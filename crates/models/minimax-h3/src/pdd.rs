//! MiniMax-H3 Parallel Decoding Distillation (PDD-8 Turbo) & `AdalnPruned` table/head-bank loaders.
//!
//! - Exact IEEE-754 float32 hexadecimal timestep formatting & parsing ([`format_f32_hex`], [`parse_f32_hex`]).
//! - [`AdalnTableLayout`] and [`AdalnPrunedHostTables`]: pre-baked per-layer AdaLN modulation
//!   tables loaded from `.safetensors` buffers, TensorFS [`Checkpoint`] components, or a mounted
//!   [`CheckpointWeightStore`].
//! - [`PddOutputHeadBank`] and [`PddOutputHeads`]: collapsed strict-FP32 per-step output head banks
//!   bound directly onto [`CheckpointWeightStore`] via disjoint step keys.
//! - [`Pdd8Schedule`] and [`Pdd8TurboOverlay`]: MiniMax-H3 PDD-8 Turbo schedule and overlay loaders.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::adapter::{LoraAdapter, LoraSet, SafetensorsArchive};
use strassen::author::CheckpointWeightStore;
use strassen_model::decode_checkpoint_tensor_f32;
use tensorfs::store::Checkpoint;

use crate::plates::{
    H3AdapterKind, H3AdapterStack, ParsedSafetensors, load_h3_adapter_safetensors_prefixed,
};
use crate::{
    H3_AUDIO_FLOW_SHIFT, H3_KEYFRAME_NOISE_AUG, H3_PDD_BLOCK_SIZE, H3_PDD_NUM_STEPS,
    H3_VIDEO_FLOW_SHIFT, H3DualSchedule, MinimaxH3Error, MinimaxH3Variant, Result,
};

pub const H3_PDD8_DEFAULT_REF: &str = "alibaba-pai/minimax-h3-turbo-lora@1.0.1";
pub const H3_OVERLAY_TABLED_FAMILY: &str = "adaln_proj.linear";

/// Canonical modality tag indices for 3-modality AdaLN tables (`video = 0`, `text = 1`, `audio = 2`).
pub const MODALITY_VIDEO_TAG: u8 = 0;
pub const MODALITY_TEXT_TAG: u8 = 1;
pub const MODALITY_AUDIO_TAG: u8 = 2;
pub const DEFAULT_MODALITY_COUNT: u64 = 3;
/// Default rectified-flow conditioning noise-augmentation floor (`0.999`).
pub const DEFAULT_CONDITION_NOISE_AUG: f32 = 0.999;

/// Disjoint weight-store key prefixes for collapsed PDD FP32 step heads so runtime LoRAs
/// targeting `proj_out` / `audio_proj_out` never mutate distilled PDD heads.
pub const PDD_VIDEO_HEAD_PREFIX: &str = "__pdd_proj_out";
pub const PDD_AUDIO_HEAD_PREFIX: &str = "__pdd_audio_proj_out";

const MODALITIES: [&str; 3] = ["video", "text", "audio"];

impl From<strassen_model::ModelError> for MinimaxH3Error {
    fn from(err: strassen_model::ModelError) -> Self {
        match err {
            strassen_model::ModelError::Cancelled => Self::Strassen(strassen::Error::Cancelled),
            strassen_model::ModelError::Strassen(s) => Self::Strassen(s),
            strassen_model::ModelError::InvalidInput(msg) => Self::Config(msg),
            other => Self::Runtime(other.to_string()),
        }
    }
}

#[inline]
fn f32_canonical_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0_f32.to_bits() } else { v.to_bits() }
}

/// Format a finite `f32` in canonical IEEE-754 hexadecimal format (`float(f32_val).hex()`).
pub fn format_f32_hex(value: f32) -> Result<String> {
    if !value.is_finite() {
        return Err(MinimaxH3Error::Config(format!(
            "cannot hex-encode non-finite float32 timestep {value}"
        )));
    }
    let bits = f64::from(value).to_bits();
    let sign = if (bits >> 63) != 0 { "-" } else { "" };
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    if exp_bits == 0 && frac == 0 {
        return Ok(format!("{sign}0x0.0p+0"));
    }
    let (lead, unbiased) = if exp_bits == 0 { (0u8, -1022) } else { (1u8, exp_bits - 1023) };
    let exp_sign = if unbiased >= 0 { "+" } else { "" };
    Ok(format!("{sign}0x{lead}.{frac:013x}p{exp_sign}{unbiased}"))
}

/// Parse an exact IEEE-754 hexadecimal float string verifying exact finite `f32` representation.
pub fn parse_f32_hex(raw: &str) -> Result<f32> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(MinimaxH3Error::Config(
            "model modulation tables contain an empty timestep label".into(),
        ));
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let rest = rest
        .strip_prefix("0x")
        .or_else(|| rest.strip_prefix("0X"))
        .ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "model modulation tables need exact float32 hexadecimal timestep labels, got {raw:?}"
            ))
        })?;
    let (mant_str, exp_str) = rest
        .split_once('p')
        .or_else(|| rest.split_once('P'))
        .ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "model modulation tables contain an invalid hex timestep label {raw:?} (missing exponent)"
            ))
        })?;
    let exp: i32 = exp_str.parse().map_err(|_| {
        MinimaxH3Error::Config(format!(
            "model modulation tables contain an invalid hex exponent in {raw:?}"
        ))
    })?;
    let (int_str, frac_str) = mant_str.split_once('.').unwrap_or((mant_str, ""));
    if int_str.is_empty() && frac_str.is_empty() {
        return Err(MinimaxH3Error::Config(format!(
            "model modulation tables contain empty mantissa in {raw:?}"
        )));
    }
    let (mut digits, mut accum, mut frac_digits_counted, mut in_frac) = (0usize, 0u128, 0i32, false);
    for ch in int_str
        .chars()
        .chain(std::iter::once('.'))
        .chain(frac_str.chars())
    {
        if ch == '.' {
            in_frac = true;
            continue;
        }
        let d = ch.to_digit(16).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "model modulation tables contain non-hex digit {ch:?} in {raw:?}"
            ))
        })?;
        if accum != 0 || d != 0 {
            if digits >= 30 {
                if d != 0 {
                    return Err(MinimaxH3Error::Config(format!(
                        "model modulation tables timestep {raw:?} exceeds exact float32 precision"
                    )));
                }
                if !in_frac {
                    frac_digits_counted -= 1;
                }
                continue;
            }
            accum = (accum << 4) | u128::from(d);
            digits += 1;
        }
        if in_frac {
            frac_digits_counted += 1;
        }
    }
    if accum == 0 {
        return Ok(if neg { -0.0_f32 } else { 0.0_f32 });
    }
    let sig_bits = 128 - accum.leading_zeros() - accum.trailing_zeros();
    if sig_bits > 24 {
        return Err(MinimaxH3Error::Config(format!(
            "model modulation tables timestep {raw:?} requires {sig_bits} significand bits (> 24-bit float32)"
        )));
    }
    let binary_exp = exp
        .checked_sub(frac_digits_counted.saturating_mul(4))
        .ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "model modulation tables exponent overflow in {raw:?}"
            ))
        })?;
    let val_f64 = (accum as f64) * 2.0_f64.powi(binary_exp);
    let signed_f64 = if neg { -val_f64 } else { val_f64 };
    if !signed_f64.is_finite() {
        return Err(MinimaxH3Error::Config(format!(
            "model modulation tables need finite float32 timestep labels, got {raw:?}"
        )));
    }
    let val_f32 = signed_f64 as f32;
    if !val_f32.is_finite() || f64::from(val_f32) != signed_f64 {
        return Err(MinimaxH3Error::Config(format!(
            "model modulation tables need exact float32 timestep labels, got {raw:?}"
        )));
    }
    Ok(val_f32)
}

// ============================================================================
// Exact AdaLN Modulation Table Layout & Pre-Baked Host Tables
// ============================================================================

#[derive(Deserialize)]
struct AdalnTableLayoutSerde {
    timesteps: Vec<f32>,
    block_keys: Vec<(usize, u8)>,
}

impl TryFrom<AdalnTableLayoutSerde> for AdalnTableLayout {
    type Error = MinimaxH3Error;
    fn try_from(raw: AdalnTableLayoutSerde) -> Result<Self> {
        Self::new(raw.timesteps, raw.block_keys)
    }
}

/// Exact ordered AdaLN row labels parsed from checkpoint `adaln_tables` or `table_keys` metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "AdalnTableLayoutSerde")]
pub struct AdalnTableLayout {
    pub timesteps: Vec<f32>,
    pub block_keys: Vec<(usize, u8)>,
    #[serde(skip)]
    timestep_to_row: BTreeMap<u32, usize>,
    #[serde(skip)]
    table_index: Vec<[Option<usize>; 3]>,
}

impl AdalnTableLayout {
    pub fn new(timesteps: Vec<f32>, block_keys: Vec<(usize, u8)>) -> Result<Self> {
        if timesteps.is_empty() || block_keys.is_empty() {
            return Err(MinimaxH3Error::Config(
                "model modulation tables must contain nonempty final-normalization and block-modulation lists".into(),
            ));
        }
        let mut timestep_to_row = BTreeMap::new();
        for (idx, &t) in timesteps.iter().enumerate() {
            if !t.is_finite() {
                return Err(MinimaxH3Error::Config(format!(
                    "model modulation tables contain non-finite timestep {t} at index {idx}"
                )));
            }
            if timestep_to_row.insert(f32_canonical_bits(t), idx).is_some() {
                return Err(MinimaxH3Error::Config(format!(
                    "model modulation tables contain duplicate final-normalization timestep {t}"
                )));
            }
        }
        let mut table_index = vec![[None; 3]; timesteps.len()];
        for (table_row, &(t_row, tag)) in block_keys.iter().enumerate() {
            if t_row >= timesteps.len() || u64::from(tag) >= DEFAULT_MODALITY_COUNT {
                return Err(MinimaxH3Error::Config(format!(
                    "model modulation tables invalid row {table_row}: (t_row={t_row}, tag={tag})"
                )));
            }
            let slot = &mut table_index[t_row][usize::from(tag)];
            if slot.is_some() {
                return Err(MinimaxH3Error::Config(format!(
                    "model modulation tables duplicate (timestep_row={t_row}, modality={tag})"
                )));
            }
            *slot = Some(table_row);
        }
        Ok(Self {
            timesteps,
            block_keys,
            timestep_to_row,
            table_index,
        })
    }

    pub fn from_config_json(value: &Value) -> Result<Self> {
        let root = value
            .get("adaln_tables")
            .or_else(|| value.get("table_keys"))
            .or_else(|| {
                value
                    .as_object()
                    .and_then(|o| o.values().find_map(|v| v.get("table_keys")))
            })
            .unwrap_or(value);
        let obj = root.as_object().ok_or_else(|| {
            MinimaxH3Error::Config(
                "model modulation tables must include final_normalization and block_modulation row labels".into(),
            )
        })?;
        let final_arr = obj
            .get("final_normalization")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
            .ok_or_else(|| {
                MinimaxH3Error::Config(
                    "model modulation tables missing nonempty final_normalization list".into(),
                )
            })?;
        let block_arr = obj
            .get("block_modulation")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
            .ok_or_else(|| {
                MinimaxH3Error::Config(
                    "model modulation tables missing nonempty block_modulation list".into(),
                )
            })?;

        let mut timesteps = Vec::with_capacity(final_arr.len());
        let mut t_index_map: BTreeMap<u32, usize> = BTreeMap::new();
        for (expected_idx, row) in final_arr.iter().enumerate() {
            let map = row.as_object().ok_or_else(|| {
                MinimaxH3Error::Config("final_normalization entry must be a JSON object".into())
            })?;
            if let Some(idx_val) = map.get("index")
                && idx_val.as_u64() != Some(expected_idx as u64)
            {
                return Err(MinimaxH3Error::Config(
                    "final_normalization rows must be in index order starting at zero".into(),
                ));
            }
            let ts_str = map
                .get("timestep")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    MinimaxH3Error::Config("missing hex timestep in final_normalization".into())
                })?;
            let t = parse_f32_hex(ts_str)?;
            if t_index_map
                .insert(f32_canonical_bits(t), expected_idx)
                .is_some()
            {
                return Err(MinimaxH3Error::Config(format!(
                    "duplicate final_normalization timestep {ts_str:?}"
                )));
            }
            timesteps.push(t);
        }

        let mut block_keys = Vec::with_capacity(block_arr.len());
        for (expected_idx, row) in block_arr.iter().enumerate() {
            let map = row.as_object().ok_or_else(|| {
                MinimaxH3Error::Config("block_modulation entry must be a JSON object".into())
            })?;
            if let Some(idx_val) = map.get("index")
                && idx_val.as_u64() != Some(expected_idx as u64)
            {
                return Err(MinimaxH3Error::Config(
                    "block_modulation rows must be in index order starting at zero".into(),
                ));
            }
            let tag = parse_modality_tag(map)?;
            let ts_str = map
                .get("timestep")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    MinimaxH3Error::Config("missing hex timestep in block_modulation".into())
                })?;
            let t = parse_f32_hex(ts_str)?;
            let &t_row = t_index_map.get(&f32_canonical_bits(t)).ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "block row {expected_idx} references timestep {ts_str:?} absent from final_normalization"
                ))
            })?;
            block_keys.push((t_row, tag));
        }
        Self::new(timesteps, block_keys)
    }

    /// Build a canonical AdaLN row layout from primary (video/image + text) and auxiliary (audio)
    /// timestep schedules plus optional conditioning floor/anchor timesteps.
    pub fn from_dual_schedule(
        primary_timesteps: &[f32],
        aux_timesteps: &[f32],
        condition_primary_floor: Option<f32>,
        condition_aux_timestep: Option<f32>,
    ) -> Result<Self> {
        let (mut timesteps, mut block_keys) = (Vec::new(), Vec::new());
        let mut t_map: BTreeMap<u32, usize> = BTreeMap::new();
        let mut seen_pairs: BTreeSet<(usize, u8)> = BTreeSet::new();
        let mut push_pair = |t: f32, tag: u8| {
            let t_row = *t_map.entry(f32_canonical_bits(t)).or_insert_with(|| {
                let idx = timesteps.len();
                timesteps.push(t);
                idx
            });
            if seen_pairs.insert((t_row, tag)) {
                block_keys.push((t_row, tag));
            }
        };
        for i in 0..primary_timesteps.len().max(aux_timesteps.len()) {
            if let Some(&tv) = primary_timesteps.get(i) {
                push_pair(tv, MODALITY_VIDEO_TAG);
                push_pair(tv, MODALITY_TEXT_TAG);
            }
            if let Some(&ta) = aux_timesteps.get(i) {
                push_pair(ta, MODALITY_AUDIO_TAG);
            }
            if let Some(floor) = condition_primary_floor
                && let Some(&tv) = primary_timesteps.get(i)
            {
                push_pair(tv.max(floor), MODALITY_VIDEO_TAG);
            }
            if let Some(cond_aux) = condition_aux_timestep {
                push_pair(cond_aux, MODALITY_AUDIO_TAG);
            }
        }
        Self::new(timesteps, block_keys)
    }

    pub fn from_schedule(
        video_timesteps: &[f32],
        audio_timesteps: &[f32],
        include_condition_video: bool,
        include_condition_audio: bool,
    ) -> Result<Self> {
        Self::from_dual_schedule(
            video_timesteps,
            audio_timesteps,
            include_condition_video.then_some(DEFAULT_CONDITION_NOISE_AUG),
            include_condition_audio.then_some(1.0_f32),
        )
    }

    #[inline]
    pub fn num_timesteps(&self) -> usize {
        self.timesteps.len()
    }

    #[inline]
    pub fn num_block_rows(&self) -> usize {
        self.block_keys.len()
    }

    pub fn lookup_timestep_row(&self, timestep: f32) -> Result<usize> {
        if !timestep.is_finite() {
            return Err(MinimaxH3Error::Config(format!(
                "model modulation tables refuse non-finite timestep {timestep}"
            )));
        }
        if let Some(&idx) = self.timestep_to_row.get(&f32_canonical_bits(timestep)) {
            return Ok(idx);
        }
        // PyTorch-baked `adaln-pruned` checkpoints can differ from Rust `1.0_f32 - sigma` by up
        // to ~1.8e-7 (1-3 ULPs of `sigma` near 1.0) while uncovered step counts sit >= 1e-3 away.
        const ADALN_TIMESTEP_ROUNDING_TOL: f32 = 1e-6;
        let mut best: Option<(f32, usize)> = None;
        for (idx, &t) in self.timesteps.iter().enumerate() {
            let diff = (t - timestep).abs();
            if diff <= ADALN_TIMESTEP_ROUNDING_TOL && best.is_none_or(|(b, _)| diff < b) {
                best = Some((diff, idx));
            }
        }
        best.map(|(_, idx)| idx).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "model modulation tables do not cover requested timestep {timestep} ({})",
                format_f32_hex(timestep).unwrap_or_default()
            ))
        })
    }

    pub fn lookup_block_row(&self, timestep: f32, token_tag: u8) -> Result<usize> {
        if u64::from(token_tag) >= DEFAULT_MODALITY_COUNT {
            return Err(MinimaxH3Error::Config(format!(
                "packed rows contain modality tag {token_tag} outside canonical 0/1/2 set"
            )));
        }
        if !timestep.is_finite() {
            return Err(MinimaxH3Error::Config(format!(
                "model modulation tables refuse non-finite timestep {timestep}"
            )));
        }
        let tag_idx = usize::from(token_tag);
        if let Some(&t_row) = self.timestep_to_row.get(&f32_canonical_bits(timestep))
            && let Some(row) = self.table_index[t_row][tag_idx]
        {
            return Ok(row);
        }
        const ADALN_TIMESTEP_ROUNDING_TOL: f32 = 1e-6;
        let mut best: Option<(f32, usize)> = None;
        for (t_row, &t) in self.timesteps.iter().enumerate() {
            let diff = (t - timestep).abs();
            if diff <= ADALN_TIMESTEP_ROUNDING_TOL
                && let Some(row) = self.table_index[t_row][tag_idx]
                && best.is_none_or(|(b, _)| diff < b)
            {
                best = Some((diff, row));
            }
        }
        if let Some((_, row)) = best {
            return Ok(row);
        }
        let _ = self.lookup_timestep_row(timestep)?;
        Err(MinimaxH3Error::Config(format!(
            "model modulation tables do not cover (timestep={timestep}, modality={} [tag={token_tag}])",
            MODALITIES[tag_idx]
        )))
    }

    pub fn require_schedule(&self, video_timesteps: &[f32], audio_timesteps: &[f32]) -> Result<()> {
        for &tv in video_timesteps {
            let _ = self.lookup_block_row(tv, MODALITY_VIDEO_TAG)?;
            let _ = self.lookup_block_row(tv, MODALITY_TEXT_TAG)?;
        }
        for &ta in audio_timesteps {
            let _ = self.lookup_block_row(ta, MODALITY_AUDIO_TAG)?;
        }
        Ok(())
    }
}

fn parse_modality_tag(row: &serde_json::Map<String, Value>) -> Result<u8> {
    let named = match row.get("modality") {
        Some(Value::String(s)) => MODALITIES
            .iter()
            .position(|&m| m == s.as_str())
            .map(|p| p as u8)
            .ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "invalid modality name {s:?}; expected video|text|audio"
                ))
            })?,
        Some(_) => return Err(MinimaxH3Error::Config("modality field must be a string".into())),
        None => u8::MAX,
    };
    let tagged = match row.get("modality_tag") {
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                MinimaxH3Error::Config("modality_tag must be integer 0, 1, or 2".into())
            })?;
            if n >= DEFAULT_MODALITY_COUNT {
                return Err(MinimaxH3Error::Config(format!(
                    "modality_tag {n} outside 0..=2"
                )));
            }
            n as u8
        }
        None => u8::MAX,
    };
    match (tagged != u8::MAX, named != u8::MAX) {
        (true, true) if tagged == named => Ok(tagged),
        (true, false) => Ok(tagged),
        (false, true) => Ok(named),
        _ => Err(MinimaxH3Error::Config(
            "model modulation tables must label modalities consistently as video=0, text=1, or audio=2".into(),
        )),
    }
}

/// Host-side parsed `AdalnPruned` table bundle loaded directly from safetensors, TensorFS, or a
/// mounted [`CheckpointWeightStore`].
#[derive(Debug, Clone, PartialEq)]
pub struct AdalnPrunedHostTables {
    pub layout: AdalnTableLayout,
    pub hidden_size: usize,
    /// Per-block `[num_block_rows, 6, hidden_size]` flattened in `f32`.
    pub block_tables: Vec<Vec<f32>>,
    /// `[num_timesteps, 2, hidden_size]` flattened in `f32`.
    pub norm_out_table: Vec<f32>,
}

impl AdalnPrunedHostTables {
    pub fn new(
        layout: AdalnTableLayout,
        hidden_size: usize,
        norm_out_table: Vec<f32>,
        block_tables: Vec<Vec<f32>>,
    ) -> Result<Self> {
        let expected_norm = layout.num_timesteps() * 2 * hidden_size;
        let expected_block = layout.num_block_rows() * 6 * hidden_size;
        if norm_out_table.len() != expected_norm {
            return Err(MinimaxH3Error::Config(format!(
                "norm_out.table len ({}) != expected ({expected_norm})",
                norm_out_table.len()
            )));
        }
        for (i, tbl) in block_tables.iter().enumerate() {
            if tbl.len() != expected_block {
                return Err(MinimaxH3Error::Config(format!(
                    "transformer_blocks.{i}.adaln_proj.table len ({}) != expected ({expected_block})",
                    tbl.len()
                )));
            }
        }
        Ok(Self {
            layout,
            hidden_size,
            block_tables,
            norm_out_table,
        })
    }

    pub fn from_safetensors_bytes(
        name: &str,
        bytes: &[u8],
        layout: AdalnTableLayout,
        num_layers: usize,
        hidden_size: usize,
    ) -> Result<Self> {
        let parsed = SafetensorsArchive::from_bytes(bytes)
            .map_err(|e| MinimaxH3Error::Runtime(format!("safetensors {name:?}: {e}")))?;
        let expected_block = [layout.num_block_rows(), 6, hidden_size];
        let mut block_tables = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let key = format!("transformer_blocks.{i}.adaln_proj.table");
            let (shape, vals) = parsed
                .read_f32(&key)
                .map_err(|e| MinimaxH3Error::Runtime(format!("safetensors {name:?}: {e}")))?;
            if shape != expected_block {
                return Err(MinimaxH3Error::Config(format!(
                    "{key} shape {shape:?} != expected {expected_block:?}"
                )));
            }
            block_tables.push(vals);
        }
        let (norm_shape, norm_out_table) = parsed
            .read_f32("norm_out.table")
            .map_err(|e| MinimaxH3Error::Runtime(format!("safetensors {name:?}: {e}")))?;
        let expected_norm = [layout.num_timesteps(), 2, hidden_size];
        if norm_shape != expected_norm {
            return Err(MinimaxH3Error::Config(format!(
                "norm_out.table shape {norm_shape:?} != expected {expected_norm:?}"
            )));
        }
        Ok(Self {
            layout,
            hidden_size,
            block_tables,
            norm_out_table,
        })
    }

    pub fn from_checkpoint_component(
        checkpoint: &Checkpoint,
        comp_name: &str,
        layout: AdalnTableLayout,
        num_layers: usize,
        hidden_size: usize,
    ) -> Result<Self> {
        let comp = checkpoint
            .component(comp_name)
            .map_err(|e| MinimaxH3Error::Runtime(format!("missing component {comp_name:?}: {e}")))?;
        let blk_shape = [layout.num_block_rows(), 6, hidden_size];
        let norm_shape = [layout.num_timesteps(), 2, hidden_size];
        let decode_key = |key: &str, expected_shape: &[usize]| -> Result<Vec<f32>> {
            let meta = comp.tensors.iter().find(|t| t.key == key).ok_or_else(|| {
                MinimaxH3Error::Runtime(format!(
                    "component {comp_name:?} missing AdaLN table {key:?}"
                ))
            })?;
            let raw = checkpoint
                .read(comp_name, key)
                .map_err(|e| MinimaxH3Error::Runtime(format!("read {comp_name}.{key}: {e}")))?;
            let (shape, vals) = decode_checkpoint_tensor_f32(key, &meta.dtype, &meta.shape, &raw)
                .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
            if shape.as_slice() != expected_shape {
                return Err(MinimaxH3Error::Config(format!(
                    "{key} shape {shape:?} != expected {expected_shape:?}"
                )));
            }
            Ok(vals)
        };
        let mut block_tables = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let key = format!("transformer_blocks.{i}.adaln_proj.table");
            block_tables.push(decode_key(&key, &blk_shape)?);
        }
        let norm_out_table = decode_key("norm_out.table", &norm_shape)?;
        Ok(Self {
            layout,
            hidden_size,
            block_tables,
            norm_out_table,
        })
    }

    pub fn from_weight_store(
        store: &CheckpointWeightStore,
        slot: &str,
        layout: AdalnTableLayout,
        num_layers: usize,
        hidden_size: usize,
    ) -> Result<Self> {
        let norm_out_table = store
            .read_f32(slot, "norm_out.table")
            .map_err(|e| MinimaxH3Error::Runtime(format!("missing {slot}:norm_out.table: {e}")))?;
        let mut block_tables = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let key = format!("transformer_blocks.{i}.adaln_proj.table");
            block_tables.push(
                store
                    .read_f32(slot, &key)
                    .map_err(|e| MinimaxH3Error::Runtime(format!("missing {slot}:{key}: {e}")))?,
            );
        }
        Self::new(layout, hidden_size, norm_out_table, block_tables)
    }

    pub fn lookup_block_row(&self, block_idx: usize, timestep: f32, token_tag: u8) -> Result<&[f32]> {
        let tbl = self.block_tables.get(block_idx).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "block_idx {block_idx} out of bounds for {} AdalnPruned blocks",
                self.block_tables.len()
            ))
        })?;
        let row = self.layout.lookup_block_row(timestep, token_tag)?;
        let stride = 6 * self.hidden_size;
        Ok(&tbl[row * stride..(row + 1) * stride])
    }

    pub fn lookup_norm_out_row(&self, timestep: f32) -> Result<&[f32]> {
        let row = self.layout.lookup_timestep_row(timestep)?;
        let stride = 2 * self.hidden_size;
        Ok(&self.norm_out_table[row * stride..(row + 1) * stride])
    }
}

// ============================================================================
// Shifted PDD Schedule & Collapsed FP32 Output Head Banks
// ============================================================================

/// Exact PDD head-fusion weighting matrix `[num_steps / block_size, num_steps]` for a shifted
/// rectified-flow schedule `t(s) = 1 - shift * s / (1 + (shift - 1) * s)`.
pub fn pdd_head_plan(shift: f64, num_steps: usize, block_size: usize) -> Result<Vec<Vec<f64>>> {
    if !shift.is_finite() || shift <= 0.0 {
        return Err(MinimaxH3Error::Config(format!(
            "PDD shift must be finite and positive, got {shift}"
        )));
    }
    if num_steps == 0 || block_size == 0 || !num_steps.is_multiple_of(block_size) {
        return Err(MinimaxH3Error::Config(format!(
            "PDD grid ({num_steps}) must be a positive multiple of block_size ({block_size})"
        )));
    }
    let grid: Vec<f64> = (0..=num_steps)
        .map(|i| {
            let s = 1.0 - (i as f64) / (num_steps as f64);
            1.0 - shift * s / (1.0 + (shift - 1.0) * s)
        })
        .collect();
    let diffs: Vec<f64> = grid.windows(2).map(|w| w[1] - w[0]).collect();
    let mut plan = vec![vec![0.0_f64; num_steps]; num_steps / block_size];
    for (b, row) in plan.iter_mut().enumerate() {
        let (start, end) = (b * block_size, (b + 1) * block_size);
        let span_sum: f64 = diffs[start..end].iter().sum();
        for i in start..end {
            row[i] = diffs[i] / span_sum;
        }
    }
    Ok(plan)
}

/// One collapsed FP32 output head bank (`weight [E, out, in]` + `bias [E, out]`).
#[derive(Debug, Clone, PartialEq)]
pub struct PddOutputHeadBank {
    pub name: String,
    pub evaluations: usize,
    pub out_features: usize,
    pub in_features: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl PddOutputHeadBank {
    pub fn new(
        name: impl Into<String>,
        evaluations: usize,
        out_features: usize,
        in_features: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self> {
        let name = name.into();
        if evaluations == 0 || out_features == 0 || in_features == 0 {
            return Err(MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: dimensions must be positive"
            )));
        }
        let expected_b = evaluations
            .checked_mul(out_features)
            .ok_or_else(|| MinimaxH3Error::Config("PddOutputHeadBank bias overflow".into()))?;
        let expected_w = expected_b
            .checked_mul(in_features)
            .ok_or_else(|| MinimaxH3Error::Config("PddOutputHeadBank weight overflow".into()))?;
        if weight.len() != expected_w || bias.len() != expected_b {
            return Err(MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: weight/bias len mismatch"
            )));
        }
        Ok(Self {
            name,
            evaluations,
            out_features,
            in_features,
            weight,
            bias,
        })
    }

    pub fn from_safetensors_bytes(
        name: &str,
        bytes: &[u8],
        weight_key: &str,
        bias_key: &str,
    ) -> Result<Self> {
        let parsed = SafetensorsArchive::from_bytes(bytes)
            .map_err(|e| MinimaxH3Error::Runtime(format!("safetensors {name:?}: {e}")))?;
        let (w_shape, w) = parsed
            .read_f32(weight_key)
            .map_err(|e| MinimaxH3Error::Runtime(format!("safetensors {name:?}: {e}")))?;
        let (b_shape, b) = parsed
            .read_f32(bias_key)
            .map_err(|e| MinimaxH3Error::Runtime(format!("safetensors {name:?}: {e}")))?;
        if w_shape.len() != 3
            || b_shape.len() != 2
            || b_shape[0] != w_shape[0]
            || b_shape[1] != w_shape[1]
        {
            return Err(MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: incompatible weight {w_shape:?} / bias {b_shape:?}"
            )));
        }
        Self::new(name, w_shape[0], w_shape[1], w_shape[2], w, b)
    }

    pub fn head_params(&self, step_idx: usize) -> Result<(&[f32], &[f32])> {
        if step_idx >= self.evaluations {
            return Err(MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {:?}: step_idx {step_idx} >= {}",
                self.name, self.evaluations
            )));
        }
        let w_stride = self.out_features * self.in_features;
        Ok((
            &self.weight[step_idx * w_stride..(step_idx + 1) * w_stride],
            &self.bias[step_idx * self.out_features..(step_idx + 1) * self.out_features],
        ))
    }

    /// Bind all per-step strict-FP32 heads onto `store` under `"{key_prefix}.{step}.{weight,bias}"`.
    pub fn bind_on_store(
        &self,
        store: &CheckpointWeightStore,
        slot: &str,
        key_prefix: &str,
    ) -> Result<()> {
        for step in 0..self.evaluations {
            let (w, b) = self.head_params(step)?;
            store
                .insert_f32(
                    slot,
                    format!("{key_prefix}.{step}.weight"),
                    [self.out_features, self.in_features],
                    w,
                )
                .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
            store
                .insert_f32(slot, format!("{key_prefix}.{step}.bias"), [self.out_features], b)
                .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
        }
        Ok(())
    }
}

/// Paired video (`proj_out`) and audio (`audio_proj_out`) collapsed FP32 output head banks.
#[derive(Debug, Clone, PartialEq)]
pub struct PddOutputHeads {
    pub video: PddOutputHeadBank,
    pub audio: PddOutputHeadBank,
}

impl PddOutputHeads {
    pub fn from_safetensors_bytes_with_keys(
        name: &str,
        bytes: &[u8],
        video_weight_key: &str,
        video_bias_key: &str,
        audio_weight_key: &str,
        audio_bias_key: &str,
    ) -> Result<Self> {
        let parsed = SafetensorsArchive::from_bytes(bytes)
            .map_err(|e| MinimaxH3Error::Runtime(format!("safetensors {name:?}: {e}")))?;
        let read = |k: &str| {
            parsed
                .read_f32(k)
                .map_err(|e| MinimaxH3Error::Runtime(format!("safetensors {name:?}: {e}")))
        };
        let (vw_shape, vw) = read(video_weight_key)?;
        let (vb_shape, vb) = read(video_bias_key)?;
        let (aw_shape, aw) = read(audio_weight_key)?;
        let (ab_shape, ab) = read(audio_bias_key)?;
        if vw_shape.len() != 3 || vb_shape.len() != 2 || aw_shape.len() != 3 || ab_shape.len() != 2
        {
            return Err(MinimaxH3Error::Config(format!(
                "PddOutputHeads {name:?}: expected 3D weights [E, out, in] and 2D biases [E, out]"
            )));
        }
        if vw_shape[0] != aw_shape[0] || vw_shape[2] != aw_shape[2] {
            return Err(MinimaxH3Error::Config(format!(
                "PddOutputHeads {name:?}: video ({vw_shape:?}) and audio ({aw_shape:?}) shapes incompatible"
            )));
        }
        Ok(Self {
            video: PddOutputHeadBank::new("proj_out", vw_shape[0], vw_shape[1], vw_shape[2], vw, vb)?,
            audio: PddOutputHeadBank::new(
                "audio_proj_out",
                aw_shape[0],
                aw_shape[1],
                aw_shape[2],
                aw,
                ab,
            )?,
        })
    }

    pub fn from_safetensors_bytes(name: &str, bytes: &[u8], prefix: Option<&str>) -> Result<Self> {
        let full = |leaf: &str| match prefix {
            Some(p) if !p.is_empty() => format!("{p}.{leaf}"),
            _ => leaf.to_owned(),
        };
        Self::from_safetensors_bytes_with_keys(
            name,
            bytes,
            &full("proj_out.weight"),
            &full("proj_out.bias"),
            &full("audio_proj_out.weight"),
            &full("audio_proj_out.bias"),
        )
    }

    #[inline]
    pub fn evaluations(&self) -> usize {
        self.video.evaluations
    }

    pub fn bind_on_store_with_prefixes(
        &self,
        store: &CheckpointWeightStore,
        slot: &str,
        video_prefix: &str,
        audio_prefix: &str,
    ) -> Result<()> {
        self.video.bind_on_store(store, slot, video_prefix)?;
        self.audio.bind_on_store(store, slot, audio_prefix)
    }

    pub fn bind_on_store(&self, store: &CheckpointWeightStore, slot: &str) -> Result<()> {
        self.bind_on_store_with_prefixes(store, slot, PDD_VIDEO_HEAD_PREFIX, PDD_AUDIO_HEAD_PREFIX)
    }
}

/// Exact PDD-8 Turbo schedule (`32`-interval grid grouped by `block_size = 4` -> `8` evaluations).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pdd8Schedule {
    pub num_intervals: usize,
    pub block_size: usize,
    pub dual: H3DualSchedule,
}

impl Pdd8Schedule {
    pub fn canonical() -> Result<Self> {
        Ok(Self {
            num_intervals: H3_PDD_NUM_STEPS,
            block_size: H3_PDD_BLOCK_SIZE,
            dual: H3DualSchedule::pdd8_turbo()?,
        })
    }

    #[inline]
    pub fn evaluations(&self) -> usize {
        self.dual.num_evaluations()
    }
    #[inline]
    pub fn video_timesteps(&self) -> &[f32] {
        &self.dual.video.timesteps
    }
    #[inline]
    pub fn audio_timesteps(&self) -> &[f32] {
        &self.dual.audio.timesteps
    }

    pub fn video_head_plan(&self) -> Result<Vec<Vec<f64>>> {
        pdd_head_plan(f64::from(H3_VIDEO_FLOW_SHIFT), self.num_intervals, self.block_size)
    }

    pub fn audio_head_plan(&self) -> Result<Vec<Vec<f64>>> {
        pdd_head_plan(f64::from(H3_AUDIO_FLOW_SHIFT), self.num_intervals, self.block_size)
    }

    pub fn default_table_layout(
        &self,
        include_condition_video: bool,
        include_condition_audio: bool,
    ) -> Result<AdalnTableLayout> {
        AdalnTableLayout::from_dual_schedule(
            &self.dual.video.timesteps,
            &self.dual.audio.timesteps,
            include_condition_video.then_some(H3_KEYFRAME_NOISE_AUG),
            include_condition_audio.then_some(1.0_f32),
        )
    }
}

/// Complete PDD-8 Turbo overlay for one MiniMax-H3 trunk (`transformer` or `transformer_ref`).
#[derive(Debug, Clone)]
pub struct Pdd8TurboOverlay {
    pub trunk: MinimaxH3Variant,
    pub model_ref: String,
    pub schedule: Pdd8Schedule,
    pub lora: LoraAdapter,
    pub heads: PddOutputHeads,
    pub adaln_layout: AdalnTableLayout,
}

impl Pdd8TurboOverlay {
    pub fn new(
        trunk: MinimaxH3Variant,
        model_ref: impl Into<String>,
        schedule: Pdd8Schedule,
        lora: LoraAdapter,
        heads: PddOutputHeads,
        adaln_layout: AdalnTableLayout,
    ) -> Result<Self> {
        if heads.evaluations() != schedule.evaluations() {
            return Err(MinimaxH3Error::Config(format!(
                "PDD-8 heads evaluations ({}) != schedule evaluations ({})",
                heads.evaluations(),
                schedule.evaluations()
            )));
        }
        for target in lora.target_modules() {
            if target.contains(H3_OVERLAY_TABLED_FAMILY) {
                return Err(MinimaxH3Error::Config(format!(
                    "PDD-8 linear overlay refuses {H3_OVERLAY_TABLED_FAMILY:?} site {target:?}"
                )));
            }
        }
        adaln_layout.require_schedule(schedule.video_timesteps(), schedule.audio_timesteps())?;
        Ok(Self {
            trunk,
            model_ref: model_ref.into(),
            schedule,
            lora,
            heads,
            adaln_layout,
        })
    }

    pub fn from_safetensors_bytes(
        trunk: MinimaxH3Variant,
        bytes: &[u8],
        adaln_layout: AdalnTableLayout,
        strength: f32,
    ) -> Result<Self> {
        let name = format!("{}_turbo", trunk.component_name());
        let parsed = ParsedSafetensors::parse(&name, bytes)?;
        let trunk_prefix = match trunk {
            MinimaxH3Variant::Ref2va => "ref2va_turbo",
            MinimaxH3Variant::Fl2va | MinimaxH3Variant::Custom => "fl2va_turbo",
        };
        let dotted = format!("{trunk_prefix}.");
        let (head_prefix, lora_prefix) = if parsed.entries.keys().any(|k| k.starts_with(&dotted)) {
            (Some(trunk_prefix), Some(dotted.as_str()))
        } else {
            (None, None)
        };
        let loaded = load_h3_adapter_safetensors_prefixed(
            &name,
            H3AdapterKind::Pdd8Turbo,
            bytes,
            strength,
            lora_prefix,
        )?;
        let heads = PddOutputHeads::from_safetensors_bytes(&name, bytes, head_prefix)?;
        Self::new(
            trunk,
            H3_PDD8_DEFAULT_REF,
            Pdd8Schedule::canonical()?,
            loaded.adapter,
            heads,
            adaln_layout,
        )
    }

    pub fn compose_with_stack(&self, stack: &H3AdapterStack) -> H3AdapterStack {
        let mut out = H3AdapterStack::new();
        out.push_lora_adapter(H3AdapterKind::Pdd8Turbo, self.lora.clone());
        for ad in stack.entries() {
            out.push(ad.clone());
        }
        out
    }

    pub fn to_lora_set(&self) -> LoraSet {
        LoraSet::empty().with_adapter(self.lora.clone())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn build_test_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let (mut header, mut payload) = (BTreeMap::<String, Value>::new(), Vec::new());
        for &(key, shape, vals) in tensors {
            let start = payload.len();
            for &v in vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                key.to_owned(),
                json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()] }),
            );
        }
        let hdr = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::with_capacity(8 + hdr.len() + payload.len());
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn f32_hex_roundtrip_and_rejects_non_finite_or_inexact() {
        for &v in &[0.0_f32, -0.0_f32, 1.0_f32, 0.25_f32, 0.999_f32, -3.5_f32] {
            let h = format_f32_hex(v).unwrap();
            assert_eq!(parse_f32_hex(&h).unwrap().to_bits(), v.to_bits());
        }
        assert!(format_f32_hex(f32::NAN).is_err());
        assert!(format_f32_hex(f32::INFINITY).is_err());
        assert!(parse_f32_hex("").is_err());
        assert!(parse_f32_hex("0.5").is_err());
        assert!(parse_f32_hex("0x1.0000008000000p+0").is_err());
    }

    #[test]
    fn adaln_table_lookup_tolerates_f32_schedule_rounding_and_refuses_uncovered() {
        let t_ckpt = parse_f32_hex("0x1.642c800000000p-4").unwrap();
        let t_rust = parse_f32_hex("0x1.642ca00000000p-4").unwrap();
        let t_qtr_a = parse_f32_hex("0x1.0000000000000p-2").unwrap();
        let t_qtr_vt = parse_f32_hex("0x1.0000040000000p-2").unwrap();
        let layout = AdalnTableLayout::new(
            vec![t_ckpt, t_qtr_a, t_qtr_vt],
            vec![
                (0, MODALITY_VIDEO_TAG),
                (0, MODALITY_TEXT_TAG),
                (1, MODALITY_AUDIO_TAG),
                (2, MODALITY_VIDEO_TAG),
                (2, MODALITY_TEXT_TAG),
            ],
        )
        .unwrap();

        assert_eq!(layout.lookup_timestep_row(t_ckpt).unwrap(), 0);
        assert_eq!(layout.lookup_timestep_row(t_rust).unwrap(), 0);
        assert_eq!(
            layout.lookup_block_row(t_rust, MODALITY_VIDEO_TAG).unwrap(),
            0
        );
        assert_eq!(
            layout.lookup_block_row(t_rust, MODALITY_TEXT_TAG).unwrap(),
            1
        );
        assert_eq!(
            layout.lookup_block_row(t_qtr_vt, MODALITY_AUDIO_TAG).unwrap(),
            2
        );
        assert!(layout.lookup_block_row(t_ckpt, MODALITY_AUDIO_TAG).is_err());
        assert!(layout.lookup_timestep_row(0.090_f32).is_err());
        assert!(layout.lookup_block_row(0.090_f32, MODALITY_VIDEO_TAG).is_err());
    }

    #[test]
    fn adaln_tables_heads_and_pdd8_schedule_roundtrip_and_bind_on_store() {
        let (t0, t1) = (format_f32_hex(0.0).unwrap(), format_f32_hex(0.5).unwrap());
        let cfg = json!({
            "custom_ns": {
                "table_keys": {
                    "final_normalization": [{ "index": 0, "timestep": t0 }, { "index": 1, "timestep": t1 }],
                    "block_modulation": [
                        { "index": 0, "modality": "video", "modality_tag": 0, "timestep": t0 },
                        { "index": 1, "modality": "text",  "modality_tag": 1, "timestep": t0 },
                        { "index": 2, "modality": "audio", "modality_tag": 2, "timestep": t1 }
                    ]
                }
            }
        });
        let layout = AdalnTableLayout::from_config_json(&cfg).unwrap();
        assert_eq!((layout.num_timesteps(), layout.num_block_rows()), (2, 3));

        let hidden = 4usize;
        let blk0: Vec<f32> = (0..(3 * 6 * hidden)).map(|i| i as f32).collect();
        let norm: Vec<f32> = (0..(2 * 2 * hidden)).map(|i| i as f32 * 0.5).collect();
        let tbl_bytes = build_test_safetensors(&[
            ("transformer_blocks.0.adaln_proj.table", &[3, 6, hidden], &blk0),
            ("norm_out.table", &[2, 2, hidden], &norm),
        ]);
        let host_tbls =
            AdalnPrunedHostTables::from_safetensors_bytes("t", &tbl_bytes, layout, 1, hidden)
                .unwrap();
        assert_eq!(
            host_tbls.lookup_norm_out_row(0.5).unwrap(),
            &norm[2 * hidden..4 * hidden]
        );
        assert_eq!(
            host_tbls
                .lookup_block_row(0, 0.5, MODALITY_AUDIO_TAG)
                .unwrap(),
            &blk0[2 * 6 * hidden..3 * 6 * hidden]
        );

        let vw: Vec<f32> = (0..(2 * 3 * 4)).map(|i| i as f32).collect();
        let vb: Vec<f32> = (0..(2 * 3)).map(|i| i as f32 * 0.1).collect();
        let aw: Vec<f32> = (0..(2 * 2 * 4)).map(|i| -(i as f32)).collect();
        let ab: Vec<f32> = (0..(2 * 2)).map(|i| i as f32 * 0.2).collect();
        let head_bytes = build_test_safetensors(&[
            ("pfx.proj_out.weight", &[2, 3, 4], &vw),
            ("pfx.proj_out.bias", &[2, 3], &vb),
            ("pfx.audio_proj_out.weight", &[2, 2, 4], &aw),
            ("pfx.audio_proj_out.bias", &[2, 2], &ab),
        ]);
        let heads =
            PddOutputHeads::from_safetensors_bytes("heads", &head_bytes, Some("pfx")).unwrap();
        let store = CheckpointWeightStore::new();
        heads.bind_on_store(&store, "model").unwrap();
        assert_eq!(
            store
                .read_f32("model", &format!("{PDD_VIDEO_HEAD_PREFIX}.1.bias"))
                .unwrap(),
            &vb[3..6]
        );
        assert_eq!(
            store
                .read_f32("model", &format!("{PDD_AUDIO_HEAD_PREFIX}.0.bias"))
                .unwrap(),
            &ab[0..2]
        );

        let sched = Pdd8Schedule::canonical().unwrap();
        assert_eq!(sched.evaluations(), 8);
        for row in sched.video_head_plan().unwrap() {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        for row in sched.audio_head_plan().unwrap() {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        let s_layout = sched.default_table_layout(true, true).unwrap();
        s_layout
            .require_schedule(sched.video_timesteps(), sched.audio_timesteps())
            .unwrap();
    }
}
