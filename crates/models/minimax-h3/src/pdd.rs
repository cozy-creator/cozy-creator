//! `AdalnPruned` exact timestep/modality modulation tables and PDD-8 Turbo 8-step fast video
//! overlay (`alibaba-pai/minimax-h3-turbo-lora@1.0.1`, `xs-238` Track B).
//!
//! Matches the authoritative Python `minimax-h3` implementation (`adaln_pruned.py`, `overlay.py`,
//! `preparation/table_layout.py`, `preparation/turbo.py`):
//! - **Exact `f32` hex-labeled `AdalnPruned` tables (`AdalnTableLayout` + `AdalnPrunedTables`):**
//!   parses canonical IEEE-754 float32 hexadecimal labels from `config.adaln_tables` or
//!   `config.cozy_h3.table_keys`, maps `(timestep_f32, token_tag)` directly to baked
//!   `transformer_blocks.{i}.adaln_proj.table` (`[num_block_rows, 6, hidden_size]`) and
//!   `norm_out.table` (`[num_timesteps, 2, hidden_size]`) rows with zero runtime AdaLN projection,
//!   and refuses missing `(timestep, token_tag)` pairs loudly.
//! - **PDD-8 Turbo (`Pdd8TurboOverlay`):**
//!   - 32-interval Parallel Decoding Distillation grouped by `block_size = 4` -> `8` evaluations
//!     (`video` shift `12.0`, `audio` shift `3.0`).
//!   - Rank-64 LoRA across all `312` sites (`(2 refiner + 50 transformer) × 6` linear families:
//!     `attn.to_q`, `attn.to_k`, `attn.to_v`, `attn.to_out.0`, `ff.net.0.proj`, `ff.net.2`),
//!     executing in deterministic `4096`-row chunks (`H3_PDD8_LORA_ROW_CHUNK`) or baking into
//!     `strassen::v1::adapter::LoraSet`.
//!   - 8 collapsed FP32 output heads (`PddOutputHeads`: `proj_out` & `audio_proj_out`), evaluated
//!     in `1024`-row zero-padded chunks (`H3_PDD8_HEAD_ROW_CHUNK`) so full tiles and tails execute
//!     identical FP32 reduction geometry across Ulysses partitions.
//!   - Supports BOTH trunks (`transformer` / FL2VA and `transformer_ref` / Ref2VA) and composes
//!     cleanly with stacked plate / `orb360` / user LoRAs!

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use serde::{Deserialize, Serialize};
use serde_json::Value;
#[cfg(test)]
use strassen::adapter::LoraDelta;
use strassen::adapter::{
    LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, f16_bits_to_f32,
};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::nn::{AdalnTable, Linear, contiguous, to_dtype};
use strassen::scheduler::bf16_bits_to_f32;
use strassen::tensor::{DType, DimVec, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightTensor};
use tensorfs::format::Dtype as TensorFsDtype;
use tensorfs::store::Checkpoint;

use crate::plates::{
    H3AdapterKind, H3AdapterStack, H3LoadedAdapter, ParsedSafetensors,
    load_h3_adapter_safetensors_prefixed,
};
use crate::{
    H3_AUDIO_FLOW_SHIFT, H3_AUDIO_TAG, H3_KEYFRAME_NOISE_AUG, H3_MODALITY_NUM, H3_PDD_BLOCK_SIZE,
    H3_PDD_NUM_STEPS, H3_TEXT_TAG, H3_VIDEO_FLOW_SHIFT, H3_VIDEO_TAG,
    H3DualSchedule, MinimaxH3Config, MinimaxH3Error, MinimaxH3Variant, Result, pdd_head_plan,
};

/// Default Hub model ref for the standalone PDD-8 Turbo overlay (`fl2va_turbo` + `ref2va_turbo`).
pub const H3_PDD8_DEFAULT_REF: &str = "alibaba-pai/minimax-h3-turbo-lora@1.0.1";
/// Canonical PDD-8 LoRA rank (`64`).
pub const H3_PDD8_LORA_RANK: usize = 64;
/// Canonical PDD-8 LoRA alpha (`64.0`, i.e. scale `1.0`).
pub const H3_PDD8_LORA_ALPHA: f32 = 64.0;
/// Fixed row chunk for PDD-8 LoRA GEMM updates (`overlay.py::_LORA_ROW_CHUNK = 4096`).
pub const H3_PDD8_LORA_ROW_CHUNK: usize = 4096;
/// Fixed row chunk for FP32 collapsed output heads (`overlay.py::_HEAD_ROW_CHUNK = 1024`).
pub const H3_PDD8_HEAD_ROW_CHUNK: usize = 1024;
/// Six linear families targeted by PDD-8 Turbo and Regenerate-2K overlays (`overlay.py::LORA_FAMILIES`).
pub const H3_OVERLAY_LORA_FAMILIES: [&str; 6] = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
];
/// Seventh linear family baked offline into AdaLN tables (refused as a runtime linear overlay site).
pub const H3_OVERLAY_TABLED_FAMILY: &str = "adaln_proj.linear";
/// Canonical total linear LoRA sites for a 2-refiner + 50-transformer H3 trunk (`52 * 6 = 312`).
pub const H3_PDD8_CANONICAL_SITE_COUNT: usize = 312;

const MODALITIES: [&str; 3] = ["video", "text", "audio"];

// ============================================================================
// Exact IEEE-754 Binary32 Hexadecimal Timestep Encoding (`table_layout.py`)
// ============================================================================

/// Normalize `-0.0` to `+0.0` and return exact IEEE-754 binary32 bit pattern for map keys.
#[inline]
fn f32_canonical_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0_f32.to_bits() } else { v.to_bits() }
}

/// Format a finite `f32` in Python `float(f32_val).hex()` canonical IEEE-754 hexadecimal format
/// (e.g. `0.0 -> "0x0.0p+0"`, `1.0 -> "0x1.0000000000000p+0"`).
pub fn format_f32_hex(value: f32) -> Result<String> {
    if !value.is_finite() {
        return Err(MinimaxH3Error::Schedule(format!(
            "cannot hex-encode non-finite float32 timestep {value}"
        )));
    }
    let d = f64::from(value);
    let bits = d.to_bits();
    let sign = if (bits >> 63) != 0 { "-" } else { "" };
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    if exp_bits == 0 && frac == 0 {
        return Ok(format!("{sign}0x0.0p+0"));
    }
    let (lead, unbiased) = if exp_bits == 0 {
        (0u8, -1022)
    } else {
        (1u8, exp_bits - 1023)
    };
    let exp_sign = if unbiased >= 0 { "+" } else { "" };
    Ok(format!("{sign}0x{lead}.{frac:013x}p{exp_sign}{unbiased}"))
}

/// Parse an exact IEEE-754 hexadecimal float string (`[+-]?0x[0-9a-fA-F]+(\.[0-9a-fA-F]+)?p[+-]?[0-9]+`)
/// and verify that it represents an exact finite `f32` value (matching `table_layout.py::_timestep`).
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
    let (int_str, frac_str) = match mant_str.split_once('.') {
        Some((i, f)) => (i, f),
        None => (mant_str, ""),
    };
    if int_str.is_empty() && frac_str.is_empty() {
        return Err(MinimaxH3Error::Config(format!(
            "model modulation tables contain empty mantissa in {raw:?}"
        )));
    }
    // Parse exact mantissa bits into u128 (up to 32 hex digits = 128 bits, plenty for f64/f32).
    let mut digits = 0usize;
    let mut accum: u128 = 0;
    let mut frac_digits_counted: i32 = 0;
    let mut in_frac = false;
    for ch in int_str.chars().chain(std::iter::once('.')).chain(frac_str.chars()) {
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

    // Verify the exact significand fits within IEEE-754 binary32's 24-bit mantissa BEFORE
    // widening to f64 (prevents >53-bit hex literals from silently rounding into an f32!).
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

    // Compute exact value in f64 via ldexp (`accum * 2^binary_exp`) and check exact f32 roundtrip.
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
// `AdalnPruned` Exact Timestep/Modality Table Layout & Runtime Lookup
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

/// Exact ordered AdaLN row labels parsed from `config.adaln_tables` or `config.cozy_h3.table_keys`
/// (exact port of `packages/minimax-h3/minimax_h3/preparation/table_layout.py::TableLayout`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "AdalnTableLayoutSerde")]
pub struct AdalnTableLayout {
    /// Ordered unique float32 timesteps indexing `norm_out.table` (`[num_timesteps, 2, hidden]`).
    pub timesteps: Vec<f32>,
    /// Ordered `(timestep_row, modality_tag)` pairs indexing `adaln_proj.table` (`[num_block_rows, 6, hidden]`).
    pub block_keys: Vec<(usize, u8)>,
    /// Exact float32 bits -> `timestep_row` map.
    #[serde(skip)]
    timestep_to_row: BTreeMap<u32, usize>,
    /// Dense `[num_timesteps][3]` -> sparse `adaln_proj.table` row index (`None` if uncovered).
    #[serde(skip)]
    table_index: Vec<[Option<usize>; 3]>,
}

impl AdalnTableLayout {
    /// Construct and validate an [`AdalnTableLayout`] from explicit `timesteps` and `block_keys`.
    pub fn new(timesteps: Vec<f32>, block_keys: Vec<(usize, u8)>) -> Result<Self> {
        if timesteps.is_empty() || block_keys.is_empty() {
            return Err(MinimaxH3Error::Config(
                "model modulation tables must contain nonempty final-normalization and block-modulation lists"
                    .into(),
            ));
        }
        let mut timestep_to_row = BTreeMap::new();
        for (idx, &t) in timesteps.iter().enumerate() {
            if !t.is_finite() {
                return Err(MinimaxH3Error::Config(format!(
                    "model modulation tables contain non-finite timestep {t} at index {idx}"
                )));
            }
            let bits = f32_canonical_bits(t);
            if timestep_to_row.insert(bits, idx).is_some() {
                return Err(MinimaxH3Error::Config(format!(
                    "model modulation tables contain duplicate final-normalization timestep {t}"
                )));
            }
        }
        let mut table_index = vec![[None; 3]; timesteps.len()];
        for (table_row, &(t_row, tag)) in block_keys.iter().enumerate() {
            if t_row >= timesteps.len() {
                return Err(MinimaxH3Error::Config(format!(
                    "model modulation tables block row {table_row} references out-of-range timestep index {t_row}"
                )));
            }
            if u64::from(tag) >= H3_MODALITY_NUM {
                return Err(MinimaxH3Error::Config(format!(
                    "model modulation tables must label modalities as video=0, text=1, or audio=2; got {tag}"
                )));
            }
            let slot = &mut table_index[t_row][usize::from(tag)];
            if slot.is_some() {
                return Err(MinimaxH3Error::Config(format!(
                    "model modulation tables contain duplicate (timestep_row={t_row}, modality={tag}) pair"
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

    /// Parse `AdalnTableLayout` from a JSON config value.
    ///
    /// Accepts:
    /// - Direct table-keys object `{"final_normalization": [...], "block_modulation": [...]}`
    /// - Wrapped `{"adaln_tables": {...}}`
    /// - Wrapped `{"cozy_h3": {"table_keys": {...}}}`
    pub fn from_config_json(value: &Value) -> Result<Self> {
        let root = if let Some(inner) = value.get("adaln_tables") {
            inner
        } else if let Some(inner) = value.get("cozy_h3").and_then(|c| c.get("table_keys")) {
            inner
        } else if let Some(inner) = value.get("table_keys") {
            inner
        } else {
            value
        };
        let obj = root.as_object().ok_or_else(|| {
            MinimaxH3Error::Config(
                "model modulation tables must include final_normalization and block_modulation row labels"
                    .into(),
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
                MinimaxH3Error::Config(
                    "final_normalization entry must be a JSON object".into(),
                )
            })?;
            if let Some(idx_val) = map.get("index")
                && idx_val.as_u64() != Some(expected_idx as u64)
            {
                return Err(MinimaxH3Error::Config(
                    "model modulation tables need final_normalization rows in index order starting at zero"
                        .into(),
                ));
            }
            let ts_str = map.get("timestep").and_then(Value::as_str).ok_or_else(|| {
                MinimaxH3Error::Config(
                    "model modulation tables need exact float32 hexadecimal timestep labels".into(),
                )
            })?;
            let t = parse_f32_hex(ts_str)?;
            let bits = f32_canonical_bits(t);
            if t_index_map.insert(bits, expected_idx).is_some() {
                return Err(MinimaxH3Error::Config(format!(
                    "model modulation tables contain duplicate final_normalization timestep {ts_str:?}"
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
                    "model modulation tables need block_modulation rows in index order starting at zero"
                        .into(),
                ));
            }
            let tag = parse_modality_tag(map)?;
            let ts_str = map.get("timestep").and_then(Value::as_str).ok_or_else(|| {
                MinimaxH3Error::Config(
                    "model modulation tables need exact float32 hexadecimal timestep labels".into(),
                )
            })?;
            let t = parse_f32_hex(ts_str)?;
            let bits = f32_canonical_bits(t);
            let &t_row = t_index_map.get(&bits).ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "model modulation tables block row {expected_idx} references timestep {ts_str:?} absent from final_normalization"
                ))
            })?;
            block_keys.push((t_row, tag));
        }

        Self::new(timesteps, block_keys)
    }

    /// Serialize this layout into the canonical `cozy_h3.table_keys` / `adaln_tables` JSON object
    /// with exact IEEE-754 float32 hexadecimal labels.
    pub fn to_config_json(&self) -> Result<Value> {
        let mut final_norm = Vec::with_capacity(self.timesteps.len());
        for (i, &t) in self.timesteps.iter().enumerate() {
            final_norm.push(serde_json::json!({
                "index": i,
                "timestep": format_f32_hex(t)?,
            }));
        }
        let mut block_mod = Vec::with_capacity(self.block_keys.len());
        for (i, &(t_row, tag)) in self.block_keys.iter().enumerate() {
            block_mod.push(serde_json::json!({
                "index": i,
                "timestep": format_f32_hex(self.timesteps[t_row])?,
                "modality": MODALITIES[usize::from(tag)],
                "modality_tag": tag,
            }));
        }
        Ok(serde_json::json!({
            "final_normalization": final_norm,
            "block_modulation": block_mod,
        }))
    }

    /// Build the canonical first-distinct layout covering paired `(video_timesteps, audio_timesteps)`
    /// plus optional visual (`max(t_v, 0.999)`) and audio (`1.0`) conditioning rows.
    pub fn from_schedule(
        video_timesteps: &[f32],
        audio_timesteps: &[f32],
        include_condition_video: bool,
        include_condition_audio: bool,
    ) -> Result<Self> {
        let mut timesteps = Vec::new();
        let mut t_map: BTreeMap<u32, usize> = BTreeMap::new();
        let mut block_keys = Vec::new();
        let mut seen_pairs: BTreeSet<(usize, u8)> = BTreeSet::new();

        let mut push_pair = |t: f32, tag: u8| {
            let bits = f32_canonical_bits(t);
            let t_row = *t_map.entry(bits).or_insert_with(|| {
                let idx = timesteps.len();
                timesteps.push(t);
                idx
            });
            if seen_pairs.insert((t_row, tag)) {
                block_keys.push((t_row, tag));
            }
        };

        let steps = video_timesteps.len().max(audio_timesteps.len());
        // Match Python `preparation/plans.py::_EXPECTED_CLASSES` order:
        // (target_video, text, target_audio, condition_video, condition_audio).
        for i in 0..steps {
            if let Some(&tv) = video_timesteps.get(i) {
                push_pair(tv, H3_VIDEO_TAG);
                push_pair(tv, H3_TEXT_TAG);
            }
            if let Some(&ta) = audio_timesteps.get(i) {
                push_pair(ta, H3_AUDIO_TAG);
            }
            if include_condition_video
                && let Some(&tv) = video_timesteps.get(i)
            {
                push_pair(tv.max(H3_KEYFRAME_NOISE_AUG), H3_VIDEO_TAG);
            }
            if include_condition_audio {
                push_pair(1.0_f32, H3_AUDIO_TAG);
            }
        }
        Self::new(timesteps, block_keys)
    }

    /// Number of unique timesteps (`norm_out.table` rows).
    #[inline]
    pub fn num_timesteps(&self) -> usize {
        self.timesteps.len()
    }

    /// Number of `(timestep, modality)` pairs (`adaln_proj.table` rows).
    #[inline]
    pub fn num_block_rows(&self) -> usize {
        self.block_keys.len()
    }

    /// Map an exact float32 `timestep` to its `norm_out.table` row index; refuses missing values loudly.
    pub fn lookup_timestep_row(&self, timestep: f32) -> Result<usize> {
        if !timestep.is_finite() {
            return Err(MinimaxH3Error::Schedule(format!(
                "model modulation tables refuse non-finite timestep {timestep}"
            )));
        }
        self.timestep_to_row
            .get(&f32_canonical_bits(timestep))
            .copied()
            .ok_or_else(|| {
                MinimaxH3Error::Schedule(format!(
                    "model modulation tables do not cover requested timestep {timestep} ({}); select a covered step count or regenerate the tables",
                    format_f32_hex(timestep).unwrap_or_default()
                ))
            })
    }

    /// Map an exact `(timestep, token_tag)` pair to its sparse `adaln_proj.table` row index;
    /// refuses invalid tags or missing `(timestep, tag)` pairs loudly!
    pub fn lookup_block_row(&self, timestep: f32, token_tag: u8) -> Result<usize> {
        if u64::from(token_tag) >= H3_MODALITY_NUM {
            return Err(MinimaxH3Error::Schedule(format!(
                "packed rows contain modality tag {token_tag} outside canonical 0/1/2 set"
            )));
        }
        let t_row = self.lookup_timestep_row(timestep)?;
        self.table_index[t_row][usize::from(token_tag)].ok_or_else(|| {
            MinimaxH3Error::Schedule(format!(
                "model modulation tables do not cover requested (timestep={timestep}, modality={} [tag={token_tag}]); regenerate tables with coverage for this reference type",
                MODALITIES[usize::from(token_tag)]
            ))
        })
    }

    /// Validate that every target `(video, 0|1)` and `(audio, 2)` pair in a schedule is covered
    /// before entering the denoise loop (exact port of `TableLayout.require`).
    pub fn require_schedule(&self, video_timesteps: &[f32], audio_timesteps: &[f32]) -> Result<()> {
        for &tv in video_timesteps {
            let _ = self.lookup_block_row(tv, H3_VIDEO_TAG)?;
            let _ = self.lookup_block_row(tv, H3_TEXT_TAG)?;
        }
        for &ta in audio_timesteps {
            let _ = self.lookup_block_row(ta, H3_AUDIO_TAG)?;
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
                    "model modulation tables invalid modality name {s:?}; expected video|text|audio"
                ))
            })?,
        Some(_) => {
            return Err(MinimaxH3Error::Config(
                "model modulation tables modality field must be a string".into(),
            ));
        }
        None => u8::MAX,
    };
    let tagged = match row.get("modality_tag") {
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                MinimaxH3Error::Config(
                    "model modulation tables modality_tag must be integer 0, 1, or 2".into(),
                )
            })?;
            if n >= H3_MODALITY_NUM {
                return Err(MinimaxH3Error::Config(format!(
                    "model modulation tables modality_tag {n} outside 0..=2"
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
            "model modulation tables must label modalities consistently as video=0, text=1, or audio=2"
                .into(),
        )),
    }
}

/// Baked `AdalnPruned` modulation table set backed by `strassen::v1::nn::AdalnTable` weights
/// (`transformer_blocks.{i}.adaln_proj.table` `[num_block_rows, 6, hidden]` + `norm_out.table`
/// `[num_timesteps, 2, hidden]`).
#[derive(Debug, Clone)]
pub struct AdalnPrunedTables {
    pub layout: AdalnTableLayout,
    pub hidden_size: usize,
    pub block_tables: Vec<AdalnTable>,
    pub norm_out_table: AdalnTable,
}

impl AdalnPrunedTables {
    /// Declare and bind every `adaln_proj.table` and `norm_out.table` tensor via [`WeightLoader`].
    pub fn load(
        config: &MinimaxH3Config,
        layout: AdalnTableLayout,
        loader: &WeightLoader,
    ) -> Result<Self> {
        let hidden = config.hidden_size as usize;
        let num_block_rows = layout.num_block_rows();
        let num_timesteps = layout.num_timesteps();
        let mut block_tables = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let tbl = loader.adaln_table(
                &format!("transformer_blocks.{i}.adaln_proj.table"),
                num_block_rows,
                6,
                hidden,
            )?;
            block_tables.push(tbl);
        }
        let norm_out_table = loader.adaln_table("norm_out.table", num_timesteps, 2, hidden)?;
        Ok(Self {
            layout,
            hidden_size: hidden,
            block_tables,
            norm_out_table,
        })
    }

    /// Look up the 6 baked modulation vectors (`[shift_msa, scale_msa, gate_msa, shift_mlp,
    /// scale_mlp, gate_mlp]`, each `[hidden_size]`) for `(block_idx, timestep, token_tag)` with
    /// zero runtime AdaLN projection overhead. Refuses missing `(timestep, tag)` pairs loudly!
    pub fn block_modulation(
        &self,
        ctx: &StepCtx,
        block_idx: usize,
        timestep: f32,
        token_tag: u8,
    ) -> Result<[Tensor; 6]> {
        let tbl = self.block_tables.get(block_idx).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "AdalnPruned block_idx {block_idx} out of bounds for {} layers",
                self.block_tables.len()
            ))
        })?;
        let row_idx = self.layout.lookup_block_row(timestep, token_tag)?;
        let chunks = tbl.lookup(ctx, row_idx)?;
        chunks.try_into().map_err(|v: Vec<Tensor>| {
            MinimaxH3Error::Runtime(format!(
                "AdalnPruned block table expected 6 chunks, got {}",
                v.len()
            ))
        })
    }

    /// Look up the 2 baked final-norm modulation vectors (`[shift, scale]`, each `[hidden_size]`)
    /// for `timestep`. Refuses missing timesteps loudly!
    pub fn norm_out_modulation(&self, ctx: &StepCtx, timestep: f32) -> Result<[Tensor; 2]> {
        let row_idx = self.layout.lookup_timestep_row(timestep)?;
        let chunks = self.norm_out_table.lookup(ctx, row_idx)?;
        chunks.try_into().map_err(|v: Vec<Tensor>| {
            MinimaxH3Error::Runtime(format!(
                "AdalnPruned norm_out table expected 2 chunks, got {}",
                v.len()
            ))
        })
    }

    /// Validate that every `(timestep, token_tag)` pair present in a packed step is covered.
    pub fn validate_step_pairs(&self, pairs: &[(f32, u8)]) -> Result<()> {
        for &(t, tag) in pairs {
            let _ = self.layout.lookup_block_row(t, tag)?;
        }
        Ok(())
    }
}

/// Host-side parsed `AdalnPruned` table bundle loaded directly from safetensors bytes
/// (convenient for offline verification, baking, or building `WeightLoader::from_host_bytes_map`).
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
    /// Load `transformer_blocks.{0..num_layers}.adaln_proj.table` and `norm_out.table` from
    /// safetensors bytes, validating exact shapes against `layout` and `hidden_size`.
    pub fn from_safetensors_bytes(
        name: &str,
        bytes: &[u8],
        layout: AdalnTableLayout,
        num_layers: usize,
        hidden_size: usize,
    ) -> Result<Self> {
        let parsed = ParsedSafetensors::parse(name, bytes)?;
        let expected_block_shape = [layout.num_block_rows(), 6, hidden_size];
        let mut block_tables = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let key = format!("transformer_blocks.{i}.adaln_proj.table");
            let (shape, vals) = parsed.read_f32(&key)?;
            if shape != expected_block_shape {
                return Err(MinimaxH3Error::Config(format!(
                    "{key} shape {shape:?} != expected {expected_block_shape:?}"
                )));
            }
            block_tables.push(vals);
        }
        let (norm_shape, norm_out_table) = parsed.read_f32("norm_out.table")?;
        let expected_norm_shape = [layout.num_timesteps(), 2, hidden_size];
        if norm_shape != expected_norm_shape {
            return Err(MinimaxH3Error::Config(format!(
                "norm_out.table shape {norm_shape:?} != expected {expected_norm_shape:?}"
            )));
        }
        Ok(Self {
            layout,
            hidden_size,
            block_tables,
            norm_out_table,
        })
    }

    /// Load `transformer_blocks.{0..num_layers}.adaln_proj.table` and `norm_out.table` directly
    /// from a `cozytensors/1` [`Checkpoint`] component in parallel without round-tripping through
    /// synthetic `.safetensors` serialization buffers.
    pub fn from_checkpoint_component(
        checkpoint: &Checkpoint,
        comp_name: &str,
        layout: AdalnTableLayout,
        num_layers: usize,
        hidden_size: usize,
    ) -> Result<Self> {
        let comp = checkpoint.component(comp_name).map_err(|e| {
            MinimaxH3Error::Config(format!("missing component {comp_name:?}: {e}"))
        })?;
        let expected_block_shape = [layout.num_block_rows() as u64, 6, hidden_size as u64];
        let expected_norm_shape = [layout.num_timesteps() as u64, 2, hidden_size as u64];

        let expected_block_elems = layout.num_block_rows() * 6 * hidden_size;
        let expected_norm_elems = layout.num_timesteps() * 2 * hidden_size;
        let mut jobs: Vec<(String, TensorFsDtype, usize)> = Vec::with_capacity(num_layers + 1);
        for i in 0..num_layers {
            let key = format!("transformer_blocks.{i}.adaln_proj.table");
            let meta = comp
                .tensors
                .iter()
                .find(|t| t.key == key)
                .ok_or_else(|| {
                    MinimaxH3Error::Config(format!(
                        "component {comp_name:?} missing required AdaLN table {key:?}"
                    ))
                })?;
            if meta.shape.as_slice() != expected_block_shape {
                return Err(MinimaxH3Error::Config(format!(
                    "{key} shape {:?} != expected {expected_block_shape:?}",
                    meta.shape
                )));
            }
            jobs.push((key, meta.dtype.clone(), expected_block_elems));
        }
        let norm_meta = comp
            .tensors
            .iter()
            .find(|t| t.key == "norm_out.table")
            .ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "component {comp_name:?} missing required AdaLN table \"norm_out.table\""
                ))
            })?;
        if norm_meta.shape.as_slice() != expected_norm_shape {
            return Err(MinimaxH3Error::Config(format!(
                "norm_out.table shape {:?} != expected {expected_norm_shape:?}",
                norm_meta.shape
            )));
        }
        jobs.push((
            "norm_out.table".to_owned(),
            norm_meta.dtype.clone(),
            expected_norm_elems,
        ));

        let decode_one =
            |key: &str, dtype: &TensorFsDtype, expected_elems: usize| -> Result<Vec<f32>> {
                let raw = checkpoint
                    .read(comp_name, key)
                    .map_err(|e| MinimaxH3Error::Config(format!("read {comp_name}.{key}: {e}")))?;
                let vals: Vec<f32> = match dtype {
                    TensorFsDtype::F32 => {
                        if raw.len() != expected_elems * 4 {
                            return Err(MinimaxH3Error::Config(format!(
                                "{key} F32 byte length {} != expected {}",
                                raw.len(),
                                expected_elems * 4
                            )));
                        }
                        raw.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&c| f32::from_le_bytes(c))
                            .collect()
                    }
                    TensorFsDtype::BF16 => {
                        if raw.len() != expected_elems * 2 {
                            return Err(MinimaxH3Error::Config(format!(
                                "{key} BF16 byte length {} != expected {}",
                                raw.len(),
                                expected_elems * 2
                            )));
                        }
                        raw.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
                            .collect()
                    }
                    TensorFsDtype::F16 => {
                        if raw.len() != expected_elems * 2 {
                            return Err(MinimaxH3Error::Config(format!(
                                "{key} F16 byte length {} != expected {}",
                                raw.len(),
                                expected_elems * 2
                            )));
                        }
                        raw.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c)))
                            .collect()
                    }
                    other => {
                        return Err(MinimaxH3Error::Config(format!(
                            "{key} unsupported AdaLN table dtype {other:?}"
                        )));
                    }
                };
                Ok(vals)
            };

        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(8)
            .min(jobs.len())
            .max(1);
        let mut decoded: Vec<Option<Vec<f32>>> = vec![None; jobs.len()];
        if workers <= 1 {
            for ((key, dtype, expected_elems), slot) in jobs.iter().zip(decoded.iter_mut()) {
                *slot = Some(decode_one(key, dtype, *expected_elems)?);
            }
        } else {
            let chunk_size = jobs.len().div_ceil(workers);
            let first_err: Result<()> = std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (job_chunk, out_chunk) in
                    jobs.chunks(chunk_size).zip(decoded.chunks_mut(chunk_size))
                {
                    let decode_ref = &decode_one;
                    handles.push(s.spawn(move || -> Result<()> {
                        for ((key, dtype, expected_elems), slot) in
                            job_chunk.iter().zip(out_chunk.iter_mut())
                        {
                            *slot = Some(decode_ref(key, dtype, *expected_elems)?);
                        }
                        Ok(())
                    }));
                }
                let mut err: Result<()> = Ok(());
                for h in handles {
                    match h.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            if err.is_ok() {
                                err = Err(e);
                            }
                        }
                        Err(_) => {
                            if err.is_ok() {
                                err = Err(MinimaxH3Error::Config(format!(
                                    "worker panicked reading AdaLN tables from {comp_name:?}"
                                )));
                            }
                        }
                    }
                }
                err
            });
            first_err?;
        }

        let norm_out_table = decoded
            .pop()
            .flatten()
            .ok_or_else(|| MinimaxH3Error::Config("missing decoded norm_out.table".into()))?;
        let mut block_tables = Vec::with_capacity(num_layers);
        for slot in decoded {
            block_tables.push(
                slot.ok_or_else(|| MinimaxH3Error::Config("missing decoded block table".into()))?,
            );
        }

        Ok(Self {
            layout,
            hidden_size,
            block_tables,
            norm_out_table,
        })
    }

    /// Borrow the exact `[6 * hidden_size]` slice for `(block_idx, timestep, token_tag)`.
    pub fn lookup_block_row(
        &self,
        block_idx: usize,
        timestep: f32,
        token_tag: u8,
    ) -> Result<&[f32]> {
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

    /// Borrow the exact `[2 * hidden_size]` slice (`[shift | scale]`) for `timestep`.
    pub fn lookup_norm_out_row(&self, timestep: f32) -> Result<&[f32]> {
        let row = self.layout.lookup_timestep_row(timestep)?;
        let stride = 2 * self.hidden_size;
        Ok(&self.norm_out_table[row * stride..(row + 1) * stride])
    }
}

// ============================================================================
// PDD-8 Turbo Schedule & 8 Collapsed FP32 Output Heads
// ============================================================================

/// Exact PDD-8 Turbo schedule (`32`-interval grid grouped by `block_size = 4` -> `8` evaluations),
/// matching `overlay.py::TurboSchedule` and `preparation/turbo.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pdd8Schedule {
    pub num_intervals: usize,
    pub block_size: usize,
    pub dual: H3DualSchedule,
}

impl Pdd8Schedule {
    /// Canonical PDD-8 Turbo schedule (`video` shift `12.0`, `audio` shift `3.0`, `8` evaluations).
    pub fn canonical() -> Result<Self> {
        let dual = H3DualSchedule::pdd8_turbo()?;
        Self::validate_disjoint_nonzero(&dual.video.timesteps, &dual.audio.timesteps)?;
        Ok(Self {
            num_intervals: H3_PDD_NUM_STEPS,
            block_size: H3_PDD_BLOCK_SIZE,
            dual,
        })
    }

    fn validate_disjoint_nonzero(video: &[f32], audio: &[f32]) -> Result<()> {
        if video.is_empty() || video.len() != audio.len() {
            return Err(MinimaxH3Error::Schedule(
                "PDD-8 schedule must pair one audio timestep with every video timestep".into(),
            ));
        }
        let v_set: BTreeSet<u32> = video.iter().map(|&t| f32_canonical_bits(t)).collect();
        let a_set: BTreeSet<u32> = audio.iter().map(|&t| f32_canonical_bits(t)).collect();
        if v_set.len() != video.len() {
            return Err(MinimaxH3Error::Schedule(
                "PDD-8 video timesteps must be distinct".into(),
            ));
        }
        let shared: Vec<u32> = v_set.intersection(&a_set).copied().collect();
        if shared != [0.0_f32.to_bits()] {
            return Err(MinimaxH3Error::Schedule(
                "PDD-8 video and audio timestep grids must share only the origin (0.0)".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn evaluations(&self) -> usize {
        self.dual.num_evaluations()
    }

    /// Video timesteps `[t_0, ..., t_7]` (`shift = 12.0`).
    #[inline]
    pub fn video_timesteps(&self) -> &[f32] {
        &self.dual.video.timesteps
    }

    /// Audio timesteps `[t_0, ..., t_7]` (`shift = 3.0`).
    #[inline]
    pub fn audio_timesteps(&self) -> &[f32] {
        &self.dual.audio.timesteps
    }

    /// Identify the unique evaluation index `0..8` from the timesteps present in one forward pass
    /// (exact port of `overlay.py::TurboSchedule.step`). Refuses ambiguous or off-plan timesteps!
    pub fn step_for_timesteps(&self, present_timesteps: &[f32]) -> Result<usize> {
        if let Some(&bad) = present_timesteps.iter().find(|t| !t.is_finite()) {
            return Err(MinimaxH3Error::Schedule(format!(
                "PDD-8 schedule refuses non-finite timestep {bad}"
            )));
        }
        let present: BTreeSet<u32> = present_timesteps
            .iter()
            .copied()
            .map(f32_canonical_bits)
            .collect();
        let matches: Vec<usize> = self
            .dual
            .video
            .timesteps
            .iter()
            .enumerate()
            .filter(|&(_, &tv)| present.contains(&f32_canonical_bits(tv)))
            .map(|(idx, _)| idx)
            .collect();
        if matches.len() != 1 {
            return Err(MinimaxH3Error::Schedule(format!(
                "timesteps {present_timesteps:?} do not uniquely name one PDD-8 evaluation (matched {matches:?})"
            )));
        }
        let step_idx = matches[0];
        let expected_audio = self.dual.audio.timesteps[step_idx];
        if !present.contains(&f32_canonical_bits(expected_audio)) {
            return Err(MinimaxH3Error::Schedule(format!(
                "timesteps {present_timesteps:?} matched PDD-8 video step {step_idx} but lack paired audio timestep {expected_audio}"
            )));
        }
        Ok(step_idx)
    }

    /// Exact `[8, 32]` PDD head collapse matrix for video (`shift = 12.0`).
    pub fn video_head_plan(&self) -> Result<Vec<Vec<f64>>> {
        pdd_head_plan(
            f64::from(H3_VIDEO_FLOW_SHIFT),
            self.num_intervals,
            self.block_size,
        )
    }

    /// Exact `[8, 32]` PDD head collapse matrix for audio (`shift = 3.0`).
    pub fn audio_head_plan(&self) -> Result<Vec<Vec<f64>>> {
        pdd_head_plan(
            f64::from(H3_AUDIO_FLOW_SHIFT),
            self.num_intervals,
            self.block_size,
        )
    }

    /// Build the canonical [`AdalnTableLayout`] covering all 8 PDD-8 evaluations plus optional
    /// conditioning rows (`0.999` visual, `1.0` audio).
    pub fn default_table_layout(
        &self,
        include_condition_video: bool,
        include_condition_audio: bool,
    ) -> Result<AdalnTableLayout> {
        AdalnTableLayout::from_schedule(
            &self.dual.video.timesteps,
            &self.dual.audio.timesteps,
            include_condition_video,
            include_condition_audio,
        )
    }
}

/// Monotonic counter generating unique `Engine` weight-group names per [`BoundPddOutputHeadBank`]
/// so multiple same-named banks on one `Engine` never collide or overwrite each other's weights.
static NEXT_PDD_BANK_GROUP_ID: AtomicU64 = AtomicU64::new(1);

/// Engine-bound strict-FP32 per-step PDD output head bank (`[evaluations, out_features, in_features]`).
///
/// Weights and biases are uploaded once into a uniquely named pinned `strassen::v1` weight group
/// (`DType::F32`, `quantizable: false`) and released automatically on [`Drop`] via
/// `Engine::release_weight_group_if_token`. [`Self::forward_tensor`] executes strict IEEE-754 FP32
/// `cuBLASLt` (`CUBLAS_COMPUTE_32F` + `add_bias_f32`) on CUDA and FP64-accumulated FP32 on CPU
/// with zero host round-trips.
#[derive(Debug)]
pub struct BoundPddOutputHeadBank {
    pub name: String,
    pub evaluations: usize,
    pub out_features: usize,
    pub in_features: usize,
    heads: PinnedModule<Vec<Linear>>,
    engine: Arc<Engine>,
    group_name: String,
    release_token: u64,
}

impl Drop for BoundPddOutputHeadBank {
    fn drop(&mut self) {
        self.engine
            .release_weight_group_if_token(&self.group_name, self.release_token);
    }
}

impl BoundPddOutputHeadBank {
    /// Execute strict IEEE-754 FP32 head `step_idx` over `[..., in_features]`, returning
    /// `[..., out_features]` in `DType::F32` on-device (GPU on CUDA, CPU on mock/CPU engines).
    ///
    /// Note: acquires a temporary `PinnedModule` pin, so it must execute outside an active
    /// `StepGraph` capture region (or inside `ctx.no_graph(...)`).
    pub fn forward_tensor(
        &self,
        ctx: &StepCtx,
        step_idx: usize,
        x: &Tensor,
    ) -> Result<Tensor> {
        if ctx.is_capturing() {
            return Err(MinimaxH3Error::Schedule(format!(
                "BoundPddOutputHeadBank {:?} acquires a temporary pin and must run outside StepGraph capture (or inside ctx.no_graph(...))",
                self.name
            )));
        }
        if step_idx >= self.evaluations {
            return Err(MinimaxH3Error::Schedule(format!(
                "BoundPddOutputHeadBank {:?}: step_idx {step_idx} out of bounds for {} evaluations",
                self.name, self.evaluations
            )));
        }
        x.validate_live()?;
        if x.ndim() == 0 {
            return Err(MinimaxH3Error::Geometry(format!(
                "BoundPddOutputHeadBank {:?} requires rank >= 1 tensor",
                self.name
            )));
        }
        let last = x.dim(-1)?;
        if last != self.in_features {
            return Err(MinimaxH3Error::Geometry(format!(
                "BoundPddOutputHeadBank {:?}: tensor last dim {last} != in_features {}",
                self.name, self.in_features
            )));
        }
        let mut out_shape = x.dim_vec();
        out_shape.as_mut_slice()[x.ndim() - 1] = self.out_features;
        self.heads
            .with_pinned(ctx, |heads| {
                let head = &heads[step_idx];
                ctx.scoped_out(out_shape, DType::F32, |s, out| {
                    let x_f32 = to_dtype(s, x, DType::F32)?;
                    head.forward_into(s, &x_f32, out)
                })
            })
            .map_err(MinimaxH3Error::from)
    }
}

/// One collapsed FP32 output head bank (`proj_out` or `audio_proj_out`):
/// `weight` `[evaluations, out_features, in_features]` + `bias` `[evaluations, out_features]`.
#[derive(Debug)]
pub struct PddOutputHeadBank {
    pub name: String,
    pub evaluations: usize,
    pub out_features: usize,
    pub in_features: usize,
    /// Strict FP32 row-major `[evaluations, out_features, in_features]`.
    pub weight: Vec<f32>,
    /// Strict FP32 row-major `[evaluations, out_features]`.
    pub bias: Vec<f32>,
    /// Lazily uploaded strict-FP32 GPU bindings keyed by owning `Engine` (supports multi-GPU
    /// Ulysses ranks concurrently without thrashing, while pruning dropped engines).
    gpu_bound: Mutex<Vec<(Weak<Engine>, Arc<BoundPddOutputHeadBank>)>>,
}

impl Clone for PddOutputHeadBank {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            evaluations: self.evaluations,
            out_features: self.out_features,
            in_features: self.in_features,
            weight: self.weight.clone(),
            bias: self.bias.clone(),
            gpu_bound: Mutex::new(Vec::new()),
        }
    }
}

impl PartialEq for PddOutputHeadBank {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.evaluations == other.evaluations
            && self.out_features == other.out_features
            && self.in_features == other.in_features
            && self.weight == other.weight
            && self.bias == other.bias
    }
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
        let expected_b = evaluations.checked_mul(out_features).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: evaluations({evaluations}) * out({out_features}) overflows usize"
            ))
        })?;
        let expected_w = expected_b.checked_mul(in_features).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: [{evaluations}, {out_features}, {in_features}] overflows usize"
            ))
        })?;
        if weight.len() != expected_w {
            return Err(MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: weight len {} != [{evaluations}, {out_features}, {in_features}] ({expected_w})",
                weight.len()
            )));
        }
        if bias.len() != expected_b {
            return Err(MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: bias len {} != [{evaluations}, {out_features}] ({expected_b})",
                bias.len()
            )));
        }
        Ok(Self {
            name,
            evaluations,
            out_features,
            in_features,
            weight,
            bias,
            gpu_bound: Mutex::new(Vec::new()),
        })
    }

    /// Collapse an upstream 32-interval head bank (`weight_32` `[32, out, in]`, `bias_32` `[32, out]`)
    /// using the `[8, 32]` PDD plan matrix in strict FP32 rounding order (matching
    /// `preparation/turbo.py::collapse_head_bank`).
    pub fn collapse_from_intervals(
        name: impl Into<String>,
        weight_intervals: &[f32],
        bias_intervals: &[f32],
        plan: &[Vec<f64>],
        out_features: usize,
        in_features: usize,
    ) -> Result<Self> {
        let name = name.into();
        let evaluations = plan.len();
        let num_intervals = plan.first().map_or(0, Vec::len);
        if evaluations == 0
            || num_intervals == 0
            || plan.iter().any(|row| row.len() != num_intervals)
        {
            return Err(MinimaxH3Error::Schedule(format!(
                "PddOutputHeadBank {name:?}: invalid collapse plan matrix"
            )));
        }
        let w_stride = out_features.checked_mul(in_features).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: out({out_features}) * in({in_features}) overflows usize"
            ))
        })?;
        let expected_in_w = num_intervals.checked_mul(w_stride).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: interval weight count overflows usize"
            ))
        })?;
        let expected_in_b = num_intervals.checked_mul(out_features).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: interval bias count overflows usize"
            ))
        })?;
        if weight_intervals.len() != expected_in_w || bias_intervals.len() != expected_in_b {
            return Err(MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: interval bank size mismatch"
            )));
        }
        let out_w = evaluations.checked_mul(w_stride).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: collapsed weight count overflows usize"
            ))
        })?;
        let out_b = evaluations.checked_mul(out_features).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "PddOutputHeadBank {name:?}: collapsed bias count overflows usize"
            ))
        })?;
        let mut weight = vec![0.0_f32; out_w];
        let mut bias = vec![0.0_f32; out_b];
        for (p, coeffs) in plan.iter().enumerate() {
            let dst_w = &mut weight[p * w_stride..(p + 1) * w_stride];
            let dst_b = &mut bias[p * out_features..(p + 1) * out_features];
            for (n, &c_f64) in coeffs.iter().enumerate() {
                // Match upstream: cast float64 grid coefficient to f32 before einsum!
                let c = c_f64 as f32;
                if c == 0.0 {
                    continue;
                }
                let src_w = &weight_intervals[n * w_stride..(n + 1) * w_stride];
                for (dw, &sw) in dst_w.iter_mut().zip(src_w.iter()) {
                    *dw += c * sw;
                }
                let src_b = &bias_intervals[n * out_features..(n + 1) * out_features];
                for (db, &sb) in dst_b.iter_mut().zip(src_b.iter()) {
                    *db += c * sb;
                }
            }
        }
        Self::new(name, evaluations, out_features, in_features, weight, bias)
    }

    /// Borrow `(weight, bias)` slices for evaluation `step_idx`.
    pub fn head_params(&self, step_idx: usize) -> Result<(&[f32], &[f32])> {
        if step_idx >= self.evaluations {
            return Err(MinimaxH3Error::Schedule(format!(
                "PddOutputHeadBank {:?}: step_idx {step_idx} out of bounds for {} evaluations",
                self.name, self.evaluations
            )));
        }
        let w_stride = self.out_features * self.in_features;
        let w = &self.weight[step_idx * w_stride..(step_idx + 1) * w_stride];
        let b = &self.bias[step_idx * self.out_features..(step_idx + 1) * self.out_features];
        Ok((w, b))
    }

    /// Execute strict FP32 linear projection for head `step_idx` over `[rows, in_features]`
    /// in `chunk_rows`-padded tiles (`H3_PDD8_HEAD_ROW_CHUNK = 1024`), matching
    /// `overlay.py::TurboHeads.forward`.
    pub fn forward_f32_chunked(
        &self,
        step_idx: usize,
        input: &[f32],
        rows: usize,
        chunk_rows: usize,
    ) -> Result<Vec<f32>> {
        if chunk_rows == 0 {
            return Err(MinimaxH3Error::Config(
                "PddOutputHeadBank chunk_rows must be >= 1".into(),
            ));
        }
        let expected_in = rows.checked_mul(self.in_features).ok_or_else(|| {
            MinimaxH3Error::Geometry(format!(
                "PddOutputHeadBank {:?}: rows({rows}) * in_features({}) overflows usize",
                self.name, self.in_features
            ))
        })?;
        if input.len() != expected_in {
            return Err(MinimaxH3Error::Geometry(format!(
                "PddOutputHeadBank {:?}: input len {} != [{rows}, {}] ({expected_in})",
                self.name,
                input.len(),
                self.in_features
            )));
        }
        let (weight, bias) = self.head_params(step_idx)?;
        let k = self.in_features;
        let out_f = self.out_features;
        let out_elems = rows.checked_mul(out_f).ok_or_else(|| {
            MinimaxH3Error::Geometry("PddOutputHeadBank output size overflow".into())
        })?;
        let tile_in_elems = chunk_rows.checked_mul(k).ok_or_else(|| {
            MinimaxH3Error::Geometry("PddOutputHeadBank tile_in size overflow".into())
        })?;
        let tile_out_elems = chunk_rows.checked_mul(out_f).ok_or_else(|| {
            MinimaxH3Error::Geometry("PddOutputHeadBank tile_out size overflow".into())
        })?;
        let mut output = vec![0.0_f32; out_elems];
        let mut tile_in = vec![0.0_f32; tile_in_elems];
        let mut tile_out = vec![0.0_f32; tile_out_elems];

        let mut start = 0usize;
        while start < rows {
            let count = (rows - start).min(chunk_rows);
            tile_in[..count * k].copy_from_slice(&input[start * k..(start + count) * k]);
            if count < chunk_rows {
                tile_in[count * k..].fill(0.0_f32);
            }
            // Execute uniform `[chunk_rows, k] @ [out_f, k]^T + bias` FP32 projection.
            for r in 0..chunk_rows {
                let x_row = &tile_in[r * k..(r + 1) * k];
                let y_row = &mut tile_out[r * out_f..(r + 1) * out_f];
                for o in 0..out_f {
                    let w_row = &weight[o * k..(o + 1) * k];
                    let mut acc = bias[o];
                    for c in 0..k {
                        acc += x_row[c] * w_row[c];
                    }
                    y_row[o] = acc;
                }
            }
            output[start * out_f..(start + count) * out_f]
                .copy_from_slice(&tile_out[..count * out_f]);
            start += count;
        }
        Ok(output)
    }

    /// Pre-upload all `evaluations` strict-FP32 `(weight, bias)` heads onto `engine` as a pinned
    /// `strassen::v1` module (`DType::F32`, `quantizable: false`) so per-step projections run
    /// directly via `cuBLASLt` `CUBLAS_COMPUTE_32F` on CUDA (or FP64-accumulated FP32 on CPU)
    /// without downloading activations to host.
    pub fn bind_on_engine(&self, engine: Arc<Engine>) -> Result<BoundPddOutputHeadBank> {
        let encode_f32 = |vals: &[f32]| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            bytes
        };
        let w_shape = DimVec::from_slice(&[self.out_features, self.in_features])?;
        let b_shape = DimVec::from_slice(&[self.out_features])?;
        let mut map = BTreeMap::new();
        for step in 0..self.evaluations {
            let (w_slice, b_slice) = self.head_params(step)?;
            map.insert(
                format!("{}.{step}.weight", self.name),
                (encode_f32(w_slice), w_shape, DType::F32),
            );
            map.insert(
                format!("{}.{step}.bias", self.name),
                (encode_f32(b_slice), b_shape, DType::F32),
            );
        }
        let group_id = NEXT_PDD_BANK_GROUP_ID.fetch_add(1, Ordering::Relaxed);
        let group_name = format!("pdd_head_bank_{}_{group_id}", self.name);
        let loader = WeightLoader::from_host_bytes_on_engine(Arc::clone(&engine), map)?;
        let heads = loader.pinned_group(&group_name, |g| {
            let mut linears = Vec::with_capacity(self.evaluations);
            for step in 0..self.evaluations {
                let p = g.pp(format!("{}.{step}", self.name));
                let weight =
                    p.tensor_dtype("weight", [self.out_features, self.in_features], DType::F32)?;
                let bias = p.tensor_dtype("bias", [self.out_features], DType::F32)?;
                linears.push(Linear {
                    weight,
                    bias: Some(bias),
                    in_features: self.in_features,
                    out_features: self.out_features,
                    quantizable: false,
                    // Disjoint internal name so active runtime LoRAs on `proj_out` never mutate
                    // distilled PDD heads.
                    lora_target: format!("__pdd_head_bank_{}_{step}", self.name),
                });
            }
            Ok(linears)
        })?;
        let release_token = engine.mark_weight_group(&group_name);
        Ok(BoundPddOutputHeadBank {
            name: self.name.clone(),
            evaluations: self.evaluations,
            out_features: self.out_features,
            in_features: self.in_features,
            heads,
            engine,
            group_name,
            release_token,
        })
    }

    /// Return the cached [`BoundPddOutputHeadBank`] for `engine`, uploading once if not yet bound.
    pub fn preupload_on_engine(&self, engine: Arc<Engine>) -> Result<Arc<BoundPddOutputHeadBank>> {
        {
            let guard = self.gpu_bound.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, bound)) = guard
                .iter()
                .find(|(weak, _)| weak.upgrade().is_some_and(|e| Arc::ptr_eq(&e, &engine)))
            {
                return Ok(Arc::clone(bound));
            }
        }
        let bound = Arc::new(self.bind_on_engine(Arc::clone(&engine))?);
        let mut guard = self.gpu_bound.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|(weak, _)| weak.strong_count() > 0);
        if let Some((_, existing)) = guard
            .iter()
            .find(|(weak, _)| weak.upgrade().is_some_and(|e| Arc::ptr_eq(&e, &engine)))
        {
            return Ok(Arc::clone(existing));
        }
        guard.push((Arc::downgrade(&engine), Arc::clone(&bound)));
        Ok(bound)
    }

    /// Execute strict FP32 output head projection on a `strassen::v1::tensor::Tensor`
    /// (`[..., in_features]` -> `[..., out_features]` in `DType::F32`).
    ///
    /// - On CUDA (`ctx.engine().is_cuda()`): lazily pre-uploads the head bank once onto the GPU
    ///   (via [`Self::preupload_on_engine`]) and executes strict IEEE-754 FP32 `cuBLASLt`
    ///   (`CUBLAS_COMPUTE_32F` + `add_bias_f32`) directly on-device with zero host round-trips.
    ///   Because GPU head execution acquires a temporary pin, it must be called outside an active
    ///   `StepGraph` capture region (or inside `ctx.no_graph(...)`).
    /// - On CPU (mock/unit tests without CUDA): falls back to the exact 1024-row chunked FP32 host
    ///   reference (`forward_f32_chunked`).
    pub fn forward_tensor(
        &self,
        ctx: &StepCtx,
        step_idx: usize,
        x: &Tensor,
    ) -> Result<Tensor> {
        if ctx.is_capturing() {
            return Err(MinimaxH3Error::Schedule(format!(
                "PddOutputHeadBank {:?} acquires a temporary pin and must run outside StepGraph capture (or inside ctx.no_graph(...))",
                self.name
            )));
        }
        x.validate_live()?;
        if x.ndim() == 0 {
            return Err(MinimaxH3Error::Geometry(format!(
                "PddOutputHeadBank {:?} requires rank >= 1 tensor",
                self.name
            )));
        }
        let last = x.dim(-1)?;
        if last != self.in_features {
            return Err(MinimaxH3Error::Geometry(format!(
                "PddOutputHeadBank {:?}: tensor last dim {last} != in_features {}",
                self.name, self.in_features
            )));
        }
        if ctx.engine().is_cuda() {
            let cached = {
                let guard = self.gpu_bound.lock().unwrap_or_else(|e| e.into_inner());
                guard.iter().find_map(|(weak, bound)| {
                    weak.upgrade()
                        .filter(|e| Arc::ptr_eq(e, ctx.engine()))
                        .map(|_| Arc::clone(bound))
                })
            };
            let bound = match cached {
                Some(b) => b,
                None => self.preupload_on_engine(Arc::clone(ctx.engine()))?,
            };
            return bound.forward_tensor(ctx, step_idx, x);
        }
        let x_c = contiguous(ctx, x)?;
        let rows = x_c.numel() / last;
        let host_in = ctx.to_host_f32(&x_c)?;
        let host_out =
            self.forward_f32_chunked(step_idx, &host_in, rows, H3_PDD8_HEAD_ROW_CHUNK)?;
        let mut out_shape = x_c.dim_vec();
        out_shape.as_mut_slice()[x_c.ndim() - 1] = self.out_features;
        Ok(ctx.from_host_f32(&host_out, out_shape)?)
    }
}

/// Paired video (`proj_out`) and audio (`audio_proj_out`) collapsed FP32 output heads for PDD-8 Turbo.
#[derive(Debug, Clone, PartialEq)]
pub struct PddOutputHeads {
    pub video: PddOutputHeadBank,
    pub audio: PddOutputHeadBank,
}

impl PddOutputHeads {
    /// Declare the FP32 head tensors via [`WeightLoader`] (for manifest & checkpoint validation).
    pub fn declare_weights(
        config: &MinimaxH3Config,
        evaluations: usize,
        loader: &WeightLoader,
    ) -> Result<(WeightTensor, WeightTensor, WeightTensor, WeightTensor)> {
        let hidden = config.hidden_size as usize;
        let video_out = config.video_patch_dim() as usize;
        let audio_out = config.audio_in_channels as usize;
        let vw =
            loader.tensor_dtype("proj_out.weight", [evaluations, video_out, hidden], DType::F32)?;
        let vb = loader.tensor_dtype("proj_out.bias", [evaluations, video_out], DType::F32)?;
        let aw = loader.tensor_dtype(
            "audio_proj_out.weight",
            [evaluations, audio_out, hidden],
            DType::F32,
        )?;
        let ab =
            loader.tensor_dtype("audio_proj_out.bias", [evaluations, audio_out], DType::F32)?;
        Ok((vw, vb, aw, ab))
    }

    /// Load collapsed FP32 `proj_out.{weight,bias}` and `audio_proj_out.{weight,bias}` directly
    /// from safetensors bytes (supports optional `fl2va_turbo.` / `ref2va_turbo.` prefixes).
    pub fn from_safetensors_bytes(
        name: &str,
        bytes: &[u8],
        prefix: Option<&str>,
    ) -> Result<Self> {
        let parsed = ParsedSafetensors::parse(name, bytes)?;
        let full = |leaf: &str| match prefix {
            Some(p) if !p.is_empty() => format!("{p}.{leaf}"),
            _ => leaf.to_owned(),
        };
        let (vw_shape, vw) = parsed.read_f32(&full("proj_out.weight"))?;
        let (vb_shape, vb) = parsed.read_f32(&full("proj_out.bias"))?;
        let (aw_shape, aw) = parsed.read_f32(&full("audio_proj_out.weight"))?;
        let (ab_shape, ab) = parsed.read_f32(&full("audio_proj_out.bias"))?;
        if vw_shape.len() != 3 || vb_shape.len() != 2 || aw_shape.len() != 3 || ab_shape.len() != 2
        {
            return Err(MinimaxH3Error::Config(format!(
                "PddOutputHeads {name:?}: expected 3D weights [E, out, in] and 2D biases [E, out]"
            )));
        }
        if vw_shape[0] != aw_shape[0] || vw_shape[2] != aw_shape[2] {
            return Err(MinimaxH3Error::Config(format!(
                "PddOutputHeads {name:?}: video ({vw_shape:?}) and audio ({aw_shape:?}) head shapes incompatible"
            )));
        }
        let video = PddOutputHeadBank::new(
            "proj_out",
            vw_shape[0],
            vw_shape[1],
            vw_shape[2],
            vw,
            vb,
        )?;
        let audio = PddOutputHeadBank::new(
            "audio_proj_out",
            aw_shape[0],
            aw_shape[1],
            aw_shape[2],
            aw,
            ab,
        )?;
        Ok(Self { video, audio })
    }

    #[inline]
    pub fn evaluations(&self) -> usize {
        self.video.evaluations
    }

    /// Project video rows `[rows, hidden_size]` through evaluation `step_idx`'s FP32 video head.
    pub fn forward_video(
        &self,
        ctx: &StepCtx,
        step_idx: usize,
        hidden_states: &Tensor,
    ) -> Result<Tensor> {
        self.video.forward_tensor(ctx, step_idx, hidden_states)
    }

    /// Project audio rows `[rows, hidden_size]` through evaluation `step_idx`'s FP32 audio head.
    pub fn forward_audio(
        &self,
        ctx: &StepCtx,
        step_idx: usize,
        hidden_states: &Tensor,
    ) -> Result<Tensor> {
        self.audio.forward_tensor(ctx, step_idx, hidden_states)
    }
}

// ============================================================================
// PDD-8 312-Site Manifest, 4096-Row Chunked LoRA Accumulate, & Overlay Composer
// ============================================================================

/// One linear site targeted by a PDD-8 Turbo or Regenerate-2K overlay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PddSiteSpec {
    pub module_path: String,
    pub in_features: usize,
    pub out_features: usize,
}

/// Enumerate all overlay LoRA linear sites for `config` (`2` refiner + `50` transformer blocks ×
/// `6` families = `312` sites for canonical MiniMax-H3), in exact `overlay.py` construction order.
pub fn pdd8_site_specs(config: &MinimaxH3Config) -> Vec<PddSiteSpec> {
    let hidden = config.hidden_size as usize;
    let inner = config.attn_inner_dim() as usize;
    let ffn = config.ffn_dim as usize;
    let families: [(&str, usize, usize); 6] = [
        ("attn.to_q", hidden, inner),
        ("attn.to_k", hidden, inner),
        ("attn.to_v", hidden, inner),
        ("attn.to_out.0", inner, hidden),
        ("ff.net.0.proj", hidden, 2 * ffn),
        ("ff.net.2", ffn, hidden),
    ];
    let mut sites =
        Vec::with_capacity((config.num_refiner_layers + config.num_layers) * families.len());
    for (prefix, count) in [
        ("token_refiner.refiner_blocks", config.num_refiner_layers),
        ("transformer_blocks", config.num_layers),
    ] {
        for idx in 0..count {
            for &(fam, in_f, out_f) in &families {
                sites.push(PddSiteSpec {
                    module_path: format!("{prefix}.{idx}.{fam}"),
                    in_features: in_f,
                    out_features: out_f,
                });
            }
        }
    }
    sites
}

/// Accumulate a low-rank LoRA delta `out += scale * (x @ down^T) @ up^T` in fixed `chunk_rows`
/// tiles (`H3_PDD8_LORA_ROW_CHUNK = 4096`), guaranteeing identical per-row numerical updates
/// regardless of sequence length or Ulysses shard boundaries (`overlay.py::LoRAFactors.forward`).
#[allow(clippy::too_many_arguments)]
pub fn chunked_lora_accumulate_f32(
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
    rank: usize,
    down: &[f32],
    up: &[f32],
    scale: f32,
    chunk_rows: usize,
) -> Result<()> {
    if chunk_rows == 0 || rank == 0 || in_features == 0 || out_features == 0 {
        return Err(MinimaxH3Error::Config(
            "chunked_lora_accumulate_f32 requires positive dimensions and chunk_rows".into(),
        ));
    }
    let expected_x = rows.checked_mul(in_features).ok_or_else(|| {
        MinimaxH3Error::Geometry("LoRA accumulate rows * in_features overflows usize".into())
    })?;
    let expected_out = rows.checked_mul(out_features).ok_or_else(|| {
        MinimaxH3Error::Geometry("LoRA accumulate rows * out_features overflows usize".into())
    })?;
    if x.len() != expected_x || out.len() != expected_out {
        return Err(MinimaxH3Error::Geometry(format!(
            "LoRA accumulate shape mismatch: x={} ([{rows},{in_features}]), out={} ([{rows},{out_features}])",
            x.len(),
            out.len()
        )));
    }
    let expected_down = rank.checked_mul(in_features).ok_or_else(|| {
        MinimaxH3Error::Geometry("LoRA accumulate rank * in_features overflows usize".into())
    })?;
    let expected_up = out_features.checked_mul(rank).ok_or_else(|| {
        MinimaxH3Error::Geometry("LoRA accumulate out_features * rank overflows usize".into())
    })?;
    if down.len() != expected_down || up.len() != expected_up {
        return Err(MinimaxH3Error::Geometry(format!(
            "LoRA factor shape mismatch: down={} ([{rank},{in_features}]), up={} ([{out_features},{rank}])",
            down.len(),
            up.len()
        )));
    }
    let mid_elems = chunk_rows.checked_mul(rank).ok_or_else(|| {
        MinimaxH3Error::Geometry("LoRA accumulate chunk_rows * rank overflows usize".into())
    })?;
    let scale_f64 = f64::from(scale);
    let mut mid = vec![0.0_f64; mid_elems];
    let mut start = 0usize;
    while start < rows {
        let count = (rows - start).min(chunk_rows);
        // Step 1: mid[count, rank] = x_chunk[count, in] @ down[rank, in]^T
        for r in 0..count {
            let x_row = &x[(start + r) * in_features..(start + r + 1) * in_features];
            let m_row = &mut mid[r * rank..(r + 1) * rank];
            for (ri, m_slot) in m_row.iter_mut().enumerate() {
                let a_row = &down[ri * in_features..(ri + 1) * in_features];
                let mut acc = 0.0_f64;
                for c in 0..in_features {
                    acc += f64::from(x_row[c]) * f64::from(a_row[c]);
                }
                *m_slot = acc * scale_f64;
            }
        }
        // Step 2: out_chunk[count, out] += mid[count, rank] @ up[out, rank]^T
        for r in 0..count {
            let m_row = &mid[r * rank..(r + 1) * rank];
            let y_row = &mut out[(start + r) * out_features..(start + r + 1) * out_features];
            for (o, y_slot) in y_row.iter_mut().enumerate() {
                let b_row = &up[o * rank..(o + 1) * rank];
                let mut acc = f64::from(*y_slot);
                for (ri, &mv) in m_row.iter().enumerate() {
                    acc += f64::from(b_row[ri]) * mv;
                }
                *y_slot = acc as f32;
            }
        }
        start += count;
    }
    Ok(())
}

/// Apply all matching [`LoraDelta`]s from a [`LoraSet`] onto `out` in `4096`-row chunks.
#[cfg(test)]
pub fn chunked_lora_set_accumulate_f32(
    deltas: &[LoraDelta<'_>],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
) -> Result<()> {
    for d in deltas {
        if d.dora_magnitude.is_some() {
            return Err(MinimaxH3Error::Config(format!(
                "runtime chunked accumulate on {:?} does not accept unbaked DoRA; bake via LoraSet::bake_*_weight",
                d.target_module
            )));
        }
        chunked_lora_accumulate_f32(
            x,
            out,
            rows,
            in_features,
            out_features,
            d.rank,
            d.down,
            d.up,
            d.effective_scale,
            H3_PDD8_LORA_ROW_CHUNK,
        )?;
    }
    Ok(())
}

/// Complete PDD-8 Turbo overlay for one MiniMax-H3 trunk (`transformer` or `transformer_ref`):
/// - `trunk`: `Fl2va` (`transformer`) or `Ref2va` (`transformer_ref`)
/// - `schedule`: exact 8-evaluation PDD-8 dual schedule (`32`-interval `block_size = 4`)
/// - `lora`: rank-64 LoRA adapter covering the 6 linear families (312 canonical sites)
/// - `heads`: 8 collapsed FP32 output heads (`proj_out` + `audio_proj_out`)
/// - `adaln_layout`: exact hex-labeled `AdalnTableLayout` covering all 8 evaluations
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
    /// Construct and validate a PDD-8 Turbo overlay from its components.
    ///
    /// Refuses any linear overlay containing `adaln_proj.linear` (baked offline into AdaLN tables,
    /// matching `overlay.py::TABLED_FAMILY`).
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
                    "PDD-8 linear overlay refuses {H3_OVERLAY_TABLED_FAMILY:?} site {target:?}: AdaLN updates are baked into AdalnPruned tables"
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

    /// Load a PDD-8 Turbo overlay from safetensors bytes (LoRA factors + collapsed FP32 heads)
    /// and a parsed [`AdalnTableLayout`] for `trunk` (`Fl2va` or `Ref2va`).
    ///
    /// Automatically scopes dual-trunk PDD-8 checkpoints (`fl2va_turbo.*` vs `ref2va_turbo.*`) to
    /// the requested `trunk` so the two trunks' LoRAs and heads never overwrite one another.
    pub fn from_safetensors_bytes(
        trunk: MinimaxH3Variant,
        bytes: &[u8],
        adaln_layout: AdalnTableLayout,
        strength: f32,
    ) -> Result<Self> {
        let name = format!("{}_turbo", trunk.component_name());
        let parsed = ParsedSafetensors::parse(&name, bytes)?;
        let (head_prefix, lora_prefix) = match trunk {
            MinimaxH3Variant::Ref2va => {
                if parsed.entries.keys().any(|k| k.starts_with("ref2va_turbo.")) {
                    (Some("ref2va_turbo"), Some("ref2va_turbo."))
                } else {
                    (None, None)
                }
            }
            MinimaxH3Variant::Fl2va | MinimaxH3Variant::Custom => {
                if parsed.entries.keys().any(|k| k.starts_with("fl2va_turbo.")) {
                    (Some("fl2va_turbo"), Some("fl2va_turbo."))
                } else {
                    (None, None)
                }
            }
        };
        let loaded = load_h3_adapter_safetensors_prefixed(
            &name,
            H3AdapterKind::Pdd8Turbo,
            bytes,
            strength,
            lora_prefix,
        )?;
        let heads = PddOutputHeads::from_safetensors_bytes(&name, bytes, head_prefix)?;
        let schedule = Pdd8Schedule::canonical()?;
        Self::new(
            trunk,
            H3_PDD8_DEFAULT_REF,
            schedule,
            loaded.adapter,
            heads,
            adaln_layout,
        )
    }

    /// Canonical trunk component name (`"transformer"` or `"transformer_ref"`).
    #[inline]
    pub fn trunk_component(&self) -> &'static str {
        self.trunk.component_name()
    }

    /// Compose PDD-8 Turbo with arbitrary stacked user / plate / `orb360` LoRAs into one
    /// deterministic [`LoraSet`] (`PDD-8 Turbo` first, followed by each extra adapter in order).
    pub fn compose_lora_set(&self, extra_adapters: &[LoraAdapter]) -> LoraSet {
        let mut set = LoraSet::empty().with_adapter(self.lora.clone());
        for extra in extra_adapters {
            set.push(extra.clone());
        }
        set
    }

    /// Compose PDD-8 Turbo on top of an [`H3AdapterStack`] (plate / `orb360` / user adapters).
    pub fn compose_with_stack(&self, stack: &H3AdapterStack) -> H3AdapterStack {
        let mut composed = H3AdapterStack::new();
        composed.push(H3LoadedAdapter {
            name: self.lora.name.clone(),
            kind: H3AdapterKind::Pdd8Turbo,
            strength: self.lora.strength,
            adapter: self.lora.clone(),
            lokr_layers: BTreeMap::new(),
            adaln_curves: BTreeMap::new(),
        });
        for entry in stack.entries() {
            composed.push(entry.clone());
        }
        composed
    }

    /// Verify that `self.lora` covers every one of the 312 sites (for canonical H3) or every site
    /// of `config` with matching `[in, out]` shapes and rank `expected_rank`.
    pub fn validate_full_site_coverage(
        &self,
        config: &MinimaxH3Config,
        expected_rank: usize,
    ) -> Result<usize> {
        let specs = pdd8_site_specs(config);
        for spec in &specs {
            let layer = self.lora.get(&spec.module_path).ok_or_else(|| {
                MinimaxH3Error::Config(format!(
                    "PDD-8 overlay missing required LoRA site {:?}",
                    spec.module_path
                ))
            })?;
            if layer.rank != expected_rank
                || layer.in_features != spec.in_features
                || layer.out_features != spec.out_features
            {
                return Err(MinimaxH3Error::Config(format!(
                    "PDD-8 site {:?}: got rank={} [{}, {}], expected rank={expected_rank} [{}, {}]",
                    spec.module_path,
                    layer.rank,
                    layer.out_features,
                    layer.in_features,
                    spec.out_features,
                    spec.in_features
                )));
            }
        }
        Ok(specs.len())
    }
}

/// Build a synthetic PDD-8 rank-`r` [`LoraAdapter`] covering every site of `config`
/// (useful for deterministic parity tests and dry-run wiring).
#[cfg(test)]
pub fn build_synthetic_pdd8_lora(
    name: impl Into<String>,
    config: &MinimaxH3Config,
    rank: usize,
    alpha: f32,
    strength: f32,
    fill_value: f32,
) -> Result<LoraAdapter> {
    let specs = pdd8_site_specs(config);
    let mut layers = Vec::with_capacity(specs.len());
    for spec in specs {
        let down = vec![fill_value; rank * spec.in_features];
        let up = vec![fill_value; spec.out_features * rank];
        layers.push(LoraLayerDelta::new(
            spec.module_path,
            spec.in_features,
            spec.out_features,
            rank,
            alpha,
            down,
            up,
            None,
            LoraFormat::StandardLora,
        )?);
    }
    Ok(LoraAdapter::from_layers(
        name,
        LoraFormat::StandardLora,
        strength,
        layers,
    ))
}

#[cfg(test)]
mod tests {
    use strassen::ctx::StepCtx;
    use strassen::engine::Engine;
    use strassen::SmArch;
    use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};

    use super::*;
    use crate::plates::{PlateMode, build_test_safetensors, load_h3_adapter_safetensors};

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect()
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
    }

    #[test]
    fn adaln_pruned_hex_label_roundtrip_lookup_and_loud_refusal() {
        let sched = Pdd8Schedule::canonical().unwrap();
        let layout = sched.default_table_layout(true, true).unwrap();

        // Exact JSON hex-label roundtrip (both `adaln_tables` and `cozy_h3.table_keys` wrappers).
        let json_inner = layout.to_config_json().unwrap();
        let wrapped_adaln = serde_json::json!({ "adaln_tables": json_inner });
        let wrapped_cozy = serde_json::json!({ "cozy_h3": { "table_keys": layout.to_config_json().unwrap() } });
        let parsed_a = AdalnTableLayout::from_config_json(&wrapped_adaln).unwrap();
        let parsed_b = AdalnTableLayout::from_config_json(&wrapped_cozy).unwrap();
        assert_eq!(parsed_a.timesteps, layout.timesteps);
        assert_eq!(parsed_a.block_keys, layout.block_keys);
        assert_eq!(parsed_b.timesteps, layout.timesteps);
        assert_eq!(parsed_b.block_keys, layout.block_keys);

        // Verify exact Python float.hex() format on key values.
        assert_eq!(format_f32_hex(0.0).unwrap(), "0x0.0p+0");
        assert_eq!(format_f32_hex(1.0).unwrap(), "0x1.0000000000000p+0");
        assert_eq!(parse_f32_hex("0x1.0000000000000p+0").unwrap(), 1.0);
        assert_eq!(
            parse_f32_hex(&format_f32_hex(0.999_f32).unwrap()).unwrap(),
            0.999_f32
        );

        // Build tiny 2-layer AdalnPruned model on strassen::v1::WeightLoader and verify exact lookup!
        let mut cfg = MinimaxH3Config::fl2va();
        cfg.num_layers = 2;
        cfg.num_refiner_layers = 1;
        cfg.hidden_size = 8;

        let num_b = layout.num_block_rows();
        let num_t = layout.num_timesteps();
        let h = cfg.hidden_size as usize;

        let mut host_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for layer_idx in 0..cfg.num_layers {
            let mut tbl = vec![0.0_f32; num_b * 6 * h];
            for r in 0..num_b {
                for p in 0..6 {
                    for d in 0..h {
                        tbl[(r * 6 + p) * h + d] =
                            ((layer_idx + 1) * 100 + r * 10 + p) as f32 + (d as f32) * 0.25;
                    }
                }
            }
            host_map.insert(
                format!("transformer_blocks.{layer_idx}.adaln_proj.table"),
                bf16_bytes(&tbl),
            );
        }
        let mut norm_tbl = vec![0.0_f32; num_t * 2 * h];
        for r in 0..num_t {
            for p in 0..2 {
                for d in 0..h {
                    norm_tbl[(r * 2 + p) * h + d] = (r * 10 + p) as f32 + (d as f32) * 0.5;
                }
            }
        }
        host_map.insert("norm_out.table".into(), bf16_bytes(&norm_tbl));

        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::from_host_bytes_map(host_map, 1);
        let tables = AdalnPrunedTables::load(&cfg, layout.clone(), &loader).unwrap();
        let ctx = StepCtx::with_engine(engine, 1 << 20).unwrap();

        let tv3 = sched.video_timesteps()[3];
        let expected_row = layout.lookup_block_row(tv3, H3_VIDEO_TAG).unwrap();
        let mod_chunks = tables.block_modulation(&ctx, 1, tv3, H3_VIDEO_TAG).unwrap();
        for (p, chunk) in mod_chunks.iter().enumerate() {
            let vals = ctx.to_host_f32(chunk).unwrap();
            for (d, &v) in vals.iter().enumerate() {
                let raw_expected = (200 + expected_row * 10 + p) as f32 + (d as f32) * 0.25;
                let expected = bf16_bits_to_f32(f32_to_bf16_bits(raw_expected));
                assert_eq!(v, expected, "bit-exact BF16 table mismatch at p={p} d={d}");
            }
        }
        let norm_row = layout.lookup_timestep_row(tv3).unwrap();
        let norm_chunks = tables.norm_out_modulation(&ctx, tv3).unwrap();
        for (p, chunk) in norm_chunks.iter().enumerate() {
            let vals = ctx.to_host_f32(chunk).unwrap();
            for (d, &v) in vals.iter().enumerate() {
                let raw_expected = (norm_row * 10 + p) as f32 + (d as f32) * 0.5;
                let expected = bf16_bits_to_f32(f32_to_bf16_bits(raw_expected));
                assert_eq!(v, expected, "bit-exact norm_out table mismatch at p={p} d={d}");
            }
        }

        // Loud refusal on missing timestep and missing (timestep, tag) pair!
        assert!(
            tables.block_modulation(&ctx, 0, 0.123_456, H3_VIDEO_TAG).is_err(),
            "uncovered timestep must fail loudly"
        );
        // An audio-only timestep (step 3 audio != any video timestep) must refuse video tag 0!
        let ta3 = sched.audio_timesteps()[3];
        assert!(
            tables.block_modulation(&ctx, 0, ta3, H3_VIDEO_TAG).is_err(),
            "missing (audio_timestep, video_tag) pair must fail loudly"
        );
        // Invalid tag >= 3 must fail loudly!
        assert!(tables.block_modulation(&ctx, 0, tv3, 3).is_err());
    }

    #[test]
    fn pdd8_schedule_312_sites_head_collapse_and_1024_chunked_fp32_parity() {
        let sched = Pdd8Schedule::canonical().unwrap();
        assert_eq!(sched.evaluations(), 8);
        assert_eq!(sched.num_intervals, 32);
        assert_eq!(sched.block_size, 4);

        // Every evaluation step is uniquely identified from its paired (t_video, t_audio).
        for step in 0..8 {
            let tv = sched.video_timesteps()[step];
            let ta = sched.audio_timesteps()[step];
            assert_eq!(sched.step_for_timesteps(&[tv, ta, 0.999, 1.0]).unwrap(), step);
        }
        // Off-plan or mismatched pairs refuse loudly!
        assert!(sched.step_for_timesteps(&[0.5, 0.25]).is_err());
        assert!(
            sched
                .step_for_timesteps(&[sched.video_timesteps()[1], sched.audio_timesteps()[2]])
                .is_err()
        );

        // Verify canonical 312-site count: (2 refiner + 50 transformer) * 6 families = 312.
        let canon_cfg = MinimaxH3Config::fl2va();
        let sites = pdd8_site_specs(&canon_cfg);
        assert_eq!(sites.len(), H3_PDD8_CANONICAL_SITE_COUNT);
        assert_eq!(sites.len(), 312);

        // Collapse 32-interval head bank -> 8 FP32 heads and verify 1024-row padded chunking
        // matches unchunked FP32 matmul identically (rows = 1500 crosses the 1024 boundary!).
        let (out_f, in_f) = (12usize, 16usize);
        let plan = sched.video_head_plan().unwrap();
        assert_eq!(plan.len(), 8);
        assert_eq!(plan[0].len(), 32);
        let w32: Vec<f32> = (0..(32 * out_f * in_f))
            .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let b32: Vec<f32> = (0..(32 * out_f))
            .map(|i| (((i * 11 + 5) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let bank =
            PddOutputHeadBank::collapse_from_intervals("proj_out", &w32, &b32, &plan, out_f, in_f)
                .unwrap();
        assert_eq!(bank.evaluations, 8);

        let rows = 1500usize; // > 1024 so we test 1 full tile (1024) + 1 padded tail (476 -> 1024)!
        let input: Vec<f32> = (0..(rows * in_f))
            .map(|i| (((i * 29 + 7) % 83) as f32 - 41.0) * 0.025)
            .collect();

        let step_idx = 5usize;
        let chunked = bank
            .forward_f32_chunked(step_idx, &input, rows, H3_PDD8_HEAD_ROW_CHUNK)
            .unwrap();
        let unchunked = bank
            .forward_f32_chunked(step_idx, &input, rows, rows)
            .unwrap();
        assert_eq!(chunked, unchunked, "1024-row padded chunks must match unchunked FP32 identically");

        // Verify different step heads produce distinct outputs and out-of-bounds step refuses.
        let step0 = bank
            .forward_f32_chunked(0, &input[..16 * in_f], 16, H3_PDD8_HEAD_ROW_CHUNK)
            .unwrap();
        let step5_head = &chunked[..16 * out_f];
        assert_ne!(step0, step5_head);
        assert!(bank.forward_f32_chunked(8, &input, rows, H3_PDD8_HEAD_ROW_CHUNK).is_err());

        // Verify StepCtx Tensor path round-trips cleanly.
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 4 << 20).unwrap();
        let x_t = ctx.from_host_f32(&input[..32 * in_f], [1, 32, in_f]).unwrap();
        let y_t = bank.forward_tensor(&ctx, step_idx, &x_t).unwrap();
        assert_eq!(y_t.shape(), &[1, 32, out_f]);
        assert_eq!(y_t.dtype(), DType::F32);
        assert_eq!(ctx.to_host_f32(&y_t).unwrap(), &chunked[..32 * out_f]);
    }

    #[test]
    fn pdd8_turbo_composes_with_plate_and_user_loras_on_both_trunks_and_4096_chunking() {
        let mut tiny_cfg = MinimaxH3Config::ref2va();
        tiny_cfg.num_layers = 1;
        tiny_cfg.num_refiner_layers = 1;
        tiny_cfg.hidden_size = 8;
        tiny_cfg.num_attention_heads = 2;
        tiny_cfg.attention_head_dim = 4; // inner = 8
        tiny_cfg.ffn_dim = 8;
        tiny_cfg.in_channels = 2; // patch_dim = 8
        tiny_cfg.audio_in_channels = 4;

        let sched = Pdd8Schedule::canonical().unwrap();
        let layout = sched.default_table_layout(true, true).unwrap();

        // Build Turbo overlay on BOTH trunks (`Fl2va` and `Ref2va`).
        for trunk in [MinimaxH3Variant::Fl2va, MinimaxH3Variant::Ref2va] {
            let turbo_lora =
                build_synthetic_pdd8_lora("pdd8_turbo", &tiny_cfg, 4, 4.0, 1.0, 0.1).unwrap();
            let heads = PddOutputHeads {
                video: PddOutputHeadBank::new(
                    "proj_out",
                    8,
                    8,
                    8,
                    vec![0.05_f32; 8 * 8 * 8],
                    vec![0.0_f32; 8 * 8],
                )
                .unwrap(),
                audio: PddOutputHeadBank::new(
                    "audio_proj_out",
                    8,
                    4,
                    8,
                    vec![0.05_f32; 8 * 4 * 8],
                    vec![0.0_f32; 8 * 4],
                )
                .unwrap(),
            };
            let overlay = Pdd8TurboOverlay::new(
                trunk,
                H3_PDD8_DEFAULT_REF,
                sched.clone(),
                turbo_lora,
                heads,
                layout.clone(),
            )
            .unwrap();
            assert_eq!(overlay.trunk_component(), trunk.component_name());
            assert_eq!(overlay.validate_full_site_coverage(&tiny_cfg, 4).unwrap(), 12);

            // Stack Plate LoRA (via ComfyUI `qkv_proj` split!) + User LoRA on top of Turbo.
            let plate_st = build_test_safetensors(&[
                (
                    "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
                    "F32",
                    vec![2, 8],
                    f32_bytes(&[0.2_f32; 2 * 8]),
                ),
                (
                    "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight",
                    "F32",
                    vec![24, 2],
                    f32_bytes(&[0.3_f32; 24 * 2]),
                ),
            ]);
            let plate = load_h3_adapter_safetensors(
                "vfx_plate",
                H3AdapterKind::Plate(PlateMode::VfxEdit),
                &plate_st,
                0.75,
            )
            .unwrap();
            let user_st = build_test_safetensors(&[
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                    "F32",
                    vec![2, 8],
                    f32_bytes(&[-0.1_f32; 2 * 8]),
                ),
                (
                    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
                    "F32",
                    vec![8, 2],
                    f32_bytes(&[0.4_f32; 8 * 2]),
                ),
            ]);
            let user =
                load_h3_adapter_safetensors("user_style", H3AdapterKind::User, &user_st, 0.5)
                    .unwrap();

            let stack = H3AdapterStack::new().with_entry(plate).with_entry(user);
            let composed = overlay.compose_with_stack(&stack);
            let lora_set = composed.to_lora_set();
            let deltas = lora_set.deltas_for("transformer_blocks.0.attn.to_q");
            assert_eq!(deltas.len(), 3, "Turbo + Plate + User must all be active on to_q");

            // Verify 4096-row chunked accumulation matches baked weight matmul across 4200 rows!
            let base = vec![0.125_f32; 8 * 8];
            let baked = lora_set
                .bake_f32_weight("transformer_blocks.0.attn.to_q", &base, 8, 8)
                .unwrap();

            let rows = 4200usize; // crosses H3_PDD8_LORA_ROW_CHUNK = 4096!
            let x: Vec<f32> = (0..(rows * 8))
                .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.05)
                .collect();

            // Path A: base matmul + 4096-row chunked LoRA accumulate
            let mut y_chunked = vec![0.0_f32; rows * 8];
            for r in 0..rows {
                for o in 0..8 {
                    let mut s = 0.0_f64;
                    for c in 0..8 {
                        s += f64::from(x[r * 8 + c]) * f64::from(base[o * 8 + c]);
                    }
                    y_chunked[r * 8 + o] = s as f32;
                }
            }
            chunked_lora_set_accumulate_f32(&deltas, &x, &mut y_chunked, rows, 8, 8).unwrap();

            // Path B: direct baked matmul
            let mut y_baked = vec![0.0_f32; rows * 8];
            for r in 0..rows {
                for o in 0..8 {
                    let mut s = 0.0_f64;
                    for c in 0..8 {
                        s += f64::from(x[r * 8 + c]) * f64::from(baked[o * 8 + c]);
                    }
                    y_baked[r * 8 + o] = s as f32;
                }
            }

            let max_diff = y_chunked
                .iter()
                .zip(y_baked.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "4096-row chunked Turbo+Plate+User LoRA must match baked matmul (max_diff={max_diff})"
            );
        }

        // Verify `adaln_proj.linear` is loudly refused if placed on the linear overlay!
        let bad_lora = LoraAdapter::from_layers(
            "bad_turbo",
            LoraFormat::StandardLora,
            1.0,
            vec![
                LoraLayerDelta::new(
                    "transformer_blocks.0.adaln_proj.linear",
                    4,
                    4,
                    2,
                    2.0,
                    vec![0.0; 8],
                    vec![0.0; 8],
                    None,
                    LoraFormat::StandardLora,
                )
                .unwrap(),
            ],
        );
        let dummy_heads = PddOutputHeads {
            video: PddOutputHeadBank::new("proj_out", 8, 4, 4, vec![0.0; 8 * 16], vec![0.0; 32])
                .unwrap(),
            audio: PddOutputHeadBank::new(
                "audio_proj_out",
                8,
                4,
                4,
                vec![0.0; 8 * 16],
                vec![0.0; 32],
            )
            .unwrap(),
        };
        assert!(
            Pdd8TurboOverlay::new(
                MinimaxH3Variant::Fl2va,
                H3_PDD8_DEFAULT_REF,
                sched,
                bad_lora,
                dummy_heads,
                layout,
            )
            .is_err()
        );
    }

    #[test]
    fn hex_parser_edge_cases_serde_roundtrip_and_dual_trunk_pdd8_isolation() {
        // 1. Leading fractional zeros (`0x0.01p+0` == 2^-8 == 0.00390625) and >24-bit rejection!
        assert_eq!(parse_f32_hex("0x0.01p+0").unwrap(), 0.003_906_25_f32);
        assert_eq!(parse_f32_hex("0x1.fffffep+0").unwrap(), f32::from_bits(0x3fff_ffff));
        assert!(
            parse_f32_hex("0x1.000000000000001p+0").is_err(),
            ">24-bit mantissa must be refused loudly before f64 cast"
        );
        assert!(parse_f32_hex("0x1.ffffffp+0").is_err());

        // 2. Serde JSON round-trip of `AdalnTableLayout` rebuilds `timestep_to_row` & `table_index`!
        let sched = Pdd8Schedule::canonical().unwrap();
        let layout = sched.default_table_layout(true, true).unwrap();
        // Verify Python `_EXPECTED_CLASSES` order on step 0: target_video, text, target_audio, condition_video, condition_audio.
        assert_eq!(layout.block_keys[0].1, H3_VIDEO_TAG);
        assert_eq!(layout.block_keys[1].1, H3_TEXT_TAG);
        assert_eq!(layout.block_keys[2].1, H3_AUDIO_TAG);
        let serialized = serde_json::to_string(&layout).unwrap();
        let deserialized: AdalnTableLayout = serde_json::from_str(&serialized).unwrap();
        for (i, &tv) in sched.video_timesteps().iter().enumerate() {
            assert_eq!(
                deserialized.lookup_timestep_row(tv).unwrap(),
                layout.lookup_timestep_row(tv).unwrap(),
                "serde round-trip timestep lookup mismatch at step {i}"
            );
            assert_eq!(
                deserialized.lookup_block_row(tv, H3_VIDEO_TAG).unwrap(),
                layout.lookup_block_row(tv, H3_VIDEO_TAG).unwrap(),
            );
            assert_eq!(
                deserialized.lookup_block_row(tv, H3_TEXT_TAG).unwrap(),
                layout.lookup_block_row(tv, H3_TEXT_TAG).unwrap(),
            );
        }

        // 3. Non-finite timestep in `step_for_timesteps` must refuse loudly!
        assert!(sched.step_for_timesteps(&[0.0, f32::NAN]).is_err());
        assert!(sched.step_for_timesteps(&[0.0, f32::INFINITY]).is_err());

        // 4. Dual-trunk PDD-8 checkpoint (`fl2va_turbo.*` + `ref2va_turbo.*`) isolates weights per trunk!
        let st_dual = build_test_safetensors(&[
            (
                "fl2va_turbo.transformer_blocks.0.attn.to_q.lora_down",
                "F32",
                vec![2, 4],
                f32_bytes(&[1.0; 8]),
            ),
            (
                "fl2va_turbo.transformer_blocks.0.attn.to_q.lora_up",
                "F32",
                vec![4, 2],
                f32_bytes(&[2.0; 8]),
            ),
            (
                "fl2va_turbo.proj_out.weight",
                "F32",
                vec![8, 4, 4],
                f32_bytes(&[0.25; 8 * 16]),
            ),
            (
                "fl2va_turbo.proj_out.bias",
                "F32",
                vec![8, 4],
                f32_bytes(&[1.0; 8 * 4]),
            ),
            (
                "fl2va_turbo.audio_proj_out.weight",
                "F32",
                vec![8, 2, 4],
                f32_bytes(&[0.5; 8 * 8]),
            ),
            (
                "fl2va_turbo.audio_proj_out.bias",
                "F32",
                vec![8, 2],
                f32_bytes(&[0.1; 8 * 2]),
            ),
            (
                "ref2va_turbo.transformer_blocks.0.attn.to_q.lora_down",
                "F32",
                vec![2, 4],
                f32_bytes(&[-3.0; 8]),
            ),
            (
                "ref2va_turbo.transformer_blocks.0.attn.to_q.lora_up",
                "F32",
                vec![4, 2],
                f32_bytes(&[-4.0; 8]),
            ),
            (
                "ref2va_turbo.proj_out.weight",
                "F32",
                vec![8, 4, 4],
                f32_bytes(&[-0.75; 8 * 16]),
            ),
            (
                "ref2va_turbo.proj_out.bias",
                "F32",
                vec![8, 4],
                f32_bytes(&[-2.0; 8 * 4]),
            ),
            (
                "ref2va_turbo.audio_proj_out.weight",
                "F32",
                vec![8, 2, 4],
                f32_bytes(&[-0.5; 8 * 8]),
            ),
            (
                "ref2va_turbo.audio_proj_out.bias",
                "F32",
                vec![8, 2],
                f32_bytes(&[-0.2; 8 * 2]),
            ),
        ]);

        let fl2va = Pdd8TurboOverlay::from_safetensors_bytes(
            MinimaxH3Variant::Fl2va,
            &st_dual,
            layout.clone(),
            1.0,
        )
        .unwrap();
        let ref2va = Pdd8TurboOverlay::from_safetensors_bytes(
            MinimaxH3Variant::Ref2va,
            &st_dual,
            layout,
            1.0,
        )
        .unwrap();
        assert_eq!(
            fl2va.lora.get("transformer_blocks.0.attn.to_q").unwrap().down,
            vec![1.0; 8]
        );
        assert_eq!(
            ref2va.lora.get("transformer_blocks.0.attn.to_q").unwrap().down,
            vec![-3.0; 8]
        );
        assert_eq!(fl2va.heads.video.bias[0], 1.0);
        assert_eq!(ref2va.heads.video.bias[0], -2.0);
    }

    #[test]
    fn pdd_output_head_bank_bound_engine_matches_cpu_reference() {
        let (steps, out_f, in_f, rows) = (6usize, 24usize, 64usize, 17usize);
        let weight: Vec<f32> = (0..steps * out_f * in_f)
            .map(|i| (((i * 19 + 7) % 101) as f32 - 50.0) * 0.015)
            .collect();
        let bias: Vec<f32> = (0..steps * out_f)
            .map(|i| (((i * 13 + 3) % 47) as f32 - 23.0) * 0.03)
            .collect();
        let bank = PddOutputHeadBank::new("pdd_proj_out", steps, out_f, in_f, weight, bias)
            .unwrap();

        let engine_a = Engine::cpu(SmArch::Sm90);
        let bound_a1 = bank.preupload_on_engine(Arc::clone(&engine_a)).unwrap();
        let bound_a2 = bank.preupload_on_engine(Arc::clone(&engine_a)).unwrap();
        assert!(
            Arc::ptr_eq(&bound_a1, &bound_a2),
            "preupload_on_engine must reuse cached binding on the same Engine"
        );
        let engine_b = Engine::cpu(SmArch::Sm120);
        let bound_b = bank.preupload_on_engine(Arc::clone(&engine_b)).unwrap();
        assert!(
            !Arc::ptr_eq(&bound_a1, &bound_b),
            "preupload_on_engine must rebind when Engine changes"
        );

        let ctx = StepCtx::with_engine(Arc::clone(&engine_a), 4 << 20).unwrap();
        let x_host: Vec<f32> = (0..rows * in_f)
            .map(|i| (((i * 31 + 11) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let x_2d = ctx.from_host_f32(&x_host, [rows, in_f]).unwrap();
        let x_3d = ctx.from_host_f32(&x_host, [1, rows, in_f]).unwrap();

        for step in 0..steps {
            let cpu_ref = bank
                .forward_f32_chunked(step, &x_host, rows, H3_PDD8_HEAD_ROW_CHUNK)
                .unwrap();
            let y_2d = bound_a1.forward_tensor(&ctx, step, &x_2d).unwrap();
            assert_eq!(y_2d.shape(), &[rows, out_f]);
            assert_eq!(y_2d.dtype(), DType::F32);
            let y_2d_host = ctx.to_host_f32(&y_2d).unwrap();
            let max_diff = cpu_ref
                .iter()
                .zip(y_2d_host.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "step {step}: BoundPddOutputHeadBank vs CPU ref max_diff={max_diff} >= 1e-5"
            );

            let y_3d = bound_a1.forward_tensor(&ctx, step, &x_3d).unwrap();
            assert_eq!(y_3d.shape(), &[1, rows, out_f]);
            assert_eq!(y_3d.dtype(), DType::F32);
            assert_eq!(ctx.to_host_f32(&y_3d).unwrap(), y_2d_host);
        }
        assert!(bound_a1.forward_tensor(&ctx, steps, &x_2d).is_err());

        // BF16 input is transparently upcast to strict FP32 before projection.
        let x_bf16 = ctx.from_host_f32_as_bf16(&x_host, [rows, in_f]).unwrap();
        let y_from_bf16 = bound_a1.forward_tensor(&ctx, 0, &x_bf16).unwrap();
        assert_eq!(y_from_bf16.dtype(), DType::F32);
        let x_bf16_rt = ctx.to_host_f32(&x_bf16).unwrap();
        let ref_bf16 = bank
            .forward_f32_chunked(0, &x_bf16_rt, rows, H3_PDD8_HEAD_ROW_CHUNK)
            .unwrap();
        let y_from_bf16_host = ctx.to_host_f32(&y_from_bf16).unwrap();
        let max_diff_bf16 = ref_bf16
            .iter()
            .zip(y_from_bf16_host.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff_bf16 < 1e-5, "BF16->F32 max_diff={max_diff_bf16}");
    }

    #[test]
    fn bound_pdd_head_bank_releases_weight_group_avoids_name_collision_and_refuses_capture() {
        use strassen::graph::{GraphKey, StepGraph};

        let (steps, out_f, in_f, rows) = (2usize, 8usize, 16usize, 4usize);
        let engine = Engine::cpu(SmArch::Sm90);
        assert_eq!(engine.weight_region_count(), 0);

        let w_a: Vec<f32> = (0..steps * out_f * in_f)
            .map(|i| 0.05 * ((i % 13) as f32 - 6.0))
            .collect();
        let b_a = vec![1.25f32; steps * out_f];
        let w_b: Vec<f32> = (0..steps * out_f * in_f)
            .map(|i| -0.07 * ((i % 11) as f32 - 5.0))
            .collect();
        let b_b = vec![-2.5f32; steps * out_f];

        // Two distinct banks with the SAME name ("proj_out") bound to ONE Engine must not collide.
        let bank_a = PddOutputHeadBank::new("proj_out", steps, out_f, in_f, w_a, b_a).unwrap();
        let bank_b = PddOutputHeadBank::new("proj_out", steps, out_f, in_f, w_b, b_b).unwrap();

        let bound_a = bank_a.bind_on_engine(Arc::clone(&engine)).unwrap();
        let count_after_a = engine.weight_region_count();
        assert!(count_after_a > 0);
        let bound_b = bank_b.bind_on_engine(Arc::clone(&engine)).unwrap();
        assert!(
            engine.weight_region_count() > count_after_a,
            "second same-named BoundPddOutputHeadBank must allocate a distinct weight group"
        );

        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 4 << 20).unwrap();
        let x_host: Vec<f32> = (0..rows * in_f)
            .map(|i| 0.1 * ((i % 7) as f32 - 3.0))
            .collect();
        let x_t = ctx.from_host_f32(&x_host, [rows, in_f]).unwrap();

        let ref_a = bank_a
            .forward_f32_chunked(0, &x_host, rows, H3_PDD8_HEAD_ROW_CHUNK)
            .unwrap();
        let ref_b = bank_b
            .forward_f32_chunked(0, &x_host, rows, H3_PDD8_HEAD_ROW_CHUNK)
            .unwrap();
        assert_ne!(ref_a, ref_b);

        let got_a = ctx
            .to_host_f32(&bound_a.forward_tensor(&ctx, 0, &x_t).unwrap())
            .unwrap();
        let got_b = ctx
            .to_host_f32(&bound_b.forward_tensor(&ctx, 0, &x_t).unwrap())
            .unwrap();
        let diff_a = ref_a
            .iter()
            .zip(got_a.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        let diff_b = ref_b
            .iter()
            .zip(got_b.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_a < 1e-5, "bank_a corrupted by bank_b: diff={diff_a}");
        assert!(diff_b < 1e-5, "bank_b mismatch: diff={diff_b}");

        // Dropping bound_a must NOT break bound_b and must release bound_a's weight group.
        drop(bound_a);
        assert_eq!(engine.weight_region_count(), count_after_a);
        let got_b_after = ctx
            .to_host_f32(&bound_b.forward_tensor(&ctx, 0, &x_t).unwrap())
            .unwrap();
        assert_eq!(got_b, got_b_after);

        // Both BoundPddOutputHeadBank::forward_tensor and PddOutputHeadBank::forward_tensor
        // must refuse loudly when invoked during an active StepGraph capture.
        let mut graph = StepGraph::new(true);
        let key = GraphKey::new(0, 0, 42);
        // Step 0 warmup (not capturing): succeeds.
        graph
            .run(&mut ctx, key, |c| {
                c.scope(|s| {
                    let _ = bound_b
                        .forward_tensor(s, 0, &x_t)
                        .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
                    Ok(())
                })
            })
            .unwrap();
        // Step 1 capture (`c.is_capturing() == true`): both entry points must refuse!
        let err_bound = graph
            .run(&mut ctx, key, |c| {
                assert!(c.is_capturing());
                assert!(
                    bank_b.forward_tensor(c, 0, &x_t).is_err(),
                    "PddOutputHeadBank::forward_tensor must refuse during StepGraph capture"
                );
                bound_b
                    .forward_tensor(c, 0, &x_t)
                    .map(|_| ())
                    .map_err(|e| strassen::Error::Schedule(e.to_string()))
            })
            .expect_err("BoundPddOutputHeadBank::forward_tensor must refuse during StepGraph capture");
        assert!(
            err_bound.to_string().contains("StepGraph capture"),
            "unexpected capture error: {err_bound}"
        );

        // Dropping bound_b returns engine weight region count cleanly to 0.
        drop(bound_b);
        assert_eq!(
            engine.weight_region_count(),
            0,
            "dropping all BoundPddOutputHeadBank instances must release all engine weight groups"
        );
    }
}
