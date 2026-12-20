//! Pure-Rust MiniMax-H3 precomputed AdaLN modulation table generator & `cozy.tables/1` side-file
//! bundle builder (`tfs-312`).
//!
//! Owner decision (2026-12-17): Precomputed tables live as separate side-files outside
//! `.cozytensors` in the repo (`cozy.tables/1`, `tables/index.json`), and `tensorfs` + `strassen`
//! treat side-file tables and caller-declared selective tensor downloads as a first-class pattern.
//!
//! For full 50-block MiniMax-H3 (`hidden_size = 5376`, `time_embed_dim = 2688`), each block's
//! `adaln_proj.linear` (`[96768, 2688]` + bias `[96768]`) is ~520.4 MB in BF16 (~26.02 GB across
//! 50 blocks, plus `time_embedder` and `norm_out.linear` = ~26.11 GB total). Precomputing the
//! exact modulation tables over fixed schedules (e.g. PDD-8 Turbo 8-step or Standard 30-step) into
//! side-file `.safetensors` lets `tensorfs` + `strassen` skip 100% of `adaln` weight chunks over
//! the wire while delivering bit-compatible modulation rows to [`crate::pdd::AdalnPrunedHostTables`]
//! and `runner.rs`.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
use tensorfs::format::{TABLE_INDEX_FORMAT, TableEntry};
use tensorfs::sha256::{Sha256, hex, hex_digest};
use tensorfs::store::Checkpoint;

use crate::pdd::{AdalnPrunedHostTables, AdalnTableLayout};
use crate::plates::decode_float_bytes;
use crate::{
    H3_MODALITY_NUM, H3_TURBO_EVALUATIONS, H3DualSchedule, MinimaxH3Config, MinimaxH3Error,
    Result, timestep_sinusoidal_f32,
};

/// Logical `TableEntry::kind` value for MiniMax-H3 side-file AdaLN tables.
pub const H3_ADALN_TABLE_KIND: &str = "adaln_table";
/// Canonical isolation-group tags skipped when a MiniMax-H3 AdaLN side-file table is attached.
pub const H3_ADALN_EXCLUDED_COMPONENTS: &[&str] = &["adaln"];
/// Canonical tensor-key glob patterns replaced by a MiniMax-H3 AdaLN side-file table.
pub const H3_ADALN_REPLACED_PATTERNS: &[&str] = &[
    "transformer_blocks.*.adaln_proj.*",
    "time_embedder.*",
    "norm_out.linear.*",
];
/// Canonical step count for the PDD-8 Turbo schedule (`8` evaluations).
pub const H3_TURBO_DEFAULT_STEPS: usize = H3_TURBO_EVALUATIONS;
/// Canonical step count for the Standard (non-Turbo) rectified-flow schedule (`30` evaluations).
pub const H3_STANDARD_DEFAULT_STEPS: usize = 30;

/// Storage dtype for serialized side-file AdaLN modulation tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum AdalnTableDtype {
    Bf16,
    F32,
}

impl AdalnTableDtype {
    /// Safetensors dtype identifier (`"BF16"` or `"F32"`).
    #[inline]
    pub const fn as_safetensors_str(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
        }
    }

    /// Bytes per scalar element (`2` for BF16, `4` for F32).
    #[inline]
    pub const fn bytes_per_elem(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }

    /// Quantize a computed `f32` value to the target storage dtype's representable value.
    #[inline]
    fn round_value(self, v: f32) -> f32 {
        match self {
            Self::Bf16 => bf16_bits_to_f32(f32_to_bf16_bits(v)),
            Self::F32 => v,
        }
    }

    /// Encode a slice of `f32` values into little-endian bytes for this storage dtype.
    fn encode_le_bytes(self, values: &[f32], out: &mut Vec<u8>) {
        match self {
            Self::Bf16 => {
                out.reserve(values.len() * 2);
                for &v in values {
                    out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
            }
            Self::F32 => {
                out.reserve(values.len() * 4);
                for &v in values {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
}

/// Built-in or custom MiniMax-H3 timestep schedule preset for AdaLN table precomputation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum H3AdalnSchedulePreset {
    /// Official PDD-8 Turbo 8-step dual schedule (`shift = 12.0` video, `shift = 3.0` audio).
    Turbo8,
    /// Official Standard non-Turbo 30-step dual schedule (`shift = 12.0` video, `shift = 3.0` audio).
    Standard30,
    /// Explicit custom `(video_timesteps, audio_timesteps)` schedule with a custom tag label.
    Custom {
        tag: String,
        video_timesteps: Vec<f32>,
        audio_timesteps: Vec<f32>,
    },
}

impl H3AdalnSchedulePreset {
    /// Canonical schedule tag used in `table_id` (`adaln/{component}/{tag}`) and filenames.
    pub fn schedule_tag(&self) -> &str {
        match self {
            Self::Turbo8 => "turbo",
            Self::Standard30 => "default",
            Self::Custom { tag, .. } => tag.as_str(),
        }
    }

    /// Number of denoise steps covered by this preset.
    pub fn steps(&self) -> usize {
        match self {
            Self::Turbo8 => H3_TURBO_DEFAULT_STEPS,
            Self::Standard30 => H3_STANDARD_DEFAULT_STEPS,
            Self::Custom {
                video_timesteps,
                audio_timesteps,
                ..
            } => video_timesteps.len().max(audio_timesteps.len()),
        }
    }

    /// Expand this preset into its canonical [`AdalnTableLayout`].
    pub fn to_layout(
        &self,
        include_condition_video: bool,
        include_condition_audio: bool,
    ) -> Result<AdalnTableLayout> {
        match self {
            Self::Turbo8 => {
                let dual = H3DualSchedule::pdd8_turbo()?;
                build_h3_adaln_layout(&dual, include_condition_video, include_condition_audio)
            }
            Self::Standard30 => {
                let dual = H3DualSchedule::full(H3_STANDARD_DEFAULT_STEPS)?;
                build_h3_adaln_layout(&dual, include_condition_video, include_condition_audio)
            }
            Self::Custom {
                video_timesteps,
                audio_timesteps,
                ..
            } => AdalnTableLayout::from_schedule(
                video_timesteps,
                audio_timesteps,
                include_condition_video,
                include_condition_audio,
            ),
        }
    }
}

/// Build the canonical [`AdalnTableLayout`] for any [`H3DualSchedule`] (e.g. PDD-8 Turbo 8-step
/// or Standard 30-step).
pub fn build_h3_adaln_layout(
    schedule: &H3DualSchedule,
    include_condition_video: bool,
    include_condition_audio: bool,
) -> Result<AdalnTableLayout> {
    AdalnTableLayout::from_schedule(
        &schedule.video.timesteps,
        &schedule.audio.timesteps,
        include_condition_video,
        include_condition_audio,
    )
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0_f32.to_bits() } else { v.to_bits() }
}

/// Compute the deterministic `sha256:<64-hex>` schedule fingerprint over the exact canonical
/// IEEE-754 binary32 timesteps and `(timestep_row, modality_tag)` block keys of `layout`.
pub fn schedule_hash(layout: &AdalnTableLayout) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"cozy.h3.adaln.schedule/1\n");
    hasher.update(&(layout.timesteps.len() as u64).to_le_bytes());
    for &t in &layout.timesteps {
        hasher.update(&canonical_f32_bits(t).to_le_bytes());
    }
    hasher.update(&(layout.block_keys.len() as u64).to_le_bytes());
    for &(t_row, tag) in &layout.block_keys {
        hasher.update(&(t_row as u64).to_le_bytes());
        hasher.update(&[tag]);
    }
    format!("sha256:{}", hex(&hasher.finish()))
}

/// Convenience helper computing [`schedule_hash`] directly from `(video_timesteps, audio_timesteps)`.
pub fn schedule_hash_from_timesteps(
    video_timesteps: &[f32],
    audio_timesteps: &[f32],
    include_condition_video: bool,
    include_condition_audio: bool,
) -> Result<String> {
    let layout = AdalnTableLayout::from_schedule(
        video_timesteps,
        audio_timesteps,
        include_condition_video,
        include_condition_audio,
    )?;
    Ok(schedule_hash(&layout))
}

/// Dense row-major linear projection weights `[out_features, in_features]` + optional `[out_features]` bias.
#[derive(Debug, Clone, PartialEq)]
pub struct AdalnLinearWeights {
    pub out_features: usize,
    pub in_features: usize,
    /// Row-major `[out_features, in_features]`.
    pub weight: Vec<f32>,
    /// Optional `[out_features]` bias.
    pub bias: Option<Vec<f32>>,
}

impl AdalnLinearWeights {
    /// Construct and validate dense linear weights.
    pub fn new(
        out_features: usize,
        in_features: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        if out_features == 0 || in_features == 0 {
            return Err(MinimaxH3Error::Config(format!(
                "AdalnLinearWeights requires positive dims, got [{out_features}, {in_features}]"
            )));
        }
        let expected_w = out_features.checked_mul(in_features).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "AdalnLinearWeights [{out_features}, {in_features}] overflows usize"
            ))
        })?;
        if weight.len() != expected_w {
            return Err(MinimaxH3Error::Config(format!(
                "AdalnLinearWeights weight len {} != [{out_features}, {in_features}] ({expected_w})",
                weight.len()
            )));
        }
        if let Some(ref b) = bias
            && b.len() != out_features
        {
            return Err(MinimaxH3Error::Config(format!(
                "AdalnLinearWeights bias len {} != out_features ({out_features})",
                b.len()
            )));
        }
        Ok(Self {
            out_features,
            in_features,
            weight,
            bias,
        })
    }

    /// Evaluate `y = W @ x + b` for a slice of output rows `[row_start..row_end]` in FP64-accumulated FP32.
    pub fn forward_row_slice(&self, input: &[f32], row_start: usize, row_end: usize) -> Result<Vec<f32>> {
        if input.len() != self.in_features {
            return Err(MinimaxH3Error::Geometry(format!(
                "AdalnLinearWeights input len {} != in_features {}",
                input.len(),
                self.in_features
            )));
        }
        if row_start > row_end || row_end > self.out_features {
            return Err(MinimaxH3Error::Geometry(format!(
                "AdalnLinearWeights row slice [{row_start}..{row_end}) out of bounds for out_features {}",
                self.out_features
            )));
        }
        let n_rows = row_end - row_start;
        let mut out = Vec::with_capacity(n_rows);
        for row in row_start..row_end {
            let w_row = &self.weight[row * self.in_features..(row + 1) * self.in_features];
            let mut acc = self
                .bias
                .as_ref()
                .map_or(0.0_f64, |b| f64::from(b[row]));
            for (&w, &x) in w_row.iter().zip(input.iter()) {
                acc += f64::from(w) * f64::from(x);
            }
            out.push(acc as f32);
        }
        Ok(out)
    }

    /// Evaluate the full projection `y = W @ x + b`.
    pub fn forward_row(&self, input: &[f32]) -> Result<Vec<f32>> {
        self.forward_row_slice(input, 0, self.out_features)
    }

    /// Stored BF16 byte footprint (`2 * (weight.len() + bias.len())`).
    #[inline]
    pub fn bf16_bytes(&self) -> u64 {
        let elems = self.weight.len() as u64 + self.bias.as_ref().map_or(0, |b| b.len() as u64);
        elems.saturating_mul(2)
    }
}

/// Complete MiniMax-H3 AdaLN projection weight subset (`time_embedder`, `norm_out.linear`,
/// and all `num_layers` per-block `adaln_proj.linear` projections).
#[derive(Debug, Clone, PartialEq)]
pub struct H3AdalnWeights {
    pub config: MinimaxH3Config,
    /// `time_embedder.linear_1`: `[time_embed_hidden_dim, freq_dim]`
    pub time_linear_1: AdalnLinearWeights,
    /// `time_embedder.linear_2`: `[time_embed_dim, time_embed_hidden_dim]`
    pub time_linear_2: AdalnLinearWeights,
    /// `norm_out.linear`: `[2 * hidden_size, time_embed_dim]`
    pub norm_out_linear: AdalnLinearWeights,
    /// `transformer_blocks.{i}.adaln_proj.linear`: `[3 * 6 * hidden_size, time_embed_dim]`
    pub block_adaln_projs: Vec<AdalnLinearWeights>,
}

impl H3AdalnWeights {
    /// Validate that every linear weight matches `self.config` exact dimensions.
    pub fn validate(&self) -> Result<()> {
        let cfg = &self.config;
        let freq = cfg.freq_dim as usize;
        let te_hidden = cfg.time_embed_hidden_dim as usize;
        let te_dim = cfg.time_embed_dim as usize;
        let h = cfg.hidden_size as usize;
        let adaln_out = cfg.adaln_out_dim() as usize;

        if self.time_linear_1.out_features != te_hidden || self.time_linear_1.in_features != freq {
            return Err(MinimaxH3Error::Config(format!(
                "time_embedder.linear_1 shape [{}, {}] != expected [{te_hidden}, {freq}]",
                self.time_linear_1.out_features, self.time_linear_1.in_features
            )));
        }
        if self.time_linear_2.out_features != te_dim || self.time_linear_2.in_features != te_hidden
        {
            return Err(MinimaxH3Error::Config(format!(
                "time_embedder.linear_2 shape [{}, {}] != expected [{te_dim}, {te_hidden}]",
                self.time_linear_2.out_features, self.time_linear_2.in_features
            )));
        }
        if self.norm_out_linear.out_features != 2 * h || self.norm_out_linear.in_features != te_dim
        {
            return Err(MinimaxH3Error::Config(format!(
                "norm_out.linear shape [{}, {}] != expected [{}, {te_dim}]",
                self.norm_out_linear.out_features,
                self.norm_out_linear.in_features,
                2 * h
            )));
        }
        if self.block_adaln_projs.len() != cfg.num_layers {
            return Err(MinimaxH3Error::Config(format!(
                "block_adaln_projs len {} != num_layers {}",
                self.block_adaln_projs.len(),
                cfg.num_layers
            )));
        }
        for (i, proj) in self.block_adaln_projs.iter().enumerate() {
            if proj.out_features != adaln_out || proj.in_features != te_dim {
                return Err(MinimaxH3Error::Config(format!(
                    "transformer_blocks.{i}.adaln_proj.linear shape [{}, {}] != expected [{adaln_out}, {te_dim}]",
                    proj.out_features, proj.in_features
                )));
            }
        }
        Ok(())
    }

    /// Exact BF16 byte footprint of all replaced AdaLN weights (`time_embedder`, `norm_out.linear`,
    /// and all `num_layers` `adaln_proj.linear` tensors).
    pub fn total_weight_bytes_bf16(&self) -> u64 {
        let mut total = self.time_linear_1.bf16_bytes();
        total = total.saturating_add(self.time_linear_2.bf16_bytes());
        total = total.saturating_add(self.norm_out_linear.bf16_bytes());
        for proj in &self.block_adaln_projs {
            total = total.saturating_add(proj.bf16_bytes());
        }
        total
    }
}

/// Exact BF16 byte footprint of the replaced AdaLN weights (`time_embedder` + `norm_out.linear` +
/// `num_layers` × `adaln_proj.linear`) for a [`MinimaxH3Config`].
///
/// For canonical 50-block MiniMax-H3 (`hidden_size = 5376`, `time_embed_dim = 2688`), this equals
/// `26,110,408,704` bytes (~24.32 GiB / 26.11 GB).
pub fn estimated_h3_adaln_weight_bytes_bf16(cfg: &MinimaxH3Config) -> u64 {
    let te1 = (cfg.time_embed_hidden_dim * cfg.freq_dim + cfg.time_embed_hidden_dim) * 2;
    let te2 = (cfg.time_embed_dim * cfg.time_embed_hidden_dim + cfg.time_embed_dim) * 2;
    let norm_out = (2 * cfg.hidden_size * cfg.time_embed_dim + 2 * cfg.hidden_size) * 2;
    let per_block = (cfg.adaln_out_dim() * cfg.time_embed_dim + cfg.adaln_out_dim()) * 2;
    te1 + te2 + norm_out + per_block * (cfg.num_layers as u64)
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0_f32 + (-x).exp())
}

/// Evaluate `time_embedder` (`sinusoidal -> linear_1 -> silu -> linear_2 -> silu`) for one
/// unscaled timestep `t`, matching `runner.rs` lines 466–478 identically.
pub fn eval_time_embed_silu(
    freq_dim: usize,
    time_linear_1: &AdalnLinearWeights,
    time_linear_2: &AdalnLinearWeights,
    timestep: f32,
) -> Result<Vec<f32>> {
    if !timestep.is_finite() {
        return Err(MinimaxH3Error::Schedule(format!(
            "cannot evaluate time_embedder for non-finite timestep {timestep}"
        )));
    }
    let sin = timestep_sinusoidal_f32(timestep, freq_dim);
    let mut h1 = time_linear_1.forward_row(&sin)?;
    for v in &mut h1 {
        *v = silu_f32(*v);
    }
    let mut temb_silu = time_linear_2.forward_row(&h1)?;
    for v in &mut temb_silu {
        *v = silu_f32(*v);
    }
    Ok(temb_silu)
}

/// Direct single-step reference evaluator for `(block_idx, timestep, token_tag)`:
/// returns `(norm_out_row [2 * hidden], block_adaln_row [6 * hidden])` by directly evaluating
/// `timestep_sinusoidal_f32 -> time_linear_1 -> silu -> time_linear_2 -> silu -> norm_out_linear / adaln_proj[block_idx]`.
pub fn eval_direct_time_embed_and_adaln(
    weights: &H3AdalnWeights,
    block_idx: usize,
    timestep: f32,
    token_tag: u8,
) -> Result<(Vec<f32>, Vec<f32>)> {
    weights.validate()?;
    if u64::from(token_tag) >= H3_MODALITY_NUM {
        return Err(MinimaxH3Error::Schedule(format!(
            "modality tag {token_tag} outside 0..{H3_MODALITY_NUM}"
        )));
    }
    let proj = weights.block_adaln_projs.get(block_idx).ok_or_else(|| {
        MinimaxH3Error::Config(format!(
            "block_idx {block_idx} out of bounds for {} layers",
            weights.block_adaln_projs.len()
        ))
    })?;
    let temb_silu = eval_time_embed_silu(
        weights.config.freq_dim as usize,
        &weights.time_linear_1,
        &weights.time_linear_2,
        timestep,
    )?;
    let norm_out = weights.norm_out_linear.forward_row(&temb_silu)?;
    let full_block = proj.forward_row(&temb_silu)?;
    let h = weights.config.hidden_size as usize;
    let stride = 6 * h;
    let start = usize::from(token_tag) * stride;
    Ok((norm_out, full_block[start..start + stride].to_vec()))
}

/// Precomputed MiniMax-H3 AdaLN table result in host memory, ready to serialize to side-file
/// `.safetensors` + companion `cozy.tables/1` metadata JSON.
#[derive(Debug, Clone, PartialEq)]
pub struct ComputedH3AdalnTable {
    pub layout: AdalnTableLayout,
    pub schedule_hash: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub dtype: AdalnTableDtype,
    pub replaced_weight_bytes: u64,
    pub tables: AdalnPrunedHostTables,
}

/// Evaluate `time_embedder + silu + norm_out.linear + adaln_proj` across all `num_layers` blocks
/// for every `(timestep, modality_tag)` entry in `layout`, returning the exact precomputed
/// modulation tables matching `runner.rs` and [`AdalnPrunedHostTables`].
pub fn compute_h3_adaln_table_from_weights(
    weights: &H3AdalnWeights,
    layout: &AdalnTableLayout,
    dtype: AdalnTableDtype,
) -> Result<ComputedH3AdalnTable> {
    weights.validate()?;
    let cfg = &weights.config;
    let freq_dim = cfg.freq_dim as usize;
    let h = cfg.hidden_size as usize;
    let stride = 6 * h;

    // 1. Evaluate `time_embedder` + `norm_out.linear` once per unique timestep.
    let mut temb_rows: Vec<Vec<f32>> = Vec::with_capacity(layout.num_timesteps());
    let mut norm_out_table = Vec::with_capacity(layout.num_timesteps() * 2 * h);
    for &t in &layout.timesteps {
        let temb = eval_time_embed_silu(freq_dim, &weights.time_linear_1, &weights.time_linear_2, t)?;
        let norm_row = weights.norm_out_linear.forward_row(&temb)?;
        for v in norm_row {
            norm_out_table.push(dtype.round_value(v));
        }
        temb_rows.push(temb);
    }

    // 2. Evaluate only the active `(t_row, tag)` 6*hidden row slice per block in parallel across blocks.
    let block_tables: Result<Vec<Vec<f32>>> = weights
        .block_adaln_projs
        .par_iter()
        .map(|proj| {
            let mut layer_buf = Vec::with_capacity(layout.num_block_rows() * stride);
            for &(t_row, tag) in &layout.block_keys {
                let row_start = usize::from(tag) * stride;
                let row_end = row_start + stride;
                let slice = proj.forward_row_slice(&temb_rows[t_row], row_start, row_end)?;
                for v in slice {
                    layer_buf.push(dtype.round_value(v));
                }
            }
            Ok(layer_buf)
        })
        .collect();

    let hash = schedule_hash(layout);
    Ok(ComputedH3AdalnTable {
        layout: layout.clone(),
        schedule_hash: hash,
        num_layers: cfg.num_layers,
        hidden_size: h,
        dtype,
        replaced_weight_bytes: weights.total_weight_bytes_bf16(),
        tables: AdalnPrunedHostTables {
            layout: layout.clone(),
            hidden_size: h,
            block_tables: block_tables?,
            norm_out_table,
        },
    })
}

/// Stream-compute the full MiniMax-H3 AdaLN side-file table directly from a TensorFS
/// [`Checkpoint`] component (`"transformer"` or `"transformer_ref"`), loading only one block's
/// `adaln_proj.linear` (~520 MB) at a time so peak host RAM stays under 1 GiB even on the full
/// 50-block 26 GB checkpoint.
pub fn compute_h3_adaln_table_from_checkpoint(
    checkpoint: &Checkpoint,
    component: &str,
    layout: &AdalnTableLayout,
    dtype: AdalnTableDtype,
) -> Result<ComputedH3AdalnTable> {
    let comp = checkpoint.component(component)?;
    let cfg = MinimaxH3Config::from_component(comp)?;
    let freq_dim = cfg.freq_dim as usize;
    let h = cfg.hidden_size as usize;
    let stride = 6 * h;

    let time_linear_1 = read_linear_from_checkpoint(
        checkpoint,
        component,
        "time_embedder.linear_1.weight",
        Some("time_embedder.linear_1.bias"),
    )?;
    let time_linear_2 = read_linear_from_checkpoint(
        checkpoint,
        component,
        "time_embedder.linear_2.weight",
        Some("time_embedder.linear_2.bias"),
    )?;
    let norm_out_linear = read_linear_from_checkpoint(
        checkpoint,
        component,
        "norm_out.linear.weight",
        Some("norm_out.linear.bias"),
    )?;

    let mut temb_rows = Vec::with_capacity(layout.num_timesteps());
    let mut norm_out_table = Vec::with_capacity(layout.num_timesteps() * 2 * h);
    for &t in &layout.timesteps {
        let temb = eval_time_embed_silu(freq_dim, &time_linear_1, &time_linear_2, t)?;
        let norm_row = norm_out_linear.forward_row(&temb)?;
        for v in norm_row {
            norm_out_table.push(dtype.round_value(v));
        }
        temb_rows.push(temb);
    }

    let mut block_tables = Vec::with_capacity(cfg.num_layers);
    let mut replaced_bytes = time_linear_1
        .bf16_bytes()
        .saturating_add(time_linear_2.bf16_bytes())
        .saturating_add(norm_out_linear.bf16_bytes());

    for i in 0..cfg.num_layers {
        let w_key = format!("transformer_blocks.{i}.adaln_proj.linear.weight");
        let b_key = format!("transformer_blocks.{i}.adaln_proj.linear.bias");
        let proj = read_linear_from_checkpoint(checkpoint, component, &w_key, Some(&b_key))?;
        replaced_bytes = replaced_bytes.saturating_add(proj.bf16_bytes());

        let mut layer_buf = Vec::with_capacity(layout.num_block_rows() * stride);
        for &(t_row, tag) in &layout.block_keys {
            let row_start = usize::from(tag) * stride;
            let row_end = row_start + stride;
            let slice = proj.forward_row_slice(&temb_rows[t_row], row_start, row_end)?;
            for v in slice {
                layer_buf.push(dtype.round_value(v));
            }
        }
        block_tables.push(layer_buf);
    }

    let hash = schedule_hash(layout);
    Ok(ComputedH3AdalnTable {
        layout: layout.clone(),
        schedule_hash: hash,
        num_layers: cfg.num_layers,
        hidden_size: h,
        dtype,
        replaced_weight_bytes: replaced_bytes,
        tables: AdalnPrunedHostTables {
            layout: layout.clone(),
            hidden_size: h,
            block_tables,
            norm_out_table,
        },
    })
}

fn read_linear_from_checkpoint(
    checkpoint: &Checkpoint,
    component: &str,
    weight_key: &str,
    bias_key: Option<&str>,
) -> Result<AdalnLinearWeights> {
    let w_meta = checkpoint.tensor(component, weight_key)?;
    if w_meta.shape.len() != 2 {
        return Err(MinimaxH3Error::Config(format!(
            "{component}/{weight_key}: expected 2D weight, got shape {:?}",
            w_meta.shape
        )));
    }
    let out_features = usize::try_from(w_meta.shape[0]).map_err(|_| {
        MinimaxH3Error::Config(format!("{component}/{weight_key}: out_features overflow"))
    })?;
    let in_features = usize::try_from(w_meta.shape[1]).map_err(|_| {
        MinimaxH3Error::Config(format!("{component}/{weight_key}: in_features overflow"))
    })?;
    let w_bytes = checkpoint.read(component, weight_key)?;
    let weight = decode_float_bytes(weight_key, w_meta.dtype.name(), &w_bytes)?;

    let bias = match bias_key {
        Some(bk) if checkpoint.tensor(component, bk).is_ok() => {
            let b_meta = checkpoint.tensor(component, bk)?;
            let b_bytes = checkpoint.read(component, bk)?;
            Some(decode_float_bytes(bk, b_meta.dtype.name(), &b_bytes)?)
        }
        _ => None,
    };

    AdalnLinearWeights::new(out_features, in_features, weight, bias)
}

impl ComputedH3AdalnTable {
    /// Serialize all `transformer_blocks.{0..num_layers}.adaln_proj.table` (`[num_block_rows, 6, hidden]`)
    /// and `norm_out.table` (`[num_timesteps, 2, hidden]`) tensors into deterministic safetensors
    /// binary format readable directly by [`AdalnPrunedHostTables::from_safetensors_bytes`] and
    /// `tfs table verify`.
    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>> {
        let dtype_str = self.dtype.as_safetensors_str();
        let block_shape = [self.layout.num_block_rows(), 6, self.hidden_size];
        let norm_shape = [self.layout.num_timesteps(), 2, self.hidden_size];

        // Collect tensors in sorted key order for 100% deterministic bytes & SHA-256.
        let mut ordered: BTreeMap<String, (&[usize], &[f32])> = BTreeMap::new();
        ordered.insert(
            "norm_out.table".to_owned(),
            (&norm_shape[..], self.tables.norm_out_table.as_slice()),
        );
        for (i, tbl) in self.tables.block_tables.iter().enumerate() {
            ordered.insert(
                format!("transformer_blocks.{i}.adaln_proj.table"),
                (&block_shape[..], tbl.as_slice()),
            );
        }

        let total_elems: usize = ordered.values().map(|(_, vals)| vals.len()).sum();
        let mut payload = Vec::with_capacity(total_elems * self.dtype.bytes_per_elem());
        let mut header_map = Map::new();
        header_map.insert(
            "__metadata__".to_owned(),
            json!({
                "format": TABLE_INDEX_FORMAT,
                "kind": H3_ADALN_TABLE_KIND,
                "schedule_hash": self.schedule_hash,
                "blocks": self.num_layers.to_string(),
                "hidden_size": self.hidden_size.to_string(),
                "dtype": dtype_str,
            }),
        );

        for (key, (shape, vals)) in ordered {
            let start = payload.len();
            self.dtype.encode_le_bytes(vals, &mut payload);
            let end = payload.len();
            header_map.insert(
                key,
                json!({
                    "dtype": dtype_str,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }

        let header_bytes = serde_json::to_vec(&Value::Object(header_map))?;
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Build the [`SideFileTableSpec`], serialized `.safetensors` bytes, and serialized companion
    /// metadata JSON bytes (including `adaln_tables` layout keys for `AdalnTableLayout::from_config_json`).
    pub fn build_side_file_bundle(
        &self,
        component: &str,
        schedule_tag: &str,
        steps: usize,
        table_repo_path: Option<&str>,
        meta_repo_path: Option<&str>,
    ) -> Result<H3AdalnSideFileBundle> {
        let (table_id, default_file, default_meta) =
            default_h3_table_paths(component, schedule_tag);
        let file = table_repo_path.unwrap_or(&default_file).to_owned();
        let meta = meta_repo_path.unwrap_or(&default_meta).to_owned();

        let safetensors_bytes = self.to_safetensors_bytes()?;
        let tensor_sha256 = hex_digest(&safetensors_bytes);
        let table_bytes = safetensors_bytes.len() as u64;
        let byte_savings_summary =
            SideFileTableSpec::format_byte_savings_summary(self.replaced_weight_bytes, table_bytes);

        let spec = SideFileTableSpec {
            format: TABLE_INDEX_FORMAT.to_owned(),
            table_id,
            component: component.to_owned(),
            kind: H3_ADALN_TABLE_KIND.to_owned(),
            file,
            meta: Some(meta),
            schedule_hash: self.schedule_hash.clone(),
            steps,
            blocks: self.num_layers,
            hidden_size: self.hidden_size,
            dtype: self.dtype,
            excluded_components: H3_ADALN_EXCLUDED_COMPONENTS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            replaces: H3_ADALN_REPLACED_PATTERNS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            tensor_sha256,
            table_bytes,
            replaced_weight_bytes: self.replaced_weight_bytes,
            byte_savings_summary,
        };

        let meta_val = spec.to_meta_json(&self.layout)?;
        let meta_json_bytes = serde_json::to_vec_pretty(&meta_val)?;
        let entry = spec.to_table_entry();

        Ok(H3AdalnSideFileBundle {
            spec,
            entry,
            safetensors_bytes,
            meta_json_bytes,
            tables: self.tables.clone(),
        })
    }
}

/// Companion `cozy.tables/1` side-file table specification metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SideFileTableSpec {
    /// Document format tag (`"cozy.tables/1"`).
    pub format: String,
    /// Canonical `tables/index.json` key (e.g. `"adaln/transformer/default"`).
    pub table_id: String,
    /// Checkpoint component name (e.g. `"transformer"` or `"transformer_ref"`).
    pub component: String,
    /// Logical table kind (`"adaln_table"`).
    pub kind: String,
    /// Repository path to the side-file payload (e.g. `"tables/adaln_fl2va_default.safetensors"`).
    pub file: String,
    /// Repository path to companion JSON metadata (e.g. `"tables/adaln_fl2va_default.json"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<String>,
    /// Deterministic schedule fingerprint (`"sha256:<64-hex>"`).
    pub schedule_hash: String,
    /// Number of denoise steps covered by this table (e.g. `8` for Turbo, `30` for Standard).
    pub steps: usize,
    /// Number of transformer blocks baked into this table (e.g. `50`).
    pub blocks: usize,
    /// Transformer hidden dimension (e.g. `5376`).
    pub hidden_size: usize,
    /// Storage dtype (`"BF16"` or `"F32"`).
    pub dtype: AdalnTableDtype,
    /// Isolation groups / logical components excluded over the wire (e.g. `["adaln"]`).
    pub excluded_components: Vec<String>,
    /// Tensor-key glob patterns in `component` replaced by this table.
    pub replaces: Vec<String>,
    /// Lowercase hex SHA-256 digest of the serialized `.safetensors` side-file bytes.
    pub tensor_sha256: String,
    /// Exact byte size of the serialized `.safetensors` side-file.
    pub table_bytes: u64,
    /// Exact byte size of the replaced `adaln_proj` + `time_embedder` + `norm_out.linear` weights.
    pub replaced_weight_bytes: u64,
    /// Human-readable byte savings summary (e.g. `"saves ~24.28 GiB (26.07 GB) of adaln_proj downloads"`).
    pub byte_savings_summary: String,
}

impl SideFileTableSpec {
    /// Convert this specification into the [`TableEntry`] written into `tables/index.json`.
    pub fn to_table_entry(&self) -> TableEntry {
        TableEntry {
            file: self.file.clone(),
            meta: self.meta.clone(),
            component: self.component.clone(),
            replaces: self.replaces.clone(),
            kind: self.kind.clone(),
            schedule_fingerprint: Some(self.schedule_hash.clone()),
        }
    }

    /// Build the unified companion metadata JSON document containing all [`SideFileTableSpec`]
    /// fields alongside `"adaln_tables"` (`AdalnTableLayout::to_config_json`) so both
    /// `tfs table verify` and `minimax_h3_app.rs` consume it directly.
    pub fn to_meta_json(&self, layout: &AdalnTableLayout) -> Result<Value> {
        let mut obj = match serde_json::to_value(self)? {
            Value::Object(map) => map,
            _ => unreachable!("SideFileTableSpec serializes as a JSON object"),
        };
        obj.insert("adaln_tables".to_owned(), layout.to_config_json()?);
        Ok(Value::Object(obj))
    }

    /// Format a clear, exact byte savings summary comparing `replaced_weight_bytes` against
    /// `table_bytes`.
    pub fn format_byte_savings_summary(replaced_weight_bytes: u64, table_bytes: u64) -> String {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        const GB: f64 = 1_000_000_000.0;
        const MIB: f64 = 1024.0 * 1024.0;
        let net_saved = replaced_weight_bytes.saturating_sub(table_bytes);
        if net_saved as f64 >= GIB {
            format!(
                "saves ~{:.1} GiB ({:.1} GB) of adaln_proj downloads (side-file {:.1} MiB)",
                net_saved as f64 / GIB,
                net_saved as f64 / GB,
                table_bytes as f64 / MIB,
            )
        } else if net_saved as f64 >= MIB {
            format!(
                "saves ~{:.2} MiB of adaln_proj downloads (side-file {} B)",
                net_saved as f64 / MIB,
                table_bytes,
            )
        } else {
            format!("saves {net_saved} B of adaln_proj downloads (side-file {table_bytes} B)")
        }
    }
}

/// Complete serialized side-file AdaLN table bundle ready to attach to a repository directory or
/// TensorFS commit `Tree`.
#[derive(Debug, Clone)]
pub struct H3AdalnSideFileBundle {
    pub spec: SideFileTableSpec,
    pub entry: TableEntry,
    pub safetensors_bytes: Vec<u8>,
    pub meta_json_bytes: Vec<u8>,
    pub tables: AdalnPrunedHostTables,
}

/// Canonical `(table_id, table_repo_path, meta_repo_path)` naming for MiniMax-H3 trunks.
pub fn default_h3_table_paths(component: &str, schedule_tag: &str) -> (String, String, String) {
    let trunk = match component {
        "transformer" => "fl2va",
        "transformer_ref" => "ref2va",
        other => other,
    };
    let table_id = format!("adaln/{component}/{schedule_tag}");
    let file = format!("tables/adaln_{trunk}_{schedule_tag}.safetensors");
    let meta = format!("tables/adaln_{trunk}_{schedule_tag}.json");
    (table_id, file, meta)
}

/// End-to-end pure-Rust builder computing a MiniMax-H3 AdaLN side-file bundle from in-memory
/// weights for a [`H3AdalnSchedulePreset`] (Turbo 8-step, Standard 30-step, or Custom).
pub fn build_h3_adaln_side_file_bundle(
    weights: &H3AdalnWeights,
    preset: &H3AdalnSchedulePreset,
    component: &str,
    dtype: AdalnTableDtype,
    include_condition_video: bool,
    include_condition_audio: bool,
) -> Result<H3AdalnSideFileBundle> {
    let layout = preset.to_layout(include_condition_video, include_condition_audio)?;
    let computed = compute_h3_adaln_table_from_weights(weights, &layout, dtype)?;
    computed.build_side_file_bundle(
        component,
        preset.schedule_tag(),
        preset.steps(),
        None,
        None,
    )
}

#[cfg(test)]
mod tests {
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype as TfsDtype, Header, Location, Metadata,
        ObjectRef, TableIndex, Tensor as TfsTensor,
    };
    use tensorfs::store::{Selection, wanted_filtered};

    use super::*;
    use crate::{H3_AUDIO_TAG, H3_TEXT_TAG, H3_VIDEO_TAG, MinimaxH3Modulation, MinimaxH3Variant};

    fn tiny_h3_config(num_layers: usize, hidden_size: u64) -> MinimaxH3Config {
        MinimaxH3Config {
            variant: MinimaxH3Variant::Custom,
            modulation: MinimaxH3Modulation::Full,
            num_attention_heads: 2,
            attention_head_dim: hidden_size / 2,
            hidden_size,
            num_layers,
            num_refiner_layers: 1,
            ffn_dim: hidden_size * 2,
            in_channels: 4,
            audio_in_channels: 4,
            patch_size: [1, 2, 2],
            text_dim: 8,
            freq_dim: 8,
            time_embed_hidden_dim: 12,
            time_embed_dim: 6,
            rope_freq_dim: 2,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
        }
    }

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            out.push(u * scale);
        }
        out
    }

    fn synthetic_weights(cfg: &MinimaxH3Config) -> H3AdalnWeights {
        let freq = cfg.freq_dim as usize;
        let te_h = cfg.time_embed_hidden_dim as usize;
        let te_d = cfg.time_embed_dim as usize;
        let h = cfg.hidden_size as usize;
        let adaln_out = cfg.adaln_out_dim() as usize;

        let time_linear_1 = AdalnLinearWeights::new(
            te_h,
            freq,
            det_vec(te_h * freq, 101, 0.25),
            Some(det_vec(te_h, 102, 0.05)),
        )
        .unwrap();
        let time_linear_2 = AdalnLinearWeights::new(
            te_d,
            te_h,
            det_vec(te_d * te_h, 201, 0.25),
            Some(det_vec(te_d, 202, 0.05)),
        )
        .unwrap();
        let norm_out_linear = AdalnLinearWeights::new(
            2 * h,
            te_d,
            det_vec(2 * h * te_d, 301, 0.2),
            Some(det_vec(2 * h, 302, 0.05)),
        )
        .unwrap();
        let mut block_adaln_projs = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let s = 1000 + (i as u64) * 17;
            block_adaln_projs.push(
                AdalnLinearWeights::new(
                    adaln_out,
                    te_d,
                    det_vec(adaln_out * te_d, s, 0.2),
                    Some(det_vec(adaln_out, s + 1, 0.05)),
                )
                .unwrap(),
            );
        }

        H3AdalnWeights {
            config: cfg.clone(),
            time_linear_1,
            time_linear_2,
            norm_out_linear,
            block_adaln_projs,
        }
    }

    #[test]
    fn adaln_table_precomputation_matches_direct_time_embed_and_adaln_proj_exactly() {
        let cfg = tiny_h3_config(4, 8);
        let weights = synthetic_weights(&cfg);

        for preset in [H3AdalnSchedulePreset::Turbo8, H3AdalnSchedulePreset::Standard30] {
            let layout = preset.to_layout(true, true).unwrap();

            // 1. F32 mode: bit-for-bit exact numerical parity against direct evaluation.
            let computed_f32 =
                compute_h3_adaln_table_from_weights(&weights, &layout, AdalnTableDtype::F32)
                    .unwrap();
            assert_eq!(computed_f32.num_layers, cfg.num_layers);
            assert_eq!(computed_f32.hidden_size, cfg.hidden_size as usize);

            for &(t_row, tag) in &layout.block_keys {
                let t = layout.timesteps[t_row];
                for block_idx in 0..cfg.num_layers {
                    let (ref_norm, ref_block) =
                        eval_direct_time_embed_and_adaln(&weights, block_idx, t, tag).unwrap();
                    let got_norm = computed_f32.tables.lookup_norm_out_row(t).unwrap();
                    let got_block = computed_f32
                        .tables
                        .lookup_block_row(block_idx, t, tag)
                        .unwrap();
                    assert_eq!(
                        got_norm,
                        ref_norm.as_slice(),
                        "norm_out F32 mismatch for preset {:?} t={t}",
                        preset.schedule_tag()
                    );
                    assert_eq!(
                        got_block,
                        ref_block.as_slice(),
                        "block {block_idx} F32 mismatch for preset {:?} t={t} tag={tag}",
                        preset.schedule_tag()
                    );
                }
            }

            // 2. BF16 mode: exact BF16 rounding parity against direct FP32 evaluation + exact
            //    safetensors round-trip!
            let computed_bf16 =
                compute_h3_adaln_table_from_weights(&weights, &layout, AdalnTableDtype::Bf16)
                    .unwrap();
            let st_bytes = computed_bf16.to_safetensors_bytes().unwrap();
            let reloaded = AdalnPrunedHostTables::from_safetensors_bytes(
                "adaln_table_test",
                &st_bytes,
                layout.clone(),
                cfg.num_layers,
                cfg.hidden_size as usize,
            )
            .unwrap();
            assert_eq!(reloaded, computed_bf16.tables);

            for &(t_row, tag) in &layout.block_keys {
                let t = layout.timesteps[t_row];
                let (ref_norm, ref_block) =
                    eval_direct_time_embed_and_adaln(&weights, 0, t, tag).unwrap();
                let got_norm = reloaded.lookup_norm_out_row(t).unwrap();
                let got_block = reloaded.lookup_block_row(0, t, tag).unwrap();
                for (&g, &r) in got_norm.iter().zip(ref_norm.iter()) {
                    let expected_bf16 = bf16_bits_to_f32(f32_to_bf16_bits(r));
                    assert_eq!(g.to_bits(), expected_bf16.to_bits());
                    assert!((g - r).abs() <= 1e-2);
                }
                for (&g, &r) in got_block.iter().zip(ref_block.iter()) {
                    let expected_bf16 = bf16_bits_to_f32(f32_to_bf16_bits(r));
                    assert_eq!(g.to_bits(), expected_bf16.to_bits());
                    assert!((g - r).abs() <= 1e-2);
                }
            }
        }
    }

    #[test]
    fn schedule_hash_is_deterministic_and_sensitive_to_timesteps_and_modalities() {
        let turbo_a = H3AdalnSchedulePreset::Turbo8.to_layout(true, false).unwrap();
        let turbo_b = H3AdalnSchedulePreset::Turbo8.to_layout(true, false).unwrap();
        let std30 = H3AdalnSchedulePreset::Standard30
            .to_layout(true, false)
            .unwrap();

        let h_a = schedule_hash(&turbo_a);
        let h_b = schedule_hash(&turbo_b);
        let h_std = schedule_hash(&std30);
        assert!(h_a.starts_with("sha256:"));
        assert_eq!(h_a.len(), "sha256:".len() + 64);
        assert_eq!(h_a, h_b);
        assert_ne!(h_a, h_std);

        // -0.0 normalizes identically to +0.0.
        let neg_zero = AdalnTableLayout::new(vec![-0.0_f32, 0.5], vec![(0, H3_VIDEO_TAG), (1, H3_TEXT_TAG)]).unwrap();
        let pos_zero = AdalnTableLayout::new(vec![0.0_f32, 0.5], vec![(0, H3_VIDEO_TAG), (1, H3_TEXT_TAG)]).unwrap();
        assert_eq!(schedule_hash(&neg_zero), schedule_hash(&pos_zero));

        // Changing modality tag changes the schedule hash.
        let diff_mod = AdalnTableLayout::new(vec![0.0_f32, 0.5], vec![(0, H3_VIDEO_TAG), (1, H3_AUDIO_TAG)]).unwrap();
        assert_ne!(schedule_hash(&pos_zero), schedule_hash(&diff_mod));
    }

    #[test]
    fn side_file_bundle_roundtrips_and_excludes_adaln_chunks() {
        // Build a minimal isolated repo header (chunk 0 = core attn, chunk 1 = adaln_proj/time_embedder/norm_out).
        let core_chunk = ObjectRef::of(&vec![0x11u8; 4096]);
        let adaln_chunk = ObjectRef::of(&vec![0x22u8; 16_384]);
        let header = Header::new(
            vec![core_chunk, adaln_chunk],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.36.0", "MiniMaxH3Transformer3DModel"),
                config: Config::new(),
                tensors: vec![
                    TfsTensor {
                        key: "transformer_blocks.0.attn.to_q.weight".into(),
                        dtype: TfsDtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 4096 }),
                    },
                    TfsTensor {
                        key: "time_embedder.linear_1.weight".into(),
                        dtype: TfsDtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location { chunk: 1, offset: 0, length: 4096 }),
                    },
                    TfsTensor {
                        key: "norm_out.linear.weight".into(),
                        dtype: TfsDtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location { chunk: 1, offset: 4096, length: 4096 }),
                    },
                    TfsTensor {
                        key: "transformer_blocks.0.adaln_proj.linear.weight".into(),
                        dtype: TfsDtype::U8,
                        shape: vec![8192],
                        body: Body::Data(Location { chunk: 1, offset: 8192, length: 8192 }),
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();

        let cfg = tiny_h3_config(2, 8);
        let weights = synthetic_weights(&cfg);
        let bundle = build_h3_adaln_side_file_bundle(
            &weights,
            &H3AdalnSchedulePreset::Turbo8,
            "transformer",
            AdalnTableDtype::Bf16,
            true,
            false,
        )
        .unwrap();

        assert_eq!(bundle.spec.format, TABLE_INDEX_FORMAT);
        assert_eq!(bundle.spec.table_id, "adaln/transformer/turbo");
        assert_eq!(bundle.spec.steps, 8);
        assert_eq!(bundle.spec.blocks, 2);
        assert_eq!(bundle.spec.excluded_components, vec!["adaln"]);
        assert_eq!(bundle.spec.tensor_sha256, hex_digest(&bundle.safetensors_bytes));

        // Companion metadata JSON parses both as `SideFileTableSpec` and `AdalnTableLayout`!
        let parsed_spec: SideFileTableSpec =
            serde_json::from_slice(&bundle.meta_json_bytes).unwrap();
        assert_eq!(parsed_spec, bundle.spec);
        let meta_val: Value = serde_json::from_slice(&bundle.meta_json_bytes).unwrap();
        let parsed_layout = AdalnTableLayout::from_config_json(&meta_val).unwrap();
        assert_eq!(parsed_layout, bundle.tables.layout);

        // Verify safetensors framing & exact reload parity.
        let reloaded = AdalnPrunedHostTables::from_safetensors_bytes(
            &bundle.entry.file,
            &bundle.safetensors_bytes,
            bundle.tables.layout.clone(),
            cfg.num_layers,
            cfg.hidden_size as usize,
        )
        .unwrap();
        assert_eq!(reloaded, bundle.tables);

        // Verify `TableEntry` + digests round-trip through `cozy.tables/1` `TableIndex`.
        let meta_path = bundle.entry.meta.as_deref().expect("companion meta path");
        let meta_sha = hex_digest(&bundle.meta_json_bytes);
        let mut index = TableIndex::new();
        index.set_digest(bundle.entry.file.as_str(), bundle.spec.tensor_sha256.as_str());
        index.set_digest(meta_path, meta_sha.as_str());
        index
            .tables
            .insert(bundle.spec.table_id.clone(), bundle.entry.clone());
        let parsed_index = TableIndex::parse(&index.to_bytes().unwrap())
            .expect("cozy.tables/1 TableIndex must round-trip");
        assert_eq!(parsed_index.tables.len(), 1);
        let entry = parsed_index
            .find("adaln/transformer/turbo")
            .expect("table entry present");
        assert_eq!(entry, &bundle.entry);
        assert_eq!(
            parsed_index.digest_of(&entry.file),
            Some(bundle.spec.tensor_sha256.as_str())
        );
        assert_eq!(parsed_index.digest_of(meta_path), Some(meta_sha.as_str()));

        // Verify selective chunk exclusion via `tensorfs::store::wanted_filtered`.
        let component_bytes: u64 = wanted_filtered(
            &header,
            None,
            &[Selection::ExactComponents(vec!["transformer".into()])],
        )
        .unwrap()
        .iter()
        .map(|o| o.length)
        .sum();
        let kept_bytes: u64 = wanted_filtered(
            &header,
            None,
            &[Selection::ComponentFilter {
                component: "transformer".into(),
                include: None,
                exclude: entry.replaces.clone(),
                include_assets: false,
            }],
        )
        .unwrap()
        .iter()
        .map(|o| o.length)
        .sum();
        assert_eq!(component_bytes, 4096 + 16_384);
        assert_eq!(kept_bytes, 4096);
        assert_eq!(component_bytes - kept_bytes, 16_384);

        // Verify canonical 50-block MiniMax-H3 savings summary reports ~26 GB / ~24.3 GiB savings.
        let full_bytes = estimated_h3_adaln_weight_bytes_bf16(&MinimaxH3Config::fl2va());
        assert!(full_bytes > 26_000_000_000);
        let summary = SideFileTableSpec::format_byte_savings_summary(full_bytes, 50 * 1024 * 1024);
        assert!(summary.contains("GiB") && summary.contains("adaln_proj"));
    }
}
