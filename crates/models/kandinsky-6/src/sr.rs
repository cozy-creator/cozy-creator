//! Kandinsky 6.0 Video Super-Resolution 2.0 (`Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers`)
//! with `Kandinsky6SRTransformer3DModel` authored on `strassen::author::Net` +
//! `CudaExecBackend` + `OomStepDownRunner` (`#![forbid(unsafe_code)]`).
//!
//! Exact Rust port of Diffusers:
//! - `Kandinsky6SRTransformer3DModel` (1.41B, 459 tensors, 32 blocks, `in_visual_dim = 64`,
//!   `out_visual_dim = 640`, `model_dim = 1792`, `ff_dim = 7168`, `axes_dims = [16, 24, 24]`,
//!   `patch_size = [1, 1, 1]`, text-free `pooled_bias` + 2-step π-Flow DX `PiflowSampler`).
//! - `Kandinsky6SRVAE` (Causal 3D K-VAE, 378 tensors, `f16t4`, `z_channels = 64`,
//!   `scaling_factor = 0.910344004631042`, `SEGMENT_FRAMES = 16`, `pixels / 128 - 1`).
//! - `Kandinsky6SRLatentUpscalerBank` (x2 + x4 cascaded 3D modulated-norm latent upscalers).
//! - `Kandinsky6SRPipeline` (scale factors `2 / 2.25 / 4`, closest trained tile selection from
//!   `[(512, 512), (512, 768), (768, 512)]`, Hann-window tile blending, variance-preserving
//!   `lq_noise_scale = 0.7`, anchor-free 129-channel conditioning).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};
use strassen::adapter::LoraSet;
use strassen::author::{
    AuthorResult, Net, Value, WeightResolver, compile_plan_for, decode_f32_slice, encode_f32_slice,
};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, HardwareBudget,
    LiveBackendConfig, LiveBackendStats, OpGraph, PlanLadder, ResidencyMode, TensorDesc, ValId,
    WeightByteSource,
};
use strassen::models::{BlockGroupKind, BlockGroupSpec, DitArchitecture, ExpectedTensor};
use strassen::nn::{self, Conv3d, Conv3dConfig, RMSNorm2d};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{WeightLoader, WeightManifest};
use strassen::yield_gate::StepYieldGate;
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

use crate::dit::{reshape_piflow_grid_first_f32, sinusoidal_time_embedding_f32};
use crate::exec_support::{
    Kandinsky6WeightStore, adaln_modulate, compute_video_3d_rope_f32, default_hw_budget,
    execute_plan_with_stepdown, gate_residual, map_author_err, map_exec_err, map_plan_err,
    repeat_axis,
};
use crate::pipeline::{seeded_gaussian_f32, video_ncthw_f32_to_rgb8};
use crate::sampler::{FlowMatchEulerSampler, PiflowSampler};
use crate::{Kandinsky6Error, Result};

/// Default Hub reference for Kandinsky 6.0 VSR 2.0 (2-step π-Flow distilled Full HD upscaler).
pub const KANDINSKY6_VSR_DEFAULT_REF: &str = "kandinskylab/kandinsky-6.0-vsr-2.0-distilled2steps@0.1.0";
/// Latent upscaler component name inside the VSR 2.0 bundle.
pub const KANDINSKY6_SR_LATENT_UPSCALER_COMPONENT: &str = "latent_upscaler";
/// Exact tensor count of `Kandinsky6SRTransformer3DModel` (32 blocks × 14 + 11 pinned = 459).
pub const KANDINSKY6_SR_TRANSFORMER_TENSOR_COUNT: usize = 459;
/// Exact tensor count of `Kandinsky6SRVAE` (`vae/diffusion_pytorch_model.safetensors`).
pub const KANDINSKY6_SR_VAE_TENSOR_COUNT: usize = 378;
/// Canonical K-VAE latent scaling factor (`vae/config.json::scaling_factor`).
pub const KANDINSKY6_SR_VAE_SCALING_FACTOR: f64 = 0.910_344_004_631_042;
/// Canonical K-VAE spatial compression ratio (`2^(5-1) = 16`).
pub const KANDINSKY6_SR_VAE_SPATIAL_STRIDE: u32 = 16;
/// Canonical K-VAE temporal compression ratio (`4`).
pub const KANDINSKY6_SR_VAE_TEMPORAL_STRIDE: u32 = 4;
/// Causal pixel frame segment size (`autoencoder_kandinsky6_sr.py::SEGMENT_FRAMES`).
pub const KANDINSKY6_SR_VAE_SEGMENT_FRAMES: usize = 16;
/// Default VSR 2.0 inference steps (`nfe = 2` for π-Flow distilled checkpoint).
pub const KANDINSKY6_SR_DEFAULT_STEPS: usize = 2;
/// Default VSR 2.0 resolution scale (`2.25`: 1.125× bilinear pre-upscale + 2× path, e.g. 480p -> 1080p).
pub const KANDINSKY6_SR_DEFAULT_SCALE: f64 = 2.25;
/// Default variance-preserving low-resolution latent noise scale (`sr_params.lq_noise_scale = 0.7`).
pub const KANDINSKY6_SR_DEFAULT_LQ_NOISE_SCALE: f64 = 0.7;
/// Default minimum tile overlap fraction (`pipeline_kandinsky6_sr.py::min_overlap = 0.2`).
pub const KANDINSKY6_SR_DEFAULT_MIN_OVERLAP: f64 = 0.2;
/// Default VSR 2.0 π-Flow shift (`scheduler_config.json::shift = 5.0`).
pub const KANDINSKY6_SR_DEFAULT_SHIFT: f64 = 5.0;
/// Hard upper bound on VSR output width or height (`8192` px; rejects e.g. 4K × 4 = 16K).
pub const KANDINSKY6_SR_MAX_OUTPUT_SIDE: usize = 8192;
/// Hard upper bound on the host FP32 Hann-blend accumulator buffer inside a single
/// [`Kandinsky6SRPipeline::upscale`] call (`4 GiB`).
pub const KANDINSKY6_SR_MAX_WINDOW_ACC_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Resolve and validate Kandinsky 6.0 VSR working and output dimensions for `resolution_scale`
/// (`2.0`, `2.25`, or `4.0`), rejecting unsupported scales or oversize outputs before any host
/// or GPU allocation.
///
/// Returns `(tiling_scale, work_h, work_w, out_h, out_w)`.
pub fn resolve_sr_output_geometry(
    raw_w: usize,
    raw_h: usize,
    resolution_scale: f64,
    snap: usize,
) -> Result<(usize, usize, usize, usize, usize)> {
    if raw_w == 0 || raw_h == 0 || snap == 0 {
        return Err(Kandinsky6Error::Config(format!(
            "Kandinsky6SRPipeline requires positive video dimensions and snap, got {raw_w}x{raw_h} (snap={snap})"
        )));
    }
    let is_scale_2 = (resolution_scale - 2.0).abs() < 1e-6;
    let is_scale_225 = (resolution_scale - 2.25).abs() < 1e-6;
    let is_scale_4 = (resolution_scale - 4.0).abs() < 1e-6;
    let (tiling_scale, pre_upscale) = if is_scale_225 {
        (2usize, 1.125_f64)
    } else if is_scale_4 {
        (4usize, 1.0_f64)
    } else if is_scale_2 {
        (2usize, 1.0_f64)
    } else {
        return Err(Kandinsky6Error::Config(format!(
            "`resolution_scale` must be 2, 2.25, or 4 (got {resolution_scale})"
        )));
    };
    let (work_h, work_w) = if (pre_upscale - 1.0).abs() > 1e-9 {
        (
            (((raw_h as f64) * pre_upscale / (snap as f64)).round() as usize).max(1) * snap,
            (((raw_w as f64) * pre_upscale / (snap as f64)).round() as usize).max(1) * snap,
        )
    } else {
        ((raw_h / snap).max(1) * snap, (raw_w / snap).max(1) * snap)
    };
    let out_h = work_h.checked_mul(tiling_scale).ok_or_else(|| {
        Kandinsky6Error::Config("Kandinsky6SRPipeline output height overflow".into())
    })?;
    let out_w = work_w.checked_mul(tiling_scale).ok_or_else(|| {
        Kandinsky6Error::Config("Kandinsky6SRPipeline output width overflow".into())
    })?;
    if out_h > KANDINSKY6_SR_MAX_OUTPUT_SIDE || out_w > KANDINSKY6_SR_MAX_OUTPUT_SIDE {
        return Err(Kandinsky6Error::Config(format!(
            "Kandinsky6SRPipeline output dimensions ({out_w}x{out_h}) for scale {resolution_scale} exceed maximum supported side ({KANDINSKY6_SR_MAX_OUTPUT_SIDE})"
        )));
    }
    Ok((tiling_scale, work_h, work_w, out_h, out_w))
}

const SR_LAYER_NORM_EPS: f32 = 1e-5;
const SR_RMS_NORM_EPS: f32 = 1e-6;
const KVAE_RMS_NORM_EPS: f32 = 1e-12;

// ============================================================================
// Configuration & Architecture Discovery
// ============================================================================

/// Configuration for `Kandinsky6SRTransformer3DModel` (1.41B, 32 blocks, text-free SR DiT).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Kandinsky6SRConfig {
    pub in_visual_dim: usize,
    pub out_visual_dim: usize,
    pub time_dim: usize,
    pub patch_size: [usize; 3],
    pub model_dim: usize,
    pub ff_dim: usize,
    pub num_visual_blocks: usize,
    pub axes_dims: [usize; 3],
    pub scale_factor: [f64; 3],
    pub visual_cond: bool,
    pub piflow_n_grid: Option<usize>,
    pub shift: f64,
    pub lq_noise_scale: f64,
    pub tile_sizes: Vec<(u32, u32)>,
}

impl Default for Kandinsky6SRConfig {
    fn default() -> Self {
        Self::canonical_vsr2_distill()
    }
}

impl Kandinsky6SRConfig {
    /// Canonical `kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers` configuration.
    pub fn canonical_vsr2_distill() -> Self {
        Self {
            in_visual_dim: 64,
            out_visual_dim: 640,
            time_dim: 512,
            patch_size: [1, 1, 1],
            model_dim: 1792,
            ff_dim: 7168,
            num_visual_blocks: 32,
            axes_dims: [16, 24, 24],
            scale_factor: [1.0, 2.0, 2.0],
            visual_cond: true,
            piflow_n_grid: Some(10),
            shift: KANDINSKY6_SR_DEFAULT_SHIFT,
            lq_noise_scale: KANDINSKY6_SR_DEFAULT_LQ_NOISE_SCALE,
            tile_sizes: vec![(512, 512), (512, 768), (768, 512)],
        }
    }

    /// Tiny synthetic SR transformer config for fast CPU unit tests.
    pub fn tiny_for_test(piflow: bool) -> Self {
        let in_visual_dim = 4;
        let n_grid = piflow.then_some(4);
        Self {
            in_visual_dim,
            out_visual_dim: in_visual_dim * n_grid.unwrap_or(1),
            time_dim: 16,
            patch_size: [1, 1, 1],
            model_dim: 32,
            ff_dim: 64,
            num_visual_blocks: 2,
            axes_dims: [4, 6, 6],
            scale_factor: [1.0, 2.0, 2.0],
            visual_cond: true,
            piflow_n_grid: n_grid,
            shift: 5.0,
            lq_noise_scale: 0.7,
            tile_sizes: vec![(32, 32)],
        }
    }

    pub fn head_dim(&self) -> usize {
        self.axes_dims.iter().sum()
    }

    pub fn num_heads(&self) -> usize {
        self.model_dim / self.head_dim().max(1)
    }

    pub fn visual_input_channels(&self) -> usize {
        if self.visual_cond {
            2 * self.in_visual_dim + 1
        } else {
            self.in_visual_dim
        }
    }

    pub fn is_piflow(&self) -> bool {
        self.piflow_n_grid.is_some()
    }

    pub fn validate(&self) -> Result<()> {
        if self.in_visual_dim == 0 || self.out_visual_dim == 0 {
            return Err(Kandinsky6Error::Config(
                "SR visual dimensions must be positive".into(),
            ));
        }
        let hd = self.head_dim();
        if hd == 0 || !self.model_dim.is_multiple_of(hd) {
            return Err(Kandinsky6Error::Config(format!(
                "SR model_dim ({}) must be divisible by head_dim ({hd})",
                self.model_dim
            )));
        }
        if !self.model_dim.is_multiple_of(2) {
            return Err(Kandinsky6Error::Config(format!(
                "SR model_dim ({}) must be even for sinusoidal time embeddings",
                self.model_dim
            )));
        }
        if let Some(n_grid) = self.piflow_n_grid
            && (n_grid < 2 || self.out_visual_dim != self.in_visual_dim * n_grid)
        {
            return Err(Kandinsky6Error::Config(format!(
                "SR PiFlow out_visual_dim ({}) != in_visual_dim ({}) * n_grid ({n_grid})",
                self.out_visual_dim, self.in_visual_dim
            )));
        }
        Ok(())
    }

    /// Parse configuration from a TensorFS transformer [`Component`] (supporting both native
    /// `sr_params` JSON from `Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers` and Diffusers
    /// `Kandinsky6SRTransformer3DModel` JSON + tensor-shape inference).
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::canonical_vsr2_distill();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_usize = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        if let Some(v) = get_usize("in_visual_dim") {
            cfg.in_visual_dim = v;
        }
        if let Some(v) = get_usize("out_visual_dim") {
            cfg.out_visual_dim = v;
        }
        if let Some(v) = get_usize("time_dim") {
            cfg.time_dim = v;
        }
        if let Some(v) = get_usize("model_dim") {
            cfg.model_dim = v;
        }
        if let Some(v) = get_usize("ff_dim") {
            cfg.ff_dim = v;
        }
        if let Some(v) = get_usize("num_visual_blocks") {
            cfg.num_visual_blocks = v;
        }
        if let Some(v) = json.get("visual_cond").and_then(serde_json::Value::as_bool) {
            cfg.visual_cond = v;
        }
        if let Some(arr) = json.get("axes_dims").and_then(serde_json::Value::as_array)
            && arr.len() == 3
            && let (Some(a), Some(b), Some(c)) =
                (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64())
        {
            cfg.axes_dims = [a as usize, b as usize, c as usize];
        }
        if let Some(arr) = json.get("patch_size").and_then(serde_json::Value::as_array)
            && arr.len() == 3
            && let (Some(a), Some(b), Some(c)) =
                (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64())
        {
            cfg.patch_size = [a as usize, b as usize, c as usize];
        }
        if let Some(sr) = json.get("sr_params").and_then(serde_json::Value::as_object) {
            if let Some(v) = sr.get("scheduler_scale").and_then(serde_json::Value::as_f64) {
                cfg.shift = v;
            }
            if let Some(v) = sr.get("lq_noise_scale").and_then(serde_json::Value::as_f64) {
                cfg.lq_noise_scale = v;
            }
            if let Some(sf_obj) = sr.get("scale_factor").and_then(serde_json::Value::as_object)
                && let Some(arr) = sf_obj
                    .get("512")
                    .or_else(|| sf_obj.values().next())
                    .and_then(serde_json::Value::as_array)
                && arr.len() == 3
                && let (Some(a), Some(b), Some(c)) =
                    (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
            {
                cfg.scale_factor = [a, b, c];
            }
        }
        if let Some(arr) = json.get("scale_factor").and_then(serde_json::Value::as_array)
            && arr.len() == 3
            && let (Some(a), Some(b), Some(c)) =
                (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
        {
            cfg.scale_factor = [a, b, c];
        }
        if let Some(arr) = json.get("tile_sizes").and_then(serde_json::Value::as_array) {
            let parsed: Vec<(u32, u32)> = arr
                .iter()
                .filter_map(|pair| {
                    let a = pair.as_array()?;
                    if a.len() == 2 {
                        Some((a[0].as_u64()? as u32, a[1].as_u64()? as u32))
                    } else {
                        None
                    }
                })
                .collect();
            if !parsed.is_empty() {
                cfg.tile_sizes = parsed;
            }
        }

        // Cross-check tensor shapes so missing config fields are inferred accurately.
        if let Some(t) = component
            .tensors
            .iter()
            .find(|t| t.key == "visual_embeddings.in_layer.weight")
            && t.shape.len() == 2
        {
            cfg.model_dim = t.shape[0] as usize;
            let in_f = t.shape[1] as usize;
            let patch_prod: usize = cfg.patch_size.iter().product();
            if patch_prod > 0 && in_f.is_multiple_of(patch_prod) {
                let raw_in = in_f / patch_prod;
                if raw_in % 2 == 1 {
                    cfg.visual_cond = true;
                    cfg.in_visual_dim = (raw_in - 1) / 2;
                } else {
                    cfg.visual_cond = false;
                    cfg.in_visual_dim = raw_in;
                }
            }
        }
        if let Some(t) = component
            .tensors
            .iter()
            .find(|t| t.key == "out_layer.out_layer.weight")
            && t.shape.len() == 2
        {
            let patch_prod: usize = cfg.patch_size.iter().product();
            if patch_prod > 0 && (t.shape[0] as usize).is_multiple_of(patch_prod) {
                cfg.out_visual_dim = (t.shape[0] as usize) / patch_prod;
            }
        }
        if let Some(t) = component
            .tensors
            .iter()
            .find(|t| t.key == "visual_transformer_blocks.0.feed_forward.net.0.proj.weight")
            && t.shape.len() == 2
        {
            cfg.ff_dim = t.shape[0] as usize;
        }
        if let Some(t) = component.tensors.iter().find(|t| t.key == "pooled_bias")
            && t.shape.len() == 1
        {
            cfg.time_dim = t.shape[0] as usize;
        }
        let max_blk = component
            .tensors
            .iter()
            .filter_map(|t| {
                let rest = t.key.strip_prefix("visual_transformer_blocks.")?;
                let (idx, _) = rest.split_once('.')?;
                idx.parse::<usize>().ok()
            })
            .max();
        if let Some(m) = max_blk {
            cfg.num_visual_blocks = m + 1;
        }
        cfg.piflow_n_grid = if cfg.out_visual_dim > cfg.in_visual_dim
            && cfg.out_visual_dim.is_multiple_of(cfg.in_visual_dim)
        {
            Some(cfg.out_visual_dim / cfg.in_visual_dim)
        } else {
            None
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Exact list of all expected transformer tensors (`459` for canonical VSR 2.0).
    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        let mut out = Vec::with_capacity(11 + 14 * self.num_visual_blocks);
        let d = self.model_dim as u64;
        let td = self.time_dim as u64;
        let ff = self.ff_dim as u64;
        let hd = self.head_dim() as u64;
        let patch_prod = self.patch_size.iter().product::<usize>() as u64;
        let in_vis = patch_prod * (self.visual_input_channels() as u64);
        let out_vis = patch_prod * (self.out_visual_dim as u64);

        let mut push = |key: String, shape: Vec<u64>, quantizable: bool| {
            out.push(ExpectedTensor {
                key,
                shape,
                quantizable,
                optional: false,
            });
        };

        push("pooled_bias".into(), vec![td], false);
        push(
            "time_embeddings.timestep_embedder.linear_1.weight".into(),
            vec![td, d],
            false,
        );
        push(
            "time_embeddings.timestep_embedder.linear_1.bias".into(),
            vec![td],
            false,
        );
        push(
            "time_embeddings.timestep_embedder.linear_2.weight".into(),
            vec![td, td],
            false,
        );
        push(
            "time_embeddings.timestep_embedder.linear_2.bias".into(),
            vec![td],
            false,
        );
        push("visual_embeddings.in_layer.weight".into(), vec![d, in_vis], false);
        push("visual_embeddings.in_layer.bias".into(), vec![d], false);
        push(
            "out_layer.modulation.out_layer.weight".into(),
            vec![2 * d, td],
            false,
        );
        push("out_layer.modulation.out_layer.bias".into(), vec![2 * d], false);
        push("out_layer.out_layer.weight".into(), vec![out_vis, d], false);
        push("out_layer.out_layer.bias".into(), vec![out_vis], false);

        for i in 0..self.num_visual_blocks {
            let p = format!("visual_transformer_blocks.{i}");
            push(format!("{p}.visual_modulation.out_layer.weight"), vec![6 * d, td], false);
            push(format!("{p}.visual_modulation.out_layer.bias"), vec![6 * d], false);
            push(format!("{p}.self_attention.to_query.weight"), vec![d, d], true);
            push(format!("{p}.self_attention.to_query.bias"), vec![d], false);
            push(format!("{p}.self_attention.to_key.weight"), vec![d, d], true);
            push(format!("{p}.self_attention.to_key.bias"), vec![d], false);
            push(format!("{p}.self_attention.to_value.weight"), vec![d, d], true);
            push(format!("{p}.self_attention.to_value.bias"), vec![d], false);
            push(format!("{p}.self_attention.query_norm.weight"), vec![hd], false);
            push(format!("{p}.self_attention.key_norm.weight"), vec![hd], false);
            push(format!("{p}.self_attention.out_layer.weight"), vec![d, d], true);
            push(format!("{p}.self_attention.out_layer.bias"), vec![d], false);
            push(format!("{p}.feed_forward.net.0.proj.weight"), vec![ff, d], true);
            push(format!("{p}.feed_forward.net.2.weight"), vec![d, ff], true);
        }
        out
    }
}

/// Structural heuristic identifying a Kandinsky 6.0 VSR (`Kandinsky6SRTransformer3DModel`) component.
pub fn looks_like_kandinsky6_sr_component(component: &Component) -> bool {
    if component.class.name == "Kandinsky6SRTransformer3DModel" {
        return true;
    }
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("pooled_bias")
        && has("visual_embeddings.in_layer.weight")
        && has("visual_transformer_blocks.0.self_attention.to_query.weight")
        && !has("audio_embeddings.in_layer.weight")
}

/// High-level model descriptor implementing [`DitArchitecture`] for `Kandinsky6SRTransformer3DModel`.
#[derive(Debug, Clone)]
pub struct Kandinsky6SRModel {
    pub config: Kandinsky6SRConfig,
}

impl Kandinsky6SRModel {
    pub fn new(config: Kandinsky6SRConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Self::new(Kandinsky6SRConfig::from_component(component)?)
    }
}

impl DitArchitecture for Kandinsky6SRModel {
    fn family(&self) -> &'static str {
        "kandinsky-6"
    }

    fn variant_name(&self) -> String {
        if self.config.is_piflow() {
            "kandinsky-6-vsr-2.0-distill".to_owned()
        } else {
            "kandinsky-6-vsr".to_owned()
        }
    }

    fn component_name(&self) -> &'static str {
        crate::config::KANDINSKY6_TRANSFORMER_COMPONENT
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.config.expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        let all = self.expected_tensors();
        let mut pinned_keys = Vec::new();
        let mut block_keys: Vec<Vec<String>> = vec![Vec::new(); self.config.num_visual_blocks];
        for t in all {
            if let Some(rest) = t.key.strip_prefix("visual_transformer_blocks.")
                && let Some((idx_str, _)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
                && idx < block_keys.len()
            {
                block_keys[idx].push(t.key);
                continue;
            }
            pinned_keys.push(t.key);
        }
        let mut groups = Vec::with_capacity(1 + self.config.num_visual_blocks);
        groups.push(BlockGroupSpec {
            name: "pinned_shared".into(),
            kind: BlockGroupKind::PinnedShared,
            tensor_keys: pinned_keys,
            stage_only: false,
        });
        for (i, keys) in block_keys.into_iter().enumerate() {
            groups.push(BlockGroupSpec {
                name: format!("visual_transformer_blocks.{i}"),
                kind: BlockGroupKind::StreamedBlock,
                tensor_keys: keys,
                stage_only: false,
            });
        }
        groups
    }
}

// ============================================================================
// Kandinsky6SRTransformer3DModel (1.41B, 459 tensors) on `strassen::author`
// ============================================================================

fn sr_net_modulation<'p>(
    net: &Net<'p>,
    name: &str,
    t_emb: Value<'p>,
    out_dim: usize,
) -> AuthorResult<Value<'p>> {
    let m = net.sub(name);
    m.linear_bias("out_layer", m.silu(t_emb)?, out_dim)
}

fn sr_net_split_mod<'p>(
    net: &Net<'p>,
    m: Value<'p>,
    sizes: &[usize],
) -> AuthorResult<Vec<Value<'p>>> {
    let mut out = Vec::with_capacity(sizes.len());
    let mut offset = 0usize;
    for &sz in sizes {
        out.push(net.slice(m, 1, offset, sz)?);
        offset += sz;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn sr_net_block<'p>(
    blk: &Net<'p>,
    cfg: &Kandinsky6SRConfig,
    x: Value<'p>,
    t_emb: Value<'p>,
    ones_d_f32: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let x_shape = blk.shape(x)?;
    let (b, seq, d) = (x_shape[0], x_shape[1], cfg.model_dim);
    let (heads, hd) = (cfg.num_heads(), cfg.head_dim());

    let p = sr_net_split_mod(
        blk,
        sr_net_modulation(blk, "visual_modulation", t_emb, 6 * d)?,
        &[d; 6],
    )?;

    // 1. AdaLN self-attention with fused per-head Q/K RMSNorm + interleaved 3D RoPE.
    let h_sa = adaln_modulate(blk, "sa_norm", x, p[0], p[1], ones_d_f32, SR_LAYER_NORM_EPS)?;
    let sa = blk.sub("self_attention");
    let q_raw = sa.reshape(sa.linear_bias("to_query", h_sa, d)?, [b, seq, heads, hd])?;
    let k_raw = sa.reshape(sa.linear_bias("to_key", h_sa, d)?, [b, seq, heads, hd])?;
    let v_raw = sa.reshape(sa.linear_bias("to_value", h_sa, d)?, [b, seq, heads, hd])?;
    let (q, k) = sa.qk_norm_rope_named(
        q_raw,
        k_raw,
        cos,
        sin,
        "query_norm",
        "key_norm",
        SR_RMS_NORM_EPS,
        true,
    )?;
    let attended = sa.attention(
        q,
        k,
        v_raw,
        AttentionParams {
            heads,
            kv_heads: heads,
            head_dim: hd,
            mask: AttentionMask::Dense,
            scale: None,
        },
    )?;
    let o_sa = sa.linear_bias("out_layer", sa.reshape(attended, [b, seq, d])?, d)?;
    let x = gate_residual(blk, x, o_sa, p[2])?;

    // 2. AdaLN bias-free exact-erf GELU FFN.
    let h_ff = adaln_modulate(blk, "ff_norm", x, p[3], p[4], ones_d_f32, SR_LAYER_NORM_EPS)?;
    let ff = blk.sub("feed_forward").sub("net");
    let up = ff.gelu_erf(ff.sub("0").linear("proj", h_ff, cfg.ff_dim)?)?;
    let o_ff = ff.linear("2", up, d)?;
    gate_residual(blk, x, o_ff, p[5])
}

/// Pure `strassen::author::Net` forward pass for `Kandinsky6SRTransformer3DModel`.
#[allow(clippy::too_many_arguments)]
pub fn sr_step_forward<'p>(
    net: &Net<'p>,
    cfg: &Kandinsky6SRConfig,
    x_flat: Value<'p>,
    t_sin: Value<'p>,
    pooled_bias_row: Value<'p>,
    ones_d_f32: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let b = net.shape(x_flat)?[0];
    let (d, td) = (cfg.model_dim, cfg.time_dim);
    let patch_prod: usize = cfg.patch_size.iter().product();

    let te = net.sub("time_embeddings").sub("timestep_embedder");
    let th1 = te.silu(te.linear_bias("linear_1", t_sin, td)?)?;
    let t_mlp = te.linear_bias("linear_2", th1, td)?;
    let pb_b = repeat_axis(net, pooled_bias_row, 0, b)?;
    let t_emb = net.add(t_mlp, pb_b)?;

    let mut h = net.sub("visual_embeddings").linear_bias("in_layer", x_flat, d)?;
    for idx in 0..cfg.num_visual_blocks {
        h = net.block(idx, "visual_transformer_blocks", |blk| {
            sr_net_block(blk, cfg, h, t_emb, ones_d_f32, cos, sin)
        })?;
    }

    let ol = net.sub("out_layer");
    let p = sr_net_split_mod(&ol, sr_net_modulation(&ol, "modulation", t_emb, 2 * d)?, &[d, d])?;
    let normed = adaln_modulate(&ol, "norm", h, p[0], p[1], ones_d_f32, SR_LAYER_NORM_EPS)?;
    ol.linear_bias("out_layer", normed, patch_prod * cfg.out_visual_dim)
}

/// Record [`sr_step_forward`] into an immutable [`OpGraph`].
pub fn record_sr_step_graph(
    cfg: &Kandinsky6SRConfig,
    batch: usize,
    seq_len: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let patch_prod: usize = cfg.patch_size.iter().product();
    let in_dim = patch_prod * cfg.visual_input_channels();
    let descs = [
        ("x_flat", TensorDesc::contiguous(vec![batch, seq_len, in_dim], dtype)),
        ("t_sin", TensorDesc::contiguous(vec![batch, cfg.model_dim], dtype)),
        ("pooled_bias", TensorDesc::contiguous(vec![1, cfg.time_dim], dtype)),
        ("ones_d_f32", TensorDesc::contiguous(vec![batch, cfg.model_dim], DType::F32)),
        ("cos", TensorDesc::contiguous(vec![seq_len, cfg.head_dim() / 2], DType::F32)),
        ("sin", TensorDesc::contiguous(vec![seq_len, cfg.head_dim() / 2], DType::F32)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        sr_step_forward(net, cfg, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5])
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SrPlanKey {
    batch: usize,
    seq_len: usize,
    dtype: DType,
    usable_vram_bytes: u64,
    vram_cap_bytes: Option<u64>,
    steps: usize,
}

/// Complete Kandinsky 6.0 VSR 2.0 `Kandinsky6SRTransformer3DModel` backed by
/// `strassen::author::Net` + `CudaExecBackend` + `OomStepDownRunner`.
///
/// Field drop order invariant: `backend` drops BEFORE `engine`.
pub struct Kandinsky6SRTransformer3DModel {
    config: Kandinsky6SRConfig,
    store: Arc<Kandinsky6WeightStore>,
    backend: CudaExecBackend,
    manifest: WeightManifest,
    plan_cache: HashMap<SrPlanKey, (OpGraph, PlanLadder)>,
    hw_budget: HardwareBudget,
    use_graphs: bool,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    plan_cache_hits: u64,
    // Declared LAST so `Engine` outlives `CudaExecBackend` on Drop.
    engine: Arc<Engine>,
}

impl Kandinsky6SRTransformer3DModel {
    /// Construct from a live TensorFS checkpoint (`"transformer"` component).
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        use_graphs: bool,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let comp = checkpoint
            .component(component)
            .map_err(|e| Kandinsky6Error::Config(format!("checkpoint missing `{component}`: {e}")))?;
        let config = Kandinsky6SRConfig::from_component(comp)?;
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let store = Arc::new(Kandinsky6WeightStore::from_checkpoint(
            checkpoint,
            component,
            DType::Bf16,
            loras,
        )?);
        Self::from_weight_store(engine, config, store, use_graphs, hw_budget)
    }

    /// Construct deterministic synthetic weights for testing & offline benchmarks.
    pub fn synthetic(
        engine: Arc<Engine>,
        config: Kandinsky6SRConfig,
        seed: u64,
        activation_dtype: DType,
        use_graphs: bool,
    ) -> Result<Self> {
        config.validate()?;
        let expected = config.expected_tensors();
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let store = Arc::new(Kandinsky6WeightStore::synthetic(
            &expected,
            seed,
            activation_dtype,
            loras,
        )?);
        let hw_budget = default_hw_budget(&engine, None, None, KANDINSKY6_SR_DEFAULT_STEPS);
        Self::from_weight_store(engine, config, store, use_graphs, hw_budget)
    }

    /// Construct from an existing [`Kandinsky6WeightStore`].
    pub fn from_weight_store(
        engine: Arc<Engine>,
        config: Kandinsky6SRConfig,
        store: Arc<Kandinsky6WeightStore>,
        use_graphs: bool,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        config.validate()?;
        let manifest =
            Kandinsky6WeightStore::build_manifest(&config.expected_tensors(), store.target_dtype())?;
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: use_graphs,
                oom_limit_bytes: None,
            },
        );
        let src: Arc<dyn WeightByteSource> = store.clone();
        backend.bind_weight_source(src);
        Ok(Self {
            config,
            store,
            backend,
            manifest,
            plan_cache: HashMap::new(),
            hw_budget,
            use_graphs,
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            plan_cache_hits: 0,
            engine,
        })
    }

    /// Build the static weight manifest for `config` without allocating device memory.
    pub fn manifest_for(config: &Kandinsky6SRConfig) -> Result<WeightManifest> {
        config.validate()?;
        Kandinsky6WeightStore::build_manifest(&config.expected_tensors(), DType::Bf16)
    }

    #[inline]
    pub fn config(&self) -> &Kandinsky6SRConfig {
        &self.config
    }

    #[inline]
    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    #[inline]
    pub fn activation_dtype(&self) -> DType {
        self.store.target_dtype()
    }

    #[inline]
    pub fn weight_store(&self) -> &Arc<Kandinsky6WeightStore> {
        &self.store
    }

    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    #[inline]
    pub fn backend(&self) -> &CudaExecBackend {
        &self.backend
    }

    #[inline]
    pub fn backend_mut(&mut self) -> &mut CudaExecBackend {
        &mut self.backend
    }

    #[inline]
    pub fn backend_stats(&self) -> &LiveBackendStats {
        self.backend.stats()
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
    }

    pub fn set_cancel_token(&self, token: Arc<AtomicBool>) {
        self.store.set_cancel_token(token);
    }

    pub fn drain_ephemeral(&mut self) {
        self.backend.drain_and_release_ephemeral();
    }

    #[inline]
    pub fn last_residency_modes(&self) -> &[ResidencyMode] {
        &self.last_residency_modes
    }

    #[inline]
    pub fn last_step_downs(&self) -> usize {
        self.last_step_downs
    }

    #[inline]
    pub fn plan_cache_hits(&self) -> u64 {
        self.plan_cache_hits
    }

    /// Forward pass on `[B, T, H, W, 2*C+1]` FP32 latent tiles and `[B]` timesteps.
    /// Returns `([B, n_grid, T, H, W, C], shape)` for PiFlow or `([B, T, H, W, out_visual_dim], shape)`.
    pub fn forward_f32(
        &mut self,
        hidden_states: &[f32],
        shape: [usize; 5],
        timesteps: &[f32],
        rope: (&[f32], &[f32]),
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        let [b, t, h, w, c] = shape;
        if hidden_states.len() != b * t * h * w * c {
            return Err(Kandinsky6Error::Config(format!(
                "SR hidden_states len ({}) != {shape:?}",
                hidden_states.len()
            )));
        }
        if timesteps.len() != b {
            return Err(Kandinsky6Error::Config(format!(
                "SR timesteps len ({}) != batch ({b})",
                timesteps.len()
            )));
        }
        let dt = self.activation_dtype();
        let seq_len = t * h * w;
        let key = SrPlanKey {
            batch: b,
            seq_len,
            dtype: dt,
            usable_vram_bytes: self.hw_budget.usable_vram_bytes,
            vram_cap_bytes: self.hw_budget.vram_cap_bytes,
            steps: self.hw_budget.steps,
        };
        if self.plan_cache.contains_key(&key) {
            self.plan_cache_hits = self.plan_cache_hits.saturating_add(1);
        } else {
            let graph = record_sr_step_graph(&self.config, b, seq_len, dt, self.store.as_ref())
                .map_err(map_author_err)?;
            let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)
                .map_err(map_plan_err)?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
        }

        let (graph, ladder) = self.plan_cache.get(&key).expect("cached SR plan");
        let sin_f32 = sinusoidal_time_embedding_f32(timesteps, self.config.model_dim);
        let pooled_bias = self.store.read_weight_f32("pooled_bias")?;
        let ones_d = vec![1.0_f32; b * self.config.model_dim];

        let mut inputs = BTreeMap::<ValId, Vec<u8>>::new();
        inputs.insert(
            graph.inputs[0],
            encode_f32_slice(hidden_states, dt).map_err(map_author_err)?,
        );
        inputs.insert(
            graph.inputs[1],
            encode_f32_slice(&sin_f32, dt).map_err(map_author_err)?,
        );
        inputs.insert(
            graph.inputs[2],
            encode_f32_slice(&pooled_bias, dt).map_err(map_author_err)?,
        );
        inputs.insert(
            graph.inputs[3],
            encode_f32_slice(&ones_d, DType::F32).map_err(map_author_err)?,
        );
        inputs.insert(
            graph.inputs[4],
            encode_f32_slice(rope.0, DType::F32).map_err(map_author_err)?,
        );
        inputs.insert(
            graph.inputs[5],
            encode_f32_slice(rope.1, DType::F32).map_err(map_author_err)?,
        );

        let (exec_out, receipt) = execute_plan_with_stepdown(
            &mut self.backend,
            graph,
            ladder,
            &inputs,
            self.use_graphs,
        )
        .map_err(map_exec_err)?;
        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);

        let raw_bytes = exec_out
            .outputs
            .get(&graph.outputs[0])
            .ok_or_else(|| Kandinsky6Error::Config("missing SR output tensor".into()))?;
        let raw_f32 = decode_f32_slice(raw_bytes, dt).map_err(map_author_err)?;
        let out_shape = vec![b, t, h, w, self.config.out_visual_dim];
        if let Some(n_grid) = self.config.piflow_n_grid {
            reshape_piflow_grid_first_f32(&raw_f32, &out_shape, n_grid)
        } else {
            Ok((raw_f32, out_shape))
        }
    }
}

// ============================================================================
// Shared 5D Helpers for K-VAE & Latent Upscaler
// ============================================================================

/// Channel-first 5D RMSNorm (`F.normalize(x.float(), dim=1) * sqrt(C) * gamma`) via [`RMSNorm2d`].
#[derive(Debug, Clone)]
struct KvaeRmsNorm5d {
    norm: RMSNorm2d,
    dtype: DType,
}

impl KvaeRmsNorm5d {
    fn load(w: &WeightLoader, channels: usize) -> strassen::Result<Self> {
        let gamma = w.tensor("gamma", [channels, 1, 1, 1])?;
        let dtype = gamma.dtype;
        let norm = RMSNorm2d::from_weight(gamma, channels, KVAE_RMS_NORM_EPS)?;
        Ok(Self { norm, dtype })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let in_dt = x.dtype();
        let x_cast = if in_dt == self.dtype {
            x.contiguous(ctx)?
        } else {
            nn::to_dtype(ctx, x, self.dtype)?
        };
        let flat = x_cast.view([b, c, t, h * w])?;
        let normed = self.norm.forward(ctx, &flat)?;
        let out_5d = normed.view([b, c, t, h, w])?;
        if in_dt == self.dtype {
            Ok(out_5d)
        } else {
            nn::to_dtype(ctx, &out_5d, in_dt)
        }
    }
}

/// 3D nearest-neighbor interpolation on 5D `[B, C, T_in, H_in, W_in]` -> `[B, C, T_out, H_out, W_out]`.
fn interpolate_nearest_5d(
    ctx: &StepCtx,
    x: &Tensor,
    t_out: usize,
    h_out: usize,
    w_out: usize,
) -> strassen::Result<Tensor> {
    let (b, c, t_in, h_in, w_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    if t_in == t_out && h_in == h_out && w_in == w_out {
        return x.contiguous(ctx);
    }
    // Fast GPU path when exact integer upsampling along (T, H, W).
    if t_out >= t_in
        && h_out >= h_in
        && w_out >= w_in
        && t_out.is_multiple_of(t_in)
        && h_out.is_multiple_of(h_in)
        && w_out.is_multiple_of(w_in)
    {
        let st = t_out / t_in;
        let sh = h_out / h_in;
        let sw = w_out / w_in;
        let mut cur = x.contiguous(ctx)?;
        if sh > 1 || sw > 1 {
            let flat = cur.view([b * c, t_in, h_in, w_in])?;
            let up = nn::upsample_nearest_2d_hw(ctx, &flat, sh, sw)?;
            cur = up.view([b, c, t_in, h_out, w_out])?;
        }
        if st > 1 {
            let flat_t = cur.view([b * c, 1, t_in, h_out * w_out])?;
            let up_t = nn::upsample_nearest_2d_hw(ctx, &flat_t, st, 1)?;
            cur = up_t.view([b, c, t_out, h_out, w_out])?;
        }
        return Ok(cur);
    }
    // General nearest-neighbor fallback for arbitrary ratios.
    let in_dt = x.dtype();
    let src = ctx.to_host_f32(&x.contiguous(ctx)?)?;
    let mut dst = vec![0.0f32; b * c * t_out * h_out * w_out];
    for bi in 0..b {
        for ci in 0..c {
            let src_bc = (bi * c + ci) * t_in * h_in * w_in;
            let dst_bc = (bi * c + ci) * t_out * h_out * w_out;
            for ti in 0..t_out {
                let st_i = ((ti * t_in) / t_out).min(t_in - 1);
                for hi in 0..h_out {
                    let sh_i = ((hi * h_in) / h_out).min(h_in - 1);
                    for wi in 0..w_out {
                        let sw_i = ((wi * w_in) / w_out).min(w_in - 1);
                        dst[dst_bc + (ti * h_out + hi) * w_out + wi] =
                            src[src_bc + (st_i * h_in + sh_i) * w_in + sw_i];
                    }
                }
            }
        }
    }
    let out = ctx.from_host_f32(&dst, [b, c, t_out, h_out, w_out])?;
    if in_dt == DType::F32 {
        Ok(out)
    } else {
        nn::to_dtype(ctx, &out, in_dt)
    }
}

/// Allocate a zero-filled 5D tensor in `dtype`.
fn zeros_tensor_5d(ctx: &StepCtx, shape: [usize; 5], dtype: DType) -> strassen::Result<Tensor> {
    let n: usize = shape.iter().product();
    if n == 0 {
        return ctx.alloc(shape, dtype);
    }
    let zeros = vec![0.0f32; n];
    match dtype {
        DType::Bf16 => ctx.from_host_f32_as_bf16(&zeros, shape),
        DType::F32 => ctx.from_host_f32(&zeros, shape),
        other => {
            let t = ctx.from_host_f32(&zeros, shape)?;
            nn::to_dtype(ctx, &t, other)
        }
    }
}

/// Zero-pad height & width symmetrically on 5D `[B, C, T, H, W]`.
fn zero_pad_hw_5d(ctx: &StepCtx, x: &Tensor, pad_h: usize, pad_w: usize) -> strassen::Result<Tensor> {
    if pad_h == 0 && pad_w == 0 {
        return x.contiguous(ctx);
    }
    let mut cur = x.contiguous(ctx)?;
    let (b, c, t, _h, w) = (
        cur.dim(0)?,
        cur.dim(1)?,
        cur.dim(2)?,
        cur.dim(3)?,
        cur.dim(4)?,
    );
    let dt = cur.dtype();
    if pad_h > 0 {
        let z_h = zeros_tensor_5d(ctx, [b, c, t, pad_h, w], dt)?;
        cur = nn::cat(ctx, &[&z_h, &cur, &z_h], 3)?;
    }
    if pad_w > 0 {
        let h_cur = cur.dim(3)?;
        let z_w = zeros_tensor_5d(ctx, [b, c, t, h_cur, pad_w], dt)?;
        cur = nn::cat(ctx, &[&z_w, &cur, &z_w], 4)?;
    }
    Ok(cur)
}

/// Replicate-pad along time on both sides `(pad_t_left, pad_t_right)`.
fn replicate_pad_time_5d(
    ctx: &StepCtx,
    x: &Tensor,
    pad_left: usize,
    pad_right: usize,
) -> strassen::Result<Tensor> {
    if pad_left == 0 && pad_right == 0 {
        return x.contiguous(ctx);
    }
    let cur = x.contiguous(ctx)?;
    let t = cur.dim(2)?;
    let first = cur.narrow(2, 0, 1)?;
    let last = cur.narrow(2, t - 1, 1)?;
    let mut parts: Vec<&Tensor> = Vec::with_capacity(pad_left + 1 + pad_right);
    for _ in 0..pad_left {
        parts.push(&first);
    }
    parts.push(&cur);
    for _ in 0..pad_right {
        parts.push(&last);
    }
    nn::cat(ctx, &parts, 2)
}

/// Apply `Conv3d` with automatic dtype cast matching the conv weight dtype.
fn run_conv3d_cast(ctx: &StepCtx, conv: &Conv3d, x: &Tensor) -> strassen::Result<Tensor> {
    let w_dt = conv.weight.dtype;
    let in_dt = x.dtype();
    let x_c = if in_dt == w_dt {
        x.contiguous(ctx)?
    } else {
        nn::to_dtype(ctx, x, w_dt)?
    };
    let y = conv.forward(ctx, &x_c)?;
    if y.dtype() == in_dt {
        Ok(y)
    } else {
        nn::to_dtype(ctx, &y, in_dt)
    }
}

// ============================================================================
// Kandinsky6SRVAE (Causal 3D K-VAE, f16t4, 64 latent channels, 378 tensors)
// ============================================================================

/// Configuration for `Kandinsky6SRVAE`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Kandinsky6SRVaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub encoder_block_out_channels: Vec<usize>,
    pub decoder_block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub temporal_compression_ratio: usize,
    pub temporal_compression_start_level: usize,
    pub scaling_factor: f64,
}

impl Default for Kandinsky6SRVaeConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl Kandinsky6SRVaeConfig {
    pub fn canonical() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 64,
            encoder_block_out_channels: vec![16, 128, 256, 512, 1024],
            decoder_block_out_channels: vec![16, 256, 512, 1024, 2048],
            layers_per_block: 2,
            temporal_compression_ratio: 4,
            temporal_compression_start_level: 1,
            scaling_factor: KANDINSKY6_SR_VAE_SCALING_FACTOR,
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            encoder_block_out_channels: vec![4, 4, 8, 8, 8],
            decoder_block_out_channels: vec![4, 4, 8, 8, 8],
            layers_per_block: 1,
            temporal_compression_ratio: 4,
            temporal_compression_start_level: 1,
            scaling_factor: KANDINSKY6_SR_VAE_SCALING_FACTOR,
        }
    }

    pub fn spatial_compression_ratio(&self) -> usize {
        1usize << self.encoder_block_out_channels.len().saturating_sub(1)
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::canonical();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_usize = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        if let Some(v) = get_usize("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_usize("out_channels") {
            cfg.out_channels = v;
        }
        if let Some(v) = get_usize("latent_channels").or_else(|| get_usize("z_channels")) {
            cfg.latent_channels = v;
        }
        if let Some(v) = get_usize("layers_per_block").or_else(|| get_usize("num_res_blocks")) {
            cfg.layers_per_block = v;
        }
        if let Some(v) = get_usize("temporal_compression_ratio")
            .or_else(|| get_usize("temporal_compress_times"))
            .or_else(|| get_usize("temporal_factor"))
        {
            cfg.temporal_compression_ratio = v;
        }
        if let Some(v) = get_usize("temporal_compression_start_level")
            .or_else(|| get_usize("temporal_compress_start_level"))
        {
            cfg.temporal_compression_start_level = v;
        }
        if let Some(v) = json.get("scaling_factor").and_then(serde_json::Value::as_f64) {
            cfg.scaling_factor = v;
        }
        if let Some(arr) = json
            .get("encoder_block_out_channels")
            .and_then(serde_json::Value::as_array)
        {
            let parsed: Vec<usize> = arr
                .iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect();
            if !parsed.is_empty() {
                cfg.encoder_block_out_channels = parsed;
            }
        } else if let (Some(ch), Some(mults)) = (
            json.get("ch").and_then(serde_json::Value::as_f64),
            json.get("ch_mult").and_then(serde_json::Value::as_array),
        ) {
            let parsed: Vec<usize> = mults
                .iter()
                .filter_map(|v| v.as_f64().map(|m| (ch * m).round() as usize))
                .collect();
            if !parsed.is_empty() {
                cfg.encoder_block_out_channels = parsed;
            }
        }
        if let Some(arr) = json
            .get("decoder_block_out_channels")
            .and_then(serde_json::Value::as_array)
        {
            let parsed: Vec<usize> = arr
                .iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect();
            if !parsed.is_empty() {
                cfg.decoder_block_out_channels = parsed;
            }
        } else if let (Some(ch), Some(mults)) = (
            json.get("decoder_ch").and_then(serde_json::Value::as_f64),
            json.get("decoder_ch_mult").and_then(serde_json::Value::as_array),
        ) {
            let parsed: Vec<usize> = mults
                .iter()
                .filter_map(|v| v.as_f64().map(|m| (ch * m).round() as usize))
                .collect();
            if !parsed.is_empty() {
                cfg.decoder_block_out_channels = parsed;
            }
        }
        Ok(cfg)
    }
}

#[derive(Debug, Clone)]
struct KvaeCausalConv3d {
    conv: Conv3d,
    height_pad: usize,
    width_pad: usize,
    time_pad: usize,
    time_kernel: usize,
    time_stride: usize,
}

impl KvaeCausalConv3d {
    fn load(
        w: &WeightLoader,
        in_c: usize,
        out_c: usize,
        kernel: (usize, usize, usize),
        stride: (usize, usize, usize),
    ) -> strassen::Result<Self> {
        let cfg = Conv3dConfig::symmetric(in_c, out_c, kernel, (0, 0, 0))
            .with_stride(stride)
            .with_bias(true);
        let conv = w.conv3d("conv", cfg)?;
        Ok(Self {
            conv,
            height_pad: kernel.1 / 2,
            width_pad: kernel.2 / 2,
            time_pad: kernel.0.saturating_sub(1),
            time_kernel: kernel.0,
            time_stride: stride.0,
        })
    }

    fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        cache: &mut Option<Tensor>,
    ) -> strassen::Result<Tensor> {
        let padded_hw = zero_pad_hw_5d(ctx, x, self.height_pad, self.width_pad)?;
        let num_frames = padded_hw.dim(2)?;
        let padding: Option<Tensor> = if let Some(prev) = cache.as_ref() {
            Some(prev.clone())
        } else if self.time_pad > 0 {
            let first = padded_hw.narrow(2, 0, 1)?;
            let parts = vec![&first; self.time_pad];
            Some(nn::cat(ctx, &parts, 2)?)
        } else {
            None
        };
        let pad_len = padding
            .as_ref()
            .map(|p| p.dim(2))
            .transpose()?
            .unwrap_or(0);
        let full = if let Some(ref p) = padding
            && pad_len > 0
        {
            nn::cat(ctx, &[p, &padded_hw], 2)?
        } else {
            padded_hw.clone()
        };
        let out = run_conv3d_cast(ctx, &self.conv, &full)?;

        // Carry exact frames needed by the next segment (`autoencoder_kandinsky6_sr.py:142-148`).
        let stride = self.time_stride as isize;
        let offset_out = (pad_len as isize + stride - 1).div_euclid(stride);
        let offset_in = offset_out * stride - (pad_len as isize);
        let steps_after =
            ((num_frames as isize) - offset_in - (self.time_kernel as isize)).div_euclid(stride);
        let pad_offset = offset_in + stride * steps_after + stride;
        let next_pad = if self.time_pad == 0 {
            None
        } else if pad_offset < 0 {
            let keep_prev = (-pad_offset) as usize;
            if let Some(ref p) = padding {
                let p_start = pad_len.saturating_sub(keep_prev);
                let tail = p.narrow(2, p_start, pad_len - p_start)?;
                Some(nn::cat(ctx, &[&tail, &padded_hw], 2)?.contiguous(ctx)?)
            } else {
                Some(padded_hw.contiguous(ctx)?)
            }
        } else {
            let start = (pad_offset as usize).min(num_frames);
            Some(
                padded_hw
                    .narrow(2, start, num_frames - start)?
                    .contiguous(ctx)?,
            )
        };
        *cache = next_pad;
        Ok(out)
    }
}

#[derive(Debug, Clone)]
struct KvaeSpatialNorm3d {
    norm_layer: KvaeRmsNorm5d,
    conv_y: Conv3d,
    conv_b: Conv3d,
}

impl KvaeSpatialNorm3d {
    fn load(w: &WeightLoader, channels: usize, zq_channels: usize) -> strassen::Result<Self> {
        let cfg = Conv3dConfig::symmetric(zq_channels, channels, (1, 1, 1), (0, 0, 0)).with_bias(true);
        Ok(Self {
            norm_layer: KvaeRmsNorm5d::load(&w.pp("norm_layer"), channels)?,
            conv_y: w.conv3d("conv_y", cfg)?,
            conv_b: w.conv3d("conv_b", cfg)?,
        })
    }

    fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        zq: &Tensor,
        is_first_segment: &mut bool,
    ) -> strassen::Result<Tensor> {
        let (t_out, h_out, w_out) = (x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let zq_up = if *is_first_segment {
            let zq_first = interpolate_nearest_5d(ctx, &zq.narrow(2, 0, 1)?, 1, h_out, w_out)?;
            if zq.dim(2)? > 1 {
                let zq_rest = interpolate_nearest_5d(
                    ctx,
                    &zq.narrow(2, 1, zq.dim(2)? - 1)?,
                    t_out.saturating_sub(1),
                    h_out,
                    w_out,
                )?;
                nn::cat(ctx, &[&zq_first, &zq_rest], 2)?
            } else {
                zq_first
            }
        } else {
            interpolate_nearest_5d(ctx, zq, t_out, h_out, w_out)?
        };
        *is_first_segment = false;
        let normed = self.norm_layer.forward(ctx, x)?;
        let y = run_conv3d_cast(ctx, &self.conv_y, &zq_up)?;
        let b = run_conv3d_cast(ctx, &self.conv_b, &zq_up)?;
        let mut out = nn::mul(ctx, &normed, &y)?;
        nn::add_in_place(ctx, &mut out, &b)?;
        Ok(out)
    }
}

#[derive(Debug, Clone)]
enum KvaeNorm {
    Rms(Box<KvaeRmsNorm5d>),
    Spatial(Box<KvaeSpatialNorm3d>),
}

#[derive(Debug, Clone)]
struct KvaeResnetBlock3d {
    norm1: KvaeNorm,
    conv1: KvaeCausalConv3d,
    norm2: KvaeNorm,
    conv2: KvaeCausalConv3d,
    nin_shortcut: Option<Conv3d>,
}

#[derive(Default)]
struct KvaeResnetCache {
    norm1_first: bool,
    norm2_first: bool,
    conv1: Option<Tensor>,
    conv2: Option<Tensor>,
}

impl KvaeResnetCache {
    fn new() -> Self {
        Self {
            norm1_first: true,
            norm2_first: true,
            conv1: None,
            conv2: None,
        }
    }
}

impl KvaeResnetBlock3d {
    fn load(
        w: &WeightLoader,
        in_c: usize,
        out_c: usize,
        zq_channels: Option<usize>,
    ) -> strassen::Result<Self> {
        let (norm1, norm2) = match zq_channels {
            None => (
                KvaeNorm::Rms(Box::new(KvaeRmsNorm5d::load(&w.pp("norm1"), in_c)?)),
                KvaeNorm::Rms(Box::new(KvaeRmsNorm5d::load(&w.pp("norm2"), out_c)?)),
            ),
            Some(zq) => (
                KvaeNorm::Spatial(Box::new(KvaeSpatialNorm3d::load(&w.pp("norm1"), in_c, zq)?)),
                KvaeNorm::Spatial(Box::new(KvaeSpatialNorm3d::load(&w.pp("norm2"), out_c, zq)?)),
            ),
        };
        let conv1 = KvaeCausalConv3d::load(&w.pp("conv1"), in_c, out_c, (3, 3, 3), (1, 1, 1))?;
        let conv2 = KvaeCausalConv3d::load(&w.pp("conv2"), out_c, out_c, (3, 3, 3), (1, 1, 1))?;
        let nin_shortcut = if in_c != out_c {
            let cfg = Conv3dConfig::symmetric(in_c, out_c, (1, 1, 1), (0, 0, 0)).with_bias(true);
            Some(w.conv3d("nin_shortcut", cfg)?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            nin_shortcut,
        })
    }

    fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        zq: Option<&Tensor>,
        cache: &mut KvaeResnetCache,
    ) -> strassen::Result<Tensor> {
        let h = match (&self.norm1, zq) {
            (KvaeNorm::Rms(n), _) => n.forward(ctx, x)?,
            (KvaeNorm::Spatial(n), Some(z)) => n.forward(ctx, x, z, &mut cache.norm1_first)?,
            _ => return Err(strassen::Error::Config("SpatialNorm3D requires zq".into())),
        };
        let h = nn::silu(ctx, &h)?;
        let h = self.conv1.forward(ctx, &h, &mut cache.conv1)?;
        let h = match (&self.norm2, zq) {
            (KvaeNorm::Rms(n), _) => n.forward(ctx, &h)?,
            (KvaeNorm::Spatial(n), Some(z)) => n.forward(ctx, &h, z, &mut cache.norm2_first)?,
            _ => return Err(strassen::Error::Config("SpatialNorm3D requires zq".into())),
        };
        let h = nn::silu(ctx, &h)?;
        let mut out = self.conv2.forward(ctx, &h, &mut cache.conv2)?;
        let res = match &self.nin_shortcut {
            Some(sc) => run_conv3d_cast(ctx, sc, x)?,
            None => x.clone(),
        };
        nn::add_in_place(ctx, &mut out, &res)?;
        Ok(out)
    }
}

#[derive(Debug, Clone)]
struct KvaeDownsample {
    spatial_conv: Conv3d,
    temporal_conv: Option<(KvaeCausalConv3d, KvaeCausalConv3d)>,
    linear: Conv3d,
}

#[derive(Default)]
struct KvaeDownsampleCache {
    t0: Option<Tensor>,
    t1: Option<Tensor>,
}

impl KvaeDownsample {
    fn load(w: &WeightLoader, in_c: usize, compress_time: bool) -> strassen::Result<Self> {
        let out_c = 2 * in_c;
        let sp_cfg = Conv3dConfig::symmetric(in_c, out_c, (1, 3, 3), (0, 1, 1))
            .with_stride((1, 2, 2))
            .with_bias(true);
        let spatial_conv = w.conv3d("spatial_conv", sp_cfg)?;
        let temporal_conv = if compress_time {
            let tc = w.pp("temporal_conv");
            let c0 = KvaeCausalConv3d::load(&tc.pp("0"), out_c, out_c, (2, 1, 1), (1, 1, 1))?;
            let c1 = KvaeCausalConv3d::load(&tc.pp("1"), out_c, out_c, (2, 1, 1), (2, 1, 1))?;
            Some((c0, c1))
        } else {
            None
        };
        let lin_cfg = Conv3dConfig::symmetric(out_c, out_c, (1, 1, 1), (0, 0, 0)).with_bias(true);
        let linear = w.conv3d("linear", lin_cfg)?;
        Ok(Self {
            spatial_conv,
            temporal_conv,
            linear,
        })
    }

    fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        cache: &mut KvaeDownsampleCache,
    ) -> strassen::Result<Tensor> {
        let (b, c, t, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let out_c = 2 * c;
        let (h2, w2) = (h / 2, w / 2);

        // PixelUnshuffle(2) -> average pairs of sub-pixel channels: [B*T, C, H, W] -> [B*T, 4C, H/2, W/2] -> [B, 2C, T, H/2, W/2].
        let frames_4d = x
            .permute(&[0, 2, 1, 3, 4])?
            .contiguous(ctx)?
            .view([b * t, c, h, w])?;
        let unshuf = nn::pixel_unshuffle_2d(ctx, &frames_4d, 2)?;
        let unshuf_5 = unshuf.view([b * t, out_c, 2, h2, w2])?;
        let p0 = unshuf_5.narrow(2, 0, 1)?.contiguous(ctx)?;
        let p1 = unshuf_5.narrow(2, 1, 1)?.contiguous(ctx)?;
        let mut avg = p0;
        nn::add_in_place(ctx, &mut avg, &p1)?;
        nn::scale_in_place(ctx, &mut avg, 0.5)?;
        let shortcut = avg
            .view([b, t, out_c, h2, w2])?
            .permute(&[0, 2, 1, 3, 4])?
            .contiguous(ctx)?;

        let mut h_sp = run_conv3d_cast(ctx, &self.spatial_conv, x)?;
        nn::add_in_place(ctx, &mut h_sp, &shortcut)?;

        let Some((tc0, tc1)) = &self.temporal_conv else {
            return run_conv3d_cast(ctx, &self.linear, &h_sp);
        };

        let is_first = cache.t0.is_none();
        let pooled = if is_first {
            let first = h_sp.narrow(2, 0, 1)?.contiguous(ctx)?;
            if t > 1 {
                let rest = h_sp.narrow(2, 1, t - 1)?.contiguous(ctx)?;
                let pairs = (t - 1) / 2;
                let rest_pairs = rest.view([b, out_c, pairs, 2, h2, w2])?;
                let e0 = rest_pairs.narrow(3, 0, 1)?.contiguous(ctx)?;
                let e1 = rest_pairs.narrow(3, 1, 1)?.contiguous(ctx)?;
                let mut m = e0;
                nn::add_in_place(ctx, &mut m, &e1)?;
                nn::scale_in_place(ctx, &mut m, 0.5)?;
                let m = m.view([b, out_c, pairs, h2, w2])?;
                nn::cat(ctx, &[&first, &m], 2)?
            } else {
                first
            }
        } else {
            let pairs = t / 2;
            let split = h_sp.contiguous(ctx)?.view([b, out_c, pairs, 2, h2, w2])?;
            let e0 = split.narrow(3, 0, 1)?.contiguous(ctx)?;
            let e1 = split.narrow(3, 1, 1)?.contiguous(ctx)?;
            let mut m = e0;
            nn::add_in_place(ctx, &mut m, &e1)?;
            nn::scale_in_place(ctx, &mut m, 0.5)?;
            m.view([b, out_c, pairs, h2, w2])?
        };

        let c0 = tc0.forward(ctx, &h_sp, &mut cache.t0)?;
        let mut c1 = tc1.forward(ctx, &c0, &mut cache.t1)?;
        nn::add_in_place(ctx, &mut c1, &pooled)?;
        run_conv3d_cast(ctx, &self.linear, &c1)
    }
}

#[derive(Debug, Clone)]
struct KvaeUpsample {
    spatial_conv: Conv3d,
    temporal_conv: Option<KvaeCausalConv3d>,
    linear: Conv3d,
}

impl KvaeUpsample {
    fn load(w: &WeightLoader, channels: usize, compress_time: bool) -> strassen::Result<Self> {
        let sp_cfg = Conv3dConfig::symmetric(channels, channels, (1, 3, 3), (0, 1, 1)).with_bias(true);
        let spatial_conv = w.conv3d("spatial_conv", sp_cfg)?;
        let temporal_conv = if compress_time {
            Some(KvaeCausalConv3d::load(
                &w.pp("temporal_conv"),
                channels,
                channels,
                (3, 1, 1),
                (1, 1, 1),
            )?)
        } else {
            None
        };
        let lin_cfg = Conv3dConfig::symmetric(channels, channels, (1, 1, 1), (0, 0, 0)).with_bias(true);
        let linear = w.conv3d("linear", lin_cfg)?;
        Ok(Self {
            spatial_conv,
            temporal_conv,
            linear,
        })
    }

    fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        t_cache: &mut Option<Tensor>,
    ) -> strassen::Result<Tensor> {
        let mut h = if let Some(tc) = &self.temporal_conv {
            let (b, c, t, hh, ww) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
            let is_first = t_cache.is_none();
            let repeated = interpolate_nearest_5d(ctx, x, t * 2, hh, ww)?;
            let repeated = if is_first {
                repeated.narrow(2, 1, t * 2 - 1)?.contiguous(ctx)?
            } else {
                repeated
            };
            let _ = (b, c);
            let mut conv_out = tc.forward(ctx, &repeated, t_cache)?;
            nn::add_in_place(ctx, &mut conv_out, &repeated)?;
            conv_out
        } else {
            x.contiguous(ctx)?
        };
        let (t, hh, ww) = (h.dim(2)?, h.dim(3)?, h.dim(4)?);
        h = interpolate_nearest_5d(ctx, &h, t, hh * 2, ww * 2)?;
        let mut sp = run_conv3d_cast(ctx, &self.spatial_conv, &h)?;
        nn::add_in_place(ctx, &mut sp, &h)?;
        run_conv3d_cast(ctx, &self.linear, &sp)
    }
}

#[derive(Debug, Clone)]
struct KvaeDownLevel {
    blocks: Vec<KvaeResnetBlock3d>,
    downsample: Option<KvaeDownsample>,
}

#[derive(Debug, Clone)]
struct KvaeUpLevel {
    blocks: Vec<KvaeResnetBlock3d>,
    upsample: Option<KvaeUpsample>,
}

/// Causal 3D K-VAE (`Kandinsky6SRVAE`, 378 tensors, `f16t4`, `z_channels = 64`).
#[derive(Debug, Clone)]
pub struct Kandinsky6SRVAE {
    config: Kandinsky6SRVaeConfig,
    enc_conv_in: KvaeCausalConv3d,
    enc_down: Vec<KvaeDownLevel>,
    enc_mid_1: KvaeResnetBlock3d,
    enc_mid_2: KvaeResnetBlock3d,
    enc_norm_out: KvaeRmsNorm5d,
    enc_conv_out: KvaeCausalConv3d,
    dec_conv_in: KvaeCausalConv3d,
    dec_mid_1: KvaeResnetBlock3d,
    dec_mid_2: KvaeResnetBlock3d,
    dec_up: Vec<KvaeUpLevel>,
    dec_norm_out: KvaeSpatialNorm3d,
    dec_conv_out: KvaeCausalConv3d,
    manifest: WeightManifest,
}

impl Kandinsky6SRVAE {
    pub fn load(config: &Kandinsky6SRVaeConfig, w: WeightLoader) -> Result<Self> {
        let num_levels = config.encoder_block_out_channels.len();
        let t_levels = (config.temporal_compression_ratio as f64).log2().round() as usize;
        let t_start = config.temporal_compression_start_level;
        let t_end = t_start + t_levels;

        // Encoder
        let ew = w.pp("encoder");
        let enc_conv_in = KvaeCausalConv3d::load(
            &ew.pp("conv_in"),
            config.in_channels,
            config.encoder_block_out_channels[0],
            (3, 3, 3),
            (1, 1, 1),
        )?;
        let mut enc_down = Vec::with_capacity(num_levels);
        let mut block_in = config.encoder_block_out_channels[0];
        for level in 0..num_levels {
            block_in = if level == 0 {
                config.encoder_block_out_channels[0]
            } else {
                2 * config.encoder_block_out_channels[level - 1]
            };
            let block_out = config.encoder_block_out_channels[level];
            let lw = ew.pp("down").pp(level.to_string());
            let mut blocks = Vec::with_capacity(config.layers_per_block);
            for bi in 0..config.layers_per_block {
                blocks.push(KvaeResnetBlock3d::load(
                    &lw.pp("block").pp(bi.to_string()),
                    block_in,
                    block_out,
                    None,
                )?);
                block_in = block_out;
            }
            let downsample = if level + 1 != num_levels {
                let compress_time = level >= t_start && level < t_end;
                Some(KvaeDownsample::load(
                    &lw.pp("downsample"),
                    block_in,
                    compress_time,
                )?)
            } else {
                None
            };
            enc_down.push(KvaeDownLevel { blocks, downsample });
        }
        let enc_mid_1 = KvaeResnetBlock3d::load(&ew.pp("mid").pp("block_1"), block_in, block_in, None)?;
        let enc_mid_2 = KvaeResnetBlock3d::load(&ew.pp("mid").pp("block_2"), block_in, block_in, None)?;
        let enc_norm_out = KvaeRmsNorm5d::load(&ew.pp("norm_out"), block_in)?;
        let enc_conv_out = KvaeCausalConv3d::load(
            &ew.pp("conv_out"),
            block_in,
            2 * config.latent_channels,
            (3, 3, 3),
            (1, 1, 1),
        )?;

        // Decoder
        let dw = w.pp("decoder");
        let mut dec_in = *config.decoder_block_out_channels.last().ok_or_else(|| {
            Kandinsky6Error::Config("decoder_block_out_channels must be non-empty".into())
        })?;
        let zc = config.latent_channels;
        let dec_conv_in =
            KvaeCausalConv3d::load(&dw.pp("conv_in"), zc, dec_in, (3, 3, 3), (1, 1, 1))?;
        let dec_mid_1 =
            KvaeResnetBlock3d::load(&dw.pp("mid").pp("block_1"), dec_in, dec_in, Some(zc))?;
        let dec_mid_2 =
            KvaeResnetBlock3d::load(&dw.pp("mid").pp("block_2"), dec_in, dec_in, Some(zc))?;
        let mut dec_up: Vec<Option<KvaeUpLevel>> = vec![None; num_levels];
        for level in (0..num_levels).rev() {
            let block_out = config.decoder_block_out_channels[level];
            let lw = dw.pp("up").pp(level.to_string());
            let mut blocks = Vec::with_capacity(config.layers_per_block + 1);
            for bi in 0..=config.layers_per_block {
                blocks.push(KvaeResnetBlock3d::load(
                    &lw.pp("block").pp(bi.to_string()),
                    dec_in,
                    block_out,
                    Some(zc),
                )?);
                dec_in = block_out;
            }
            let upsample = if level != 0 {
                let compress_time =
                    level < num_levels.saturating_sub(t_start) && level >= num_levels.saturating_sub(t_end);
                Some(KvaeUpsample::load(&lw.pp("upsample"), dec_in, compress_time)?)
            } else {
                None
            };
            dec_up[level] = Some(KvaeUpLevel { blocks, upsample });
        }
        let dec_up: Vec<KvaeUpLevel> = dec_up.into_iter().map(|u| u.unwrap()).collect();
        let dec_norm_out = KvaeSpatialNorm3d::load(&dw.pp("norm_out"), dec_in, zc)?;
        let dec_conv_out = KvaeCausalConv3d::load(
            &dw.pp("conv_out"),
            dec_in,
            config.out_channels,
            (3, 3, 3),
            (1, 1, 1),
        )?;

        let manifest = w.finish_manifest();
        Ok(Self {
            config: config.clone(),
            enc_conv_in,
            enc_down,
            enc_mid_1,
            enc_mid_2,
            enc_norm_out,
            enc_conv_out,
            dec_conv_in,
            dec_mid_1,
            dec_mid_2,
            dec_up,
            dec_norm_out,
            dec_conv_out,
            manifest,
        })
    }

    pub fn config(&self) -> &Kandinsky6SRVaeConfig {
        &self.config
    }

    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    /// Encode `[B, 3, T, H, W]` video in `[-1, 1]` into scaled K-VAE latents `[B, C_z, T_lat, H/16, W/16]` (F32).
    /// Applies the exact K-VAE pixel scale `(video + 1) * (127.5 / 128) - 1` and `* scaling_factor`.
    pub fn encode_video(&self, ctx: &StepCtx, video_ncthw: &Tensor) -> Result<Tensor> {
        let total_frames = video_ncthw.dim(2)?;
        // Apply K-VAE training normalization `(video + 1) * (127.5 / 128) - 1`.
        let scale = 127.5_f32 / 128.0_f32;
        let offset = scale - 1.0_f32;
        let v_f32 = ctx.to_host_f32(&video_ncthw.contiguous(ctx)?)?;
        let adjusted: Vec<f32> = v_f32.iter().map(|&v| v * scale + offset).collect();
        let x = ctx.from_host_f32_as_bf16(&adjusted, video_ncthw.shape().to_vec())?;

        let mut seg_lens = vec![(KANDINSKY6_SR_VAE_SEGMENT_FRAMES + 1).min(total_frames)];
        let mut rem = total_frames.saturating_sub(seg_lens[0]);
        while rem > 0 {
            let take = KANDINSKY6_SR_VAE_SEGMENT_FRAMES.min(rem);
            seg_lens.push(take);
            rem -= take;
        }

        let mut c_in: Option<Tensor> = None;
        let mut c_down_blocks: Vec<Vec<KvaeResnetCache>> = self
            .enc_down
            .iter()
            .map(|l| (0..l.blocks.len()).map(|_| KvaeResnetCache::new()).collect())
            .collect();
        let mut c_down_ds: Vec<KvaeDownsampleCache> = (0..self.enc_down.len())
            .map(|_| KvaeDownsampleCache::default())
            .collect();
        let mut c_mid1 = KvaeResnetCache::new();
        let mut c_mid2 = KvaeResnetCache::new();
        let mut c_out: Option<Tensor> = None;

        let mut seg_outputs: Vec<Tensor> = Vec::with_capacity(seg_lens.len());
        let mut t_cursor = 0usize;
        for &len in &seg_lens {
            let seg = x.narrow(2, t_cursor, len)?.contiguous(ctx)?;
            t_cursor += len;
            let mut h = self.enc_conv_in.forward(ctx, &seg, &mut c_in)?;
            for (li, level) in self.enc_down.iter().enumerate() {
                for (bi, blk) in level.blocks.iter().enumerate() {
                    h = blk.forward(ctx, &h, None, &mut c_down_blocks[li][bi])?;
                }
                if let Some(ref ds) = level.downsample {
                    h = ds.forward(ctx, &h, &mut c_down_ds[li])?;
                }
            }
            h = self.enc_mid_1.forward(ctx, &h, None, &mut c_mid1)?;
            h = self.enc_mid_2.forward(ctx, &h, None, &mut c_mid2)?;
            h = self.enc_norm_out.forward(ctx, &h)?;
            h = nn::silu(ctx, &h)?;
            h = self.enc_conv_out.forward(ctx, &h, &mut c_out)?;
            // Take posterior mode (first `latent_channels` of `2 * latent_channels`).
            let mut mean = h.narrow(1, 0, self.config.latent_channels)?.contiguous(ctx)?;
            nn::scale_in_place(ctx, &mut mean, self.config.scaling_factor as f32)?;
            seg_outputs.push(nn::to_dtype(ctx, &mean, DType::F32)?);
        }
        let refs: Vec<&Tensor> = seg_outputs.iter().collect();
        Ok(nn::cat(ctx, &refs, 2)?)
    }

    /// Decode scaled K-VAE latents `[B, C_z, T_lat, H_lat, W_lat]` into `[B, 3, T, H, W]` in `[-1, 1]` (F32).
    pub fn decode_latents(&self, ctx: &StepCtx, latents: &Tensor) -> Result<Tensor> {
        let mut z = nn::to_dtype(ctx, latents, DType::Bf16)?;
        nn::scale_in_place(ctx, &mut z, (1.0 / self.config.scaling_factor) as f32)?;

        let num_lat = z.dim(2)?;
        let lat_seg = (KANDINSKY6_SR_VAE_SEGMENT_FRAMES / self.config.temporal_compression_ratio).max(1);
        let seg_lens: Vec<usize> = if num_lat == 1 {
            vec![1]
        } else {
            let mut v = vec![lat_seg; (num_lat - 1) / lat_seg];
            if (num_lat - 1) % lat_seg != 0 {
                v.push((num_lat - 1) % lat_seg);
            }
            if v.is_empty() {
                v.push(num_lat);
            } else {
                v[0] += 1;
            }
            v
        };

        let mut c_in: Option<Tensor> = None;
        let mut c_mid1 = KvaeResnetCache::new();
        let mut c_mid2 = KvaeResnetCache::new();
        let mut c_up_blocks: Vec<Vec<KvaeResnetCache>> = self
            .dec_up
            .iter()
            .map(|l| (0..l.blocks.len()).map(|_| KvaeResnetCache::new()).collect())
            .collect();
        let mut c_up_us: Vec<Option<Tensor>> = vec![None; self.dec_up.len()];
        let mut c_norm_out_first = true;
        let mut c_out: Option<Tensor> = None;

        let mut seg_outputs: Vec<Tensor> = Vec::with_capacity(seg_lens.len());
        let mut t_cursor = 0usize;
        for &len in &seg_lens {
            let z_seg = z.narrow(2, t_cursor, len)?.contiguous(ctx)?;
            t_cursor += len;
            let mut h = self.dec_conv_in.forward(ctx, &z_seg, &mut c_in)?;
            h = self.dec_mid_1.forward(ctx, &h, Some(&z_seg), &mut c_mid1)?;
            h = self.dec_mid_2.forward(ctx, &h, Some(&z_seg), &mut c_mid2)?;
            for level in (0..self.dec_up.len()).rev() {
                for (bi, blk) in self.dec_up[level].blocks.iter().enumerate() {
                    h = blk.forward(ctx, &h, Some(&z_seg), &mut c_up_blocks[level][bi])?;
                }
                if let Some(ref us) = self.dec_up[level].upsample {
                    h = us.forward(ctx, &h, &mut c_up_us[level])?;
                }
            }
            h = self
                .dec_norm_out
                .forward(ctx, &h, &z_seg, &mut c_norm_out_first)?;
            h = nn::silu(ctx, &h)?;
            h = self.dec_conv_out.forward(ctx, &h, &mut c_out)?;
            seg_outputs.push(nn::to_dtype(ctx, &h, DType::F32)?);
        }
        let refs: Vec<&Tensor> = seg_outputs.iter().collect();
        let cat = nn::cat(ctx, &refs, 2)?;
        // Inverse K-VAE scaling: `((video + 1) * (128 / 127.5) - 1).clamp(-1, 1)`.
        let inv_scale = 128.0_f32 / 127.5_f32;
        let raw = ctx.to_host_f32(&cat.contiguous(ctx)?)?;
        let adjusted: Vec<f32> = raw
            .iter()
            .map(|&v| ((v + 1.0) * inv_scale - 1.0).clamp(-1.0, 1.0))
            .collect();
        Ok(ctx.from_host_f32(&adjusted, cat.shape().to_vec())?)
    }
}

// ============================================================================
// Kandinsky6SRLatentUpscalerBank (x2 & x4 Latent Upscalers)
// ============================================================================

/// Configuration for `Kandinsky6SRLatentUpscalerBank`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Kandinsky6SRLatentUpscalerConfig {
    pub in_channels: usize,
    pub stage_channels: [usize; 3],
    pub num_pre_blocks: usize,
    pub num_mid_blocks: usize,
    pub num_post_blocks: usize,
    pub num_x2_adapter_blocks: usize,
    pub x2_model_index: Option<usize>,
    pub x4_model_index: Option<usize>,
    pub scaling_factor: f64,
}

impl Default for Kandinsky6SRLatentUpscalerConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl Kandinsky6SRLatentUpscalerConfig {
    pub fn canonical() -> Self {
        Self {
            in_channels: 64,
            stage_channels: [2048, 1024, 512],
            num_pre_blocks: 5,
            num_mid_blocks: 3,
            num_post_blocks: 3,
            num_x2_adapter_blocks: 2,
            // Verified against `Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/latent_upscaler`:
            // `_models.0` has `x2_branch.*` (scale=2), `_models.1` is x4 (scale=4).
            x2_model_index: Some(0),
            x4_model_index: Some(1),
            scaling_factor: KANDINSKY6_SR_VAE_SCALING_FACTOR,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.x2_model_index.is_none() && self.x4_model_index.is_none()
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::canonical();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        if let Some(v) = json.get("scaling_factor").and_then(serde_json::Value::as_f64) {
            cfg.scaling_factor = v;
        }
        // Parse from either Diffusers top-level fields or native `models[..].model` entries.
        let model_obj = json
            .get("models")
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|m| m.get("model"))
            .unwrap_or(&json);
        let get_usize = |k: &str| {
            model_obj
                .get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|v| v as usize)
        };
        if let Some(v) = get_usize("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_usize("num_pre_blocks") {
            cfg.num_pre_blocks = v;
        }
        if let Some(v) = get_usize("num_mid_blocks") {
            cfg.num_mid_blocks = v;
        }
        if let Some(v) = get_usize("num_post_blocks") {
            cfg.num_post_blocks = v;
        }
        if let Some(v) = get_usize("num_x2_adapter_blocks").or_else(|| get_usize("x2_adapter_blocks"))
        {
            cfg.num_x2_adapter_blocks = v;
        }
        if let Some(arr) = model_obj
            .get("stage_channels")
            .and_then(serde_json::Value::as_array)
            && arr.len() == 3
            && let (Some(a), Some(b), Some(c)) =
                (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64())
        {
            cfg.stage_channels = [a as usize, b as usize, c as usize];
        }
        // Detect actual `_models.<i>` indices from tensor keys (authoritative over JSON array order!).
        let has_key = |prefix: &str| component.tensors.iter().any(|t| t.key.starts_with(prefix));
        if !component.tensors.is_empty() {
            cfg.x2_model_index = None;
            cfg.x4_model_index = None;
            for idx in 0..4 {
                let p = format!("_models.{idx}.");
                if !has_key(&p) {
                    continue;
                }
                if has_key(&format!("{p}x2_branch.")) {
                    cfg.x2_model_index = Some(idx);
                } else {
                    cfg.x4_model_index = Some(idx);
                }
            }
        }
        Ok(cfg)
    }
}

#[derive(Debug, Clone)]
struct LuConv3d {
    conv: Conv3d,
    temporal_pad: usize,
}

impl LuConv3d {
    fn load(w: &WeightLoader, name: &str, in_c: usize, out_c: usize, kernel: usize) -> strassen::Result<Self> {
        let p = kernel / 2;
        let cfg = Conv3dConfig::symmetric(in_c, out_c, (kernel, kernel, kernel), (0, p, p))
            .with_bias(true);
        Ok(Self {
            conv: w.conv3d(name, cfg)?,
            temporal_pad: p,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let padded = replicate_pad_time_5d(ctx, x, self.temporal_pad, self.temporal_pad)?;
        run_conv3d_cast(ctx, &self.conv, &padded)
    }
}

#[derive(Debug, Clone)]
struct LuModulatedNorm {
    norm: KvaeRmsNorm5d,
    conv_y: Conv3d,
    conv_b: Conv3d,
}

impl LuModulatedNorm {
    fn load(w: &WeightLoader, channels: usize, zq_channels: usize) -> strassen::Result<Self> {
        let cfg = Conv3dConfig::symmetric(zq_channels, channels, (1, 1, 1), (0, 0, 0)).with_bias(true);
        Ok(Self {
            norm: KvaeRmsNorm5d::load(&w.pp("norm"), channels)?,
            conv_y: w.conv3d("conv_y", cfg)?,
            conv_b: w.conv3d("conv_b", cfg)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor, zq: &Tensor) -> strassen::Result<Tensor> {
        let zq_up = interpolate_nearest_5d(ctx, zq, x.dim(2)?, x.dim(3)?, x.dim(4)?)?;
        let normed = self.norm.forward(ctx, x)?;
        let y = run_conv3d_cast(ctx, &self.conv_y, &zq_up)?;
        let b = run_conv3d_cast(ctx, &self.conv_b, &zq_up)?;
        let mut out = nn::mul(ctx, &normed, &y)?;
        nn::add_in_place(ctx, &mut out, &b)?;
        Ok(out)
    }
}

#[derive(Debug, Clone)]
struct LuResBlock {
    norm1: LuModulatedNorm,
    conv1: LuConv3d,
    norm2: LuModulatedNorm,
    conv2: LuConv3d,
    shortcut: Option<Conv3d>,
}

impl LuResBlock {
    fn load(w: &WeightLoader, in_c: usize, out_c: usize, zq_c: usize) -> strassen::Result<Self> {
        let shortcut = if in_c != out_c {
            let cfg = Conv3dConfig::symmetric(in_c, out_c, (1, 1, 1), (0, 0, 0)).with_bias(true);
            Some(w.conv3d("shortcut", cfg)?)
        } else {
            None
        };
        Ok(Self {
            norm1: LuModulatedNorm::load(&w.pp("norm1"), in_c, zq_c)?,
            conv1: LuConv3d::load(w, "conv1", in_c, out_c, 3)?,
            norm2: LuModulatedNorm::load(&w.pp("norm2"), out_c, zq_c)?,
            conv2: LuConv3d::load(w, "conv2", out_c, out_c, 3)?,
            shortcut,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor, zq: &Tensor) -> strassen::Result<Tensor> {
        let h = self.norm1.forward(ctx, x, zq)?;
        let h = nn::silu(ctx, &h)?;
        let h = self.conv1.forward(ctx, &h)?;
        let h = self.norm2.forward(ctx, &h, zq)?;
        let h = nn::silu(ctx, &h)?;
        let mut out = self.conv2.forward(ctx, &h)?;
        let res = match &self.shortcut {
            Some(sc) => run_conv3d_cast(ctx, sc, x)?,
            None => x.clone(),
        };
        nn::add_in_place(ctx, &mut out, &res)?;
        Ok(out)
    }
}

#[derive(Debug, Clone)]
struct LuUpsample2x {
    spatial_conv: Conv3d,
    linear: Conv3d,
}

impl LuUpsample2x {
    fn load(w: &WeightLoader, channels: usize) -> strassen::Result<Self> {
        let sp = Conv3dConfig::symmetric(channels, channels, (1, 3, 3), (0, 1, 1)).with_bias(true);
        let lin = Conv3dConfig::symmetric(channels, channels, (1, 1, 1), (0, 0, 0)).with_bias(true);
        Ok(Self {
            spatial_conv: w.conv3d("spatial_conv", sp)?,
            linear: w.conv3d("linear", lin)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor, do_nearest: bool) -> strassen::Result<Tensor> {
        let h = if do_nearest {
            interpolate_nearest_5d(ctx, x, x.dim(2)?, x.dim(3)? * 2, x.dim(4)? * 2)?
        } else {
            x.contiguous(ctx)?
        };
        let mut sp = run_conv3d_cast(ctx, &self.spatial_conv, &h)?;
        nn::add_in_place(ctx, &mut sp, &h)?;
        run_conv3d_cast(ctx, &self.linear, &sp)
    }
}

#[derive(Debug, Clone)]
struct LuOutputHead {
    norm: LuModulatedNorm,
    conv: LuConv3d,
}

impl LuOutputHead {
    fn load(w: &WeightLoader, in_c: usize, out_c: usize, zq_c: usize) -> strassen::Result<Self> {
        Ok(Self {
            norm: LuModulatedNorm::load(&w.pp("norm"), in_c, zq_c)?,
            conv: LuConv3d::load(w, "conv", in_c, out_c, 3)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor, zq: &Tensor) -> strassen::Result<Tensor> {
        let h = self.norm.forward(ctx, x, zq)?;
        let h = nn::silu(ctx, &h)?;
        self.conv.forward(ctx, &h)
    }
}

#[derive(Debug, Clone)]
struct LuX2Model {
    mid_input_proj: LuConv3d,
    adapter: Vec<LuResBlock>,
    finisher: LuUpsample2x,
    mid_blocks: Vec<LuResBlock>,
    upsample: LuUpsample2x,
    blocks: Vec<LuResBlock>,
    output_proj: LuOutputHead,
}

impl LuX2Model {
    fn load(w: &WeightLoader, cfg: &Kandinsky6SRLatentUpscalerConfig) -> strassen::Result<Self> {
        let [w1, w2, w3] = cfg.stage_channels;
        let ic = cfg.in_channels;
        let mid_input_proj = LuConv3d::load(&w.pp("mid_input_proj"), "0", ic, w1, 3)?;
        let xb = w.pp("x2_branch");
        let mut adapter = Vec::with_capacity(cfg.num_x2_adapter_blocks);
        for i in 0..cfg.num_x2_adapter_blocks {
            adapter.push(LuResBlock::load(&xb.pp("adapter").pp(i.to_string()), w1, w1, ic)?);
        }
        let finisher = LuUpsample2x::load(&xb.pp("finisher"), w1)?;
        let mut mid_blocks = Vec::with_capacity(cfg.num_mid_blocks);
        for i in 0..cfg.num_mid_blocks {
            let in_c = if i == 0 { w1 } else { w2 };
            mid_blocks.push(LuResBlock::load(
                &xb.pp("mid_blocks").pp(i.to_string()),
                in_c,
                w2,
                ic,
            )?);
        }
        let upsample = LuUpsample2x::load(&xb.pp("upsample"), w2)?;
        let mut blocks = Vec::with_capacity(cfg.num_post_blocks);
        for i in 0..cfg.num_post_blocks {
            let in_c = if i == 0 { w2 } else { w3 };
            blocks.push(LuResBlock::load(&xb.pp("blocks").pp(i.to_string()), in_c, w3, ic)?);
        }
        let output_proj = LuOutputHead::load(&xb.pp("output_proj"), w3, ic, ic)?;
        Ok(Self {
            mid_input_proj,
            adapter,
            finisher,
            mid_blocks,
            upsample,
            blocks,
            output_proj,
        })
    }

    fn forward(&self, ctx: &StepCtx, latents: &Tensor) -> strassen::Result<Tensor> {
        let zq = nn::to_dtype(ctx, latents, DType::Bf16)?;
        let mut h = self.mid_input_proj.forward(ctx, &zq)?;
        for blk in &self.adapter {
            h = blk.forward(ctx, &h, &zq)?;
        }
        h = self.finisher.forward(ctx, &h, false)?;
        for blk in &self.mid_blocks {
            h = blk.forward(ctx, &h, &zq)?;
        }
        h = self.upsample.forward(ctx, &h, true)?;
        for blk in &self.blocks {
            h = blk.forward(ctx, &h, &zq)?;
        }
        self.output_proj.forward(ctx, &h, &zq)
    }
}

#[derive(Debug, Clone)]
struct LuX4Model {
    input_proj: LuConv3d,
    pre_blocks: Vec<LuResBlock>,
    upsample_1: LuUpsample2x,
    mid_blocks: Vec<LuResBlock>,
    upsample_2: LuUpsample2x,
    post_blocks: Vec<LuResBlock>,
    output_proj: LuOutputHead,
}

impl LuX4Model {
    fn load(w: &WeightLoader, cfg: &Kandinsky6SRLatentUpscalerConfig) -> strassen::Result<Self> {
        let [w1, w2, w3] = cfg.stage_channels;
        let ic = cfg.in_channels;
        let input_proj = LuConv3d::load(&w.pp("input_proj"), "0", ic, w1, 3)?;
        let mut pre_blocks = Vec::with_capacity(cfg.num_pre_blocks);
        for i in 0..cfg.num_pre_blocks {
            pre_blocks.push(LuResBlock::load(
                &w.pp("pre_blocks").pp(i.to_string()),
                w1,
                w1,
                ic,
            )?);
        }
        let upsample_1 = LuUpsample2x::load(&w.pp("upsample_1"), w1)?;
        let mut mid_blocks = Vec::with_capacity(cfg.num_mid_blocks);
        for i in 0..cfg.num_mid_blocks {
            let in_c = if i == 0 { w1 } else { w2 };
            mid_blocks.push(LuResBlock::load(
                &w.pp("mid_blocks").pp(i.to_string()),
                in_c,
                w2,
                ic,
            )?);
        }
        let upsample_2 = LuUpsample2x::load(&w.pp("upsample_2"), w2)?;
        let mut post_blocks = Vec::with_capacity(cfg.num_post_blocks);
        for i in 0..cfg.num_post_blocks {
            let in_c = if i == 0 { w2 } else { w3 };
            post_blocks.push(LuResBlock::load(
                &w.pp("post_blocks").pp(i.to_string()),
                in_c,
                w3,
                ic,
            )?);
        }
        let output_proj = LuOutputHead::load(&w.pp("output_proj"), w3, ic, ic)?;
        Ok(Self {
            input_proj,
            pre_blocks,
            upsample_1,
            mid_blocks,
            upsample_2,
            post_blocks,
            output_proj,
        })
    }

    fn forward(&self, ctx: &StepCtx, latents: &Tensor) -> strassen::Result<Tensor> {
        let zq = nn::to_dtype(ctx, latents, DType::Bf16)?;
        let mut h = self.input_proj.forward(ctx, &zq)?;
        for blk in &self.pre_blocks {
            h = blk.forward(ctx, &h, &zq)?;
        }
        h = self.upsample_1.forward(ctx, &h, true)?;
        for blk in &self.mid_blocks {
            h = blk.forward(ctx, &h, &zq)?;
        }
        h = self.upsample_2.forward(ctx, &h, true)?;
        for blk in &self.post_blocks {
            h = blk.forward(ctx, &h, &zq)?;
        }
        self.output_proj.forward(ctx, &h, &zq)
    }
}

/// Bank of 2× and 4× K-VAE latent upscalers (`Kandinsky6SRLatentUpscalerBank`).
#[derive(Debug, Clone)]
pub struct Kandinsky6SRLatentUpscalerBank {
    x2: Option<LuX2Model>,
    x4: Option<LuX4Model>,
}

impl Kandinsky6SRLatentUpscalerBank {
    /// Load only the active inference paths (`x2` branch for `scale=2`, `x4` backbone for `scale=4`).
    pub fn load_for_scale(
        cfg: &Kandinsky6SRLatentUpscalerConfig,
        w: &WeightLoader,
        tiling_scale: usize,
    ) -> Result<Self> {
        let x2 = if tiling_scale == 2
            && let Some(idx) = cfg.x2_model_index
        {
            Some(LuX2Model::load(&w.pp("_models").pp(idx.to_string()), cfg)?)
        } else {
            None
        };
        let x4 = if tiling_scale == 4
            && let Some(idx) = cfg.x4_model_index
        {
            Some(LuX4Model::load(&w.pp("_models").pp(idx.to_string()), cfg)?)
        } else {
            None
        };
        Ok(Self { x2, x4 })
    }

    pub fn supports_scale(&self, scale: usize) -> bool {
        match scale {
            2 => self.x2.is_some(),
            4 => self.x4.is_some(),
            _ => false,
        }
    }

    pub fn forward(&self, ctx: &StepCtx, latents: &Tensor, scale: usize) -> Result<Tensor> {
        let out = match scale {
            2 => self
                .x2
                .as_ref()
                .ok_or_else(|| Kandinsky6Error::Config("x2 latent upscaler not loaded".into()))?
                .forward(ctx, latents)?,
            4 => self
                .x4
                .as_ref()
                .ok_or_else(|| Kandinsky6Error::Config("x4 latent upscaler not loaded".into()))?
                .forward(ctx, latents)?,
            other => {
                return Err(Kandinsky6Error::Config(format!(
                    "unsupported latent upscaler scale {other} (expected 2 or 4)"
                )));
            }
        };
        Ok(nn::to_dtype(ctx, &out, DType::F32)?)
    }
}

// ============================================================================
// Kandinsky6SRPipeline (2 / 2.25 / 4x Tiled Video Super-Resolution)
// ============================================================================

/// Parameters for [`Kandinsky6SRPipeline::upscale`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Kandinsky6SRParams {
    /// Total spatial upscale: `2.0`, `2.25` (1.125× pre-upscale + 2× path), or `4.0`.
    pub resolution_scale: f64,
    /// Denoising steps per tile (`2` for distilled VSR 2.0).
    pub num_inference_steps: usize,
    /// Variance-preserving Gaussian noise mixed into low-resolution latents (`0.7`).
    pub lq_noise_scale: f64,
    /// Minimum overlap fraction between neighboring tiles (`0.2`).
    pub min_overlap: f64,
    /// Deterministic RNG seed.
    pub seed: u64,
}

impl Default for Kandinsky6SRParams {
    fn default() -> Self {
        Self {
            resolution_scale: KANDINSKY6_SR_DEFAULT_SCALE,
            num_inference_steps: KANDINSKY6_SR_DEFAULT_STEPS,
            lq_noise_scale: KANDINSKY6_SR_DEFAULT_LQ_NOISE_SCALE,
            min_overlap: KANDINSKY6_SR_DEFAULT_MIN_OVERLAP,
            seed: 1137,
        }
    }
}

/// Output of [`Kandinsky6SRPipeline::upscale`].
#[derive(Debug, Clone)]
pub struct Kandinsky6SROutput {
    pub video_rgb8: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub tile_count: usize,
}

/// Exact port of `pipeline_kandinsky6_sr.py::_tile_positions`.
pub fn sr_tile_positions(length: usize, tile: usize, min_overlap: f64, snap: usize) -> Vec<usize> {
    if tile >= length {
        return vec![0];
    }
    let span = (length - tile) / snap;
    let max_stride = (((tile as f64) * (1.0 - min_overlap) / (snap as f64)).floor() as usize).max(1);
    let count = span.div_ceil(max_stride) + 1;
    (0..count)
        .map(|index| {
            let pos = ((index * span) as f64 / ((count - 1) as f64)).round() as usize;
            pos * snap
        })
        .collect()
}

/// Exact port of `pipeline_kandinsky6_sr.py::_hann_window_2d`:
/// `torch.hann_window(n + 2)[1:-1]` along height and width so borders remain strictly positive.
pub fn sr_hann_window_2d(height: usize, width: usize) -> Vec<f32> {
    let hann1d = |n: usize| -> Vec<f32> {
        let m = (n + 2) as f64;
        (1..=n)
            .map(|i| {
                let phase = std::f64::consts::PI * (i as f64) / m;
                let s = phase.sin();
                (s * s) as f32
            })
            .collect()
    };
    let wy = hann1d(height);
    let wx = hann1d(width);
    let mut out = Vec::with_capacity(height * width);
    for &y in &wy {
        for &x in &wx {
            out.push(y * x);
        }
    }
    out
}

/// Select the trained tile `(height, width)` whose aspect ratio is closest to `width / height`.
pub fn select_sr_tile_size(tile_sizes: &[(u32, u32)], width: u32, height: u32) -> (usize, usize) {
    let target = f64::from(width.max(1)) / f64::from(height.max(1));
    let (bh, bw) = tile_sizes
        .iter()
        .copied()
        .min_by(|&(h1, w1), &(h2, w2)| {
            let d1 = (f64::from(w1) / f64::from(h1) - target).abs();
            let d2 = (f64::from(w2) / f64::from(h2) - target).abs();
            d1.total_cmp(&d2)
        })
        .unwrap_or((512, 512));
    (bh as usize, bw as usize)
}

/// Bilinear resize a 5D `[1, 3, T, H, W]` video tensor along `(H, W)`.
fn bilinear_resize_video_5d(
    ctx: &StepCtx,
    video: &Tensor,
    target_h: usize,
    target_w: usize,
) -> strassen::Result<Tensor> {
    let (b, c, t, h, w) = (
        video.dim(0)?,
        video.dim(1)?,
        video.dim(2)?,
        video.dim(3)?,
        video.dim(4)?,
    );
    if h == target_h && w == target_w {
        return video.contiguous(ctx);
    }
    let frames = video
        .permute(&[0, 2, 1, 3, 4])?
        .contiguous(ctx)?
        .view([b * t, c, h, w])?;
    let resized = nn::interpolate_2d_bilinear(ctx, &frames, target_h, target_w, false)?;
    resized
        .view([b, t, c, target_h, target_w])?
        .permute(&[0, 2, 1, 3, 4])?
        .contiguous(ctx)
}

/// End-to-end Kandinsky 6.0 VSR 2.0 super-resolution pipeline (`Kandinsky6SRPipeline`).
pub struct Kandinsky6SRPipeline {
    pub transformer: Kandinsky6SRTransformer3DModel,
    pub vae: Kandinsky6SRVAE,
    pub latent_upscaler: Option<Kandinsky6SRLatentUpscalerBank>,
    yield_gate: Option<Arc<StepYieldGate>>,
}

impl Kandinsky6SRPipeline {
    pub fn new(
        transformer: Kandinsky6SRTransformer3DModel,
        vae: Kandinsky6SRVAE,
        latent_upscaler: Option<Kandinsky6SRLatentUpscalerBank>,
    ) -> Self {
        Self {
            transformer,
            vae,
            latent_upscaler,
            yield_gate: None,
        }
    }

    /// Attach a cooperative Tier 2 [`StepYieldGate`] (`xs-262`) checked lock-free between denoise
    /// steps so an interactive request can pause and reclaim VSR transformer VMM weight slabs
    /// without losing latent progress.
    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }

    /// Replace or clear the attached [`StepYieldGate`] on this pipeline.
    pub fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    /// Return the pipeline-level [`StepYieldGate`], if attached.
    pub fn yield_gate(&self) -> Option<&Arc<StepYieldGate>> {
        self.yield_gate.as_ref()
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.transformer.set_hw_budget(hw_budget);
    }

    pub fn set_cancel_token(&self, token: Arc<AtomicBool>) {
        self.transformer.set_cancel_token(token);
    }

    pub fn drain_ephemeral(&mut self) {
        self.transformer.drain_ephemeral();
    }

    /// Super-resolve a `[1, 3, T, H, W]` video in `[-1, 1]` (`T = 1 + k * 4`), returning RGB8 frames
    /// and emitting per-step progress `on_step(completed_steps, total_steps)`.
    pub fn upscale<F>(
        &mut self,
        ctx: &mut StepCtx,
        video_ncthw: &Tensor,
        params: &Kandinsky6SRParams,
        mut on_step: F,
    ) -> Result<Kandinsky6SROutput>
    where
        F: FnMut(usize, usize),
    {
        if video_ncthw.ndim() != 5 || video_ncthw.dim(0)? != 1 || video_ncthw.dim(1)? != 3 {
            return Err(Kandinsky6Error::Config(format!(
                "Kandinsky6SRPipeline expects [1, 3, T, H, W] video, got {:?}",
                video_ncthw.shape()
            )));
        }
        let raw_h = video_ncthw.dim(3)?;
        let raw_w = video_ncthw.dim(4)?;
        let snap = self.vae.config().spatial_compression_ratio();
        let t_stride = self.vae.config().temporal_compression_ratio;
        let num_frames = video_ncthw.dim(2)?;
        if num_frames == 0 || (num_frames - 1) % t_stride != 0 {
            return Err(Kandinsky6Error::Config(format!(
                "Kandinsky6SRPipeline requires `1 + k * {t_stride}` frames, got {num_frames}"
            )));
        }

        // 1. Resolve output geometry and enforce bounded host accumulator cap BEFORE any GPU/host alloc.
        let (tiling_scale, work_h, work_w, out_h, out_w) =
            resolve_sr_output_geometry(raw_w, raw_h, params.resolution_scale, snap)?;
        let out_hw = out_h.checked_mul(out_w).ok_or_else(|| {
            Kandinsky6Error::Config("Kandinsky6SRPipeline output frame size overflow".into())
        })?;
        let out_thw = num_frames.checked_mul(out_hw).ok_or_else(|| {
            Kandinsky6Error::Config("Kandinsky6SRPipeline output video element count overflow".into())
        })?;
        let acc_elems = out_thw.checked_mul(3).ok_or_else(|| {
            Kandinsky6Error::Config(
                "Kandinsky6SRPipeline output accumulator element count overflow".into(),
            )
        })?;
        let acc_bytes = acc_elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                Kandinsky6Error::Config(
                    "Kandinsky6SRPipeline output accumulator byte size overflow".into(),
                )
            })?;
        if acc_bytes > KANDINSKY6_SR_MAX_WINDOW_ACC_BYTES {
            return Err(Kandinsky6Error::Config(format!(
                "Kandinsky6SRPipeline output accumulator ({acc_bytes} bytes for {num_frames} frames at {out_w}x{out_h}) exceeds bounded limit of {KANDINSKY6_SR_MAX_WINDOW_ACC_BYTES} bytes; split into smaller temporal windows"
            )));
        }

        if params.num_inference_steps < 1 {
            return Err(Kandinsky6Error::Config(
                "`num_inference_steps` must be >= 1".into(),
            ));
        }
        if !params.lq_noise_scale.is_finite()
            || params.lq_noise_scale <= 0.0
            || params.lq_noise_scale > 1.0
        {
            return Err(Kandinsky6Error::Config(format!(
                "`lq_noise_scale` ({}) must be in (0, 1]",
                params.lq_noise_scale
            )));
        }
        if !params.min_overlap.is_finite() || params.min_overlap < 0.0 || params.min_overlap >= 1.0
        {
            return Err(Kandinsky6Error::Config(format!(
                "`min_overlap` ({}) must be in [0, 1)",
                params.min_overlap
            )));
        }

        let video = bilinear_resize_video_5d(ctx, video_ncthw, work_h, work_w)?;

        // 2. Build overlapping spatial tile grid at the input resolution.
        let cfg = self.transformer.config().clone();
        let (base_h, base_w) = select_sr_tile_size(&cfg.tile_sizes, work_w as u32, work_h as u32);
        if !base_h.is_multiple_of(snap * tiling_scale) || !base_w.is_multiple_of(snap * tiling_scale)
        {
            return Err(Kandinsky6Error::Config(format!(
                "SR tile size ({base_h}, {base_w}) must be divisible by {}",
                snap * tiling_scale
            )));
        }
        let tile_h = base_h / tiling_scale;
        let tile_w = base_w / tiling_scale;
        if work_h < tile_h || work_w < tile_w {
            return Err(Kandinsky6Error::Config(format!(
                "video ({work_h}x{work_w}) must be at least {tile_h}x{tile_w} for scale {}",
                params.resolution_scale
            )));
        }
        let tops = sr_tile_positions(work_h, tile_h, params.min_overlap, snap);
        let lefts = sr_tile_positions(work_w, tile_w, params.min_overlap, snap);
        let mut tile_grid: Vec<(usize, usize)> = Vec::with_capacity(tops.len() * lefts.len());
        for &top in &tops {
            for &left in &lefts {
                tile_grid.push((top, left));
            }
        }

        // 3. Build low-resolution latent tiles at `(base_h / snap, base_w / snap)`.
        if ctx.is_cancelled() {
            return Err(Kandinsky6Error::Strassen(strassen::Error::Cancelled));
        }
        let use_lu = self
            .latent_upscaler
            .as_ref()
            .is_some_and(|lu| lu.supports_scale(tiling_scale));
        let mut lq_tiles: Vec<Tensor> = Vec::with_capacity(tile_grid.len());
        if use_lu {
            let full_latents = self.vae.encode_video(ctx, &video)?;
            let lu = self.latent_upscaler.as_ref().unwrap();
            for &(top, left) in &tile_grid {
                if ctx.is_cancelled() {
                    return Err(Kandinsky6Error::Strassen(strassen::Error::Cancelled));
                }
                let tile_lat = full_latents
                    .narrow(3, top / snap, tile_h / snap)?
                    .narrow(4, left / snap, tile_w / snap)?
                    .contiguous(ctx)?;
                lq_tiles.push(lu.forward(ctx, &tile_lat, tiling_scale)?);
            }
        } else {
            for &(top, left) in &tile_grid {
                if ctx.is_cancelled() {
                    return Err(Kandinsky6Error::Strassen(strassen::Error::Cancelled));
                }
                let pixel_tile = video
                    .narrow(3, top, tile_h)?
                    .narrow(4, left, tile_w)?
                    .contiguous(ctx)?;
                let up_pixel = bilinear_resize_video_5d(ctx, &pixel_tile, base_h, base_w)?;
                lq_tiles.push(self.vae.encode_video(ctx, &up_pixel)?);
            }
        }

        // 4. Denoise every tile and Hann-blend decoded pixels into the bounded output canvas.
        let mut video_acc = vec![0.0f32; acc_elems];
        let mut weight_acc = vec![0.0f32; out_hw];
        let window = sr_hann_window_2d(base_h, base_w);
        for &(top, left) in &tile_grid {
            let ot = top * tiling_scale;
            let ol = left * tiling_scale;
            for y in 0..base_h {
                for x in 0..base_w {
                    weight_acc[(ot + y) * out_w + (ol + x)] += window[y * base_w + x];
                }
            }
        }

        let steps = params.num_inference_steps;
        let total_steps = tile_grid.len() * steps;
        let mut completed_steps = 0usize;
        let lq_s = params.lq_noise_scale as f32;
        let lq_signal = (1.0 - params.lq_noise_scale * params.lq_noise_scale).sqrt() as f32;

        let t_lat = lq_tiles[0].dim(2)?;
        let h_lat = lq_tiles[0].dim(3)?;
        let w_lat = lq_tiles[0].dim(4)?;
        let c_lat = cfg.in_visual_dim;
        let (rope_cos, rope_sin) =
            compute_video_3d_rope_f32(t_lat, h_lat, w_lat, cfg.axes_dims, cfg.scale_factor, 0)?;

        let piflow_sampler = PiflowSampler {
            shift: cfg.shift,
            ..PiflowSampler::default_kandinsky6()
        };
        let euler_sampler = FlowMatchEulerSampler {
            shift: cfg.shift,
            ..FlowMatchEulerSampler::default_kandinsky6()
        };

        let active_yield_gate = self.yield_gate.clone();
        let _yield_loop_guard = active_yield_gate.as_ref().map(|g| g.enter_loop());
        let cancel_token = Arc::clone(ctx.cancel_token());
        self.transformer.set_cancel_token(Arc::clone(&cancel_token));

        for (tile_idx, lq_ncthw) in lq_tiles.iter().enumerate() {
            if ctx.is_cancelled() {
                self.transformer.drain_ephemeral();
                return Err(Kandinsky6Error::Strassen(strassen::Error::Cancelled));
            }
            let lq_thwc = lq_ncthw.permute(&[0, 2, 3, 4, 1])?.contiguous(ctx)?;
            let lq_host = ctx.to_host_f32(&lq_thwc)?;
            let noise = seeded_gaussian_f32(params.seed.wrapping_add(tile_idx as u64), lq_host.len());
            let mut latents: Vec<f32> = lq_host
                .iter()
                .zip(noise.iter())
                .map(|(&lq, &n)| lq_signal * lq + lq_s * n)
                .collect();

            if let Some(n_grid) = cfg.piflow_n_grid {
                let segments = piflow_sampler.segments(steps)?;
                for seg in &segments {
                    if ctx.is_cancelled() {
                        self.transformer.drain_ephemeral();
                        return Err(Kandinsky6Error::Strassen(strassen::Error::Cancelled));
                    }
                    let cond_in = crate::pipeline::build_visual_cond_input(
                        &latents,
                        t_lat,
                        h_lat,
                        w_lat,
                        c_lat,
                        0,
                        cfg.visual_cond,
                    );
                    let (u_grid, _shape) = self.transformer.forward_f32(
                        &cond_in,
                        [1, t_lat, h_lat, w_lat, cfg.visual_input_channels()],
                        &[seg.dit_timestep],
                        (&rope_cos, &rope_sin),
                    )?;
                    piflow_sampler.step_segment(&mut latents, &u_grid, n_grid, seg)?;
                    completed_steps += 1;
                    on_step(completed_steps, total_steps);
                    if let Some(ref gate) = active_yield_gate
                        && completed_steps < total_steps
                    {
                        gate.maybe_yield_at_step_boundary_with(
                            completed_steps - 1,
                            Some(&cancel_token),
                            &mut self.transformer,
                            |transformer| {
                                transformer.engine().sync_compute()?;
                                transformer.drain_ephemeral();
                                Ok(0)
                            },
                            |_transformer| Ok(()),
                        )?;
                    }
                }
            } else {
                let sigmas = euler_sampler.sigmas(steps);
                for s_idx in 0..steps {
                    if ctx.is_cancelled() {
                        self.transformer.drain_ephemeral();
                        return Err(Kandinsky6Error::Strassen(strassen::Error::Cancelled));
                    }
                    let ts = euler_sampler.timestep_from_sigma(sigmas[s_idx]);
                    let cond_in = crate::pipeline::build_visual_cond_input(
                        &latents,
                        t_lat,
                        h_lat,
                        w_lat,
                        c_lat,
                        0,
                        cfg.visual_cond,
                    );
                    let (vel, _shape) = self.transformer.forward_f32(
                        &cond_in,
                        [1, t_lat, h_lat, w_lat, cfg.visual_input_channels()],
                        &[ts],
                        (&rope_cos, &rope_sin),
                    )?;
                    FlowMatchEulerSampler::step_in_place(
                        &mut latents,
                        &vel,
                        sigmas[s_idx],
                        sigmas[s_idx + 1],
                    )?;
                    completed_steps += 1;
                    on_step(completed_steps, total_steps);
                    if let Some(ref gate) = active_yield_gate
                        && completed_steps < total_steps
                    {
                        gate.maybe_yield_at_step_boundary_with(
                            completed_steps - 1,
                            Some(&cancel_token),
                            &mut self.transformer,
                            |transformer| {
                                transformer.engine().sync_compute()?;
                                transformer.drain_ephemeral();
                                Ok(0)
                            },
                            |_transformer| Ok(()),
                        )?;
                    }
                }
            }

            self.transformer.drain_ephemeral();
            let lat_thwc = ctx.from_host_f32(&latents, [1, t_lat, h_lat, w_lat, c_lat])?;
            let lat_ncthw = lat_thwc.permute(&[0, 4, 1, 2, 3])?.contiguous(ctx)?;
            let dec = self.vae.decode_latents(ctx, &lat_ncthw)?;
            let dec_f32 = ctx.to_host_f32(&dec)?;
            let (top, left) = tile_grid[tile_idx];
            let ot = top * tiling_scale;
            let ol = left * tiling_scale;
            let tile_hw = base_h * base_w;
            let tile_thw = num_frames * tile_hw;
            for ch in 0..3 {
                for ti in 0..num_frames {
                    let src_base = ch * tile_thw + ti * tile_hw;
                    let dst_base = ch * out_thw + ti * out_hw;
                    for y in 0..base_h {
                        for x in 0..base_w {
                            let w_val = window[y * base_w + x];
                            video_acc[dst_base + (ot + y) * out_w + (ol + x)] +=
                                dec_f32[src_base + y * base_w + x] * w_val;
                        }
                    }
                }
            }
        }
        drop(_yield_loop_guard);

        for ch in 0..3 {
            for ti in 0..num_frames {
                let base = ch * out_thw + ti * out_hw;
                for px in 0..out_hw {
                    let w_sum = weight_acc[px].max(1e-8);
                    video_acc[base + px] = (video_acc[base + px] / w_sum).clamp(-1.0, 1.0);
                }
            }
        }
        let video_rgb8 = video_ncthw_f32_to_rgb8(&video_acc, num_frames, out_h, out_w);
        Ok(Kandinsky6SROutput {
            video_rgb8,
            width: out_w as u32,
            height: out_h as u32,
            num_frames: num_frames as u32,
            tile_count: tile_grid.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strassen::engine::Engine;
    use strassen::exec::{
        ExecTarget, compile_plan_ladder_prepared, verify_schedule,
    };
    use strassen::{QuantLane, SmArch};

    #[test]
    fn canonical_vsr2_manifest_counts_and_tile_helpers() {
        let cfg = Kandinsky6SRConfig::canonical_vsr2_distill();
        cfg.validate().unwrap();
        assert_eq!(cfg.expected_tensors().len(), KANDINSKY6_SR_TRANSFORMER_TENSOR_COUNT);
        assert_eq!(cfg.visual_input_channels(), 129);
        assert_eq!(cfg.piflow_n_grid, Some(10));

        let manifest = Kandinsky6SRTransformer3DModel::manifest_for(&cfg).unwrap();
        assert_eq!(manifest.weights.len(), KANDINSKY6_SR_TRANSFORMER_TENSOR_COUNT);

        let vae = Kandinsky6SRVAE::load(&Kandinsky6SRVaeConfig::canonical(), WeightLoader::manifest())
            .unwrap();
        assert_eq!(vae.manifest().weights.len(), KANDINSKY6_SR_VAE_TENSOR_COUNT);

        // Tile grid & Hann window verification.
        assert_eq!(sr_tile_positions(480, 256, 0.2, 16), vec![0, 112, 224]);
        assert_eq!(select_sr_tile_size(&cfg.tile_sizes, 864, 480), (512, 768));
        assert_eq!(select_sr_tile_size(&cfg.tile_sizes, 480, 864), (768, 512));
        let win = sr_hann_window_2d(8, 8);
        assert_eq!(win.len(), 64);
        assert!(win.iter().all(|&v| v > 0.0 && v <= 1.0));
    }

    #[test]
    fn tiny_vsr_end_to_end_2step_piflow_on_cpu() {
        let engine = Engine::cpu(SmArch::Sm90);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();
        let dit_cfg = Kandinsky6SRConfig::tiny_for_test(true);
        let dit = Kandinsky6SRTransformer3DModel::synthetic(
            Arc::clone(&engine),
            dit_cfg,
            71,
            DType::Bf16,
            false,
        )
        .unwrap();
        let vae_cfg = Kandinsky6SRVaeConfig::tiny_for_test();
        let vae = Kandinsky6SRVAE::load(
            &vae_cfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 73),
        )
        .unwrap();
        let mut pipe = Kandinsky6SRPipeline::new(dit, vae, None);
        // 5 frames (`1 + 1*4`), 16x16 -> 2x upscale -> 32x32!
        let video = ctx
            .from_host_f32(&vec![0.1f32; 3 * 5 * 16 * 16], [1, 3, 5, 16, 16])
            .unwrap();
        let mut steps_seen = Vec::new();
        let out = pipe
            .upscale(
                &mut ctx,
                &video,
                &Kandinsky6SRParams {
                    resolution_scale: 2.0,
                    num_inference_steps: 2,
                    lq_noise_scale: 0.7,
                    min_overlap: 0.2,
                    seed: 1137,
                },
                |done, total| steps_seen.push((done, total)),
            )
            .unwrap();
        assert_eq!((out.width, out.height, out.num_frames), (32, 32, 5));
        assert_eq!(out.video_rgb8.len(), 5 * 32 * 32 * 3);
        assert_eq!(steps_seen, vec![(1, 2), (2, 2)]);
    }

    #[test]
    fn author_sr_dit_sm120_warm_cache_oom_stepdown_and_cancellation() {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = Kandinsky6SRConfig::tiny_for_test(true);
        let mut dit = Kandinsky6SRTransformer3DModel::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            79,
            DType::Bf16,
            false,
        )
        .unwrap();

        // 1. Verify Sm120 CUDA kernel planning & schedule verification.
        let graph =
            record_sr_step_graph(&cfg, 1, 8, DType::Bf16, dit.weight_store().as_ref()).unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 2 * 1024 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 2,
            block_compute_ms_hint: 4.0,
        };
        let ladder =
            compile_plan_ladder_prepared(&graph, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 16))
                .expect("SR DiT must plan cleanly on ExecTarget::Sm120");
        for plan in &ladder.plans {
            verify_schedule(&graph, plan).expect("SR Sm120 schedule must verify");
        }

        // 2. Warm cache hit & 0 B pinned movement across consecutive steps.
        let x = vec![0.1_f32; 2 * 2 * 2 * cfg.visual_input_channels()];
        let (rc, rs) = compute_video_3d_rope_f32(2, 2, 2, cfg.axes_dims, cfg.scale_factor, 0).unwrap();
        let (out1, sh1) = dit
            .forward_f32(&x, [1, 2, 2, 2, cfg.visual_input_channels()], &[800.0], (&rc, &rs))
            .unwrap();
        assert_eq!(sh1, vec![1, 4, 2, 2, 2, cfg.in_visual_dim]);
        assert!(out1.iter().all(|v| v.is_finite()));
        assert_eq!(dit.plan_cache_hits(), 0);
        let allocs_after_cold = dit.backend_stats().total_device_allocations;

        let (out2, _) = dit
            .forward_f32(&x, [1, 2, 2, 2, cfg.visual_input_channels()], &[800.0], (&rc, &rs))
            .unwrap();
        assert_eq!(dit.plan_cache_hits(), 1);
        assert!(dit.backend_stats().warm_prepare_hits >= 1);
        assert_eq!(dit.backend_stats().pinned_bytes_uploaded_last_run, 0);
        assert_eq!(dit.backend_stats().total_device_allocations, allocs_after_cold);
        assert_eq!(out1, out2);

        // 3. OOM step-down via simulated `oom_limit_bytes` produces bit-identical output.
        let cpu_ladder = compile_plan_for(&graph, dit.backend(), &budget).unwrap();
        let full_peak = cpu_ladder.plans[0].peak_total_vram_bytes;
        if let Some(fallback) = cpu_ladder
            .plans
            .iter()
            .skip(1)
            .find(|p| p.residency_mode != ResidencyMode::FullResident && p.peak_total_vram_bytes < full_peak)
        {
            let sin_f32 = sinusoidal_time_embedding_f32(&[800.0], cfg.model_dim);
            let pb_f32 = dit.weight_store().read_weight_f32("pooled_bias").unwrap();
            let ones_d = vec![1.0_f32; cfg.model_dim];
            let ins = BTreeMap::from([
                (graph.inputs[0], encode_f32_slice(&x, DType::Bf16).unwrap()),
                (graph.inputs[1], encode_f32_slice(&sin_f32, DType::Bf16).unwrap()),
                (graph.inputs[2], encode_f32_slice(&pb_f32, DType::Bf16).unwrap()),
                (graph.inputs[3], encode_f32_slice(&ones_d, DType::F32).unwrap()),
                (graph.inputs[4], encode_f32_slice(&rc, DType::F32).unwrap()),
                (graph.inputs[5], encode_f32_slice(&rs, DType::F32).unwrap()),
            ]);
            let weight_src: Arc<dyn WeightByteSource> = dit.weight_store().clone();
            let mut full_be = CudaExecBackend::new(Arc::clone(&engine));
            full_be.bind_weight_source(Arc::clone(&weight_src));
            let (full_out, full_rec) =
                strassen::exec::OomStepDownRunner::run(&graph, &cpu_ladder, &mut full_be, &ins)
                    .unwrap();
            assert_eq!(full_rec.step_downs, 0);

            let mut oom_be = CudaExecBackend::with_config(
                Arc::clone(&engine),
                LiveBackendConfig {
                    enable_cuda_graphs: false,
                    oom_limit_bytes: Some(fallback.peak_total_vram_bytes),
                },
            );
            oom_be.bind_weight_source(weight_src);
            let (oom_out, oom_rec) =
                strassen::exec::OomStepDownRunner::run(&graph, &cpu_ladder, &mut oom_be, &ins)
                    .unwrap();
            assert!(oom_rec.step_downs >= 1);
            assert_ne!(oom_rec.winning_mode, ResidencyMode::FullResident);
            assert_eq!(oom_out.outputs[&graph.outputs[0]], full_out.outputs[&graph.outputs[0]]);
        }

        // 4. Cooperative H2D cancellation.
        let cancel = Arc::new(AtomicBool::new(true));
        dit.drain_ephemeral();
        dit.set_cancel_token(cancel);
        let err = dit
            .forward_f32(&x, [1, 2, 2, 2, cfg.visual_input_channels()], &[800.0], (&rc, &rs))
            .unwrap_err();
        assert!(matches!(err, Kandinsky6Error::Strassen(strassen::Error::Cancelled)));
    }

    #[test]
    fn upscale_step_yield_gate_preserves_bit_identical_output_and_cancels_cleanly() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use strassen::yield_gate::YieldWaitOutcome;

        let engine = Engine::cpu(SmArch::Sm90);
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();
        let dit_cfg = Kandinsky6SRConfig::tiny_for_test(true);
        let dit = Kandinsky6SRTransformer3DModel::synthetic(
            Arc::clone(&engine),
            dit_cfg,
            71,
            DType::Bf16,
            false,
        )
        .unwrap();
        let vae_cfg = Kandinsky6SRVaeConfig::tiny_for_test();
        let vae = Kandinsky6SRVAE::load(
            &vae_cfg,
            WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 73),
        )
        .unwrap();
        let mut pipe = Kandinsky6SRPipeline::new(dit, vae, None);
        let video = ctx
            .from_host_f32(&vec![0.1f32; 3 * 5 * 16 * 16], [1, 3, 5, 16, 16])
            .unwrap();
        let params = Kandinsky6SRParams {
            resolution_scale: 2.0,
            num_inference_steps: 2,
            lq_noise_scale: 0.7,
            min_overlap: 0.2,
            seed: 1137,
        };

        // 1. Baseline unpreempted run.
        let base = pipe.upscale(&mut ctx, &video, &params, |_, _| {}).unwrap();

        // 2. Preempted run between step 0 and step 1 must produce bit-identical RGB frames.
        let gate = StepYieldGate::new_arc();
        pipe.set_yield_gate(Some(Arc::clone(&gate)));
        let steps_seen = Arc::new(AtomicUsize::new(0));
        let mut waiter: Option<std::thread::JoinHandle<YieldWaitOutcome>> = None;
        let yielded = pipe
            .upscale(&mut ctx, &video, &params, |done, _total| {
                steps_seen.fetch_add(1, Ordering::Relaxed);
                if done == 1 {
                    let handle = gate.request_yield();
                    waiter = Some(std::thread::spawn(move || {
                        let outcome = handle.wait_until_yielded();
                        handle.release_yield();
                        outcome
                    }));
                }
            })
            .unwrap();
        let outcome = waiter
            .take()
            .expect("step 1 must spawn yield waiter")
            .join()
            .unwrap();
        assert_eq!(
            outcome,
            YieldWaitOutcome::Yielded {
                step_idx: 0,
                freed_vram_bytes: 0,
            }
        );
        assert_eq!(steps_seen.load(Ordering::Relaxed), 2);
        assert_eq!(gate.stats().yield_count, 1);
        assert_eq!(yielded.video_rgb8, base.video_rgb8);

        // 3. Cancellation while yielded returns `Kandinsky6Error::Strassen(Error::Cancelled)` without running step 2.
        let cancel_gate = StepYieldGate::new_arc();
        pipe.set_yield_gate(Some(Arc::clone(&cancel_gate)));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        ctx.set_cancel(Arc::clone(&cancel_flag));
        let cancel_steps = Arc::new(AtomicUsize::new(0));
        let mut cancel_waiter: Option<std::thread::JoinHandle<YieldWaitOutcome>> = None;
        let res = pipe.upscale(&mut ctx, &video, &params, |done, _total| {
            cancel_steps.fetch_add(1, Ordering::Relaxed);
            if done == 1 {
                let handle = cancel_gate.request_yield();
                let gate_c = Arc::clone(&cancel_gate);
                let flag_c = Arc::clone(&cancel_flag);
                cancel_waiter = Some(std::thread::spawn(move || {
                    let outcome = handle.wait_until_yielded();
                    flag_c.store(true, Ordering::Release);
                    gate_c.cancel();
                    handle.release_yield();
                    outcome
                }));
            }
        });
        assert!(matches!(
            res,
            Err(Kandinsky6Error::Strassen(strassen::Error::Cancelled))
        ));
        let cancel_outcome = cancel_waiter
            .take()
            .expect("step 1 must spawn cancel waiter")
            .join()
            .unwrap();
        assert_eq!(
            cancel_outcome,
            YieldWaitOutcome::Yielded {
                step_idx: 0,
                freed_vram_bytes: 0,
            }
        );
        assert_eq!(cancel_steps.load(Ordering::Relaxed), 1);
    }
}
