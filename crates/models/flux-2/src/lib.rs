//! Complete FLUX.2 flagship DiT topology (`Flux2Transformer2DModel` — `[dev]`, `[klein] 9B`,
//! and `[klein] 4B`), matching `packages/flux-2/flux_2/model.py`, `packages/flux-2/flux_2/quantize.py`,
//! and `crates/tensorfs/families/flux-2.json` 100% accurately.
//!
//! Architecture summary (`FLUX.2 [dev]`):
//! - Hidden dim: `6144` (`48` heads × `128` head_dim), MLP inner dim `18432` (SwiGLU `2 × 18432 = 36864`).
//! - Shared AdaLN-Zero modulation heads: `double_stream_modulation_img` (`36864 × 6144`),
//!   `double_stream_modulation_txt` (`36864 × 6144`), `single_stream_modulation` (`18432 × 6144`).
//! - `8` double-stream blocks (`transformer_blocks.0..7`, 16 tensors each = 128 tensors).
//! - `48` single-stream blocks (`single_transformer_blocks.0..47`, 4 tensors each = 192 tensors).
//! - `11` pinned non-block tensors (embedders, shared modulations, final norm/proj).
//! - Total: `331` transformer tensors.
//! - 4D RoPE axes `[32, 32, 32, 32]` (`theta = 2000.0`), `(t, h, w, l)` IDs with reference
//!   images placed at `t = 10 * (1 + index)`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod runner;

use strassen::graph::BlockGraphSpec;
use strassen::kernels::{BlockKernelOp, QuantLane};
use strassen::models::{
    BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily,
};
use strassen::scheduler::{FlowScheduleKind, build_schedule};
use serde::{Deserialize, Serialize};
use tensorfs::format::Component;

/// Pixels per packed latent token (VAE 8× spatial downsample × 2×2 patchify).
pub const FLUX2_PATCH_PX: u32 = 16;
/// Reference image time step spacing (`packages/flux-2/flux_2/model.py::REFERENCE_TIME`).
pub const FLUX2_REFERENCE_TIME_STEP: u32 = 10;
/// 4D RoPE base frequency (`theta`) and per-axis rotary dimensions `(t, h, w, l)`.
pub const FLUX2_ROPE_THETA: f64 = 2000.0;
pub const FLUX2_ROPE_AXES_DIMS: [usize; 4] = [32, 32, 32, 32];
/// Max prompt token count (`packages/flux-2/flux_2/model.py::MAX_TOKENS`).
pub const FLUX2_MAX_TEXT_TOKENS: u32 = 512;

/// Typed error surface for `flux-2`.
#[derive(Debug, thiserror::Error)]
pub enum Flux2Error {
    #[error("invalid FLUX.2 configuration: {0}")]
    Config(String),
}

/// Crate-wide result alias for `flux-2`.
pub type Result<T> = std::result::Result<T, Flux2Error>;

/// Expected tensor declaration in a FLUX.2 `cozytensors/1` transformer component.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Flux2ExpectedTensor {
    pub key: String,
    pub shape: Vec<u64>,
    pub quantizable: bool,
    pub optional: bool,
}

/// Whether a weight group stays permanently resident or streams per-block via `varena` VMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flux2BlockGroupKind {
    PinnedShared,
    StreamedBlock,
}

/// Logical grouping of FLUX.2 tensors into a `varena` `Region`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Flux2BlockGroup {
    pub name: String,
    pub kind: Flux2BlockGroupKind,
    pub tensor_keys: Vec<String>,
}

/// Per-block kernel capture plan produced by [`Flux2Model::block_kernel_plan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Flux2BlockPlan {
    pub block_index: usize,
    pub name: String,
    pub estimated_ms: f64,
    pub ops: Vec<BlockKernelOp>,
}

/// FLUX.2 model checkpoint variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Flux2Variant {
    /// FLUX.2 [dev]: 32B DiT, Mistral-Small-3.2 (3 layers × 5120 = 15360), embedded guidance.
    Dev,
    /// FLUX.2 [klein] 9B: Qwen3 conditioned, no embedded guidance (Base CFG or 4-step distilled).
    Klein9B,
    /// FLUX.2 [klein] 4B: Qwen3 conditioned, compact hidden width, no embedded guidance.
    Klein4B,
    /// Custom FLUX.2-compatible geometry inferred directly from component config/tensors.
    Custom,
}

/// Exact structural hyperparameters of a `Flux2Transformer2DModel`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Flux2Config {
    pub variant: Flux2Variant,
    pub in_channels: u64,
    pub out_channels: u64,
    pub num_attention_heads: u64,
    pub attention_head_dim: u64,
    pub num_layers: usize,
    pub num_single_layers: usize,
    pub joint_attention_dim: u64,
    pub timestep_embed_dim: u64,
    pub mlp_ratio: u64,
    pub guidance_embeds: bool,
}

impl Flux2Config {
    /// Exact FLUX.2 [dev] configuration matching `crates/tensorfs/families/flux-2.json`.
    pub fn dev() -> Self {
        Self {
            variant: Flux2Variant::Dev,
            in_channels: 128,
            out_channels: 128,
            num_attention_heads: 48,
            attention_head_dim: 128,
            num_layers: 8,
            num_single_layers: 48,
            joint_attention_dim: 15360,
            timestep_embed_dim: 256,
            mlp_ratio: 3,
            guidance_embeds: true,
        }
    }

    /// FLUX.2 [klein] 9B configuration (Qwen3-8B text encoder: 3 layers × 4096 = 12288).
    pub fn klein_9b() -> Self {
        Self {
            variant: Flux2Variant::Klein9B,
            in_channels: 128,
            out_channels: 128,
            num_attention_heads: 32,
            attention_head_dim: 128,
            num_layers: 8,
            num_single_layers: 24,
            joint_attention_dim: 12288,
            timestep_embed_dim: 256,
            mlp_ratio: 3,
            guidance_embeds: false,
        }
    }

    /// FLUX.2 [klein] 4B configuration (Qwen3-4B text encoder: 3 layers × 2560 = 7680).
    pub fn klein_4b() -> Self {
        Self {
            variant: Flux2Variant::Klein4B,
            in_channels: 128,
            out_channels: 128,
            num_attention_heads: 24,
            attention_head_dim: 128,
            num_layers: 5,
            num_single_layers: 20,
            joint_attention_dim: 7680,
            timestep_embed_dim: 256,
            mlp_ratio: 3,
            guidance_embeds: false,
        }
    }

    /// Model hidden dimension (`num_attention_heads * attention_head_dim`, 6144 on [dev]).
    #[inline]
    pub fn hidden_dim(&self) -> u64 {
        self.num_attention_heads * self.attention_head_dim
    }

    /// SwiGLU inner hidden dimension (`hidden_dim * mlp_ratio`, 18432 on [dev]).
    #[inline]
    pub fn ff_inner_dim(&self) -> u64 {
        self.hidden_dim() * self.mlp_ratio
    }

    /// Total number of per-block `CUgraphExec` units (`double + single`, 56 on [dev]).
    #[inline]
    pub fn total_blocks(&self) -> usize {
        self.num_layers + self.num_single_layers
    }

    /// Compare all structural hyperparameters, ignoring the derived `variant` tag.
    fn matches_architecture(&self, other: &Self) -> bool {
        self.in_channels == other.in_channels
            && self.out_channels == other.out_channels
            && self.num_attention_heads == other.num_attention_heads
            && self.attention_head_dim == other.attention_head_dim
            && self.num_layers == other.num_layers
            && self.num_single_layers == other.num_single_layers
            && self.joint_attention_dim == other.joint_attention_dim
            && self.timestep_embed_dim == other.timestep_embed_dim
            && self.mlp_ratio == other.mlp_ratio
            && self.guidance_embeds == other.guidance_embeds
    }

    /// Infer exact `Flux2Config` from a real `tensorfs::format::Component` (reads Diffusers
    /// JSON `config` when present and falls back to exact tensor shapes in the header).
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::dev();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let get_u64 = |key: &str| json.get(key).and_then(serde_json::Value::as_u64);
        let get_bool = |key: &str| json.get(key).and_then(serde_json::Value::as_bool);

        // Count actual double and single blocks present in the component tensors.
        let mut max_double: Option<usize> = None;
        let mut max_single: Option<usize> = None;
        let mut has_guidance = false;
        let mut x_embedder_hidden_dim: Option<u64> = None;
        let mut proj_out_channels: Option<u64> = None;
        for t in &component.tensors {
            if let Some(rest) = t.key.strip_prefix("transformer_blocks.")
                && let Some((idx_str, _)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_double = Some(max_double.map_or(idx, |m| m.max(idx)));
            } else if let Some(rest) = t.key.strip_prefix("single_transformer_blocks.")
                && let Some((idx_str, _)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_single = Some(max_single.map_or(idx, |m| m.max(idx)));
            }
            if t.key.starts_with("time_guidance_embed.guidance_embedder.") {
                has_guidance = true;
            }
            if t.key == "x_embedder.weight" && t.shape.len() == 2 {
                cfg.in_channels = t.shape[1];
                cfg.out_channels = t.shape[1];
                x_embedder_hidden_dim = Some(t.shape[0]);
            } else if t.key == "proj_out.weight" && t.shape.len() == 2 {
                proj_out_channels = Some(t.shape[0]);
            } else if t.key == "context_embedder.weight" && t.shape.len() == 2 {
                cfg.joint_attention_dim = t.shape[1];
            } else if t.key == "time_guidance_embed.timestep_embedder.linear_1.weight"
                && t.shape.len() == 2
            {
                cfg.timestep_embed_dim = t.shape[1];
            } else if t.key == "transformer_blocks.0.attn.norm_q.weight" && t.shape.len() == 1 {
                cfg.attention_head_dim = t.shape[0];
            } else if t.key == "transformer_blocks.0.ff.linear_out.weight"
                && t.shape.len() == 2
                && let Some(ratio) = t.shape[1].checked_div(t.shape[0])
                && ratio * t.shape[0] == t.shape[1]
            {
                cfg.mlp_ratio = ratio;
            }
        }

        if let Some(v) = get_u64("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_u64("out_channels") {
            cfg.out_channels = v;
        } else if let Some(v) = proj_out_channels {
            cfg.out_channels = v;
        }
        if let Some(v) = get_u64("attention_head_dim") {
            cfg.attention_head_dim = v;
        }
        if let Some(v) = get_u64("num_attention_heads") {
            cfg.num_attention_heads = v;
        } else if let Some(hidden) = x_embedder_hidden_dim {
            if cfg.attention_head_dim == 0 || hidden % cfg.attention_head_dim != 0 {
                return Err(Flux2Error::Config(format!(
                    "x_embedder hidden_dim ({hidden}) is not divisible by attention_head_dim ({})",
                    cfg.attention_head_dim
                )));
            }
            cfg.num_attention_heads = hidden / cfg.attention_head_dim;
        }
        if let Some(v) = get_u64("joint_attention_dim") {
            cfg.joint_attention_dim = v;
        }
        if let Some(v) = get_u64("timestep_embed_dim") {
            cfg.timestep_embed_dim = v;
        }
        if let Some(v) = get_u64("mlp_ratio") {
            cfg.mlp_ratio = v;
        }
        if let Some(v) = get_u64("num_layers") {
            cfg.num_layers = v as usize;
        } else if let Some(m) = max_double {
            cfg.num_layers = m + 1;
        }
        if let Some(v) = get_u64("num_single_layers") {
            cfg.num_single_layers = v as usize;
        } else if let Some(m) = max_single {
            cfg.num_single_layers = m + 1;
        }
        if let Some(g) = get_bool("guidance_embeds") {
            cfg.guidance_embeds = g;
        } else {
            cfg.guidance_embeds = has_guidance;
        }

        if cfg.num_layers == 0 || cfg.num_single_layers == 0 || cfg.hidden_dim() == 0 {
            return Err(Flux2Error::Config(
                "invalid Flux2Transformer2DModel dimensions in checkpoint".into(),
            ));
        }

        cfg.variant = if cfg.matches_architecture(&Self::dev()) {
            Flux2Variant::Dev
        } else if cfg.matches_architecture(&Self::klein_9b()) {
            Flux2Variant::Klein9B
        } else if cfg.matches_architecture(&Self::klein_4b()) {
            Flux2Variant::Klein4B
        } else {
            Flux2Variant::Custom
        };
        Ok(cfg)
    }
}

/// Quick structural heuristic for identifying a FLUX.2 transformer component even when
/// `ClassRef` metadata is omitted.
pub fn looks_like_flux2_component(component: &Component) -> bool {
    let has_double_mod = component
        .tensors
        .iter()
        .any(|t| t.key == "double_stream_modulation_img.linear.weight");
    let has_single_mod = component
        .tensors
        .iter()
        .any(|t| t.key == "single_stream_modulation.linear.weight");
    let has_fused_single = component
        .tensors
        .iter()
        .any(|t| t.key == "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight");
    has_double_mod && has_single_mod && has_fused_single
}

/// Exact FLUX.2 quantization policy from `packages/flux-2/flux_2/quantize.py`:
/// given a checkpoint's target lane and a transformer weight key, returns the exact lane
/// that tensor uses (e.g. NVFP4 keeps double-block text attention in `int8.convrot`, while
/// embedders/modulations/norms stay `bf16`).
pub fn flux2_tensor_lane(checkpoint_lane: QuantLane, key: &str) -> QuantLane {
    let is_block_linear = (key.starts_with("transformer_blocks.")
        || key.starts_with("single_transformer_blocks."))
        && !key.contains(".norm_");
    if !is_block_linear {
        return QuantLane::Bf16;
    }
    match checkpoint_lane {
        QuantLane::Nvfp4 | QuantLane::SvdqNvfp4 => {
            // BFL's NVFP4 [dev] keeps double blocks' text attention (`add_*_proj`, `to_add_out`)
            // in `int8.convrot` (`packages/flux-2/flux_2/quantize.py::_NVFP4`).
            if key.starts_with("transformer_blocks.")
                && (key.contains(".attn.add_") || key.ends_with(".attn.to_add_out.weight"))
            {
                QuantLane::Int8ConvRot
            } else {
                checkpoint_lane
            }
        }
        other => other,
    }
}

/// 4D RoPE position IDs `(t, h, w, l)` for a packed image latent grid
/// (`packages/flux-2/flux_2/model.py::grid_ids`).
pub fn grid_position_ids(rows: u32, cols: u32, time: u32) -> Vec<[u32; 4]> {
    let mut ids = Vec::with_capacity((rows as usize) * (cols as usize));
    for r in 0..rows {
        for c in 0..cols {
            ids.push([time, r, c, 0]);
        }
    }
    ids
}

/// 4D RoPE position IDs `(0, 0, 0, l)` for text conditioning tokens
/// (`packages/flux-2/flux_2/model.py::text_ids`).
pub fn text_position_ids(length: u32) -> Vec<[u32; 4]> {
    (0..length).map(|l| [0, 0, 0, l]).collect()
}

/// Reference image time coordinate (`10 * (1 + index)` per BFL `encode_image_refs`).
#[inline]
pub fn reference_time_index(reference_idx: u32) -> u32 {
    FLUX2_REFERENCE_TIME_STEP * (1 + reference_idx)
}

/// FLUX.2 DiT architecture implementation (`Flux2Transformer2DModel`).
#[derive(Debug, Clone)]
pub struct Flux2Model {
    pub config: Flux2Config,
}

impl Flux2Model {
    pub fn new(config: Flux2Config) -> Self {
        Self { config }
    }

    pub fn dev() -> Self {
        Self::new(Flux2Config::dev())
    }

    pub fn klein_9b() -> Self {
        Self::new(Flux2Config::klein_9b())
    }

    pub fn klein_4b() -> Self {
        Self::new(Flux2Config::klein_4b())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self::new(Flux2Config::from_component(component)?))
    }

    pub fn variant_name(&self) -> String {
        match self.config.variant {
            Flux2Variant::Dev => "flux-2-dev".into(),
            Flux2Variant::Klein9B => "flux-2-klein-9b".into(),
            Flux2Variant::Klein4B => "flux-2-klein-4b".into(),
            Flux2Variant::Custom => format!(
                "flux-2-custom-{}d-{}s-h{}",
                self.config.num_layers,
                self.config.num_single_layers,
                self.config.hidden_dim()
            ),
        }
    }

    pub fn component_name(&self) -> &'static str {
        "transformer"
    }

    pub fn class_names(&self) -> &'static [&'static str] {
        &["Flux2Transformer2DModel"]
    }

    fn pinned_expected(&self) -> Vec<Flux2ExpectedTensor> {
        let d = self.config.hidden_dim();
        let mut out = vec![
            Flux2ExpectedTensor {
                key: "context_embedder.weight".into(),
                shape: vec![d, self.config.joint_attention_dim],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: "double_stream_modulation_img.linear.weight".into(),
                shape: vec![6 * d, d],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: "double_stream_modulation_txt.linear.weight".into(),
                shape: vec![6 * d, d],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: "single_stream_modulation.linear.weight".into(),
                shape: vec![3 * d, d],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: "time_guidance_embed.timestep_embedder.linear_1.weight".into(),
                shape: vec![d, self.config.timestep_embed_dim],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: "time_guidance_embed.timestep_embedder.linear_2.weight".into(),
                shape: vec![d, d],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: "x_embedder.weight".into(),
                shape: vec![d, self.config.in_channels],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: "norm_out.linear.weight".into(),
                shape: vec![2 * d, d],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: "proj_out.weight".into(),
                shape: vec![self.config.out_channels, d],
                quantizable: false,
                optional: false,
            },
        ];
        if self.config.guidance_embeds {
            out.push(Flux2ExpectedTensor {
                key: "time_guidance_embed.guidance_embedder.linear_1.weight".into(),
                shape: vec![d, self.config.timestep_embed_dim],
                quantizable: false,
                optional: false,
            });
            out.push(Flux2ExpectedTensor {
                key: "time_guidance_embed.guidance_embedder.linear_2.weight".into(),
                shape: vec![d, d],
                quantizable: false,
                optional: false,
            });
        }
        out
    }

    fn double_block_expected(&self, idx: usize) -> Vec<Flux2ExpectedTensor> {
        let d = self.config.hidden_dim();
        let h = self.config.attention_head_dim;
        let ff = self.config.ff_inner_dim();
        let p = format!("transformer_blocks.{idx}");
        vec![
            Flux2ExpectedTensor {
                key: format!("{p}.attn.add_k_proj.weight"),
                shape: vec![d, d],
                quantizable: true,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.add_q_proj.weight"),
                shape: vec![d, d],
                quantizable: true,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.add_v_proj.weight"),
                shape: vec![d, d],
                quantizable: true,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.norm_added_k.weight"),
                shape: vec![h],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.norm_added_q.weight"),
                shape: vec![h],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.norm_k.weight"),
                shape: vec![h],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.norm_q.weight"),
                shape: vec![h],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.to_add_out.weight"),
                shape: vec![d, d],
                quantizable: true,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.to_k.weight"),
                shape: vec![d, d],
                quantizable: true,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.to_out.0.weight"),
                shape: vec![d, d],
                quantizable: true,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.to_q.weight"),
                shape: vec![d, d],
                quantizable: true,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.to_v.weight"),
                shape: vec![d, d],
                quantizable: true,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.ff.linear_in.weight"),
                shape: vec![2 * ff, d],
                quantizable: true,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.ff.linear_out.weight"),
                shape: vec![d, ff],
                quantizable: true,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.ff_context.linear_in.weight"),
                shape: vec![2 * ff, d],
                quantizable: true,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.ff_context.linear_out.weight"),
                shape: vec![d, ff],
                quantizable: true,
                optional: false,
            },
        ]
    }

    fn single_block_expected(&self, idx: usize) -> Vec<Flux2ExpectedTensor> {
        let d = self.config.hidden_dim();
        let h = self.config.attention_head_dim;
        let ff = self.config.ff_inner_dim();
        let p = format!("single_transformer_blocks.{idx}");
        vec![
            Flux2ExpectedTensor {
                key: format!("{p}.attn.norm_k.weight"),
                shape: vec![h],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.norm_q.weight"),
                shape: vec![h],
                quantizable: false,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.to_out.weight"),
                shape: vec![d, d + ff],
                quantizable: true,
                optional: false,
            },
            Flux2ExpectedTensor {
                key: format!("{p}.attn.to_qkv_mlp_proj.weight"),
                shape: vec![3 * d + 2 * ff, d],
                quantizable: true,
                optional: false,
            },
        ]
    }

    /// Every expected tensor key and exact logical shape in the FLUX.2 transformer component.
    pub fn expected_tensors(&self) -> Vec<Flux2ExpectedTensor> {
        let mut all = self.pinned_expected();
        for i in 0..self.config.num_layers {
            all.extend(self.double_block_expected(i));
        }
        for i in 0..self.config.num_single_layers {
            all.extend(self.single_block_expected(i));
        }
        all
    }

    /// Partition of all 331 tensors into 1 pinned shared region + 56 streamed per-block regions.
    pub fn block_groups(&self) -> Vec<Flux2BlockGroup> {
        let mut groups = Vec::with_capacity(1 + self.config.total_blocks());
        groups.push(Flux2BlockGroup {
            name: "pinned_shared".into(),
            kind: Flux2BlockGroupKind::PinnedShared,
            tensor_keys: self
                .pinned_expected()
                .into_iter()
                .map(|t| t.key)
                .collect(),
        });
        for i in 0..self.config.num_layers {
            groups.push(Flux2BlockGroup {
                name: format!("transformer_blocks.{i}"),
                kind: Flux2BlockGroupKind::StreamedBlock,
                tensor_keys: self
                    .double_block_expected(i)
                    .into_iter()
                    .map(|t| t.key)
                    .collect(),
            });
        }
        for i in 0..self.config.num_single_layers {
            groups.push(Flux2BlockGroup {
                name: format!("single_transformer_blocks.{i}"),
                kind: Flux2BlockGroupKind::StreamedBlock,
                tensor_keys: self
                    .single_block_expected(i)
                    .into_iter()
                    .map(|t| t.key)
                    .collect(),
            });
        }
        groups
    }

    /// Estimate peak working activation + attention scratch bytes for `(batch, total_seq_tokens)`.
    pub fn estimate_activation_bytes(&self, batch: u32, total_seq_tokens: usize) -> u64 {
        let seq = total_seq_tokens as u64;
        let batch = u64::from(batch.max(1));
        let d = self.config.hidden_dim();
        let ff = self.config.ff_inner_dim();
        // Working ping-pong hidden states + Q/K/V + SwiGLU intermediate + RoPE freqs + quant scratch:
        //   hidden (2x) + QKV (3x) + MLP gated (2*ff) in BF16 (2 B/elem), plus 64 MiB workspace margin.
        let token_elems = batch * seq;
        let hidden_and_qkv = token_elems * (5 * d) * 2;
        let mlp_scratch = token_elems * (2 * ff) * 2;
        let rope_and_workspace = 64 * 1024 * 1024_u64;
        hidden_and_qkv + mlp_scratch + rope_and_workspace
    }

    /// Build the ordered kernel capture specification for streamed block `block_index`.
    pub fn block_kernel_plan(
        &self,
        block_index: usize,
        seq_len: usize,
        lane: QuantLane,
    ) -> Flux2BlockPlan {
        let d = self.config.hidden_dim() as usize;
        let ff = self.config.ff_inner_dim() as usize;
        let heads = self.config.num_attention_heads as usize;
        let head_dim = self.config.attention_head_dim as usize;
        let fused_quant = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);

        if block_index < self.config.num_layers {
            let p = format!("transformer_blocks.{block_index}");
            let img_lane = flux2_tensor_lane(lane, &format!("{p}.attn.to_q.weight"));
            let txt_lane = flux2_tensor_lane(lane, &format!("{p}.attn.add_q_proj.weight"));
            let ops = vec![
                BlockKernelOp::ModulatedNorm {
                    label: "img_adaln_attn".into(),
                    hidden_dim: d,
                    fused_with_quant: fused_quant,
                },
                BlockKernelOp::Linear {
                    label: "img_q".into(),
                    weight_key: format!("{p}.attn.to_q.weight"),
                    in_features: d,
                    out_features: d,
                    lane: img_lane,
                },
                BlockKernelOp::Linear {
                    label: "img_k".into(),
                    weight_key: format!("{p}.attn.to_k.weight"),
                    in_features: d,
                    out_features: d,
                    lane: img_lane,
                },
                BlockKernelOp::Linear {
                    label: "img_v".into(),
                    weight_key: format!("{p}.attn.to_v.weight"),
                    in_features: d,
                    out_features: d,
                    lane: img_lane,
                },
                BlockKernelOp::ModulatedNorm {
                    label: "txt_adaln_attn".into(),
                    hidden_dim: d,
                    fused_with_quant: fused_quant,
                },
                BlockKernelOp::Linear {
                    label: "txt_q".into(),
                    weight_key: format!("{p}.attn.add_q_proj.weight"),
                    in_features: d,
                    out_features: d,
                    lane: txt_lane,
                },
                BlockKernelOp::Linear {
                    label: "txt_k".into(),
                    weight_key: format!("{p}.attn.add_k_proj.weight"),
                    in_features: d,
                    out_features: d,
                    lane: txt_lane,
                },
                BlockKernelOp::Linear {
                    label: "txt_v".into(),
                    weight_key: format!("{p}.attn.add_v_proj.weight"),
                    in_features: d,
                    out_features: d,
                    lane: txt_lane,
                },
                BlockKernelOp::QkRmsNormRope {
                    label: "joint_qk_rms_rope".into(),
                    heads,
                    head_dim,
                    interleaved: true,
                },
                BlockKernelOp::Attention {
                    label: "joint_attn".into(),
                    heads,
                    head_dim,
                    seq_len,
                },
                BlockKernelOp::Linear {
                    label: "img_out".into(),
                    weight_key: format!("{p}.attn.to_out.0.weight"),
                    in_features: d,
                    out_features: d,
                    lane: img_lane,
                },
                BlockKernelOp::Linear {
                    label: "txt_out".into(),
                    weight_key: format!("{p}.attn.to_add_out.weight"),
                    in_features: d,
                    out_features: d,
                    lane: txt_lane,
                },
                BlockKernelOp::ModulatedNorm {
                    label: "img_adaln_mlp".into(),
                    hidden_dim: d,
                    fused_with_quant: fused_quant,
                },
                BlockKernelOp::Linear {
                    label: "img_ff_in".into(),
                    weight_key: format!("{p}.ff.linear_in.weight"),
                    in_features: d,
                    out_features: 2 * ff,
                    lane: img_lane,
                },
                BlockKernelOp::GatedMlpResidual {
                    label: "img_swiglu".into(),
                    hidden_dim: d,
                    ff_dim: ff,
                },
                BlockKernelOp::Linear {
                    label: "img_ff_out".into(),
                    weight_key: format!("{p}.ff.linear_out.weight"),
                    in_features: ff,
                    out_features: d,
                    lane: img_lane,
                },
                BlockKernelOp::ModulatedNorm {
                    label: "txt_adaln_mlp".into(),
                    hidden_dim: d,
                    fused_with_quant: fused_quant,
                },
                BlockKernelOp::Linear {
                    label: "txt_ff_in".into(),
                    weight_key: format!("{p}.ff_context.linear_in.weight"),
                    in_features: d,
                    out_features: 2 * ff,
                    lane: img_lane,
                },
                BlockKernelOp::GatedMlpResidual {
                    label: "txt_swiglu".into(),
                    hidden_dim: d,
                    ff_dim: ff,
                },
                BlockKernelOp::Linear {
                    label: "txt_ff_out".into(),
                    weight_key: format!("{p}.ff_context.linear_out.weight"),
                    in_features: ff,
                    out_features: d,
                    lane: img_lane,
                },
            ];
            Flux2BlockPlan {
                block_index,
                name: p,
                estimated_ms: 8.5,
                ops,
            }
        } else {
            let s_idx = block_index - self.config.num_layers;
            let p = format!("single_transformer_blocks.{s_idx}");
            let single_lane = flux2_tensor_lane(lane, &format!("{p}.attn.to_qkv_mlp_proj.weight"));
            let ops = vec![
                BlockKernelOp::ModulatedNorm {
                    label: "single_adaln".into(),
                    hidden_dim: d,
                    fused_with_quant: fused_quant,
                },
                BlockKernelOp::Linear {
                    label: "single_qkv_mlp".into(),
                    weight_key: format!("{p}.attn.to_qkv_mlp_proj.weight"),
                    in_features: d,
                    out_features: 3 * d + 2 * ff,
                    lane: single_lane,
                },
                BlockKernelOp::QkRmsNormRope {
                    label: "single_qk_rms_rope".into(),
                    heads,
                    head_dim,
                    interleaved: true,
                },
                BlockKernelOp::Attention {
                    label: "single_attn".into(),
                    heads,
                    head_dim,
                    seq_len,
                },
                BlockKernelOp::GatedMlpResidual {
                    label: "single_swiglu".into(),
                    hidden_dim: d,
                    ff_dim: ff,
                },
                BlockKernelOp::Linear {
                    label: "single_out".into(),
                    weight_key: format!("{p}.attn.to_out.weight"),
                    in_features: d + ff,
                    out_features: d,
                    lane: single_lane,
                },
            ];
            Flux2BlockPlan {
                block_index,
                name: p,
                estimated_ms: 5.0,
                ops,
            }
        }
    }
}

impl DitArchitecture for Flux2Model {
    fn family(&self) -> ModelFamily {
        ModelFamily::Flux2
    }

    fn variant_name(&self) -> String {
        Flux2Model::variant_name(self)
    }

    fn component_name(&self) -> &'static str {
        Flux2Model::component_name(self)
    }

    fn class_names(&self) -> &'static [&'static str] {
        Flux2Model::class_names(self)
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        Flux2Model::expected_tensors(self)
            .into_iter()
            .map(|t| ExpectedTensor {
                key: t.key,
                shape: t.shape,
                quantizable: t.quantizable,
                optional: t.optional,
            })
            .collect()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        Flux2Model::block_groups(self)
            .into_iter()
            .map(|g| BlockGroupSpec {
                name: g.name,
                kind: match g.kind {
                    Flux2BlockGroupKind::PinnedShared => BlockGroupKind::PinnedShared,
                    Flux2BlockGroupKind::StreamedBlock => BlockGroupKind::StreamedBlock,
                },
                tensor_keys: g.tensor_keys,
            })
            .collect()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        Flux2Model::estimate_activation_bytes(
            self,
            geom.batch,
            geom.total_sequence_tokens(FLUX2_PATCH_PX),
        )
    }

    fn default_schedule(&self, geom: &DenoiseGeometry, steps: usize, turbo: bool) -> Vec<f64> {
        let image_tokens = geom.latent_tokens(FLUX2_PATCH_PX);
        build_schedule(
            FlowScheduleKind::Flux2Empirical {
                image_tokens,
                turbo,
            },
            steps,
        )
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let plan = self.block_kernel_plan(
            block_index,
            geom.total_sequence_tokens(FLUX2_PATCH_PX),
            lane,
        );
        BlockGraphSpec {
            block_index: plan.block_index,
            name: plan.name,
            region_bytes: 0,
            estimated_ms: plan.estimated_ms,
            ops: plan.ops,
        }
    }
}


#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    /// Verifies 100% bijective equality (every single key name AND exact tensor shape)
    /// between `Flux2Model::dev()` and the real `crates/tensorfs/families/flux-2.json`
    /// canonical checkpoint specification!
    #[test]
    fn flux2_dev_keys_and_shapes_match_tensorfs_family_100_percent() {
        let family_json: serde_json::Value =
            serde_json::from_str(include_str!("../../../tensorfs/families/flux-2.json"))
                .expect("valid flux-2.json family spec");
        let keys_arr = family_json["components"]["transformer"]["keys"]
            .as_array()
            .expect("transformer keys array");

        let mut canonical: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for entry in keys_arr {
            let pair = entry.as_array().expect("key/shape pair");
            let name = pair[0].as_str().expect("key string").to_owned();
            let shape: Vec<u64> = pair[1]
                .as_array()
                .expect("shape array")
                .iter()
                .map(|v| v.as_u64().expect("dim u64"))
                .collect();
            canonical.insert(name, shape);
        }

        let model = Flux2Model::dev();
        let expected = model.expected_tensors();
        assert_eq!(expected.len(), 331, "FLUX.2 [dev] has exactly 331 transformer tensors");
        assert_eq!(canonical.len(), expected.len());

        let rust_map: BTreeMap<String, Vec<u64>> = expected
            .into_iter()
            .map(|t| (t.key, t.shape))
            .collect();
        assert_eq!(rust_map, canonical);

        // Verify block groups partition all 331 tensors cleanly into 1 pinned + 56 streamed blocks.
        let groups = model.block_groups();
        assert_eq!(groups.len(), 1 + 8 + 48);
        let grouped_count: usize = groups.iter().map(|g| g.tensor_keys.len()).sum();
        assert_eq!(grouped_count, 331);
    }

    #[test]
    fn flux2_quantize_policy_matches_packages_flux2_rules() {
        // Embedders, modulation heads, and QK RMSNorms always stay BF16.
        assert_eq!(
            flux2_tensor_lane(QuantLane::Nvfp4, "x_embedder.weight"),
            QuantLane::Bf16
        );
        assert_eq!(
            flux2_tensor_lane(QuantLane::Int8ConvRot, "double_stream_modulation_img.linear.weight"),
            QuantLane::Bf16
        );
        assert_eq!(
            flux2_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.0.attn.norm_q.weight"),
            QuantLane::Bf16
        );
        // NVFP4 keeps double-block text attention (`add_*_proj`, `to_add_out`) in int8.convrot!
        assert_eq!(
            flux2_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.3.attn.add_q_proj.weight"),
            QuantLane::Int8ConvRot
        );
        assert_eq!(
            flux2_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.3.attn.to_add_out.weight"),
            QuantLane::Int8ConvRot
        );
        // Image attention, MLPs, and single-stream blocks use NVFP4.
        assert_eq!(
            flux2_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.3.attn.to_q.weight"),
            QuantLane::Nvfp4
        );
        assert_eq!(
            flux2_tensor_lane(QuantLane::Nvfp4, "single_transformer_blocks.12.attn.to_qkv_mlp_proj.weight"),
            QuantLane::Nvfp4
        );
    }

    #[test]
    fn rope_position_ids_match_bfl_reference() {
        let grid = grid_position_ids(2, 3, 0);
        assert_eq!(
            grid,
            vec![
                [0, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 2, 0],
                [0, 1, 0, 0],
                [0, 1, 1, 0],
                [0, 1, 2, 0],
            ]
        );
        let ref_grid = grid_position_ids(1, 2, reference_time_index(0));
        assert_eq!(ref_grid, vec![[10, 0, 0, 0], [10, 0, 1, 0]]);
        assert_eq!(reference_time_index(1), 20);
        assert_eq!(text_position_ids(3), vec![[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2]]);
    }

    fn component_from_config(cfg: &Flux2Config, reverse_tensors: bool) -> Component {
        use tensorfs::format::{Body, ClassRef, Config, Dtype, Location, Tensor};

        let model = Flux2Model::new(cfg.clone());
        let mut tensors: Vec<Tensor> = model
            .expected_tensors()
            .into_iter()
            .map(|exp| {
                let len = Dtype::BF16.byte_len(&exp.shape).unwrap();
                Tensor {
                    key: exp.key,
                    dtype: Dtype::BF16,
                    shape: exp.shape,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: len,
                    }),
                }
            })
            .collect();
        if reverse_tensors {
            tensors.reverse();
        }
        Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        }
    }

    #[test]
    fn from_component_classifies_all_variants_regardless_of_tensor_order() {
        let custom = Flux2Config {
            variant: Flux2Variant::Custom,
            in_channels: 128,
            out_channels: 128,
            num_attention_heads: 32,
            attention_head_dim: 64, // Non-128 head_dim proves order-independent head count inference
            num_layers: 4,
            num_single_layers: 12,
            joint_attention_dim: 4096,
            timestep_embed_dim: 256,
            mlp_ratio: 4,
            guidance_embeds: true,
        };

        for expected in [
            Flux2Config::dev(),
            Flux2Config::klein_9b(),
            Flux2Config::klein_4b(),
            custom,
        ] {
            for reversed in [false, true] {
                let comp = component_from_config(&expected, reversed);
                let inferred = Flux2Config::from_component(&comp).unwrap();
                assert_eq!(
                    inferred, expected,
                    "mismatch for {:?} (reversed={reversed})",
                    expected.variant
                );
            }
        }
    }

    #[test]
    fn from_component_resolves_heads_after_attention_head_dim_in_both_orders() {
        use tensorfs::format::{Body, ClassRef, Config, Dtype, Location, Tensor};

        let make_tensor = |key: &str, shape: Vec<u64>| Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape,
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 0,
            }),
        };

        // x_embedder.weight [2048, 128] with attention_head_dim = 64 -> must yield 32 heads
        // whether x_embedder appears before or after norm_q!
        let base_tensors = vec![
            make_tensor("x_embedder.weight", vec![2048, 128]),
            make_tensor("transformer_blocks.0.attn.norm_q.weight", vec![64]),
            make_tensor("single_transformer_blocks.0.attn.norm_q.weight", vec![64]),
        ];

        for reversed in [false, true] {
            let mut tensors = base_tensors.clone();
            if reversed {
                tensors.reverse();
            }
            let comp = Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            };
            let inferred = Flux2Config::from_component(&comp).unwrap();
            assert_eq!(inferred.attention_head_dim, 64);
            assert_eq!(inferred.num_attention_heads, 32);
            assert_eq!(inferred.hidden_dim(), 2048);
            assert_eq!(inferred.variant, Flux2Variant::Custom);
        }
    }

    #[test]
    fn resolves_flux2_across_bf16_int8_fp8_and_nvfp4_with_256b_alignment() {
        use strassen::weights::{CheckpointResolver, VARENA_PART_ALIGN};
        use tensorfs::format::{
            Body, ClassRef, Config, Dtype, Encoding, Header, Location, Metadata, ObjectRef, Part,
            Tensor, Value,
        };

        fn align_chunk(offset: u64) -> u64 {
            let align = tensorfs::format::layout::ALIGN;
            (offset + align - 1) & !(align - 1)
        }

        fn make_flux2_header_for_lane(lane: QuantLane) -> Header {
            let model = Flux2Model::new(Flux2Config::dev());
            let mut cursor = 0u64;
            let mut tensors = Vec::new();
            for exp in model.expected_tensors() {
                let eff_lane = flux2_tensor_lane(lane, &exp.key);
                let tensor = match eff_lane {
                    QuantLane::Bf16 | QuantLane::Fp16 => {
                        cursor = align_chunk(cursor);
                        let dtype = Dtype::BF16;
                        let len = dtype.byte_len(&exp.shape).unwrap();
                        let loc = Location {
                            chunk: 0,
                            offset: cursor,
                            length: len,
                        };
                        cursor += len;
                        Tensor {
                            key: exp.key,
                            dtype,
                            shape: exp.shape,
                            body: Body::Data(loc),
                        }
                    }
                    QuantLane::Int8ConvRot => {
                        let rows = exp.shape[0];
                        cursor = align_chunk(cursor);
                        let w_len = Dtype::I8.byte_len(&exp.shape).unwrap();
                        let w_part = Part {
                            role: "weight".into(),
                            dtype: Dtype::I8,
                            shape: exp.shape.clone(),
                            chunk: 0,
                            offset: cursor,
                            length: w_len,
                        };
                        cursor += w_len;
                        cursor = align_chunk(cursor);
                        let s_shape = vec![rows];
                        let s_len = Dtype::F32.byte_len(&s_shape).unwrap();
                        let s_part = Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: s_shape,
                            chunk: 0,
                            offset: cursor,
                            length: s_len,
                        };
                        cursor += s_len;
                        let mut params = Metadata::new();
                        params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
                        params.insert("rotation_size".into(), Value::Int(256));
                        Tensor {
                            key: exp.key,
                            dtype: Dtype::BF16,
                            shape: exp.shape,
                            body: Body::Encoded {
                                encoding: Encoding {
                                    scheme: "int8.convrot".into(),
                                    params,
                                },
                                parts: vec![w_part, s_part],
                            },
                        }
                    }
                    QuantLane::Fp8Rowwise => {
                        let rows = exp.shape[0];
                        cursor = align_chunk(cursor);
                        let w_len = Dtype::F8_E4M3.byte_len(&exp.shape).unwrap();
                        let w_part = Part {
                            role: "weight".into(),
                            dtype: Dtype::F8_E4M3,
                            shape: exp.shape.clone(),
                            chunk: 0,
                            offset: cursor,
                            length: w_len,
                        };
                        cursor += w_len;
                        cursor = align_chunk(cursor);
                        let s_shape = vec![rows];
                        let s_len = Dtype::F32.byte_len(&s_shape).unwrap();
                        let s_part = Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: s_shape,
                            chunk: 0,
                            offset: cursor,
                            length: s_len,
                        };
                        cursor += s_len;
                        Tensor {
                            key: exp.key,
                            dtype: Dtype::BF16,
                            shape: exp.shape,
                            body: Body::Encoded {
                                encoding: Encoding {
                                    scheme: "fp8.rowwise".into(),
                                    params: Metadata::new(),
                                },
                                parts: vec![w_part, s_part],
                            },
                        }
                    }
                    QuantLane::Nvfp4 => {
                        let rows = exp.shape[0];
                        let cols = exp.shape[1];
                        cursor = align_chunk(cursor);
                        let w_len = Dtype::F4.byte_len(&exp.shape).unwrap();
                        let w_part = Part {
                            role: "weight".into(),
                            dtype: Dtype::F4,
                            shape: exp.shape.clone(),
                            chunk: 0,
                            offset: cursor,
                            length: w_len,
                        };
                        cursor += w_len;
                        cursor = align_chunk(cursor);
                        let s_shape = vec![rows, cols / 16];
                        let s_len = Dtype::F8_E4M3.byte_len(&s_shape).unwrap();
                        let s_part = Part {
                            role: "scale".into(),
                            dtype: Dtype::F8_E4M3,
                            shape: s_shape,
                            chunk: 0,
                            offset: cursor,
                            length: s_len,
                        };
                        cursor += s_len;
                        cursor = align_chunk(cursor);
                        let g_shape = vec![1];
                        let g_len = Dtype::F32.byte_len(&g_shape).unwrap();
                        let g_part = Part {
                            role: "scale_2".into(),
                            dtype: Dtype::F32,
                            shape: g_shape,
                            chunk: 0,
                            offset: cursor,
                            length: g_len,
                        };
                        cursor += g_len;
                        let mut params = Metadata::new();
                        params.insert("block_size".into(), Value::Int(16));
                        params.insert("global_scale".into(), Value::Str("multiply".into()));
                        params.insert("nibble_order".into(), Value::Str("low_first".into()));
                        Tensor {
                            key: exp.key,
                            dtype: Dtype::BF16,
                            shape: exp.shape,
                            body: Body::Encoded {
                                encoding: Encoding {
                                    scheme: "nvfp4".into(),
                                    params,
                                },
                                parts: vec![w_part, s_part, g_part],
                            },
                        }
                    }
                    other => unreachable!("unexpected test lane {other:?}"),
                };
                tensors.push(tensor);
            }
            cursor = align_chunk(cursor);
            let chunk = ObjectRef {
                sha256: "a".repeat(64),
                length: cursor,
            };
            let comp = Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            };
            Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap()
        }

        let model = Flux2Model::dev();
        for lane in [
            QuantLane::Bf16,
            QuantLane::Int8ConvRot,
            QuantLane::Fp8Rowwise,
            QuantLane::Nvfp4,
        ] {
            let header = make_flux2_header_for_lane(lane);
            let resolved = CheckpointResolver::resolve(&header, &model).unwrap();
            assert_eq!(resolved.total_tensors, 331);
            assert_eq!(resolved.blocks.len(), 56);
            assert_eq!(resolved.dominant_lane, lane);
            for region in std::iter::once(&resolved.pinned).chain(resolved.blocks.iter()) {
                assert_eq!(region.aligned_bytes % VARENA_PART_ALIGN, 0);
                for t in &region.tensors {
                    for p in &t.parts {
                        assert_eq!(p.region_offset % VARENA_PART_ALIGN, 0);
                    }
                }
            }
            if lane == QuantLane::Nvfp4 {
                assert!(
                    resolved.total_stored_bytes * 3 < resolved.total_logical_bytes,
                    "expected NVFP4 stored bytes ({}) << logical bytes ({})",
                    resolved.total_stored_bytes,
                    resolved.total_logical_bytes
                );
            }
        }
    }
}
