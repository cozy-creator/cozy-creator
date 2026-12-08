//! MOSS-Image configuration, `DitArchitecture` implementation (`MossImageModel`),
//! component detection (`looks_like_moss_image_component`), quantization policy, and
//! exact 463/463 checkpoint manifest bijection verification against `moss.json`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use strassen::graph::BlockGraphSpec;
use strassen::kernels::{BlockKernelOp, QuantLane};
use strassen::models::{
    BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily,
};
use strassen::scheduler::{
    FlowScheduleKind, MOSS_DEFAULT_SHIFT, MOSS_DEFAULT_TRAIN_TIMESTEPS,
    MOSS_DEFAULT_TRAINING_SHIFT, build_schedule,
};
use strassen::v1::weights::{WeightLoader, WeightManifest};
use tensorfs::format::Component;

use crate::model::MOSSImageTransformer;
use crate::{
    MOSS_DEFAULT_EPS, MOSS_DEFAULT_ROPE_BASE, MOSS_DEFAULT_UNCOND_SKIP, MOSS_PATCH_PX,
    MOSS_TEXT_ENCODER_MODEL, MOSS_TEXT_ENCODER_NORM_KEY,
};

/// Exact structural hyperparameters of a `MOSSImageTransformer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MossImageConfig {
    /// DiT hidden dimension (`3072` in production MOSS-Image 5B).
    pub dim: usize,
    /// Number of attention heads (`24`).
    pub num_heads: usize,
    /// Per-head attention dimension (`128`; must satisfy `dim == num_heads * head_dim` and `head_dim % 8 == 0`).
    pub head_dim: usize,
    /// SiTU FFN hidden width (`8192`; `ffn_up_gate` outputs `2 * ffn_dim = 16384` as `[up | gate]`).
    pub ffn_dim: usize,
    /// Number of single-stream DiT blocks (`42`).
    pub num_layers: usize,
    /// Number of `TextBlock` refiner layers inside `text_embedder.blocks` (`2`).
    pub text_embedder_layers: usize,
    /// Upstream text encoder hidden dimension (`4096` for Qwen3.5-9B `result_norm`).
    pub text_dim: usize,
    /// Sinusoidal timestep embedding width (`256`).
    pub freq_dim: usize,
    /// Packed latent token channels (`128` = 2×2 patchify × 32 FLUX.2 VAE latent channels).
    pub latent_channels: usize,
    /// 4D RoPE base frequency (`10000.0`).
    pub rope_base: f64,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Zero-based DiT block indices skipped on the unconditional CFG branch (`[22]`).
    pub uncond_skip_layers: Vec<usize>,
    /// Upstream text encoder identifier (`"Qwen3.5-9B"`).
    pub text_encoder_model: String,
    /// Upstream text encoder output norm key (`"language_model.norm.weight"` / `result_norm`).
    pub text_encoder_norm_key: String,
}

impl Default for MossImageConfig {
    fn default() -> Self {
        Self::production()
    }
}

impl MossImageConfig {
    /// Canonical production MOSS-Image 5B SFT/Base hyperparameters (463 transformer tensors).
    pub fn production() -> Self {
        Self {
            dim: 3072,
            num_heads: 24,
            head_dim: 128,
            ffn_dim: 8192,
            num_layers: 42,
            text_embedder_layers: 2,
            text_dim: 4096,
            freq_dim: 256,
            latent_channels: 128,
            rope_base: MOSS_DEFAULT_ROPE_BASE,
            eps: MOSS_DEFAULT_EPS,
            uncond_skip_layers: MOSS_DEFAULT_UNCOND_SKIP.to_vec(),
            text_encoder_model: MOSS_TEXT_ENCODER_MODEL.to_owned(),
            text_encoder_norm_key: MOSS_TEXT_ENCODER_NORM_KEY.to_owned(),
        }
    }

    /// Number of RoPE frequency bands per axis (`head_dim / 8`, `16` in production).
    #[inline]
    pub fn num_rope_bands(&self) -> usize {
        self.head_dim / 8
    }

    /// Per-axis rotary dimension for 4D `(r, f, h, w)` RoPE (`[head_dim / 4; 4] = [32, 32, 32, 32]`).
    #[inline]
    pub fn rope_axes_dims(&self) -> [usize; 4] {
        let axis_dim = self.head_dim / 4;
        [axis_dim, axis_dim, axis_dim, axis_dim]
    }

    /// Returns `true` if DiT block `layer_idx` is skipped on the unconditional CFG branch.
    #[inline]
    pub fn is_uncond_skip_layer(&self, layer_idx: usize) -> bool {
        self.uncond_skip_layers.contains(&layer_idx)
    }

    /// Sorted, deduplicated copy of `uncond_skip_layers` for deterministic hashing.
    pub fn canonical_uncond_skip_layers(&self) -> Vec<usize> {
        let mut sorted = self.uncond_skip_layers.clone();
        sorted.sort_unstable();
        sorted.dedup();
        sorted
    }

    /// Validate all dimensions, divisibility constraints, floating-point parameters, and skip indices.
    pub fn validate(&self) -> strassen::Result<()> {
        if self.dim == 0 {
            return Err(strassen::Error::Config(
                "MossImageConfig.dim must be positive".into(),
            ));
        }
        if self.num_heads == 0 {
            return Err(strassen::Error::Config(
                "MossImageConfig.num_heads must be positive".into(),
            ));
        }
        if self.head_dim == 0 {
            return Err(strassen::Error::Config(
                "MossImageConfig.head_dim must be positive".into(),
            ));
        }
        if self.num_heads.checked_mul(self.head_dim) != Some(self.dim) {
            return Err(strassen::Error::Config(format!(
                "MossImageConfig requires num_heads ({}) * head_dim ({}) == dim ({})",
                self.num_heads, self.head_dim, self.dim
            )));
        }
        if !self.head_dim.is_multiple_of(8) {
            return Err(strassen::Error::Config(format!(
                "MossImageConfig.head_dim ({}) must be a multiple of 8 for 4D split-half RoPE (4 axes * 2 * num_bands)",
                self.head_dim
            )));
        }
        if self.ffn_dim == 0 {
            return Err(strassen::Error::Config(
                "MossImageConfig.ffn_dim must be positive".into(),
            ));
        }
        if self.num_layers == 0 {
            return Err(strassen::Error::Config(
                "MossImageConfig.num_layers must be positive".into(),
            ));
        }
        if self.text_dim == 0 {
            return Err(strassen::Error::Config(
                "MossImageConfig.text_dim must be positive".into(),
            ));
        }
        if self.freq_dim == 0 || !self.freq_dim.is_multiple_of(2) {
            return Err(strassen::Error::Config(format!(
                "MossImageConfig.freq_dim ({}) must be even and positive",
                self.freq_dim
            )));
        }
        if self.latent_channels == 0 {
            return Err(strassen::Error::Config(
                "MossImageConfig.latent_channels must be positive".into(),
            ));
        }
        if !self.rope_base.is_finite() || self.rope_base <= 0.0 {
            return Err(strassen::Error::Config(format!(
                "MossImageConfig.rope_base must be finite and positive, got {}",
                self.rope_base
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(strassen::Error::Config(format!(
                "MossImageConfig.eps must be finite and positive, got {}",
                self.eps
            )));
        }
        for &skip_idx in &self.uncond_skip_layers {
            if skip_idx >= self.num_layers {
                return Err(strassen::Error::Config(format!(
                    "MossImageConfig.uncond_skip_layers contains out-of-range block index {skip_idx} (num_layers = {})",
                    self.num_layers
                )));
            }
        }
        Ok(())
    }

    /// Infer exact [`MossImageConfig`] from a `tensorfs::format::Component`.
    pub fn from_component(component: &Component) -> strassen::Result<Self> {
        let mut cfg = Self::production();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_usize = |k: &str| {
            json.get(k)
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
        };
        let get_f64 = |k: &str| json.get(k).and_then(serde_json::Value::as_f64);

        let mut max_layer: Option<usize> = None;
        let mut max_text_block: Option<usize> = None;
        let mut inferred_dim: Option<usize> = None;
        let mut inferred_head_dim: Option<usize> = None;
        let mut inferred_ffn_dim: Option<usize> = None;
        let mut inferred_text_dim: Option<usize> = None;
        let mut inferred_freq_dim: Option<usize> = None;
        let mut inferred_latent_channels: Option<usize> = None;

        for t in &component.tensors {
            if let Some(idx) = t
                .key
                .strip_prefix("layers.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
            {
                max_layer = Some(max_layer.map_or(idx, |m| m.max(idx)));
            }
            if let Some(idx) = t
                .key
                .strip_prefix("text_embedder.blocks.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
            {
                max_text_block = Some(max_text_block.map_or(idx, |m| m.max(idx)));
            }
            match (t.key.as_str(), t.shape.as_slice()) {
                ("video_embedder.weight", &[d, c]) => {
                    inferred_dim = Some(d as usize);
                    inferred_latent_channels = Some(c as usize);
                }
                ("text_embedder.proj.weight", &[d, td]) => {
                    inferred_dim.get_or_insert(d as usize);
                    inferred_text_dim = Some(td as usize);
                }
                ("time_embedding.0.weight", &[d, fd]) => {
                    inferred_dim.get_or_insert(d as usize);
                    inferred_freq_dim = Some(fd as usize);
                }
                ("layers.0.q_norm.weight", &[hd]) => {
                    inferred_head_dim = Some(hd as usize);
                }
                ("layers.0.proj.ffn_down.weight", &[d, ff]) => {
                    inferred_dim.get_or_insert(d as usize);
                    inferred_ffn_dim = Some(ff as usize);
                }
                _ => {}
            }
        }

        if let Some(d) = get_usize("dim").or(inferred_dim) {
            cfg.dim = d;
        }
        if let Some(ff) = get_usize("ffn_dim").or(inferred_ffn_dim) {
            cfg.ffn_dim = ff;
        }
        if let Some(td) = get_usize("text_dim").or(inferred_text_dim) {
            cfg.text_dim = td;
        }
        if let Some(fd) = get_usize("freq_dim").or(inferred_freq_dim) {
            cfg.freq_dim = fd;
        }
        if let Some(lc) = get_usize("latent_channels").or(inferred_latent_channels) {
            cfg.latent_channels = lc;
        }
        if let Some(nl) = get_usize("num_layers").or_else(|| max_layer.map(|m| m + 1)) {
            cfg.num_layers = nl;
        }
        if let Some(tl) =
            get_usize("text_embedder_layers").or_else(|| max_text_block.map(|m| m + 1))
        {
            cfg.text_embedder_layers = tl;
        }
        if let Some(rb) = get_f64("rope_base") {
            cfg.rope_base = rb;
        }
        if let Some(eps) = get_f64("eps") {
            cfg.eps = eps as f32;
        }

        let explicit_heads = get_usize("num_heads");
        let explicit_head_dim = get_usize("head_dim").or(inferred_head_dim);
        match (explicit_heads, explicit_head_dim) {
            (Some(nh), Some(hd)) => {
                cfg.num_heads = nh;
                cfg.head_dim = hd;
            }
            (Some(nh), None) => {
                cfg.num_heads = nh;
                if nh > 0 && cfg.dim.is_multiple_of(nh) {
                    cfg.head_dim = cfg.dim / nh;
                }
            }
            (None, Some(hd)) => {
                cfg.head_dim = hd;
                if hd > 0 && cfg.dim.is_multiple_of(hd) {
                    cfg.num_heads = cfg.dim / hd;
                }
            }
            (None, None) => {}
        }

        if let Some(arr) = json
            .get("uncond_skip_layers")
            .and_then(serde_json::Value::as_array)
        {
            let mut skips = Vec::with_capacity(arr.len());
            for v in arr {
                let idx = v
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        strassen::Error::Config(format!(
                            "invalid uncond_skip_layers entry {v} in MOSS component config"
                        ))
                    })?;
                skips.push(idx);
            }
            cfg.uncond_skip_layers = skips;
        } else {
            cfg.uncond_skip_layers.retain(|&idx| idx < cfg.num_layers);
        }

        cfg.validate()?;
        Ok(cfg)
    }

    fn matches_production(&self) -> bool {
        let p = Self::production();
        self.dim == p.dim
            && self.num_heads == p.num_heads
            && self.head_dim == p.head_dim
            && self.ffn_dim == p.ffn_dim
            && self.num_layers == p.num_layers
            && self.text_embedder_layers == p.text_embedder_layers
            && self.text_dim == p.text_dim
            && self.freq_dim == p.freq_dim
            && self.latent_channels == p.latent_channels
    }
}

/// Quick structural heuristic identifying a `MOSSImageTransformer` checkpoint component.
pub fn looks_like_moss_image_component(component: &Component) -> bool {
    if component.class.name == "MOSSImageTransformer" {
        return true;
    }
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("shared_block_modulation.weight")
        && has("video_head_modulation.weight")
        && has("text_embedder.blocks.0.qkv.weight")
        && has("layers.0.proj.ffn_up_gate.weight")
}

/// Exact MOSS-Image quantization policy (`packages/moss-image/moss_image/quantize.py`):
/// only the 42 DiT blocks' `layers.*.proj.*.weight` projections (`q`, `k`, `v`, `o`,
/// `ffn_up_gate`, `ffn_down`) are quantized; `text_embedder`, `video_embedder`, `time_embedding`,
/// modulations, norms, and `final_linear_video` stay BF16.
pub fn moss_tensor_lane(checkpoint_lane: QuantLane, key: &str) -> QuantLane {
    let is_block_linear = key.starts_with("layers.")
        && key.contains(".proj.")
        && key.ends_with(".weight");
    if is_block_linear {
        checkpoint_lane
    } else {
        QuantLane::Bf16
    }
}

/// Result of verifying an exact 1-to-1 bijection between a [`MossImageModel`]'s declared
/// tensor manifest and an external checkpoint manifest (such as `crates/tensorfs/families/moss.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestBijectionReport {
    pub expected_count: usize,
    pub actual_count: usize,
    pub pinned_count: usize,
    pub streamed_block_count: usize,
    pub streamed_tensor_count: usize,
}

/// MOSS-Image DiT architecture descriptor (`MOSSImageTransformer`, 463 tensors).
#[derive(Debug, Clone)]
pub struct MossImageModel {
    pub config: MossImageConfig,
}

impl MossImageModel {
    pub fn new(config: MossImageConfig) -> strassen::Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn production() -> Self {
        Self {
            config: MossImageConfig::production(),
        }
    }

    pub fn from_component(component: &Component) -> strassen::Result<Self> {
        Ok(Self {
            config: MossImageConfig::from_component(component)?,
        })
    }

    /// Single-source-of-truth manifest derived directly from [`MOSSImageTransformer::load`].
    pub fn weight_manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        MOSSImageTransformer::load(self.config.clone(), &loader)
            .expect("validated MossImageConfig manifest dry-run")
            .manifest
    }

    /// Verify exact 1-to-1 key and shape bijection against an external `(key, shape)` manifest
    /// (e.g., `crates/tensorfs/families/moss.json` `components.transformer.keys`: 463/463).
    pub fn verify_manifest_bijection<'a>(
        &self,
        actual_keys: impl IntoIterator<Item = (&'a str, &'a [u64])>,
    ) -> strassen::Result<ManifestBijectionReport> {
        let manifest = self.weight_manifest();
        let expected_list = manifest.to_expected_tensors();
        let expected: BTreeMap<String, Vec<u64>> = expected_list
            .iter()
            .map(|t| (t.key.clone(), t.shape.clone()))
            .collect();
        if expected.len() != expected_list.len() {
            return Err(strassen::Error::Weights(format!(
                "duplicate tensor keys in MOSS-Image manifest ({} unique vs {} total)",
                expected.len(),
                expected_list.len()
            )));
        }

        let mut actual: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        let mut duplicates: Vec<String> = Vec::new();
        for (k, shape) in actual_keys {
            if actual.insert(k.to_owned(), shape.to_vec()).is_some() {
                duplicates.push(k.to_owned());
            }
        }
        if !duplicates.is_empty() {
            return Err(strassen::Error::Weights(format!(
                "duplicate keys in actual manifest: {duplicates:?}"
            )));
        }

        let expected_set: BTreeSet<&str> = expected.keys().map(String::as_str).collect();
        let actual_set: BTreeSet<&str> = actual.keys().map(String::as_str).collect();

        let missing: Vec<&str> = expected_set.difference(&actual_set).copied().collect();
        let extra: Vec<&str> = actual_set.difference(&expected_set).copied().collect();
        let mut shape_mismatches: Vec<String> = Vec::new();
        for (k, exp_shape) in &expected {
            if let Some(act_shape) = actual.get(k)
                && act_shape != exp_shape
            {
                shape_mismatches.push(format!("{k}: expected {exp_shape:?}, actual {act_shape:?}"));
            }
        }

        if !missing.is_empty() || !extra.is_empty() || !shape_mismatches.is_empty() {
            return Err(strassen::Error::Weights(format!(
                "MOSS-Image manifest bijection failed (expected={}, actual={}): missing={missing:?}, extra={extra:?}, shape_mismatches={shape_mismatches:?}",
                expected.len(),
                actual.len()
            )));
        }

        let groups = manifest.to_block_group_specs();
        let pinned_count = groups
            .iter()
            .filter(|g| g.kind == strassen::models::BlockGroupKind::PinnedShared)
            .map(|g| g.tensor_keys.len())
            .sum();
        let streamed_block_count = groups
            .iter()
            .filter(|g| g.kind == strassen::models::BlockGroupKind::StreamedBlock)
            .count();
        let streamed_tensor_count = groups
            .iter()
            .filter(|g| g.kind == strassen::models::BlockGroupKind::StreamedBlock)
            .map(|g| g.tensor_keys.len())
            .sum();

        Ok(ManifestBijectionReport {
            expected_count: expected.len(),
            actual_count: actual.len(),
            pinned_count,
            streamed_block_count,
            streamed_tensor_count,
        })
    }

    /// Parse and verify exact 463/463 bijection directly from `moss.json` JSON text.
    pub fn verify_moss_family_json(&self, json_str: &str) -> strassen::Result<ManifestBijectionReport> {
        let root: serde_json::Value = serde_json::from_str(json_str)?;
        let keys_arr = root
            .get("components")
            .and_then(|c| c.get("transformer"))
            .and_then(|t| t.get("keys"))
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                strassen::Error::Config(
                    "moss.json missing components.transformer.keys array".into(),
                )
            })?;

        let mut parsed: Vec<(String, Vec<u64>)> = Vec::with_capacity(keys_arr.len());
        for entry in keys_arr {
            let pair = entry.as_array().ok_or_else(|| {
                strassen::Error::Config("expected [key, shape] pair in moss.json".into())
            })?;
            if pair.len() != 2 {
                return Err(strassen::Error::Config(format!(
                    "expected 2-element [key, shape] pair, got {} elements",
                    pair.len()
                )));
            }
            let key = pair[0].as_str().ok_or_else(|| {
                strassen::Error::Config("tensor key in moss.json must be string".into())
            })?;
            let shape_arr = pair[1].as_array().ok_or_else(|| {
                strassen::Error::Config(format!("tensor shape for {key:?} must be array"))
            })?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for d in shape_arr {
                shape.push(d.as_u64().ok_or_else(|| {
                    strassen::Error::Config(format!("non-u64 dim in shape for {key:?}"))
                })?);
            }
            parsed.push((key.to_owned(), shape));
        }

        self.verify_manifest_bijection(parsed.iter().map(|(k, s)| (k.as_str(), s.as_slice())))
    }
}

impl DitArchitecture for MossImageModel {
    fn family(&self) -> ModelFamily {
        ModelFamily::MossImage
    }

    fn variant_name(&self) -> String {
        if self.config.matches_production() {
            "moss-image-sft".into()
        } else {
            format!(
                "moss-image-custom-{}l-h{}",
                self.config.num_layers, self.config.dim
            )
        }
    }

    fn component_name(&self) -> &'static str {
        "transformer"
    }

    fn class_names(&self) -> &'static [&'static str] {
        &["MOSSImageTransformer"]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weight_manifest().to_expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.weight_manifest().to_block_group_specs()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let total_seq = geom.total_sequence_tokens(MOSS_PATCH_PX) as u64;
        let token_elems = u64::from(geom.batch.max(1)) * total_seq;
        let d = self.config.dim as u64;
        let ff = self.config.ffn_dim as u64;
        // Stream + Q/K/V + attn out + SiTU up_gate (2*ff) + bounded BF16 scratch cushion.
        token_elems * (5 * d + 2 * ff) * 2 + 64 * 1024 * 1024
    }

    fn default_schedule(&self, _geom: &DenoiseGeometry, steps: usize, _turbo: bool) -> Vec<f64> {
        build_schedule(
            FlowScheduleKind::MossSnapped {
                num_train_timesteps: MOSS_DEFAULT_TRAIN_TIMESTEPS,
                shift: MOSS_DEFAULT_SHIFT,
                training_shift: MOSS_DEFAULT_TRAINING_SHIFT,
            },
            steps.max(1),
        )
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let d = self.config.dim;
        let ff = self.config.ffn_dim;
        let heads = self.config.num_heads;
        let head_dim = self.config.head_dim;
        let seq_len = geom.total_sequence_tokens(MOSS_PATCH_PX);
        let p = format!("layers.{block_index}");
        let fused_quant = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);

        let lin = |label: &str, key: String, i: usize, o: usize| BlockKernelOp::Linear {
            label: label.into(),
            lane: moss_tensor_lane(lane, &key),
            weight_key: key,
            in_features: i,
            out_features: o,
        };

        BlockGraphSpec {
            block_index,
            name: p.clone(),
            region_bytes: 0,
            estimated_ms: 4.5,
            ops: vec![
                BlockKernelOp::ModulatedNorm {
                    label: "adaln_rms_attn".into(),
                    hidden_dim: d,
                    fused_with_quant: fused_quant,
                },
                lin("q", format!("{p}.proj.q.weight"), d, d),
                lin("k", format!("{p}.proj.k.weight"), d, d),
                lin("v", format!("{p}.proj.v.weight"), d, d),
                BlockKernelOp::QkRmsNormRope {
                    label: "qk_rms_rope_split_half".into(),
                    heads,
                    head_dim,
                    interleaved: false,
                },
                BlockKernelOp::Attention {
                    label: "self_attn".into(),
                    heads,
                    head_dim,
                    seq_len,
                },
                lin("o", format!("{p}.proj.o.weight"), d, d),
                BlockKernelOp::ModulatedNorm {
                    label: "adaln_rms_ffn".into(),
                    hidden_dim: d,
                    fused_with_quant: fused_quant,
                },
                lin("ffn_up_gate", format!("{p}.proj.ffn_up_gate.weight"), d, 2 * ff),
                BlockKernelOp::GatedMlpResidual {
                    label: "situ_ffn".into(),
                    hidden_dim: d,
                    ff_dim: ff,
                },
                lin("ffn_down", format!("{p}.proj.ffn_down.weight"), ff, d),
            ],
        }
    }
}
