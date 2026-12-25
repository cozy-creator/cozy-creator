//! SeedVR2 7B configuration, validation, checkpoint component detection, and exact
//! 1128-tensor (`NaDiT`) / 250-tensor (`VideoAutoencoderKLWrapper`) / 2-tensor (`Conditioning`)
//! weight specifications.

use serde::{Deserialize, Serialize};
use strassen::prelude::DType;
use strassen::{Error, Result};
use tensorfs::format::Component;

/// Canonical architecture identifier (`model` component config `architecture`).
pub const ARCHITECTURE_NAME: &str = "SeedVR2-7B";

/// Default SeedVR2 7B model reference (`bytedance-seed/seedvr2-7b@0.1.1`, `bf16` + `int8` lanes).
pub const DEFAULT_MODEL_ID: &str = "bytedance-seed/seedvr2-7b@0.1.1";

/// Checkpoint component names (`bytedance-seed/seedvr2-7b@0.1.1`).
pub const DIT_COMPONENT_NAME: &str = "dit";
pub const VAE_COMPONENT_NAME: &str = "vae";
pub const CONDITIONING_COMPONENT_NAME: &str = "conditioning";

/// Exact tensor counts in `bytedance-seed/seedvr2-7b@0.1.1`.
pub const SEEDVR2_DIT_EXPECTED_TENSOR_COUNT: usize = 1128; // 12 shared + 36 * 31 block tensors
pub const SEEDVR2_VAE_EXPECTED_TENSOR_COUNT: usize = 250;
pub const SEEDVR2_CONDITIONING_EXPECTED_TENSOR_COUNT: usize = 2;

/// Fixed one-step distilled diffusion schedule endpoint (`t = 1000.0`, `sigma = 1.0`).
pub const SEEDVR2_FIXED_TIMESTEP: f64 = 1000.0;

/// Maximum DiT 2×2 patch tokens restored together in one temporal piece (matches upstream `PIECE`).
pub const SEEDVR2_DIT_MAX_PIECE_TOKENS: usize = 131_072;

fn component_tensor_shape<'a>(component: &'a Component, key: &str) -> Option<&'a [u64]> {
    component
        .tensors
        .iter()
        .find(|t| t.key == key)
        .map(|t| t.shape.as_slice())
}

fn count_indexed_prefix(component: &Component, prefix: &str) -> Option<usize> {
    let mut max_idx: Option<usize> = None;
    for t in &component.tensors {
        let Some(rest) = t.key.strip_prefix(prefix) else {
            continue;
        };
        let Some((idx_str, _)) = rest.split_once('.') else {
            continue;
        };
        if let Ok(idx) = idx_str.parse::<usize>() {
            max_idx = Some(max_idx.map_or(idx, |m| m.max(idx)));
        }
    }
    max_idx.map(|m| m + 1)
}

/// Configuration for `NaDiT` (SeedVR2 7B Native-Resolution Diffusion Transformer, 1128 tensors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SeedVr2DitConfig {
    /// Concatenated input channels (`16` noise + `16` latent_blur + `1` ones mask = `33`).
    pub vid_in_channels: usize,
    /// Output velocity / latent channels (`16`).
    pub vid_out_channels: usize,
    /// Video hidden width (`3072`).
    pub vid_dim: usize,
    /// Conditioning text embedding input width (`5120`).
    pub txt_in_dim: usize,
    /// Text hidden width (`3072`).
    pub txt_dim: usize,
    /// Sinusoidal timestep embedding dimension (`256`).
    pub sinusoidal_dim: usize,
    /// AdaSingle embedding output width (`6 * vid_dim = 18432`).
    pub emb_dim: usize,
    /// Attention heads (`24`).
    pub heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// MLP expansion factor (`4`, giving `12288`).
    pub expand_ratio: usize,
    /// RMSNorm epsilon (`1e-5`).
    pub norm_eps: f32,
    /// 3D patch size `[t, h, w]` (`[1, 2, 2]`).
    pub patch_size: [usize; 3],
    /// Transformer block count (`36`).
    pub num_layers: usize,
    /// 720p window grid `[nt, nh, nw]` (`[4, 3, 3]`).
    pub window: [usize; 3],
    /// Positive conditioning token length (`58`).
    pub text_tokens: usize,
    /// 3D pixel RoPE frequency count per axis (`(head_dim / 2) / 3 / 2 = 10` -> 60 rotated dims).
    pub rope_freq_count: usize,
    /// 3D pixel RoPE `max_freq` (`256.0`, so frequencies span `[1, 128] * pi`).
    pub rope_max_freq: f32,
}

impl Default for SeedVr2DitConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl SeedVr2DitConfig {
    /// Canonical SeedVR2 7B `NaDiT` (`configs_7b/main.yaml`, 1128 tensors).
    pub fn canonical() -> Self {
        Self {
            vid_in_channels: 33,
            vid_out_channels: 16,
            vid_dim: 3072,
            txt_in_dim: 5120,
            txt_dim: 3072,
            sinusoidal_dim: 256,
            emb_dim: 6 * 3072,
            heads: 24,
            head_dim: 128,
            expand_ratio: 4,
            norm_eps: 1e-5,
            patch_size: [1, 2, 2],
            num_layers: 36,
            window: [4, 3, 3],
            text_tokens: 58,
            rope_freq_count: 10,
            rope_max_freq: 256.0,
        }
    }

    /// Compact valid `NaDiT` config (`heads=2, head_dim=64, 2 layers`) for deterministic CPU and
    /// `sm_89`/`sm_120` CUDA parity & plan-bind tests.
    pub fn tiny_test() -> Self {
        Self {
            vid_in_channels: 9, // 4 noise + 4 cond + 1 mask
            vid_out_channels: 4,
            vid_dim: 128,
            txt_in_dim: 64,
            txt_dim: 128,
            sinusoidal_dim: 32,
            emb_dim: 6 * 128,
            heads: 2,
            head_dim: 64,
            expand_ratio: 2,
            norm_eps: 1e-5,
            patch_size: [1, 2, 2],
            num_layers: 2,
            window: [2, 2, 2],
            text_tokens: 6,
            rope_freq_count: 5, // (64/2)/3 = 10 -> 5 pairs per axis -> 30 rotated dims
            rope_max_freq: 256.0,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.vid_dim == 0 || self.txt_dim == 0 || self.heads == 0 || self.head_dim == 0 {
            return Err(Error::Config("SeedVr2DitConfig requires positive dims/heads".into()));
        }
        if self.vid_dim != self.heads * self.head_dim || self.txt_dim != self.vid_dim {
            return Err(Error::Config(format!(
                "SeedVr2DitConfig vid_dim={} txt_dim={} must equal heads*head_dim={}",
                self.vid_dim,
                self.txt_dim,
                self.heads * self.head_dim
            )));
        }
        if self.emb_dim != 6 * self.vid_dim {
            return Err(Error::Config(format!(
                "SeedVr2DitConfig emb_dim={} must equal 6*vid_dim={}",
                self.emb_dim,
                6 * self.vid_dim
            )));
        }
        if self.vid_in_channels != self.vid_out_channels * 2 + 1 {
            return Err(Error::Config(format!(
                "SeedVr2DitConfig vid_in_channels={} must equal 2*vid_out_channels+1={}",
                self.vid_in_channels,
                self.vid_out_channels * 2 + 1
            )));
        }
        if self.patch_size != [1, 2, 2] {
            return Err(Error::Config(format!(
                "SeedVr2DitConfig requires patch_size [1, 2, 2], got {:?}",
                self.patch_size
            )));
        }
        if self.num_layers == 0 || self.expand_ratio == 0 || self.text_tokens == 0 {
            return Err(Error::Config(
                "SeedVr2DitConfig requires positive num_layers, expand_ratio, text_tokens".into(),
            ));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(Error::Config("SeedVr2DitConfig norm_eps must be finite and positive".into()));
        }
        if self.rope_freq_count * 6 > self.head_dim {
            return Err(Error::Config(format!(
                "SeedVr2DitConfig 6*rope_freq_count={} exceeds head_dim={}",
                self.rope_freq_count * 6,
                self.head_dim
            )));
        }
        Ok(())
    }

    pub fn patch_in_dim(&self) -> usize {
        self.vid_in_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }

    pub fn patch_out_dim(&self) -> usize {
        self.vid_out_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }

    pub fn mlp_hidden_dim(&self) -> usize {
        self.vid_dim * self.expand_ratio
    }

    /// Exact tensor specification list (`1128` tensors for [`Self::canonical`], matching
    /// `bytedance-seed/seedvr2-7b@0.1.1` `dit` component verbatim).
    pub fn weight_specs(&self, dtype: DType) -> Result<Vec<(String, Vec<usize>, DType)>> {
        self.validate()?;
        let d = self.vid_dim;
        let mlp_h = self.mlp_hidden_dim();
        let mut specs = Vec::with_capacity(12 + self.num_layers * 31);
        let mut push = |key: String, shape: Vec<usize>| specs.push((key, shape, dtype));

        // 10 input/time shared tensors + 2 output tensors = 12 shared tensors.
        push("vid_in.proj.weight".into(), vec![d, self.patch_in_dim()]);
        push("vid_in.proj.bias".into(), vec![d]);
        push("txt_in.weight".into(), vec![d, self.txt_in_dim]);
        push("txt_in.bias".into(), vec![d]);
        push("emb_in.proj_in.weight".into(), vec![d, self.sinusoidal_dim]);
        push("emb_in.proj_in.bias".into(), vec![d]);
        push("emb_in.proj_hid.weight".into(), vec![d, d]);
        push("emb_in.proj_hid.bias".into(), vec![d]);
        push("emb_in.proj_out.weight".into(), vec![self.emb_dim, d]);
        push("emb_in.proj_out.bias".into(), vec![self.emb_dim]);

        // 31 tensors per NaMMSRTransformerBlock.
        for i in 0..self.num_layers {
            let p = format!("blocks.{i}");
            push(format!("{p}.attn.proj_qkv.vid.weight"), vec![3 * d, d]);
            push(format!("{p}.attn.proj_qkv.txt.weight"), vec![3 * d, d]);
            push(format!("{p}.attn.proj_out.vid.weight"), vec![d, d]);
            push(format!("{p}.attn.proj_out.vid.bias"), vec![d]);
            push(format!("{p}.attn.proj_out.txt.weight"), vec![d, d]);
            push(format!("{p}.attn.proj_out.txt.bias"), vec![d]);
            push(format!("{p}.attn.norm_q.vid.weight"), vec![self.head_dim]);
            push(format!("{p}.attn.norm_q.txt.weight"), vec![self.head_dim]);
            push(format!("{p}.attn.norm_k.vid.weight"), vec![self.head_dim]);
            push(format!("{p}.attn.norm_k.txt.weight"), vec![self.head_dim]);
            push(format!("{p}.attn.rope.rope.freqs"), vec![self.rope_freq_count]);
            push(format!("{p}.mlp.vid.proj_in.weight"), vec![mlp_h, d]);
            push(format!("{p}.mlp.vid.proj_in.bias"), vec![mlp_h]);
            push(format!("{p}.mlp.vid.proj_out.weight"), vec![d, mlp_h]);
            push(format!("{p}.mlp.vid.proj_out.bias"), vec![d]);
            push(format!("{p}.mlp.txt.proj_in.weight"), vec![mlp_h, d]);
            push(format!("{p}.mlp.txt.proj_in.bias"), vec![mlp_h]);
            push(format!("{p}.mlp.txt.proj_out.weight"), vec![d, mlp_h]);
            push(format!("{p}.mlp.txt.proj_out.bias"), vec![d]);
            for branch in ["vid", "txt"] {
                for layer in ["attn", "mlp"] {
                    for part in ["shift", "scale", "gate"] {
                        push(format!("{p}.ada.{branch}.{layer}_{part}"), vec![d]);
                    }
                }
            }
        }

        push("vid_out.proj.weight".into(), vec![self.patch_out_dim(), d]);
        push("vid_out.proj.bias".into(), vec![self.patch_out_dim()]);

        Ok(specs)
    }

    /// Infer [`SeedVr2DitConfig`] from a `tensorfs` `dit` component (and optional `conditioning`
    /// component for `text_tokens`).
    pub fn from_component(dit: &Component, cond: Option<&Component>) -> Result<Self> {
        let shape_of = |key: &str, rank: usize| -> Result<&[u64]> {
            let s = component_tensor_shape(dit, key)
                .ok_or_else(|| Error::Weights(format!("SeedVR2 dit missing tensor {key:?}")))?;
            if s.len() != rank {
                return Err(Error::Weights(format!(
                    "SeedVR2 dit tensor {key:?} expected rank {rank}, got shape {s:?}"
                )));
            }
            Ok(s)
        };
        let vid_in = shape_of("vid_in.proj.weight", 2)?;
        let txt_in = shape_of("txt_in.weight", 2)?;
        let emb_in = shape_of("emb_in.proj_in.weight", 2)?;
        let emb_out = shape_of("emb_in.proj_out.weight", 2)?;
        let norm_q = shape_of("blocks.0.attn.norm_q.vid.weight", 1)?;
        let mlp_in = shape_of("blocks.0.mlp.vid.proj_in.weight", 2)?;
        let vid_out = shape_of("vid_out.proj.weight", 2)?;
        let num_layers = count_indexed_prefix(dit, "blocks.")
            .ok_or_else(|| Error::Weights("SeedVR2 dit missing blocks.<i/> tensors".into()))?;

        let vid_dim = vid_in[0] as usize;
        let head_dim = norm_q[0] as usize;
        let patch_area = 4usize; // patch_size = [1, 2, 2]
        if !(vid_in[1] as usize).is_multiple_of(patch_area)
            || !(vid_out[0] as usize).is_multiple_of(patch_area)
        {
            return Err(Error::Weights(format!(
                "SeedVR2 dit patch dims not divisible by {patch_area}: vid_in={vid_in:?}, vid_out={vid_out:?}"
            )));
        }
        if vid_dim == 0 || !(mlp_in[0] as usize).is_multiple_of(vid_dim) {
            return Err(Error::Weights(format!(
                "SeedVR2 dit mlp_in {mlp_in:?} not divisible by vid_dim {vid_dim}"
            )));
        }
        let heads = vid_dim / head_dim.max(1);
        let vid_in_channels = (vid_in[1] as usize) / patch_area;
        let vid_out_channels = (vid_out[0] as usize) / patch_area;
        let rope_freq_count = component_tensor_shape(dit, "blocks.0.attn.rope.rope.freqs")
            .and_then(|s| s.first().copied())
            .map_or((head_dim / 2) / 6, |v| v as usize);
        let text_tokens = cond
            .and_then(|c| component_tensor_shape(c, "positive"))
            .and_then(|s| s.first().copied())
            .map_or(58, |v| v as usize);

        let mut cfg = Self::canonical();
        cfg.vid_in_channels = vid_in_channels;
        cfg.vid_out_channels = vid_out_channels;
        cfg.vid_dim = vid_dim;
        cfg.txt_in_dim = txt_in[1] as usize;
        cfg.txt_dim = txt_in[0] as usize;
        cfg.sinusoidal_dim = emb_in[1] as usize;
        cfg.emb_dim = emb_out[0] as usize;
        cfg.heads = heads;
        cfg.head_dim = head_dim;
        cfg.expand_ratio = (mlp_in[0] as usize) / vid_dim.max(1);
        cfg.num_layers = num_layers;
        cfg.rope_freq_count = rope_freq_count;
        cfg.text_tokens = text_tokens;
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Configuration for `VideoAutoencoderKLWrapper` (`s8_c16_t4_inflation_sd3.yaml`, 250 tensors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SeedVr2VaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub latent_channels: usize,
    pub block_out_channels: [usize; 4],
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub temporal_scale_num: usize,
    pub spatial_downsample_factor: usize,
    pub temporal_downsample_factor: usize,
    pub slicing_sample_min_size: usize,
    pub slicing_latent_min_size: usize,
    pub scaling_factor: f32,
}

impl Default for SeedVr2VaeConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl SeedVr2VaeConfig {
    /// Canonical SeedVR2 7B 3D Causal VAE (`s8_c16_t4_inflation_sd3.yaml`, 250 tensors).
    pub fn canonical() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 16,
            block_out_channels: [128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            norm_eps: 1e-6,
            temporal_scale_num: 2,
            spatial_downsample_factor: 8,
            temporal_downsample_factor: 4,
            slicing_sample_min_size: 4,
            slicing_latent_min_size: 1,
            scaling_factor: 0.9152,
        }
    }

    /// Compact valid 3D Causal VAE config for fast CPU & CUDA parity tests.
    pub fn tiny_test() -> Self {
        Self {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 4,
            block_out_channels: [8, 16, 16, 16],
            layers_per_block: 1,
            norm_num_groups: 4,
            norm_eps: 1e-6,
            temporal_scale_num: 2,
            spatial_downsample_factor: 8,
            temporal_downsample_factor: 4,
            slicing_sample_min_size: 4,
            slicing_latent_min_size: 1,
            scaling_factor: 0.9152,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.in_channels != 3 || self.out_channels != 3 {
            return Err(Error::Config("SeedVr2VaeConfig requires 3 RGB channels".into()));
        }
        if self.latent_channels == 0 || self.layers_per_block == 0 || self.norm_num_groups == 0 {
            return Err(Error::Config("SeedVr2VaeConfig requires positive channels/layers/groups".into()));
        }
        for &c in &self.block_out_channels {
            if c == 0 || !c.is_multiple_of(self.norm_num_groups) {
                return Err(Error::Config(format!(
                    "SeedVr2VaeConfig block channel {c} not divisible by norm_num_groups {}",
                    self.norm_num_groups
                )));
            }
        }
        if !self.scaling_factor.is_finite() || self.scaling_factor <= 0.0 {
            return Err(Error::Config("SeedVr2VaeConfig scaling_factor must be positive".into()));
        }
        Ok(())
    }

    /// Whether encoder `down_blocks[i]` downsamples temporally (`i >= 4 - temporal_scale_num - 1`).
    pub fn down_block_is_temporal(&self, block_idx: usize) -> bool {
        block_idx < 3 && block_idx >= 4usize.saturating_sub(self.temporal_scale_num + 1)
    }

    /// Whether decoder `up_blocks[i]` upsamples temporally (`i < temporal_scale_num`).
    pub fn up_block_is_temporal(&self, block_idx: usize) -> bool {
        block_idx < self.temporal_scale_num
    }

    /// Exact tensor specification list (`250` tensors for [`Self::canonical`], matching
    /// `bytedance-seed/seedvr2-7b@0.1.1` `vae` component verbatim).
    pub fn weight_specs(&self, dtype: DType) -> Result<Vec<(String, Vec<usize>, DType)>> {
        self.validate()?;
        let mut specs = Vec::with_capacity(250);
        fn push_t(specs: &mut Vec<(String, Vec<usize>, DType)>, dtype: DType, key: String, shape: Vec<usize>) {
            specs.push((key, shape, dtype));
        }
        fn push_resnet(
            specs: &mut Vec<(String, Vec<usize>, DType)>,
            dtype: DType,
            prefix: String,
            in_c: usize,
            out_c: usize,
        ) {
            push_t(specs, dtype, format!("{prefix}.norm1.weight"), vec![in_c]);
            push_t(specs, dtype, format!("{prefix}.norm1.bias"), vec![in_c]);
            push_t(specs, dtype, format!("{prefix}.conv1.weight"), vec![out_c, in_c, 3, 3, 3]);
            push_t(specs, dtype, format!("{prefix}.conv1.bias"), vec![out_c]);
            push_t(specs, dtype, format!("{prefix}.norm2.weight"), vec![out_c]);
            push_t(specs, dtype, format!("{prefix}.norm2.bias"), vec![out_c]);
            push_t(specs, dtype, format!("{prefix}.conv2.weight"), vec![out_c, out_c, 3, 3, 3]);
            push_t(specs, dtype, format!("{prefix}.conv2.bias"), vec![out_c]);
            if in_c != out_c {
                push_t(specs, dtype, format!("{prefix}.conv_shortcut.weight"), vec![out_c, in_c, 1, 1, 1]);
                push_t(specs, dtype, format!("{prefix}.conv_shortcut.bias"), vec![out_c]);
            }
        }
        fn push_mid(specs: &mut Vec<(String, Vec<usize>, DType)>, dtype: DType, prefix: &str, c: usize) {
            push_t(specs, dtype, format!("{prefix}.mid_block.attentions.0.group_norm.weight"), vec![c]);
            push_t(specs, dtype, format!("{prefix}.mid_block.attentions.0.group_norm.bias"), vec![c]);
            for proj in ["to_q", "to_k", "to_v", "to_out.0"] {
                push_t(specs, dtype, format!("{prefix}.mid_block.attentions.0.{proj}.weight"), vec![c, c]);
                push_t(specs, dtype, format!("{prefix}.mid_block.attentions.0.{proj}.bias"), vec![c]);
            }
            push_resnet(specs, dtype, format!("{prefix}.mid_block.resnets.0"), c, c);
            push_resnet(specs, dtype, format!("{prefix}.mid_block.resnets.1"), c, c);
        }

        // Encoder.
        let c0 = self.block_out_channels[0];
        push_t(&mut specs, dtype, "encoder.conv_in.weight".into(), vec![c0, self.in_channels, 3, 3, 3]);
        push_t(&mut specs, dtype, "encoder.conv_in.bias".into(), vec![c0]);
        let mut cur_c = c0;
        for (bi, &out_c) in self.block_out_channels.iter().enumerate() {
            for li in 0..self.layers_per_block {
                let in_c = if li == 0 { cur_c } else { out_c };
                push_resnet(&mut specs, dtype, format!("encoder.down_blocks.{bi}.resnets.{li}"), in_c, out_c);
            }
            cur_c = out_c;
            if bi < 3 {
                let kt = if self.down_block_is_temporal(bi) { 3 } else { 1 };
                push_t(
                    &mut specs,
                    dtype,
                    format!("encoder.down_blocks.{bi}.downsamplers.0.conv.weight"),
                    vec![out_c, out_c, kt, 3, 3],
                );
                push_t(
                    &mut specs,
                    dtype,
                    format!("encoder.down_blocks.{bi}.downsamplers.0.conv.bias"),
                    vec![out_c],
                );
            }
        }
        push_mid(&mut specs, dtype, "encoder", cur_c);
        push_t(&mut specs, dtype, "encoder.conv_norm_out.weight".into(), vec![cur_c]);
        push_t(&mut specs, dtype, "encoder.conv_norm_out.bias".into(), vec![cur_c]);
        push_t(
            &mut specs,
            dtype,
            "encoder.conv_out.weight".into(),
            vec![2 * self.latent_channels, cur_c, 3, 3, 3],
        );
        push_t(&mut specs, dtype, "encoder.conv_out.bias".into(), vec![2 * self.latent_channels]);

        // Decoder.
        let mut rev_channels = self.block_out_channels;
        rev_channels.reverse();
        let d0 = rev_channels[0];
        push_t(
            &mut specs,
            dtype,
            "decoder.conv_in.weight".into(),
            vec![d0, self.latent_channels, 3, 3, 3],
        );
        push_t(&mut specs, dtype, "decoder.conv_in.bias".into(), vec![d0]);
        let mut prev_c = d0;
        for (bi, &out_c) in rev_channels.iter().enumerate() {
            for li in 0..=self.layers_per_block {
                let in_c = if li == 0 { prev_c } else { out_c };
                push_resnet(&mut specs, dtype, format!("decoder.up_blocks.{bi}.resnets.{li}"), in_c, out_c);
            }
            prev_c = out_c;
            if bi < 3 {
                let factor = if self.up_block_is_temporal(bi) { 8 } else { 4 };
                push_t(
                    &mut specs,
                    dtype,
                    format!("decoder.up_blocks.{bi}.upsamplers.0.conv.weight"),
                    vec![out_c, out_c, 3, 3, 3],
                );
                push_t(
                    &mut specs,
                    dtype,
                    format!("decoder.up_blocks.{bi}.upsamplers.0.conv.bias"),
                    vec![out_c],
                );
                push_t(
                    &mut specs,
                    dtype,
                    format!("decoder.up_blocks.{bi}.upsamplers.0.upscale_conv.weight"),
                    vec![out_c * factor, out_c, 1, 1, 1],
                );
                push_t(
                    &mut specs,
                    dtype,
                    format!("decoder.up_blocks.{bi}.upsamplers.0.upscale_conv.bias"),
                    vec![out_c * factor],
                );
            }
        }
        push_mid(&mut specs, dtype, "decoder", d0);
        push_t(&mut specs, dtype, "decoder.conv_norm_out.weight".into(), vec![prev_c]);
        push_t(&mut specs, dtype, "decoder.conv_norm_out.bias".into(), vec![prev_c]);
        push_t(
            &mut specs,
            dtype,
            "decoder.conv_out.weight".into(),
            vec![self.out_channels, prev_c, 3, 3, 3],
        );
        push_t(&mut specs, dtype, "decoder.conv_out.bias".into(), vec![self.out_channels]);

        Ok(specs)
    }

    pub fn from_component(vae: &Component) -> Result<Self> {
        let shape_of = |key: &str, rank: usize| -> Result<&[u64]> {
            let s = component_tensor_shape(vae, key)
                .ok_or_else(|| Error::Weights(format!("SeedVR2 vae missing tensor {key:?}")))?;
            if s.len() != rank {
                return Err(Error::Weights(format!(
                    "SeedVR2 vae tensor {key:?} expected rank {rank}, got shape {s:?}"
                )));
            }
            Ok(s)
        };
        let enc_in = shape_of("encoder.conv_in.weight", 5)?;
        let enc_out = shape_of("encoder.conv_out.weight", 5)?;
        let dec_in = shape_of("decoder.conv_in.weight", 5)?;
        let dec_out = shape_of("decoder.conv_out.weight", 5)?;
        let mut block_out_channels = [128usize; 4];
        for (i, slot) in block_out_channels.iter_mut().enumerate() {
            let w = shape_of(&format!("encoder.down_blocks.{i}.resnets.0.conv1.weight"), 5)?;
            *slot = w[0] as usize;
        }
        let layers_per_block =
            count_indexed_prefix(vae, "encoder.down_blocks.0.resnets.").unwrap_or(2);
        let mut cfg = Self::canonical();
        cfg.in_channels = enc_in[1] as usize;
        cfg.out_channels = dec_out[0] as usize;
        cfg.latent_channels = dec_in[1] as usize;
        if enc_out[0] as usize != 2 * cfg.latent_channels {
            return Err(Error::Config(format!(
                "SeedVR2 vae encoder.conv_out {} != 2 * latent_channels {}",
                enc_out[0], cfg.latent_channels
            )));
        }
        cfg.block_out_channels = block_out_channels;
        cfg.layers_per_block = layers_per_block;
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Complete SeedVR2 7B model configuration (`NaDiT` + `VideoAutoencoderKLWrapper`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SeedVr2Config {
    pub dit: SeedVr2DitConfig,
    pub vae: SeedVr2VaeConfig,
}

impl SeedVr2Config {
    pub fn canonical() -> Self {
        Self {
            dit: SeedVr2DitConfig::canonical(),
            vae: SeedVr2VaeConfig::canonical(),
        }
    }

    pub fn tiny_test() -> Self {
        Self {
            dit: SeedVr2DitConfig::tiny_test(),
            vae: SeedVr2VaeConfig::tiny_test(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.dit.validate()?;
        self.vae.validate()?;
        if self.dit.vid_out_channels != self.vae.latent_channels {
            return Err(Error::Config(format!(
                "SeedVr2Config dit.vid_out_channels {} != vae.latent_channels {}",
                self.dit.vid_out_channels, self.vae.latent_channels
            )));
        }
        Ok(())
    }
}

pub fn looks_like_seedvr2_dit_component(comp: &Component) -> bool {
    let has = |k: &str| comp.tensors.iter().any(|t| t.key == k);
    has("vid_in.proj.weight")
        && has("txt_in.weight")
        && has("emb_in.proj_out.weight")
        && has("blocks.0.attn.proj_qkv.vid.weight")
        && has("blocks.0.ada.vid.attn_shift")
        && has("vid_out.proj.weight")
}

pub fn looks_like_seedvr2_vae_component(comp: &Component) -> bool {
    let has = |k: &str| comp.tensors.iter().any(|t| t.key == k);
    has("encoder.conv_in.weight")
        && has("encoder.down_blocks.0.downsamplers.0.conv.weight")
        && has("decoder.up_blocks.0.upsamplers.0.upscale_conv.weight")
        && has("decoder.conv_out.weight")
}

pub fn looks_like_seedvr2_conditioning_component(comp: &Component) -> bool {
    let has = |k: &str| comp.tensors.iter().any(|t| t.key == k);
    has("positive") && comp.tensors.len() <= 4
}
