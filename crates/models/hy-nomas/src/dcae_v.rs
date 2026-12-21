//! Apache/MIT-clean **`DC-AE-V` (`dc-ae-v-1.0-f32t4c32`)** 3D video encoder and decoder
//! authored cleanly on `strassen::author::Net` + `strassen::exec::CudaExecBackend` +
//! `OomStepDownRunner` (`#![forbid(unsafe_code)]`).
//!
//! Provides the Hy-Nomas I2V reference encoder (120× repeated-frame reference seeding) and
//! optional alternative video decoder (`DecoderKind::DcAeV`, with temporal chunking and spatial
//! feather tiling). Hy-Nomas defaults to [`crate::pixelumm::PixelUmmDecoder`]
//! (`DecoderKind::PixelUmm`) for video decoding.
//!
//! Architecture (`f32t4c32`, compression `32×` spatial, `4×` temporal, `32` latent channels):
//! - `width_list = [128, 256, 512, 512, 1024, 1024, 1024]`
//! - `depth_list = [0, 5, 10, 4, 4, 4, 4]`
//! - Encoder (`169` tensors) + Decoder (`171` tensors) = `340` canonical tensors.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::DType;
use strassen::author::{
    AuthorResult, BiasMode, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver,
    WeightSlot, compile_plan_for, decode_f32_slice, encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, HardwareBudget, OpGraph, OpKind, PlanLadder,
    TensorDesc, WeightByteSource, WeightEncoding,
};
use strassen::models::ExpectedTensor;
use strassen::{Error, Result};
use tensorfs::format::Body;
use tensorfs::store::Checkpoint;

use crate::dit::{
    cozy_dtype_to_strassen, encoding_for_dtype, execute_plan_with_stepdown, repeat_axis,
    synthetic_vals,
};

/// Configuration for `DC-AE-V` (`f32t4c32` canonical or tiny test variant).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DcaeVConfig {
    pub in_channels: usize,
    pub latent_channels: usize,
    /// Per-stage channel widths (canonical: `[128, 256, 512, 512, 1024, 1024, 1024]`).
    pub width_list: Vec<usize>,
    /// Per-stage residual block counts (canonical: `[0, 5, 10, 4, 4, 4, 4]`).
    pub depth_list: Vec<usize>,
    /// Per-stage `(spatial_factor, temporal_factor)` for stage transitions `0..num_stages-1`.
    pub stage_factors: Vec<(usize, usize)>,
    /// `(spatial_factor, temporal_factor)` for `encoder.project_in` and `decoder.project_out`.
    pub io_factor: (usize, usize),
    /// Temporal chunk length in pixel frames (`40` canonical = `10` latent frames).
    pub temporal_chunk_frames: usize,
}

impl Default for DcaeVConfig {
    fn default() -> Self {
        Self::f32t4c32()
    }
}

impl DcaeVConfig {
    /// Canonical `dc-ae-v-1.0-f32t4c32` configuration (`169` encoder + `171` decoder = `340` tensors).
    pub fn f32t4c32() -> Self {
        Self {
            in_channels: 3,
            latent_channels: 32,
            width_list: vec![128, 256, 512, 512, 1024, 1024, 1024],
            depth_list: vec![0, 5, 10, 4, 4, 4, 4],
            stage_factors: vec![(2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (1, 4)],
            io_factor: (2, 1),
            temporal_chunk_frames: 40,
        }
    }

    /// Tiny synthetic DC-AE-V (`spatial = 4`, `temporal = 2`, `latent_channels = 4`) for fast CPU tests.
    pub fn tiny_test() -> Self {
        Self {
            in_channels: 3,
            latent_channels: 4,
            width_list: vec![8, 8, 16],
            depth_list: vec![0, 1, 1],
            stage_factors: vec![(2, 1), (2, 2)],
            io_factor: (2, 1),
            temporal_chunk_frames: 4,
        }
    }

    /// Total spatial downsampling/upsampling factor (`32` canonical, `4` tiny).
    pub fn spatial_compression(&self) -> usize {
        let mut s = self.io_factor.0;
        for (sid, &d) in self.depth_list.iter().enumerate() {
            if sid + 1 < self.width_list.len() && d > 0 {
                s *= self.stage_factors[sid].0;
            }
        }
        s
    }

    /// Total temporal downsampling/upsampling factor (`4` canonical, `2` tiny).
    pub fn temporal_compression(&self) -> usize {
        let mut t = self.io_factor.1;
        for (sid, &d) in self.depth_list.iter().enumerate() {
            if sid + 1 < self.width_list.len() && d > 0 {
                t *= self.stage_factors[sid].1;
            }
        }
        t
    }

    pub fn entry_width(&self) -> usize {
        if self.depth_list[0] > 0 {
            self.width_list[0]
        } else {
            self.width_list[1]
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.width_list.len() < 2
            || self.width_list.len() != self.depth_list.len()
            || self.stage_factors.len() + 1 != self.width_list.len()
        {
            return Err(Error::Config(
                "DcaeVConfig width_list, depth_list, and stage_factors length mismatch".into(),
            ));
        }
        Ok(())
    }
}

/// Tiling settings for low-VRAM `DC-AE-V` encoding/decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DcaeVTileConfig {
    /// Latent frames per temporal decode/encode chunk (`10` canonical = 40 pixel frames).
    pub temporal_tile_latents: usize,
    /// Optional spatial tile size in latent units (`None` = full frame; e.g. `Some(16)` for low-VRAM tiling).
    pub spatial_tile_latents: Option<usize>,
    /// Overlap in latent units when spatial tiling is active.
    pub spatial_overlap_latents: usize,
}

impl Default for DcaeVTileConfig {
    fn default() -> Self {
        Self {
            temporal_tile_latents: 2,
            spatial_tile_latents: Some(8),
            spatial_overlap_latents: 2,
        }
    }
}

impl DcaeVTileConfig {
    /// Select a VRAM-appropriate temporal & spatial tiling configuration for `DC-AE-V` (`f32t4c32`).
    pub fn for_vram(vram_bytes: u64) -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        if vram_bytes >= 64 * GIB {
            Self {
                temporal_tile_latents: 10,
                spatial_tile_latents: None,
                spatial_overlap_latents: 0,
            }
        } else if vram_bytes >= 32 * GIB {
            Self {
                temporal_tile_latents: 4,
                spatial_tile_latents: None,
                spatial_overlap_latents: 0,
            }
        } else if vram_bytes >= 20 * GIB {
            Self {
                temporal_tile_latents: 2,
                spatial_tile_latents: Some(16),
                spatial_overlap_latents: 2,
            }
        } else {
            Self::default()
        }
    }
}

// ============================================================================
// Pure `strassen::author::Net` 3D Building Blocks (`RMSNorm3d`, PixelShuffle3d)
// ============================================================================

/// Channel-wise 3D RMSNorm with affine `weight` and `bias` on `[B, C, T, H, W]`.
fn rms_norm_3d_net<'p>(net: &Net<'p>, name: &str, x: Value<'p>) -> AuthorResult<Value<'p>> {
    let desc = net.desc(x)?;
    let [b, c, t, h, w] = [
        desc.shape[0],
        desc.shape[1],
        desc.shape[2],
        desc.shape[3],
        desc.shape[4],
    ];
    let spatial = t * h * w;
    let flat = net.reshape(x, [b, c, spatial])?;
    let last = net.permute(flat, &[0, 2, 1])?; // [B, T*H*W, C]
    let normed = net.rms_norm_weighted(name, last, 1e-5)?;
    let bias = net.weight_tensor(&format!("{name}.bias"), &[c], desc.dtype)?;
    let bias_3d = net.reshape(bias, [1, 1, c])?;
    let bias_b = repeat_axis(net, repeat_axis(net, bias_3d, 0, b)?, 1, spatial)?;
    let shifted = net.add(normed, bias_b)?;
    let back = net.permute(shifted, &[0, 2, 1])?; // [B, C, T*H*W]
    net.reshape(back, [b, c, t, h, w])
}

/// 3D pixel unshuffle (`[B, C, T, H, W] -> [B, C * tf * s * s, T / tf, H / s, W / s]`, rank <= 6).
fn pixel_unshuffle_3d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    spatial_factor: usize,
    temporal_factor: usize,
) -> AuthorResult<Value<'p>> {
    let sh = net.shape(x)?;
    let [b, c, t, h, w] = [sh[0], sh[1], sh[2], sh[3], sh[4]];
    let (nt, nh, nw) = (t / temporal_factor, h / spatial_factor, w / spatial_factor);

    let cur = if temporal_factor > 1 {
        let r5 = net.reshape(x, [b, c, nt, temporal_factor, h * w])?;
        let p5 = net.permute(r5, &[0, 1, 3, 2, 4])?;
        net.reshape(p5, [b, c * temporal_factor, nt, h, w])?
    } else {
        x
    };
    let c_t = c * temporal_factor;

    if spatial_factor > 1 {
        let p_tlast = net.permute(cur, &[0, 1, 3, 4, 2])?; // [B, C_t, H, W, nt]
        let r6 = net.reshape(p_tlast, [b * c_t, nh, spatial_factor, nw, spatial_factor, nt])?;
        let p6 = net.permute(r6, &[0, 2, 4, 5, 1, 3])?; // [B*C_t, s, s, nt, nh, nw]
        net.reshape(p6, [b, c_t * spatial_factor * spatial_factor, nt, nh, nw])
    } else {
        Ok(cur)
    }
}

/// 3D pixel shuffle (`[B, C, T, H, W] -> [B, C / (tf * s * s), T * tf, H * s, W * s]`, rank <= 6).
fn pixel_shuffle_3d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    spatial_factor: usize,
    temporal_factor: usize,
) -> AuthorResult<Value<'p>> {
    let sh = net.shape(x)?;
    let [b, c, t, h, w] = [sh[0], sh[1], sh[2], sh[3], sh[4]];
    let ratio = temporal_factor * spatial_factor * spatial_factor;
    let out_c = c / ratio;
    let c_t = out_c * temporal_factor;
    let out_h = h * spatial_factor;
    let out_w = w * spatial_factor;

    let cur = if spatial_factor > 1 {
        let r6 = net.reshape(x, [b * c_t, spatial_factor, spatial_factor, t, h, w])?;
        let p6 = net.permute(r6, &[0, 3, 4, 1, 5, 2])?; // [B*C_t, T, H, s, W, s]
        net.reshape(p6, [b, out_c, temporal_factor, t, out_h * out_w])?
    } else {
        net.reshape(x, [b, out_c, temporal_factor, t, out_h * out_w])?
    };

    if temporal_factor > 1 {
        let p5 = net.permute(cur, &[0, 1, 3, 2, 4])?; // [B, out_c, T, tf, out_h*out_w]
        net.reshape(p5, [b, out_c, t * temporal_factor, out_h, out_w])
    } else {
        net.reshape(cur, [b, out_c, t, out_h, out_w])
    }
}

/// Residual shortcut for 3D downsample (`pixel_unshuffle_3d` + group mean over channels).
fn channel_averaging_unshuffle_3d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    out_channels: usize,
    spatial_factor: usize,
    temporal_factor: usize,
) -> AuthorResult<Value<'p>> {
    let unshuffled = pixel_unshuffle_3d_net(net, x, spatial_factor, temporal_factor)?;
    let sh = net.shape(unshuffled)?;
    let [b, c_tot, nt, nh, nw] = [sh[0], sh[1], sh[2], sh[3], sh[4]];
    let g = c_tot / out_channels;
    if g <= 1 {
        return Ok(unshuffled);
    }
    let spatial = nt * nh * nw;
    let r4 = net.reshape(unshuffled, [b, out_channels, g, spatial])?;
    let mut sum = net.slice(r4, 2, 0, 1)?;
    for gi in 1..g {
        let part = net.slice(r4, 2, gi, 1)?;
        sum = net.add(sum, part)?;
    }
    let mean = net.scale(sum, 1.0_f32 / (g as f32))?;
    net.reshape(mean, [b, out_channels, nt, nh, nw])
}

/// Residual shortcut for 3D upsample (channel duplication + `pixel_shuffle_3d`).
fn channel_duplicating_shuffle_3d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    out_channels: usize,
    spatial_factor: usize,
    temporal_factor: usize,
) -> AuthorResult<Value<'p>> {
    let sh = net.shape(x)?;
    let [b, c_in, t, h, w] = [sh[0], sh[1], sh[2], sh[3], sh[4]];
    let ratio = spatial_factor * spatial_factor * temporal_factor;
    let total_c = out_channels * ratio;
    let repeats = total_c / c_in;
    if repeats <= 1 {
        return pixel_shuffle_3d_net(net, x, spatial_factor, temporal_factor);
    }
    let r4 = net.reshape(x, [b, c_in, 1, t * h * w])?;
    let dup = repeat_axis(net, r4, 2, repeats)?;
    let dup5 = net.reshape(dup, [b, total_c, t, h, w])?;
    pixel_shuffle_3d_net(net, dup5, spatial_factor, temporal_factor)
}

/// Residual 3D Conv block (`conv1(bias) -> SiLU -> conv2(no_bias) -> RMSNorm3d + identity`).
fn res_block_3d_net<'p>(net: &Net<'p>, x: Value<'p>, channels: usize) -> AuthorResult<Value<'p>> {
    let main = net.sub("main");
    let h = main.conv3d_grouped(
        "conv1.conv",
        x,
        channels,
        [3, 3, 3],
        [1, 1, 1],
        [1, 1, 1],
        1,
        BiasMode::Required,
    )?;
    let h = main.silu(h)?;
    let h = main.conv3d_grouped(
        "conv2.conv",
        h,
        channels,
        [3, 3, 3],
        [1, 1, 1],
        [1, 1, 1],
        1,
        BiasMode::None,
    )?;
    let h = rms_norm_3d_net(&main.sub("conv2"), "norm", h)?;
    main.add(h, x)
}

/// Downsample 3D block (`Conv3d -> pixel_unshuffle_3d`, optional `ChannelAveraging` shortcut).
fn downsample_3d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    out_channels: usize,
    spatial_factor: usize,
    temporal_factor: usize,
    has_shortcut: bool,
) -> AuthorResult<Value<'p>> {
    let ratio = spatial_factor * spatial_factor * temporal_factor;
    let conv_out = out_channels / ratio;
    let conv_key = if has_shortcut {
        "main.conv.conv"
    } else {
        "conv.conv"
    };
    let h = net.conv3d_grouped(
        conv_key,
        x,
        conv_out,
        [3, 3, 3],
        [1, 1, 1],
        [1, 1, 1],
        1,
        BiasMode::Required,
    )?;
    let main = pixel_unshuffle_3d_net(net, h, spatial_factor, temporal_factor)?;
    if has_shortcut {
        let sc = channel_averaging_unshuffle_3d_net(
            net,
            x,
            out_channels,
            spatial_factor,
            temporal_factor,
        )?;
        net.add(main, sc)
    } else {
        Ok(main)
    }
}

/// Upsample 3D block (`Conv3d -> pixel_shuffle_3d`, optional `ChannelDuplicating` shortcut).
fn upsample_3d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    out_channels: usize,
    spatial_factor: usize,
    temporal_factor: usize,
    has_shortcut: bool,
) -> AuthorResult<Value<'p>> {
    let ratio = spatial_factor * spatial_factor * temporal_factor;
    let conv_out = out_channels * ratio;
    let conv_key = if has_shortcut {
        "main.conv.conv"
    } else {
        "conv.conv"
    };
    let h = net.conv3d_grouped(
        conv_key,
        x,
        conv_out,
        [3, 3, 3],
        [1, 1, 1],
        [1, 1, 1],
        1,
        BiasMode::Required,
    )?;
    let main = pixel_shuffle_3d_net(net, h, spatial_factor, temporal_factor)?;
    if has_shortcut {
        let sc = channel_duplicating_shuffle_3d_net(
            net,
            x,
            out_channels,
            spatial_factor,
            temporal_factor,
        )?;
        net.add(main, sc)
    } else {
        Ok(main)
    }
}

/// Complete `DC-AE-V` encoder forward on `strassen::author::Net` (prefix `"encoder"`, 169 tensors).
pub fn dcae_v_encoder_forward<'p>(
    net: &Net<'p>,
    cfg: &DcaeVConfig,
    video: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let enc = net.sub("encoder");
    let num_stages = cfg.width_list.len();
    let mut h = downsample_3d_net(
        &enc.sub("project_in"),
        video,
        cfg.entry_width(),
        cfg.io_factor.0,
        cfg.io_factor.1,
        false,
    )?;
    for sid in 0..num_stages {
        let w = cfg.width_list[sid];
        let d = cfg.depth_list[sid];
        if d == 0 {
            continue;
        }
        let stage_net = enc.sub(format!("stages.{sid}.op_list"));
        for op in 0..d {
            h = res_block_3d_net(&stage_net.sub(op.to_string()), h, w)?;
        }
        if sid + 1 < num_stages {
            let (sf, tf) = cfg.stage_factors[sid];
            h = downsample_3d_net(
                &stage_net.sub(d.to_string()),
                h,
                cfg.width_list[sid + 1],
                sf,
                tf,
                true,
            )?;
        }
    }
    enc.conv3d_grouped(
        "project_out.conv",
        h,
        cfg.latent_channels,
        [3, 3, 3],
        [1, 1, 1],
        [1, 1, 1],
        1,
        BiasMode::Required,
    )
}

/// Complete `DC-AE-V` decoder forward on `strassen::author::Net` (prefix `"decoder"`, 171 tensors).
pub fn dcae_v_decoder_forward<'p>(
    net: &Net<'p>,
    cfg: &DcaeVConfig,
    latents: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let dec = net.sub("decoder");
    let num_stages = cfg.width_list.len();
    let mut h = dec.conv3d_grouped(
        "project_in.conv",
        latents,
        *cfg.width_list.last().unwrap(),
        [3, 3, 3],
        [1, 1, 1],
        [1, 1, 1],
        1,
        BiasMode::Required,
    )?;
    for sid in (0..num_stages).rev() {
        let w = cfg.width_list[sid];
        let d = cfg.depth_list[sid];
        if d == 0 {
            continue;
        }
        let stage_net = dec.sub(format!("stages.{sid}.op_list"));
        let op_offset = if sid + 1 < num_stages {
            let (sf, tf) = cfg.stage_factors[sid];
            h = upsample_3d_net(&stage_net.sub("0"), h, w, sf, tf, true)?;
            1usize
        } else {
            0usize
        };
        for k in 0..d {
            h = res_block_3d_net(&stage_net.sub((op_offset + k).to_string()), h, w)?;
        }
    }
    let pout = dec.sub("project_out.op_list");
    let h = rms_norm_3d_net(&pout, "0", h)?;
    let h = pout.silu(h)?;
    upsample_3d_net(
        &pout.sub("2"),
        h,
        cfg.in_channels,
        cfg.io_factor.0,
        cfg.io_factor.1,
        false,
    )
}

pub fn record_dcae_v_encoder_graph(
    cfg: &DcaeVConfig,
    shape: [usize; 5],
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    Net::record(
        &[("video", TensorDesc::contiguous(shape.to_vec(), dtype))],
        resolver,
        |net, ins| dcae_v_encoder_forward(net, cfg, ins[0]),
    )
}

pub fn record_dcae_v_decoder_graph(
    cfg: &DcaeVConfig,
    shape: [usize; 5],
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    Net::record(
        &[("latents", TensorDesc::contiguous(shape.to_vec(), dtype))],
        resolver,
        |net, ins| dcae_v_decoder_forward(net, cfg, ins[0]),
    )
}

struct ManifestProbeResolver;
impl WeightResolver for ManifestProbeResolver {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(2, WeightEncoding::Bf16))
    }
    fn contains(&self, _slot: &str, _key: &str) -> bool {
        true
    }
}

fn collect_dcae_v_tensors(graph: &OpGraph) -> Vec<ExpectedTensor> {
    let (mut shapes, mut keys, mut seen) = (BTreeMap::new(), Vec::new(), BTreeSet::new());
    let mut record = |key: &str, shape: Vec<u64>| {
        if seen.insert(key.to_owned()) {
            keys.push(key.to_owned());
            shapes.insert(key.to_owned(), shape);
        }
    };
    for node in &graph.nodes {
        match &node.op {
            OpKind::Conv3d {
                in_channels,
                out_channels,
                kernel,
                groups,
                weight,
                bias,
                ..
            } => {
                record(
                    &weight.key,
                    vec![
                        *out_channels as u64,
                        (*in_channels / *groups) as u64,
                        kernel[0] as u64,
                        kernel[1] as u64,
                        kernel[2] as u64,
                    ],
                );
                if let Some(b) = bias {
                    record(&b.key, vec![*out_channels as u64]);
                }
            }
            OpKind::RmsNorm {
                weight: Some(w), ..
            } => {
                let dim = graph
                    .value_desc(node.inputs[0])
                    .and_then(|d| d.shape.last().copied())
                    .unwrap_or(0);
                record(&w.key, vec![dim as u64]);
            }
            OpKind::WeightConst { weight } => {
                let sh = graph
                    .value_desc(node.outputs[0])
                    .map(|d| d.shape.iter().map(|&v| v as u64).collect())
                    .unwrap_or_default();
                record(&weight.key, sh);
            }
            _ => {}
        }
    }
    keys.into_iter()
        .map(|key| ExpectedTensor {
            shape: shapes.remove(&key).expect("shape recorded"),
            quantizable: false,
            optional: false,
            key,
        })
        .collect()
}

/// Derive all 169 `DC-AE-V` encoder tensors directly from ONE recording of [`dcae_v_encoder_forward`].
pub fn derive_dcae_v_encoder_manifest(cfg: &DcaeVConfig) -> Result<Vec<ExpectedTensor>> {
    cfg.validate()?;
    let sf = cfg.spatial_compression();
    let tf = cfg.temporal_compression();
    let g = record_dcae_v_encoder_graph(cfg, [1, cfg.in_channels, tf, sf, sf], DType::Bf16, &ManifestProbeResolver)
        .map_err(|e| Error::Config(e.to_string()))?;
    Ok(collect_dcae_v_tensors(&g))
}

/// Derive all 171 `DC-AE-V` decoder tensors directly from ONE recording of [`dcae_v_decoder_forward`].
pub fn derive_dcae_v_decoder_manifest(cfg: &DcaeVConfig) -> Result<Vec<ExpectedTensor>> {
    cfg.validate()?;
    let g = record_dcae_v_decoder_graph(cfg, [1, cfg.latent_channels, 1, 1, 1], DType::Bf16, &ManifestProbeResolver)
        .map_err(|e| Error::Config(e.to_string()))?;
    Ok(collect_dcae_v_tensors(&g))
}

/// Derive all 340 `DC-AE-V` (`encoder.*` + `decoder.*`) tensors directly from `Net` recordings.
pub fn derive_dcae_v_manifest(cfg: &DcaeVConfig) -> Result<Vec<ExpectedTensor>> {
    let mut all = derive_dcae_v_encoder_manifest(cfg)?;
    all.extend(derive_dcae_v_decoder_manifest(cfg)?);
    Ok(all)
}

// ============================================================================
// DC-AE-V WeightByteSource & Executable `DcaeVEncoder` / `DcaeVDecoder`
// ============================================================================

enum DcaeVBaseStore {
    Checkpoint {
        checkpoint: Arc<Checkpoint>,
        component: String,
        key_map: BTreeMap<String, (String, DType)>,
    },
    Memory {
        bytes: BTreeMap<String, Vec<u8>>,
        src_dtype: DType,
    },
}

struct DcaeVWeightSource {
    base: DcaeVBaseStore,
    target_dtype: DType,
}

impl WeightByteSource for DcaeVWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let (raw, raw_dt) = match &self.base {
            DcaeVBaseStore::Checkpoint {
                checkpoint,
                component,
                key_map,
            } => {
                let (phys, dt) = key_map
                    .get(key)
                    .map(|(k, d)| (k.as_str(), *d))
                    .unwrap_or((key, self.target_dtype));
                let data = checkpoint.read(component, phys).map_err(|e| ExecError::Backend {
                    context: format!("checkpoint.read({component}/{phys})"),
                    detail: e.to_string(),
                })?;
                (data, dt)
            }
            DcaeVBaseStore::Memory { bytes, src_dtype } => {
                let data = bytes.get(key).cloned().ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })?;
                (data, *src_dtype)
            }
        };
        if raw_dt == self.target_dtype {
            return Ok(raw);
        }
        let vals = decode_f32_slice(&raw, raw_dt).map_err(|e| ExecError::Backend {
            context: format!("decode({key})"),
            detail: e.to_string(),
        })?;
        encode_f32_slice(&vals, self.target_dtype).map_err(|e| ExecError::Backend {
            context: format!("encode({key})"),
            detail: e.to_string(),
        })
    }
}

fn build_dcae_v_checkpoint_parts(
    checkpoint: Arc<Checkpoint>,
    component: &str,
    target_dtype: DType,
) -> Result<(MemoryWeightResolver, Arc<dyn WeightByteSource>)> {
    let comp = checkpoint
        .component(component)
        .map_err(|e| Error::Config(format!("checkpoint missing `{component}` component: {e}")))?;
    let target_enc = encoding_for_dtype(target_dtype)?;
    let mut resolver = MemoryWeightResolver::new();
    let mut key_map = BTreeMap::new();
    for t in &comp.tensors {
        let canon = strassen::weights::canonical_component_tensor_key(comp, &t.key).into_owned();
        let src_dt = match &t.body {
            Body::Data(_) => match cozy_dtype_to_strassen(&t.dtype) {
                Some(dt) => dt,
                None => continue,
            },
            Body::Encoded { .. } => continue,
        };
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        let bytes = shape.iter().map(|&d| d as u64).product::<u64>() * (target_dtype.byte_size() as u64);
        if resolver
            .insert_shaped(WeightSlot::DEFAULT, &canon, shape, target_enc)
            .is_err()
        {
            resolver.insert(WeightSlot::DEFAULT, &canon, bytes, target_enc);
        }
        key_map.insert(canon, (t.key.clone(), src_dt));
    }
    let src: Arc<dyn WeightByteSource> = Arc::new(DcaeVWeightSource {
        base: DcaeVBaseStore::Checkpoint {
            checkpoint,
            component: component.to_owned(),
            key_map,
        },
        target_dtype,
    });
    Ok((resolver, src))
}

fn build_dcae_v_memory_parts(
    expected: &[ExpectedTensor],
    weights: BTreeMap<String, Vec<u8>>,
    src_dtype: DType,
    target_dtype: DType,
) -> Result<(MemoryWeightResolver, Arc<dyn WeightByteSource>)> {
    let target_enc = encoding_for_dtype(target_dtype)?;
    let mut resolver = MemoryWeightResolver::new();
    for exp in expected {
        let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
        resolver
            .insert_shaped(WeightSlot::DEFAULT, &exp.key, shape, target_enc)
            .map_err(|e| Error::Config(e.to_string()))?;
    }
    let src: Arc<dyn WeightByteSource> = Arc::new(DcaeVWeightSource {
        base: DcaeVBaseStore::Memory {
            bytes: weights,
            src_dtype,
        },
        target_dtype,
    });
    Ok((resolver, src))
}

/// Clean Apache/MIT `DC-AE-V` Encoder (`169` tensors canonical) on `CudaExecBackend`.
pub struct DcaeVEncoder {
    pub config: DcaeVConfig,
    pub compute_dtype: DType,
    pub hw_budget: HardwareBudget,
    resolver: MemoryWeightResolver,
    backend: CudaExecBackend,
    plans: BTreeMap<[usize; 5], (OpGraph, PlanLadder)>,
}

impl DcaeVEncoder {
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        config: DcaeVConfig,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        config.validate()?;
        let compute_dtype = if engine.is_cuda() { DType::Bf16 } else { DType::F32 };
        let (resolver, src) = build_dcae_v_checkpoint_parts(checkpoint, component, compute_dtype)?;
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(src);
        Ok(Self {
            config,
            compute_dtype,
            hw_budget,
            resolver,
            backend,
            plans: BTreeMap::new(),
        })
    }

    pub fn from_host_bytes(
        engine: Arc<Engine>,
        config: DcaeVConfig,
        weights: BTreeMap<String, Vec<u8>>,
        src_dtype: DType,
        compute_dtype: DType,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let expected = derive_dcae_v_encoder_manifest(&config)?;
        let (resolver, src) = build_dcae_v_memory_parts(&expected, weights, src_dtype, compute_dtype)?;
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(src);
        Ok(Self {
            config,
            compute_dtype,
            hw_budget,
            resolver,
            backend,
            plans: BTreeMap::new(),
        })
    }

    pub fn release_ephemera(&mut self) {
        self.backend.drain_and_release_ephemeral();
    }

    /// Encode RGB video `[B, 3, T, H, W]` FP32 (in `[-1, 1]`) -> latents `[B, C_lat, T/tf, H/sf, W/sf]` FP32.
    pub fn encode_f32(&mut self, video_f32: &[f32], shape: [usize; 5]) -> Result<Vec<f32>> {
        if !self.plans.contains_key(&shape) {
            let graph =
                record_dcae_v_encoder_graph(&self.config, shape, self.compute_dtype, &self.resolver)
                    .map_err(|e| Error::Config(e.to_string()))?;
            let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)
                .map_err(|e| Error::Runtime(format!("DC-AE-V encoder plan failed: {e}")))?;
            self.plans.insert(shape, (graph, ladder));
        }
        let (graph, ladder) = &self.plans[&shape];
        let mut inputs = BTreeMap::new();
        inputs.insert(
            graph.inputs[0],
            encode_f32_slice(video_f32, self.compute_dtype).map_err(|e| Error::Config(e.to_string()))?,
        );
        let (out, _) = execute_plan_with_stepdown(&mut self.backend, graph, ladder, &inputs, false)
            .map_err(|e| Error::Runtime(format!("DC-AE-V encoder exec failed: {e}")))?;
        decode_f32_slice(&out.outputs[&graph.outputs[0]], self.compute_dtype)
            .map_err(|e| Error::Config(e.to_string()))
    }

    /// Encode with temporal chunking (`tile.temporal_tile_latents`).
    pub fn encode_tiled_f32(
        &mut self,
        video_f32: &[f32],
        shape: [usize; 5],
        tile: DcaeVTileConfig,
    ) -> Result<(Vec<f32>, [usize; 5])> {
        let [b, c, t_frames, h, w] = shape;
        let t_comp = self.config.temporal_compression();
        let s_comp = self.config.spatial_compression();
        if !t_frames.is_multiple_of(t_comp) || !h.is_multiple_of(s_comp) || !w.is_multiple_of(s_comp) {
            return Err(Error::Config(format!(
                "DcaeVEncoder shape {shape:?} must be divisible by (t={t_comp}, s={s_comp})"
            )));
        }
        let out_shape = [b, self.config.latent_channels, t_frames / t_comp, h / s_comp, w / s_comp];
        let chunk_frames = tile.temporal_tile_latents.max(1) * t_comp;
        if t_frames <= chunk_frames {
            return Ok((self.encode_f32(video_f32, shape)?, out_shape));
        }
        let hw = h * w;
        let l_hw = (h / s_comp) * (w / s_comp);
        let out_t = out_shape[2];
        let out_c = self.config.latent_channels;
        let mut assembled = vec![0.0_f32; b * out_c * out_t * l_hw];
        let mut t0 = 0usize;
        while t0 < t_frames {
            let len = chunk_frames.min(t_frames - t0);
            let mut sub = vec![0.0_f32; b * c * len * hw];
            for bi in 0..b {
                for ci in 0..c {
                    for ti in 0..len {
                        let src = ((bi * c + ci) * t_frames + (t0 + ti)) * hw;
                        let dst = ((bi * c + ci) * len + ti) * hw;
                        sub[dst..dst + hw].copy_from_slice(&video_f32[src..src + hw]);
                    }
                }
            }
            let chunk = self.encode_f32(&sub, [b, c, len, h, w])?;
            let ct = len / t_comp;
            let dst_t0 = t0 / t_comp;
            for bi in 0..b {
                for ci in 0..out_c {
                    for ti in 0..ct {
                        let src = ((bi * out_c + ci) * ct + ti) * l_hw;
                        let dst = ((bi * out_c + ci) * out_t + (dst_t0 + ti)) * l_hw;
                        assembled[dst..dst + l_hw].copy_from_slice(&chunk[src..src + l_hw]);
                    }
                }
            }
            t0 += len;
        }
        Ok((assembled, out_shape))
    }

    /// I2V reference image seeding (`reference_image.py`): repeat `[B, 3, 1, H, W]` `num_frames`
    /// times per temporal chunk and encode into `[B, C_lat, num_frames / t_comp, H / s, W / s]`.
    pub fn encode_repeated_reference_image_f32(
        &mut self,
        frame_f32: &[f32],
        frame_shape: [usize; 5],
        num_frames: usize,
        tile: DcaeVTileConfig,
    ) -> Result<(Vec<f32>, [usize; 5])> {
        let [b, c, f_t, h, w] = frame_shape;
        if f_t != 1 || c != self.config.in_channels {
            return Err(Error::Config(format!(
                "DcaeVEncoder::encode_repeated_reference_image expects [B, {}, 1, H, W], got {frame_shape:?}",
                self.config.in_channels
            )));
        }
        let t_comp = self.config.temporal_compression();
        let s_comp = self.config.spatial_compression();
        if !num_frames.is_multiple_of(t_comp) {
            return Err(Error::Config(format!(
                "num_frames {num_frames} not divisible by temporal_compression {t_comp}"
            )));
        }
        let out_shape = [b, self.config.latent_channels, num_frames / t_comp, h / s_comp, w / s_comp];
        let out_c = out_shape[1];
        let out_t = out_shape[2];
        let l_hw = out_shape[3] * out_shape[4];
        let hw = h * w;
        let chunk_frames = tile.temporal_tile_latents.max(1) * t_comp;
        let mut assembled = vec![0.0_f32; b * out_c * out_t * l_hw];
        let mut remaining = num_frames;
        let mut dst_t0 = 0usize;
        while remaining > 0 {
            let len = chunk_frames.min(remaining);
            let mut clip = vec![0.0_f32; b * c * len * hw];
            for bi in 0..b {
                for ci in 0..c {
                    let src = (bi * c + ci) * hw;
                    for ti in 0..len {
                        let dst = ((bi * c + ci) * len + ti) * hw;
                        clip[dst..dst + hw].copy_from_slice(&frame_f32[src..src + hw]);
                    }
                }
            }
            let chunk = self.encode_f32(&clip, [b, c, len, h, w])?;
            let ct = len / t_comp;
            for bi in 0..b {
                for ci in 0..out_c {
                    for ti in 0..ct {
                        let src = ((bi * out_c + ci) * ct + ti) * l_hw;
                        let dst = ((bi * out_c + ci) * out_t + (dst_t0 + ti)) * l_hw;
                        assembled[dst..dst + l_hw].copy_from_slice(&chunk[src..src + l_hw]);
                    }
                }
            }
            dst_t0 += ct;
            remaining -= len;
        }
        Ok((assembled, out_shape))
    }
}

/// Clean Apache/MIT `DC-AE-V` Decoder (`171` tensors canonical) on `CudaExecBackend`.
pub struct DcaeVDecoder {
    pub config: DcaeVConfig,
    pub compute_dtype: DType,
    pub hw_budget: HardwareBudget,
    resolver: MemoryWeightResolver,
    backend: CudaExecBackend,
    plans: BTreeMap<[usize; 5], (OpGraph, PlanLadder)>,
}

impl DcaeVDecoder {
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        config: DcaeVConfig,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        config.validate()?;
        let compute_dtype = if engine.is_cuda() { DType::Bf16 } else { DType::F32 };
        let (resolver, src) = build_dcae_v_checkpoint_parts(checkpoint, component, compute_dtype)?;
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(src);
        Ok(Self {
            config,
            compute_dtype,
            hw_budget,
            resolver,
            backend,
            plans: BTreeMap::new(),
        })
    }

    pub fn from_host_bytes(
        engine: Arc<Engine>,
        config: DcaeVConfig,
        weights: BTreeMap<String, Vec<u8>>,
        src_dtype: DType,
        compute_dtype: DType,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let expected = derive_dcae_v_decoder_manifest(&config)?;
        let (resolver, src) = build_dcae_v_memory_parts(&expected, weights, src_dtype, compute_dtype)?;
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(src);
        Ok(Self {
            config,
            compute_dtype,
            hw_budget,
            resolver,
            backend,
            plans: BTreeMap::new(),
        })
    }

    pub fn release_ephemera(&mut self) {
        self.backend.drain_and_release_ephemeral();
    }

    /// Decode a latent chunk `[B, C_lat, T_lat, H_lat, W_lat]` FP32 -> RGB `[B, 3, T, H, W]` FP32.
    pub fn decode_chunk_f32(&mut self, latents_f32: &[f32], shape: [usize; 5]) -> Result<Vec<f32>> {
        if !self.plans.contains_key(&shape) {
            let graph =
                record_dcae_v_decoder_graph(&self.config, shape, self.compute_dtype, &self.resolver)
                    .map_err(|e| Error::Config(e.to_string()))?;
            let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)
                .map_err(|e| Error::Runtime(format!("DC-AE-V decoder plan failed: {e}")))?;
            self.plans.insert(shape, (graph, ladder));
        }
        let (graph, ladder) = &self.plans[&shape];
        let mut inputs = BTreeMap::new();
        inputs.insert(
            graph.inputs[0],
            encode_f32_slice(latents_f32, self.compute_dtype)
                .map_err(|e| Error::Config(e.to_string()))?,
        );
        let (out, _) = execute_plan_with_stepdown(&mut self.backend, graph, ladder, &inputs, false)
            .map_err(|e| Error::Runtime(format!("DC-AE-V decoder exec failed: {e}")))?;
        decode_f32_slice(&out.outputs[&graph.outputs[0]], self.compute_dtype)
            .map_err(|e| Error::Config(e.to_string()))
    }

    /// Decode with temporal chunking and spatial overlap feather tiling.
    pub fn decode_f32(
        &mut self,
        latents_f32: &[f32],
        shape: [usize; 5],
        tile: DcaeVTileConfig,
    ) -> Result<(Vec<f32>, [usize; 5])> {
        let [b, c_lat, t_lat, h_lat, w_lat] = shape;
        let sf = self.config.spatial_compression();
        let tf = self.config.temporal_compression();
        let out_t = t_lat * tf;
        let out_h = h_lat * sf;
        let out_w = w_lat * sf;
        let c_out = self.config.in_channels;
        let out_shape = [b, c_out, out_t, out_h, out_w];

        let chunk_t = tile.temporal_tile_latents.max(1);
        if t_lat <= chunk_t {
            let vals = self.decode_spatial_tiled_f32(latents_f32, shape, tile)?;
            return Ok((vals, out_shape));
        }
        let lat_hw = h_lat * w_lat;
        let px_hw = out_h * out_w;
        let mut assembled = vec![0.0_f32; b * c_out * out_t * px_hw];
        let mut t0 = 0usize;
        while t0 < t_lat {
            let len = chunk_t.min(t_lat - t0);
            let mut sub = vec![0.0_f32; b * c_lat * len * lat_hw];
            for bi in 0..b {
                for ci in 0..c_lat {
                    for ti in 0..len {
                        let src = ((bi * c_lat + ci) * t_lat + (t0 + ti)) * lat_hw;
                        let dst = ((bi * c_lat + ci) * len + ti) * lat_hw;
                        sub[dst..dst + lat_hw].copy_from_slice(&latents_f32[src..src + lat_hw]);
                    }
                }
            }
            let chunk_vals =
                self.decode_spatial_tiled_f32(&sub, [b, c_lat, len, h_lat, w_lat], tile)?;
            let ct = len * tf;
            let dst_t0 = t0 * tf;
            for bi in 0..b {
                for ci in 0..c_out {
                    for ti in 0..ct {
                        let src = ((bi * c_out + ci) * ct + ti) * px_hw;
                        let dst = ((bi * c_out + ci) * out_t + (dst_t0 + ti)) * px_hw;
                        assembled[dst..dst + px_hw].copy_from_slice(&chunk_vals[src..src + px_hw]);
                    }
                }
            }
            t0 += len;
        }
        Ok((assembled, out_shape))
    }

    fn decode_spatial_tiled_f32(
        &mut self,
        latents_f32: &[f32],
        shape: [usize; 5],
        tile: DcaeVTileConfig,
    ) -> Result<Vec<f32>> {
        let [b, c_lat, t_lat, h_lat, w_lat] = shape;
        let Some(tile_lat) = tile.spatial_tile_latents else {
            return self.decode_chunk_f32(latents_f32, shape);
        };
        if h_lat <= tile_lat && w_lat <= tile_lat {
            return self.decode_chunk_f32(latents_f32, shape);
        }
        let ov = tile.spatial_overlap_latents.min(tile_lat / 2);
        let step = (tile_lat - ov).max(1);
        let sf = self.config.spatial_compression();
        let tf = self.config.temporal_compression();
        let out_t = t_lat * tf;
        let out_h = h_lat * sf;
        let out_w = w_lat * sf;
        let c_out = self.config.in_channels;

        let mut acc = vec![0.0_f64; b * c_out * out_t * out_h * out_w];
        let mut wsum = vec![0.0_f64; out_h * out_w];

        let mut y0 = 0usize;
        loop {
            let y1 = (y0 + tile_lat).min(h_lat);
            let ty0 = y1.saturating_sub(tile_lat);
            let th = y1 - ty0;
            let mut x0 = 0usize;
            loop {
                let x1 = (x0 + tile_lat).min(w_lat);
                let tx0 = x1.saturating_sub(tile_lat);
                let tw = x1 - tx0;

                let mut sub = vec![0.0_f32; b * c_lat * t_lat * th * tw];
                for bi in 0..b {
                    for ci in 0..c_lat {
                        for ti in 0..t_lat {
                            for ly in 0..th {
                                let src = (((bi * c_lat + ci) * t_lat + ti) * h_lat + (ty0 + ly))
                                    * w_lat
                                    + tx0;
                                let dst = (((bi * c_lat + ci) * t_lat + ti) * th + ly) * tw;
                                sub[dst..dst + tw].copy_from_slice(&latents_f32[src..src + tw]);
                            }
                        }
                    }
                }
                let vals = self.decode_chunk_f32(&sub, [b, c_lat, t_lat, th, tw])?;
                let ph = th * sf;
                let pw = tw * sf;
                let ov_px = ov * sf;

                for py in 0..ph {
                    let gy = ty0 * sf + py;
                    let wy = linear_feather(py, ph, ty0 > 0, y1 < h_lat, ov_px);
                    for px in 0..pw {
                        let gx = tx0 * sf + px;
                        let wx = linear_feather(px, pw, tx0 > 0, x1 < w_lat, ov_px);
                        let wt = wy * wx;
                        wsum[gy * out_w + gx] += wt;
                        for bi in 0..b {
                            for ci in 0..c_out {
                                for ti in 0..out_t {
                                    let src =
                                        ((((bi * c_out + ci) * out_t + ti) * ph + py) * pw) + px;
                                    let dst =
                                        ((((bi * c_out + ci) * out_t + ti) * out_h + gy) * out_w)
                                            + gx;
                                    acc[dst] += f64::from(vals[src]) * wt;
                                }
                            }
                        }
                    }
                }

                if x1 >= w_lat {
                    break;
                }
                x0 += step;
            }
            if y1 >= h_lat {
                break;
            }
            y0 += step;
        }

        let mut out_vals = vec![0.0_f32; acc.len()];
        for bi in 0..b {
            for ci in 0..c_out {
                for ti in 0..out_t {
                    for gy in 0..out_h {
                        for gx in 0..out_w {
                            let idx = ((((bi * c_out + ci) * out_t + ti) * out_h + gy) * out_w) + gx;
                            let denom = wsum[gy * out_w + gx].max(1e-12);
                            out_vals[idx] = (acc[idx] / denom) as f32;
                        }
                    }
                }
            }
        }
        Ok(out_vals)
    }
}

/// Combined Apache/MIT-clean `DC-AE-V` autoencoder (`encoder.*` + `decoder.*`, `340` tensors canonical).
pub struct DcaeV {
    pub config: DcaeVConfig,
    pub encoder: Option<DcaeVEncoder>,
    pub decoder: Option<DcaeVDecoder>,
}

impl DcaeV {
    pub fn from_checkpoint_full(
        engine: Arc<Engine>,
        config: DcaeVConfig,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let encoder = DcaeVEncoder::from_checkpoint(
            Arc::clone(&engine),
            config.clone(),
            Arc::clone(&checkpoint),
            component,
            hw_budget.clone(),
        )?;
        let decoder =
            DcaeVDecoder::from_checkpoint(engine, config.clone(), checkpoint, component, hw_budget)?;
        Ok(Self {
            config,
            encoder: Some(encoder),
            decoder: Some(decoder),
        })
    }

    pub fn from_checkpoint_encoder_only(
        engine: Arc<Engine>,
        config: DcaeVConfig,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let encoder =
            DcaeVEncoder::from_checkpoint(engine, config.clone(), checkpoint, component, hw_budget)?;
        Ok(Self {
            config,
            encoder: Some(encoder),
            decoder: None,
        })
    }

    pub fn from_host_bytes_full(
        engine: Arc<Engine>,
        config: DcaeVConfig,
        weights: BTreeMap<String, Vec<u8>>,
        src_dtype: DType,
        compute_dtype: DType,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let encoder = DcaeVEncoder::from_host_bytes(
            Arc::clone(&engine),
            config.clone(),
            weights.clone(),
            src_dtype,
            compute_dtype,
            hw_budget.clone(),
        )?;
        let decoder = DcaeVDecoder::from_host_bytes(
            engine,
            config.clone(),
            weights,
            src_dtype,
            compute_dtype,
            hw_budget,
        )?;
        Ok(Self {
            config,
            encoder: Some(encoder),
            decoder: Some(decoder),
        })
    }

    pub fn synthetic_full(
        engine: Arc<Engine>,
        config: DcaeVConfig,
        seed: u64,
        compute_dtype: DType,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let expected = derive_dcae_v_manifest(&config)?;
        let mut map = BTreeMap::new();
        for (idx, t) in expected.iter().enumerate() {
            let numel: usize = t.shape.iter().map(|&d| d as usize).product();
            let vals = synthetic_vals(&t.key, idx, numel, seed);
            let enc =
                encode_f32_slice(&vals, compute_dtype).map_err(|e| Error::Config(e.to_string()))?;
            map.insert(t.key.clone(), enc);
        }
        Self::from_host_bytes_full(engine, config, map, compute_dtype, compute_dtype, hw_budget)
    }
}

fn linear_feather(pos: usize, len: usize, has_prev: bool, has_next: bool, overlap: usize) -> f64 {
    if overlap == 0 {
        return 1.0;
    }
    let mut w = 1.0_f64;
    if has_prev && pos < overlap {
        w = w.min(((pos + 1) as f64) / ((overlap + 1) as f64));
    }
    if has_next && pos + overlap >= len {
        let from_end = len - 1 - pos;
        w = w.min(((from_end + 1) as f64) / ((overlap + 1) as f64));
    }
    w.max(1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dcae_v_tile_config_for_vram_scales_tiers() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(DcaeVTileConfig::for_vram(0), DcaeVTileConfig::default());
        assert_eq!(DcaeVTileConfig::for_vram(16 * GIB), DcaeVTileConfig::default());

        let t24 = DcaeVTileConfig::for_vram(24 * GIB);
        assert_eq!(t24.temporal_tile_latents, 2);
        assert_eq!(t24.spatial_tile_latents, Some(16));

        let t32 = DcaeVTileConfig::for_vram(32 * GIB);
        assert_eq!(t32.temporal_tile_latents, 4);
        assert_eq!(t32.spatial_tile_latents, None);

        let t80 = DcaeVTileConfig::for_vram(80 * GIB);
        assert_eq!(t80.temporal_tile_latents, 10);
        assert_eq!(t80.spatial_tile_latents, None);
    }
}
