//! Open-H3-Regenerate-2K (`efficient-large-model/open-h3-regenerate-2k@0.1.0`) and
//! 345M `LatentResizer3D` (`lbh-123-ai/h3-latent-upscaler@0.1.2`) as a pure stateless `Ops<'g>`
//! network on the Strassen Developer API (zero legacy `v1`).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::author::net::BiasMode;
use strassen::prelude::*;
use tensorfs::format::Component;

use crate::pdd::AdalnTableLayout;
use crate::{
    H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, H3_LATENTS_PER_CHUNK, H3_PATCH_SIZE,
    H3_VAE_SPATIAL_COMPRESSION, MinimaxH3Error, MinimaxH3Variant, Result,
};

pub const H3_LATENT_UPSCALER_DEFAULT_REF: &str = "lbh-123-ai/h3-latent-upscaler@0.1.2";
pub const H3_UPSCALE_2K_DEFAULT_REF: &str = "efficient-large-model/open-h3-regenerate-2k@0.1.0";
pub const H3_LATENT_UPSCALER_PARAM_COUNT: u64 = 345_280_216;
pub const H3_LATENT_UPSCALER_MAX_SCALE: f32 = 4.0;
pub const H3_UPSCALE_LORA_RANK: usize = 576;
pub const H3_UPSCALE_CURVE_RANK: usize = 64;
pub const H3_UPSCALE_SHIFT: f64 = 6.0;
pub const H3_UPSCALE_RELEASE_SIGMAS: [f64; 3] =
    [0.909_375, 0.857_142_857_142_857_1, 0.666_666_666_666_666_6];
pub const H3_UPSCALE_STARTS: [f64; 3] = [0.7, 0.8, 0.909_375];
pub const H3_UPSCALE_WINDOW_ROWS: usize = 133_200;
pub const H3_UPSCALE_OVERLAP: usize = 7;
pub const H3_UPSCALE_ALIGN: usize = H3_LATENTS_PER_CHUNK as usize;

/// Exact 24-channel MiniMax-H3 video VAE latent normalization mean (`latent_upscaler/config.json`).
pub const H3_VIDEO_LATENT_MEAN: [f32; 24] = [
    0.858_090_34, -0.960_659_15, 1.066_164, -0.509_032_55, -0.272_758_2, -1.367_541_4,
    -0.255_325_5, -0.269_075_54, -0.537_684_1, -0.046_409_73, 0.665_737_03, 0.196_901_28,
    -0.546_060_8, -0.403_534_2, -0.236_830_24, 0.259_284_53, -0.301_339_45, 0.211_341_99,
    -1.120_684_9, 0.358_193_34, -0.042_251_438, 0.260_483, 0.228_640_93, 0.705_603_2,
];

/// Exact 24-channel MiniMax-H3 video VAE latent normalization std (`latent_upscaler/config.json`).
pub const H3_VIDEO_LATENT_STD: [f32; 24] = [
    1.222_377_4, 1.276_726_4, 1.683_177_5, 1.754_945_5, 1.563_621_6, 2.194_143_5, 0.965_313_8,
    1.056_988_6, 0.841_948_9, 0.772_995_3, 1.895_593_8, 0.946_841_84, 0.799_680_95, 0.449_889,
    0.719_74, 0.693_629_3, 2.961_095, 2.769_42, 3.049_618_5, 2.108_805_4, 3.276_226_3,
    3.162_735_7, 2.281_681_3, 2.612_784_4,
];

/// Exact structural hyperparameters of `LatentResizer3D` (`latent_upscaler/config.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatentResizer3DConfig {
    pub in_channels: usize,
    pub channels: usize,
    pub in_blocks: usize,
    pub out_blocks: usize,
    pub embed_dim: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub temporal_every: usize,
    pub temporal_kernel: usize,
}

impl LatentResizer3DConfig {
    pub fn canonical() -> Self {
        Self {
            in_channels: 24,
            channels: 512,
            in_blocks: 12,
            out_blocks: 12,
            embed_dim: 64,
            norm_num_groups: 32,
            norm_eps: 1e-5,
            temporal_every: 2,
            temporal_kernel: 5,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0
            || self.channels == 0
            || self.embed_dim == 0
            || self.norm_num_groups == 0
            || !self.channels.is_multiple_of(self.norm_num_groups)
        {
            return Err(MinimaxH3Error::Config(format!(
                "invalid LatentResizer3DConfig channels={} groups={} embed_dim={}",
                self.channels, self.norm_num_groups, self.embed_dim
            )));
        }
        if self.temporal_every > 0
            && (self.temporal_kernel == 0 || self.temporal_kernel.is_multiple_of(2))
        {
            return Err(MinimaxH3Error::Config(format!(
                "LatentResizer3D temporal_kernel must be odd and positive, got {}",
                self.temporal_kernel
            )));
        }
        Ok(())
    }

    /// Deserialize and validate [`LatentResizer3DConfig`] directly from a `cozytensors/2`
    /// component's canonical typed `config` JSON (zero tensor-shape heuristics, `tfs-324` Phase 3).
    pub fn from_config(component: &Component) -> Result<Self> {
        let cfg: Self = component.config_as().map_err(|e| {
            MinimaxH3Error::Config(format!(
                "invalid LatentResizer3DConfig in cozytensors/2 component {:?}: {e}",
                component.name
            ))
        })?;
        cfg.validate()?;
        Ok(cfg)
    }
}

fn res_block_emb_3d<'g>(
    ops: &Ops<'g>,
    cfg: &LatentResizer3DConfig,
    x: Value<'g>,
    emb: Value<'g>,
) -> AuthorResult<Value<'g>> {
    let sh = ops.shape(x)?;
    let (b, c, t, h_dim, w_dim) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    let h = ops.silu(ops.group_norm("in_layers.0", x, cfg.norm_num_groups, cfg.norm_eps)?)?;
    let h = ops.conv3d("in_layers.2", h, c, [3, 3, 3], [1, 1, 1], [1, 1, 1])?;

    let emb_out = ops.linear_bias("emb_layers.1", ops.silu(emb)?, 2 * c)?;
    let scale = ops.slice(emb_out, 1, 0, c)?;
    let shift = ops.slice(emb_out, 1, c, c)?;

    let h_norm = ops.group_norm("out_norm", h, cfg.norm_num_groups, cfg.norm_eps)?;
    let h_ndhwc = ops.permute(h_norm, &[0, 2, 3, 4, 1])?;
    let n_vox = t * h_dim * w_dim;
    let h_flat = ops.reshape(h_ndhwc, [b, n_vox, c])?;
    let h_scaled = ops.gate_residual(
        h_flat,
        h_flat,
        scale,
        Rows::PerBatch,
        GateMode::Linear,
    )?;
    let shift_exp = ops.expand(ops.reshape(shift, [b, 1, c])?, &[b, n_vox, c])?;
    let h_mod = ops.add(h_scaled, shift_exp)?;
    let h_mod = ops.permute(ops.reshape(h_mod, [b, t, h_dim, w_dim, c])?, &[0, 4, 1, 2, 3])?;
    let h_out = ops.conv3d("out_layers.2", ops.silu(h_mod)?, c, [3, 3, 3], [1, 1, 1], [1, 1, 1])?;
    ops.add(x, h_out)
}

fn temporal_conv_3d<'g>(
    ops: &Ops<'g>,
    cfg: &LatentResizer3DConfig,
    x: Value<'g>,
) -> AuthorResult<Value<'g>> {
    let sh = ops.shape(x)?;
    let (b, c, t, h_dim, w_dim) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
    let dt = ops.dtype(x)?;
    let h = ops.silu(ops.group_norm("norm", x, cfg.norm_num_groups, cfg.norm_eps)?)?;
    let bhwct = ops.permute(h, &[0, 3, 4, 1, 2])?;
    let folded = ops.reshape(bhwct, [b * h_dim * w_dim, c, t])?;
    let folded_f32 = if dt != DType::F32 { ops.cast(folded, DType::F32)? } else { folded };
    let pad = cfg.temporal_kernel / 2;
    let dw = ops.conv1d(
        "dwconv",
        folded_f32,
        c,
        cfg.temporal_kernel,
        1,
        pad,
        pad,
        1,
        c,
        0,
        BiasMode::Required,
    )?;
    let dw = if dt != DType::F32 { ops.cast(dw, dt)? } else { dw };
    let dw_5d = ops.permute(ops.reshape(dw, [b, h_dim, w_dim, c, t])?, &[0, 3, 4, 1, 2])?;
    let pw = ops.conv3d("pwconv", dw_5d, c, [1, 1, 1], [1, 1, 1], [0, 0, 0])?;
    ops.add(x, pw)
}

/// Pure stateless `Ops<'g>` forward pass for 345M `LatentResizer3D` (spatial upsample with `T`
/// preserved): `conv_in -> in_blocks -> interpolate_2d_bilinear -> out_blocks -> norm_out -> silu -> conv_out`.
pub fn forward_latent_resizer_3d<'g>(
    ops: &Ops<'g>,
    cfg: &LatentResizer3DConfig,
    x: Value<'g>,
    scale_in: Value<'g>,
    target_hw: (usize, usize),
) -> AuthorResult<Value<'g>> {
    let sh = ops.shape(x)?;
    let (b, t, h_in, w_in) = (sh[0], sh[2], sh[3], sh[4]);
    let (h_out, w_out) = target_hw;
    let c = cfg.channels;

    let emb = ops.linear_bias("embed.0", scale_in, cfg.embed_dim)?;
    let emb = ops.linear_bias("embed.2", ops.silu(emb)?, cfg.embed_dim)?;

    let mut h = ops.conv3d("conv_in", x, c, [3, 3, 3], [1, 1, 1], [1, 1, 1])?;

    let run_half = |stage: &str, count: usize, mut cur: Value<'g>| -> AuthorResult<Value<'g>> {
        let mut idx = 0usize;
        for b_i in 0..count {
            cur = ops.block(idx, stage, |blk| res_block_emb_3d(blk, cfg, cur, emb))?;
            idx += 1;
            if cfg.temporal_every > 0 && b_i % cfg.temporal_every == 0 {
                cur = ops.block(idx, stage, |blk| temporal_conv_3d(blk, cfg, cur))?;
                idx += 1;
            }
        }
        Ok(cur)
    };

    h = run_half("in_blocks", cfg.in_blocks, h)?;

    // Spatial bilinear interpolation with preserved `T`: `[B, C, T, H, W] -> [B*T, C, H, W] -> upsample -> [B, C, T, H', W']`.
    if (h_out, w_out) != (h_in, w_in) {
        let btchw = ops.reshape(ops.permute(h, &[0, 2, 1, 3, 4])?, [b * t, c, h_in, w_in])?;
        let up = ops.interpolate_2d_bilinear(btchw, h_out, w_out, false)?;
        h = ops.permute(ops.reshape(up, [b, t, c, h_out, w_out])?, &[0, 2, 1, 3, 4])?;
    }

    h = run_half("out_blocks", cfg.out_blocks, h)?;
    h = ops.silu(ops.group_norm("norm_out", h, cfg.norm_num_groups, cfg.norm_eps)?)?;
    ops.conv3d("conv_out", h, cfg.in_channels, [3, 3, 3], [1, 1, 1], [1, 1, 1])
}

/// What [`forward_latent_resizer_3d`] needs at least to make latents of this size, beside its weights: in 16 parts of the rows
/// (`strassen::exec::parts`) two values of all frames, and what one part takes. Whole it needs 7 (cr-681).
pub(crate) fn latent_resizer_bytes(cfg: &LatentResizer3DConfig, frames: usize, (h, w): (usize, usize)) -> u64 {
    (2 * cfg.channels * frames * h * w) as u64 * 21 / 8
}

/// Permute a 5D channels-last Conv3d weight `[C_out, kT, kH, kW, C_in]` (as stored by TensorFS
/// `int8.convrot` conv checkpoints such as `lbh-123-ai/h3-latent-upscaler@0.1.2 int8`) into the
/// channels-first `[C_out, C_in, kT, kH, kW]` layout expected by `ops.conv3d`.
fn permute_5d_conv3d_cl_to_cf(
    bytes: Vec<u8>,
    src_shape: [usize; 5],
    elem_bytes: usize,
) -> (Vec<usize>, Vec<u8>) {
    let [c_out, kt, kh, kw, c_in] = src_shape;
    let dst_shape = vec![c_out, c_in, kt, kh, kw];
    let k_prod = kt * kh * kw;
    if c_out == 0 || c_in <= 1 || k_prod <= 1 || elem_bytes == 0 {
        return (dst_shape, bytes);
    }
    let expected = c_out * c_in * k_prod * elem_bytes;
    if bytes.len() != expected {
        return (dst_shape, bytes);
    }
    let mut out = vec![0u8; expected];
    let slice_elems = c_in * k_prod;
    for o in 0..c_out {
        let o_base = o * slice_elems;
        for k in 0..k_prod {
            let src_k = o_base + k * c_in;
            for i in 0..c_in {
                let src_off = (src_k + i) * elem_bytes;
                let dst_off = (o_base + i * k_prod + k) * elem_bytes;
                out[dst_off..dst_off + elem_bytes]
                    .copy_from_slice(&bytes[src_off..src_off + elem_bytes]);
            }
        }
    }
    (dst_shape, out)
}

/// Returns `true` when an encoded 5D Conv3d tensor shape `[C_out, kT, kH, kW, C_in]` is stored
/// channels-last and needs permutation to channels-first `[C_out, C_in, kT, kH, kW]` for
/// `ops.conv3d`, covering both `conv_in.weight` (`expected_in_ch = cfg.in_channels`) and internal
/// / `conv_out` weights (`expected_in_ch = cfg.channels`) (`cr-669`).
#[inline]
fn should_permute_5d_conv3d_cl_to_cf(shape: &[u64], expected_in_ch: usize) -> bool {
    shape.len() == 5
        && (shape[4] as usize) == expected_in_ch
        && matches!((shape[1], shape[2], shape[3]), (1, 1, 1) | (3, 3, 3))
}

/// Mount `LatentResizer3D` checkpoint onto `store` under `slot`, reshaping 5D depthwise
/// `*.dwconv.weight` `[C, 1, k, 1, 1]` -> F32 3D `[C, 1, k]` (and `*.dwconv.bias` -> F32 `[C]`)
/// so `ops.conv1d` executes natively on GPU without shape mismatch, and decoding any encoded 5D
/// `int8.convrot` Conv3d weights (e.g. `lbh-123-ai/h3-latent-upscaler@0.1.2 int8`) back to
/// channels-first `[C_out, C_in, kT, kH, kW]` BF16/F16/F32 tensors.
pub fn mount_latent_resizer_3d(
    checkpoint: &tensorfs::store::Checkpoint,
    comp_name: &str,
    store: &strassen::author::CheckpointWeightStore,
    slot: &str,
) -> Result<LatentResizer3DConfig> {
    use std::collections::HashSet;
    use strassen::author::CheckpointMount;
    use strassen::exec::WeightEncoding;

    if !checkpoint.header().is_v2() {
        return Err(MinimaxH3Error::Config(
            tensorfs::format::V2_REQUIRED_ERROR.into(),
        ));
    }
    let comp = checkpoint
        .component(comp_name)
        .map_err(|e| MinimaxH3Error::Config(format!("missing `{comp_name}` component: {e}")))?;
    let cfg = LatentResizer3DConfig::from_config(comp)?;

    // `CheckpointWeightStore::mount` only binds 2D `[n, k]` quantized weights; 5D encoded Conv3d
    // weights (such as `int8.convrot` on `lbh-123-ai/h3-latent-upscaler@0.1.2 int8`) must be
    // decoded via `checkpoint.read` and permuted from `[C_out, kT, kH, kW, C_in]` to
    // `[C_out, C_in, kT, kH, kW]` for `ops.conv3d`.
    let encoded_non_2d: HashSet<String> = comp
        .tensors
        .iter()
        .filter(|t| {
            matches!(t.body, tensorfs::format::Body::Encoded { .. }) && t.shape.len() != 2
        })
        .map(|t| t.key.clone())
        .collect();

    if encoded_non_2d.is_empty() {
        store
            .mount_checkpoint(slot, std::sync::Arc::new(checkpoint.clone()), comp_name)
            .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
    } else {
        let skip = encoded_non_2d.clone();
        let mount = CheckpointMount::new(slot, std::sync::Arc::new(checkpoint.clone()), comp_name)
            .with_key_filter(move |k| !skip.contains(k));
        store
            .mount(mount)
            .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;

        let to_decode: Vec<&tensorfs::format::Tensor> = comp
            .tensors
            .iter()
            .filter(|t| encoded_non_2d.contains(&t.key))
            .collect();
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .min(to_decode.len().max(1));
        let chunk_size = to_decode.len().div_ceil(workers);
        let decoded: Vec<(String, Vec<usize>, WeightEncoding, Vec<u8>)> =
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for chunk in to_decode.chunks(chunk_size) {
                    handles.push(scope.spawn(move || -> Result<Vec<_>> {
                        let mut out = Vec::with_capacity(chunk.len());
                        for t in chunk {
                            let bytes = checkpoint.read(comp_name, &t.key).map_err(|e| {
                                MinimaxH3Error::Config(format!(
                                    "decode encoded {comp_name}.{}: {e}",
                                    t.key
                                ))
                            })?;
                            let (enc, elem_bytes) = match t.dtype.name() {
                                "BF16" => (WeightEncoding::Bf16, 2usize),
                                "F16" => (WeightEncoding::F16, 2usize),
                                "F32" => (WeightEncoding::F32, 4usize),
                                other => {
                                    return Err(MinimaxH3Error::Config(format!(
                                        "unsupported decoded dtype {other} for {comp_name}.{}",
                                        t.key
                                    )));
                                }
                            };
                            let expected_in_ch = if t.key == "conv_in.weight" {
                                cfg.in_channels
                            } else {
                                cfg.channels
                            };
                            let (shape, bytes) = if should_permute_5d_conv3d_cl_to_cf(
                                &t.shape,
                                expected_in_ch,
                            ) {
                                permute_5d_conv3d_cl_to_cf(
                                    bytes,
                                    [
                                        t.shape[0] as usize,
                                        t.shape[1] as usize,
                                        t.shape[2] as usize,
                                        t.shape[3] as usize,
                                        t.shape[4] as usize,
                                    ],
                                    elem_bytes,
                                )
                            } else {
                                (t.shape.iter().map(|&d| d as usize).collect(), bytes)
                            };
                            out.push((t.key.clone(), shape, enc, bytes));
                        }
                        Ok(out)
                    }));
                }
                let mut all = Vec::with_capacity(to_decode.len());
                for h in handles {
                    let part = h.join().map_err(|_| {
                        MinimaxH3Error::Runtime("LatentResizer3D decode worker panicked".into())
                    })??;
                    all.extend(part);
                }
                Ok::<_, MinimaxH3Error>(all)
            })?;
        for (key, shape, enc, bytes) in decoded {
            store
                .insert_bytes(slot, &key, shape, enc, bytes)
                .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
        }
    }

    for t in &comp.tensors {
        if t.key.ends_with(".dwconv.weight") || t.key.ends_with(".dwconv.bias") {
            let raw = checkpoint
                .read(comp_name, &t.key)
                .map_err(|e| MinimaxH3Error::Config(format!("read {comp_name}.{}: {e}", t.key)))?;
            let vals = strassen_components::fixture::convert_bytes_to_f32(t.dtype.name(), &raw)
                .map_err(|e| MinimaxH3Error::Config(format!("decode {}: {e}", t.key)))?;
            let shape: Vec<usize> = if t.key.ends_with(".dwconv.weight") && t.shape.len() == 5 {
                vec![t.shape[0] as usize, t.shape[1] as usize, t.shape[2] as usize]
            } else {
                t.shape.iter().map(|&d| d as usize).collect()
            };
            store
                .insert_f32(slot, &t.key, shape, &vals)
                .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
        }
    }
    Ok(cfg)
}

fn interp_axis_plan(in_len: usize, out_len: usize) -> Vec<(usize, usize, f64)> {
    let scale = (in_len as f64) / (out_len as f64);
    (0..out_len)
        .map(|o| {
            let src = ((o as f64) + 0.5) * scale - 0.5;
            if src <= 0.0 {
                (0, 0, 0.0)
            } else if src >= (in_len - 1) as f64 {
                (in_len - 1, in_len - 1, 0.0)
            } else {
                let lo = src.floor() as usize;
                (lo, (lo + 1).min(in_len - 1), src - (lo as f64))
            }
        })
        .collect()
}

/// Pure FP64-accumulated trilinear interpolation matching `F.interpolate(..., mode="trilinear", align_corners=False)`.
pub fn interpolate_trilinear_f32(
    src: &[f32],
    batch: usize,
    channels: usize,
    in_size: (usize, usize, usize),
    out_size: (usize, usize, usize),
) -> Result<Vec<f32>> {
    let ((t_in, h_in, w_in), (t_out, h_out, w_out)) = (in_size, out_size);
    if batch == 0 || channels == 0 || t_in == 0 || h_in == 0 || w_in == 0 || t_out == 0 || h_out == 0 || w_out == 0 {
        return Err(MinimaxH3Error::Geometry("interpolate_trilinear_f32 requires positive dims".into()));
    }
    let bc_total = batch * channels;
    let in_plane = t_in * h_in * w_in;
    let out_plane = t_out * h_out * w_out;
    if src.len() != bc_total * in_plane {
        return Err(MinimaxH3Error::Geometry("interpolate_trilinear_f32 src len mismatch".into()));
    }
    let (t_plan, h_plan, w_plan) = (
        interp_axis_plan(t_in, t_out),
        interp_axis_plan(h_in, h_out),
        interp_axis_plan(w_in, w_out),
    );
    let mut out = vec![0.0_f32; bc_total * out_plane];
    for bc in 0..bc_total {
        let (s_base, d_base) = (bc * in_plane, bc * out_plane);
        for (ot, &(t0, t1, wt)) in t_plan.iter().enumerate() {
            let wt0 = 1.0 - wt;
            for (oh, &(y0, y1, wy)) in h_plan.iter().enumerate() {
                let wy0 = 1.0 - wy;
                let dst_row = d_base + (ot * h_out + oh) * w_out;
                let s00 = s_base + (t0 * h_in + y0) * w_in;
                let s01 = s_base + (t0 * h_in + y1) * w_in;
                let s10 = s_base + (t1 * h_in + y0) * w_in;
                let s11 = s_base + (t1 * h_in + y1) * w_in;
                for (ow, &(x0, x1, wx)) in w_plan.iter().enumerate() {
                    let wx0 = 1.0 - wx;
                    let v00 = f64::from(src[s00 + x0]) * wx0 + f64::from(src[s00 + x1]) * wx;
                    let v01 = f64::from(src[s01 + x0]) * wx0 + f64::from(src[s01 + x1]) * wx;
                    let v10 = f64::from(src[s10 + x0]) * wx0 + f64::from(src[s10 + x1]) * wx;
                    let v11 = f64::from(src[s11 + x0]) * wx0 + f64::from(src[s11 + x1]) * wx;
                    out[dst_row + ow] = ((v00 * wy0 + v01 * wy) * wt0 + (v10 * wy0 + v11 * wy) * wt) as f32;
                }
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpscaleResolution {
    R768p,
    R1080p,
    R1440p,
    R2160p,
}

impl UpscaleResolution {
    #[inline]
    pub const fn canonical_16_9(self) -> (u32, u32, u32) {
        match self {
            Self::R768p => (768, 1344, 768),
            Self::R1080p => (1088, 1920, 1080),
            Self::R1440p => (1440, 2560, 1440),
            Self::R2160p => (2176, 3840, 2160),
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "768p" => Ok(Self::R768p),
            "1080p" => Ok(Self::R1080p),
            "1440p" | "2k" => Ok(Self::R1440p),
            "2160p" | "4k" => Ok(Self::R2160p),
            other => Err(MinimaxH3Error::Config(format!(
                "unknown H3 upscale resolution {other:?}; expected 768p|1080p|1440p|2160p"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpscalePreset {
    Full,
    Standard,
    Fast,
}

impl UpscalePreset {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "full" => Ok(Self::Full),
            "standard" | "" => Ok(Self::Standard),
            "fast" => Ok(Self::Fast),
            other => Err(MinimaxH3Error::Config(format!(
                "unknown H3 upscale preset {other:?}; expected full|standard|fast"
            ))),
        }
    }

    #[inline]
    pub const fn dense_and_tau(self) -> (Option<usize>, f32) {
        match self {
            Self::Full => (None, 1.0),
            Self::Standard => (Some(1), 1.0),
            Self::Fast => (Some(0), 1.75),
        }
    }
}

pub fn target_canvas(
    resolution: UpscaleResolution,
    draft_hw: (u32, u32),
) -> Result<((u32, u32), (u32, u32))> {
    if draft_hw.0 == 0 || draft_hw.1 == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "H3 upscale draft canvas dimensions must be positive, got {draft_hw:?}"
        )));
    }
    let (height, width, keep) = resolution.canonical_16_9();
    if resolution == UpscaleResolution::R768p {
        return Ok((draft_hw, draft_hw));
    }
    if draft_hw == (H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH) {
        return Ok(((height, width), (keep, width)));
    }
    if draft_hw == (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT) {
        return Ok(((width, height), (width, keep)));
    }
    let mut scale = (f64::from(keep) / f64::from(draft_hw.0.min(draft_hw.1)))
        .min((f64::from(height) * f64::from(width) / (f64::from(draft_hw.0) * f64::from(draft_hw.1))).sqrt());
    let grid = H3_CANVAS_MULTIPLE;
    loop {
        let kept_h = 2 * ((f64::from(draft_hw.0) * scale / 2.0).round() as u32).max(1);
        let kept_w = 2 * ((f64::from(draft_hw.1) * scale / 2.0).round() as u32).max(1);
        let comp_h = kept_h.div_ceil(grid) * grid;
        let comp_w = kept_w.div_ceil(grid) * grid;
        if u64::from(comp_h) * u64::from(comp_w) <= u64::from(height) * u64::from(width) {
            return Ok(((comp_h, comp_w), (kept_h, kept_w)));
        }
        scale *= 0.995;
    }
}

pub fn upscale_passes(
    resolution: UpscaleResolution,
    draft_hw: (u32, u32),
) -> Result<Vec<(usize, usize)>> {
    if draft_hw.0 == 0 || draft_hw.1 == 0 {
        return Err(MinimaxH3Error::Geometry("draft canvas dims must be positive".into()));
    }
    if resolution == UpscaleResolution::R768p {
        return Ok(Vec::new());
    }
    let (ch, cw) = target_canvas(UpscaleResolution::R1440p, draft_hw)?.0;
    let (wh, ww) = target_canvas(resolution, draft_hw)?.0;
    let r = H3_VAE_SPATIAL_COMPRESSION as usize;
    let ceiling = ((ch as usize) / r, (cw as usize) / r);
    let wanted = ((wh as usize) / r, (ww as usize) / r);
    let raw_targets = if wanted.0 * wanted.1 > ceiling.0 * ceiling.1 {
        vec![ceiling, wanted]
    } else {
        vec![wanted]
    };
    let max_factor = H3_LATENT_UPSCALER_MAX_SCALE as usize;
    let align = (H3_PATCH_SIZE[1] as usize).max(1);
    let snap_even = |val: f64, lo: usize, hi: usize| -> usize {
        (((val / (align as f64)).round().max(1.0) as usize) * align).clamp(lo, hi)
    };
    let mut cur = (((draft_hw.0 as usize) / r).max(1), ((draft_hw.1 as usize) / r).max(1));
    let mut passes = Vec::with_capacity(raw_targets.len());
    for dst in raw_targets {
        while dst.0 > cur.0.saturating_mul(max_factor) || dst.1 > cur.1.saturating_mul(max_factor) {
            let max_ratio = ((dst.0 as f64) / (cur.0 as f64)).max((dst.1 as f64) / (cur.1 as f64));
            let hops = max_ratio.log(f64::from(H3_LATENT_UPSCALER_MAX_SCALE)).ceil().max(2.0);
            let next_even_h = ((cur.0 / align) + 1) * align;
            let next_even_w = ((cur.1 / align) + 1) * align;
            let mid_h = snap_even(
                (cur.0 as f64) * ((dst.0 as f64) / (cur.0 as f64)).powf(1.0 / hops),
                next_even_h.min(dst.0),
                dst.0.min(cur.0.saturating_mul(max_factor)),
            );
            let mid_w = snap_even(
                (cur.1 as f64) * ((dst.1 as f64) / (cur.1 as f64)).powf(1.0 / hops),
                next_even_w.min(dst.1),
                dst.1.min(cur.1.saturating_mul(max_factor)),
            );
            let next = (mid_h.max(next_even_h).min(dst.0), mid_w.max(next_even_w).min(dst.1));
            if next == cur || next == dst {
                break;
            }
            passes.push(next);
            cur = next;
        }
        passes.push(dst);
        cur = dst;
    }
    Ok(passes)
}

pub fn upscale_shifted_grid(start: f64, steps: usize, shift: f64) -> Result<Vec<f64>> {
    if !start.is_finite() || start <= 0.0 || start >= 1.0 || steps == 0 || !shift.is_finite() || shift <= 0.0 {
        return Err(MinimaxH3Error::Schedule(format!(
            "invalid H3 upscale schedule start={start} steps={steps} shift={shift}"
        )));
    }
    let raw = start / (shift - (shift - 1.0) * start);
    let mut sigmas = Vec::with_capacity(steps);
    sigmas.push(start);
    for i in 1..steps {
        let x = raw * (1.0 - (i as f64) / (steps as f64));
        sigmas.push(strassen::diffusion::rational_time_shift(shift, x));
    }
    Ok(sigmas)
}

pub fn upscale_sigmas(start: f64) -> Result<Vec<f64>> {
    if (start - H3_UPSCALE_RELEASE_SIGMAS[0]).abs() == 0.0 {
        return Ok(H3_UPSCALE_RELEASE_SIGMAS.to_vec());
    }
    if !start.is_finite() || start <= 0.0 || start >= 1.0 {
        return Err(MinimaxH3Error::Schedule(format!(
            "H3 upscale start sigma must be in (0, 1), got {start}"
        )));
    }
    let unshifted = |v: f64| v / (H3_UPSCALE_SHIFT - (H3_UPSCALE_SHIFT - 1.0) * v);
    let steps = (3.0 * unshifted(start) / unshifted(H3_UPSCALE_RELEASE_SIGMAS[0]) - 1e-9)
        .ceil()
        .max(1.0) as usize;
    upscale_shifted_grid(start, steps, H3_UPSCALE_SHIFT)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalWindow {
    pub index: usize,
    pub start_frame: usize,
    pub num_frames: usize,
    pub start_row: usize,
    pub num_rows: usize,
}

impl TemporalWindow {
    #[inline]
    pub fn end_frame(&self) -> usize {
        self.start_frame + self.num_frames
    }
}

pub fn plan_temporal_windows(
    latent_frames: usize,
    latent_height: usize,
    latent_width: usize,
    window_rows: usize,
    overlap: usize,
    align: usize,
) -> Result<Vec<TemporalWindow>> {
    let (ph, pw) = (H3_PATCH_SIZE[1] as usize, H3_PATCH_SIZE[2] as usize);
    if latent_frames == 0
        || latent_height == 0
        || latent_width == 0
        || !latent_height.is_multiple_of(ph)
        || !latent_width.is_multiple_of(pw)
        || align == 0
        || window_rows == 0
    {
        return Err(MinimaxH3Error::Geometry("invalid H3 upscale window geometry".into()));
    }
    let rows_per_frame = (latent_height / ph) * (latent_width / pw);
    if latent_frames * rows_per_frame <= window_rows {
        return Ok(vec![TemporalWindow {
            index: 0,
            start_frame: 0,
            num_frames: latent_frames,
            start_row: 0,
            num_rows: latent_frames * rows_per_frame,
        }]);
    }
    let max_frames = window_rows / rows_per_frame;
    let rem = latent_frames % align;
    let mut len = max_frames;
    while len > 0 && len % align != rem {
        len -= 1;
    }
    if len <= overlap {
        return Err(MinimaxH3Error::Geometry(format!(
            "H3 upscale window len={len} <= overlap={overlap}"
        )));
    }
    let max_stride = ((len - overlap) / align) * align;
    if max_stride == 0 {
        return Err(MinimaxH3Error::Geometry("H3 upscale aligned stride is 0".into()));
    }
    let span_units = (latent_frames - len) / align;
    let max_stride_units = max_stride / align;
    let num_steps = span_units.div_ceil(max_stride_units);
    let num_windows = num_steps + 1;
    let (base_step, extra_steps) = (span_units / num_steps, span_units % num_steps);
    let mut windows = Vec::with_capacity(num_windows);
    let mut cursor_units = 0usize;
    for i in 0..num_windows {
        let start_frame = cursor_units * align;
        windows.push(TemporalWindow {
            index: i,
            start_frame,
            num_frames: len,
            start_row: start_frame * rows_per_frame,
            num_rows: len * rows_per_frame,
        });
        if i < num_steps {
            cursor_units += base_step + usize::from(i < extra_steps);
        }
    }
    Ok(windows)
}

pub fn blend_temporal_windows(
    windows: &[TemporalWindow],
    window_outputs: &[&[f32]],
    latent_frames: usize,
    frame_stride: usize,
) -> Result<Vec<f32>> {
    let spans: Vec<(usize, usize)> = windows.iter().map(|w| (w.start_frame, w.num_frames)).collect();
    Ok(strassen_media::tiling::blend_temporal_windows(
        &spans,
        window_outputs,
        latent_frames,
        frame_stride,
    )?)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Upscale2kPlan {
    pub trunk: MinimaxH3Variant,
    pub upscaler_ref: String,
    pub upscale_lora_ref: String,
    pub lora_rank: usize,
    pub adaln_curve_rank: usize,
    pub shift: f64,
    pub start_sigma: f64,
    pub sigmas: Vec<f32>,
    pub video_timesteps: Vec<f32>,
    pub audio_timesteps: Vec<f32>,
    pub resolution: UpscaleResolution,
    pub computed_hw: (u32, u32),
    pub kept_hw: (u32, u32),
    pub upscale_passes_latent_hw: Vec<(usize, usize)>,
    pub window_rows_limit: usize,
    pub overlap_frames: usize,
    pub align_frames: usize,
    pub windows: Vec<TemporalWindow>,
    pub dense_steps: usize,
    pub sol_tau: f32,
    pub adaln_layout: AdalnTableLayout,
}

impl Upscale2kPlan {
    pub fn build(
        latent_frames: usize,
        draft_hw: (u32, u32),
        resolution: UpscaleResolution,
        start_sigma: f64,
        preset: UpscalePreset,
    ) -> Result<Self> {
        let (computed_hw, kept_hw) = target_canvas(resolution, draft_hw)?;
        let passes = upscale_passes(resolution, draft_hw)?;
        let r = H3_VAE_SPATIAL_COMPRESSION as usize;
        let (target_lat_h, target_lat_w) = ((computed_hw.0 as usize) / r, (computed_hw.1 as usize) / r);
        let active_sigmas = upscale_sigmas(start_sigma)?;
        let mut sigmas: Vec<f32> = active_sigmas.iter().map(|&s| s as f32).collect();
        let video_timesteps: Vec<f32> = sigmas.iter().map(|&s| 1.0_f32 - s).collect();
        sigmas.push(0.0_f32);
        let audio_timesteps = vec![1.0_f32; video_timesteps.len()];
        let windows = plan_temporal_windows(
            latent_frames,
            target_lat_h,
            target_lat_w,
            H3_UPSCALE_WINDOW_ROWS,
            H3_UPSCALE_OVERLAP,
            H3_UPSCALE_ALIGN,
        )?;
        let (dense_opt, sol_tau) = preset.dense_and_tau();
        let dense_steps = dense_opt.unwrap_or(video_timesteps.len());
        let adaln_layout =
            AdalnTableLayout::from_schedule(&video_timesteps, &audio_timesteps, true, true)?;
        Ok(Self {
            trunk: MinimaxH3Variant::Fl2va,
            upscaler_ref: H3_LATENT_UPSCALER_DEFAULT_REF.to_owned(),
            upscale_lora_ref: H3_UPSCALE_2K_DEFAULT_REF.to_owned(),
            lora_rank: H3_UPSCALE_LORA_RANK,
            adaln_curve_rank: H3_UPSCALE_CURVE_RANK,
            shift: H3_UPSCALE_SHIFT,
            start_sigma,
            sigmas,
            video_timesteps,
            audio_timesteps,
            resolution,
            computed_hw,
            kept_hw,
            upscale_passes_latent_hw: passes,
            window_rows_limit: H3_UPSCALE_WINDOW_ROWS,
            overlap_frames: H3_UPSCALE_OVERLAP,
            align_frames: H3_UPSCALE_ALIGN,
            windows,
            dense_steps,
            sol_tau,
            adaln_layout,
        })
    }

    #[inline]
    pub fn num_steps(&self) -> usize {
        self.video_timesteps.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 5 s to 1440p and on to 2160p. On an RTX 4090 the session asked for 3,644 and 8,288 MiB (cr-619).
    #[test]
    fn the_upscaler_needs_what_admission_counts() {
        use strassen::author::MemoryWeightResolver;
        use strassen::exec::WeightEncoding;
        use strassen::exec::kernels::ExecTarget;
        use strassen::exec::check::verify_schedule;
        use strassen::exec::bind_cuda_plan;
        use strassen::exec::graph::{OpGraph, OpKind, OpNode};
        use strassen::exec::parts::in_parts;
        use strassen::exec::planner::{HardwareBudget, PlanSearchPolicy, compile_plan_ladder_prepared_with_policy};
        let cfg = LatentResizer3DConfig::canonical();
        let (c, embed) = (cfg.channels, cfg.embed_dim);
        let mut r = MemoryWeightResolver::new();
        let mut weight = |key: String, shape: Vec<usize>, encoding| {
            r.insert_shaped("model", format!("{key}.bias"), vec![shape[0]], encoding).unwrap();
            r.insert_shaped("model", format!("{key}.weight"), shape, encoding).unwrap();
        };
        weight("embed.0".into(), vec![embed, 1], WeightEncoding::Bf16);
        weight("embed.2".into(), vec![embed, embed], WeightEncoding::Bf16);
        weight("conv_in".into(), vec![c, cfg.in_channels, 3, 3, 3], WeightEncoding::Bf16);
        weight("norm_out".into(), vec![c], WeightEncoding::Bf16);
        weight("conv_out".into(), vec![cfg.in_channels, c, 3, 3, 3], WeightEncoding::Bf16);
        for (half, count) in [("in_blocks", cfg.in_blocks), ("out_blocks", cfg.out_blocks)] {
            let mut at = 0;
            for block in 0..count {
                for (name, shape) in [
                    ("in_layers.0", vec![c]),
                    ("in_layers.2", vec![c, c, 3, 3, 3]),
                    ("emb_layers.1", vec![2 * c, embed]),
                    ("out_norm", vec![c]),
                    ("out_layers.2", vec![c, c, 3, 3, 3]),
                ] {
                    weight(format!("{half}.{at}.{name}"), shape, WeightEncoding::Bf16);
                }
                at += 1;
                if block % cfg.temporal_every == 0 {
                    weight(format!("{half}.{at}.norm"), vec![c], WeightEncoding::Bf16);
                    weight(format!("{half}.{at}.dwconv"), vec![c, 1, cfg.temporal_kernel], WeightEncoding::F32);
                    weight(format!("{half}.{at}.pwconv"), vec![c, c, 1, 1, 1], WeightEncoding::Bf16);
                    at += 1;
                }
            }
        }
        let passes = upscale_passes(UpscaleResolution::R2160p, (768, 1344)).unwrap();
        assert_eq!(passes, [(90, 160), (136, 240)]);
        let mut from = (48, 84);
        for to in passes {
            let inputs = [
                ("x", TensorDesc::contiguous(vec![1, cfg.in_channels, 37, from.0, from.1], DType::Bf16)),
                ("scale", TensorDesc::contiguous(vec![1, 1], DType::Bf16)),
            ];
            let graph = Ops::record_multi(&inputs, &r, |ops, xs| Ok(vec![forward_latent_resizer_3d(ops, &cfg, xs[0], xs[1], to)?])).unwrap();
            let budget = HardwareBudget { usable_vram_bytes: 60 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
            let value = (2 * cfg.channels * 37 * to.0 * to.1) as u64;
            let planned = |graph: &OpGraph, over_operands: bool| {
                // cuDNN asked for 1,054 and 2,372 MiB of the whole: as much as the convolution along the frames makes in F32.
                let of_its_own = |node: &OpNode, _: &_| {
                    let made = graph.value_desc(node.outputs[0]).unwrap().byte_len().unwrap();
                    Ok(if matches!(node.op, OpKind::Conv1d { .. }) { made } else { 1 << 20 })
                };
                let policy = PlanSearchPolicy { tight: over_operands, over_operands, ..PlanSearchPolicy::default() };
                let ladder = compile_plan_ladder_prepared_with_policy(graph, ExecTarget::Sm89, &budget, policy, of_its_own).unwrap();
                verify_schedule(graph, ladder.primary().unwrap()).unwrap();
                bind_cuda_plan(graph, ladder.primary().unwrap()).unwrap();
                ladder.primary().unwrap().arena.total_arena_bytes
            };
            // What the card asked for: 3,644 and 8,258 MiB.
            assert!(planned(&graph, false).abs_diff(7 * value) < 64 << 20);
            let in_parts = [4, 8, 16].map(|parts| {
                let cut = in_parts(&graph, parts).unwrap();
                // The card writes a part's rows in one copy if they're shorter along one axis only. One copy for each run of rows
                // would be over 5 million to 2160p in 8 parts. The convolutions before the picture grows are small and stay whole.
                let mut writes = 0;
                for node in cut.nodes.iter().filter(|node| matches!(node.op, OpKind::WriteSlice { .. })) {
                    let [whole, part] = [0, 1].map(|input| &cut.value_desc(node.inputs[input]).unwrap().shape);
                    assert_eq!(whole.iter().zip(part).filter(|(whole, part)| whole != part).count(), 1);
                    writes += 1;
                }
                assert_eq!(writes, 36 * parts, "so many copies");
                planned(&cut, true)
            });
            let counted = latent_resizer_bytes(&cfg, 37, to);
            eprintln!("to {to:?}: {:?} MiB in 4, 8 and 16 parts, {} counted", in_parts.map(|bytes| bytes >> 20), counted >> 20);
            assert!(in_parts[2] <= counted && counted - in_parts[2] < counted / 16, "{in_parts:?} for {counted}");
            from = to;
        }
    }

    #[test]
    fn permute_5d_conv3d_cl_to_cf_matches_channels_first_indexing() {
        let src_shape = [2, 3, 3, 3, 4]; // [O=2, Kt=3, Kh=3, Kw=3, I=4]
        let mut raw = Vec::with_capacity(2 * 27 * 4 * 2);
        for o in 0..2u16 {
            for k in 0..27u16 {
                for i in 0..4u16 {
                    let tag: u16 = o * 1000 + i * 100 + k;
                    raw.extend_from_slice(&tag.to_le_bytes());
                }
            }
        }
        let (dst_shape, out) = permute_5d_conv3d_cl_to_cf(raw, src_shape, 2);
        assert_eq!(dst_shape, vec![2, 4, 3, 3, 3]);
        for o in 0..2usize {
            for i in 0..4usize {
                for k in 0..27usize {
                    let idx = ((o * 4 + i) * 27 + k) * 2;
                    let got = u16::from_le_bytes([out[idx], out[idx + 1]]);
                    let exp = (o as u16) * 1000 + (i as u16) * 100 + (k as u16);
                    assert_eq!(got, exp, "mismatch at o={o} i={i} k={k}");
                }
            }
        }

        // 1x1x1 pointwise: bytes unchanged, shape transposed to [O, I, 1, 1, 1].
        let pw_raw: Vec<u8> = (0u8..16).collect();
        let (pw_shape, pw_out) = permute_5d_conv3d_cl_to_cf(pw_raw.clone(), [2, 1, 1, 1, 4], 2);
        assert_eq!(pw_shape, vec![2, 4, 1, 1, 1]);
        assert_eq!(pw_out, pw_raw);

        // `conv_in.weight` guard (`cr-669`): encoded channels-last `[512, 3, 3, 3, 24]` MUST match
        // (`expected_in_ch = cfg.in_channels = 24`), while already-CF `[512, 24, 3, 3, 3]` must NOT.
        let cfg = LatentResizer3DConfig::canonical();
        assert!(should_permute_5d_conv3d_cl_to_cf(&[512, 3, 3, 3, 24], cfg.in_channels));
        assert!(!should_permute_5d_conv3d_cl_to_cf(&[512, 24, 3, 3, 3], cfg.in_channels));
        assert!(should_permute_5d_conv3d_cl_to_cf(&[512, 3, 3, 3, 512], cfg.channels));
        assert!(should_permute_5d_conv3d_cl_to_cf(&[24, 3, 3, 3, 512], cfg.channels));
        assert!(!should_permute_5d_conv3d_cl_to_cf(&[512, 512, 3, 3, 3], cfg.channels));
    }
}
