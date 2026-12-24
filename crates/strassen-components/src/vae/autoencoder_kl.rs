//! `AutoencoderKL` / `AutoencoderKLFlux2` configuration, latent patchify and reference preparation;
//! [`super::autoencoder_kl_net`] is the encoder and decoder.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen_media::resize::{RoundingMode, center_crop_rgb_u8, resize_lanczos3_rgb8};
use tensorfs::format::Component;

use crate::{Error, Result};

#[inline]
fn map_media_err(err: strassen_media::MediaError) -> Error {
    match err {
        strassen_media::MediaError::Config(msg)
        | strassen_media::MediaError::Geometry(msg)
        | strassen_media::MediaError::Codec(msg) => Error::Config(msg),
        strassen_media::MediaError::Runtime(msg) => Error::Kernel(msg),
        strassen_media::MediaError::Io(e) => Error::Io(e),
        strassen_media::MediaError::Json(e) => Error::Json(e),
    }
}

fn default_in_channels() -> u64 {
    3
}

fn default_true() -> bool {
    true
}

/// Supported `AutoencoderKL` VAE variants sharing the Conv2d encoder & decoder implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VaeVariant {
    Sdxl,
    Flux2,
}

impl VaeVariant {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sdxl" | "autoencoder-kl" | "autoencoderkl" => Ok(Self::Sdxl),
            "flux2" | "flux-2" | "autoencoder-kl-flux2" | "autoencoderklflux2" => Ok(Self::Flux2),
            other => Err(Error::Config(format!(
                "unknown --vae-variant {other:?}; expected sdxl|flux2"
            ))),
        }
    }
}

/// Exact structural hyperparameters of an `AutoencoderKL` / `AutoencoderKLFlux2` VAE
/// (encoder + decoder, including asymmetric decoder channels such as MOSS-Image).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaeConfig {
    pub variant: VaeVariant,
    #[serde(default = "default_in_channels")]
    pub in_channels: u64,
    pub latent_channels: u64,
    pub out_channels: u64,
    pub block_out_channels: Vec<u64>,
    /// Optional asymmetric decoder channel widths (e.g. `[96, 192, 384, 384]` for MOSS-Image's
    /// `AutoencoderKLFlux2`). When `None`, the decoder uses [`Self::block_out_channels`].
    #[serde(default)]
    pub decoder_block_out_channels: Option<Vec<u64>>,
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub scaling_factor: f64,
    pub shift_factor: f64,
    #[serde(default = "default_true")]
    pub has_quant_conv: bool,
    pub has_post_quant_conv: bool,
    pub has_batch_norm: bool,
    pub batch_norm_eps: f32,
    pub patch_size: usize,
}

impl VaeConfig {
    pub fn sdxl() -> Self {
        Self {
            variant: VaeVariant::Sdxl,
            in_channels: 3,
            latent_channels: 4,
            out_channels: 3,
            block_out_channels: vec![128, 256, 512, 512],
            decoder_block_out_channels: None,
            layers_per_block: 2,
            norm_num_groups: 32,
            norm_eps: 1e-6,
            scaling_factor: 0.13025,
            shift_factor: 0.0,
            has_quant_conv: true,
            has_post_quant_conv: true,
            has_batch_norm: false,
            batch_norm_eps: 1e-4,
            patch_size: 1,
        }
    }

    pub fn flux2() -> Self {
        Self {
            variant: VaeVariant::Flux2,
            in_channels: 3,
            latent_channels: 32,
            out_channels: 3,
            block_out_channels: vec![128, 256, 512, 512],
            decoder_block_out_channels: None,
            layers_per_block: 2,
            norm_num_groups: 32,
            norm_eps: 1e-6,
            scaling_factor: 1.0,
            shift_factor: 0.0,
            has_quant_conv: true,
            has_post_quant_conv: true,
            has_batch_norm: true,
            batch_norm_eps: 1e-4,
            patch_size: 2,
        }
    }

    /// MOSS-Image's asymmetric `AutoencoderKLFlux2`: encoder `[128, 256, 512, 512]` paired with
    /// lightweight decoder `[96, 192, 384, 384]` (`decoder.conv_in [384, 32, 3, 3]`,
    /// `decoder.conv_out [3, 96, 3, 3]`).
    pub fn moss_flux2() -> Self {
        Self {
            decoder_block_out_channels: Some(vec![96, 192, 384, 384]),
            ..Self::flux2()
        }
    }

    /// Model-family preset alias for `flux-2` (`AutoencoderKLFlux2`).
    pub fn flux_2() -> Self {
        Self::flux2()
    }

    /// Model-family preset alias for `flux-3-klein` (shared `AutoencoderKLFlux2`).
    pub fn flux_3_klein() -> Self {
        Self::flux2()
    }

    /// Model-family preset alias for `fibo-2` (shared `AutoencoderKLFlux2`).
    pub fn fibo_2() -> Self {
        Self::flux2()
    }

    /// Model-family preset alias for `ideogram-4-6` (shared `AutoencoderKLFlux2`).
    pub fn ideogram_4_6() -> Self {
        Self::flux2()
    }

    /// Model-family preset alias for `moss-image` (asymmetric `AutoencoderKLFlux2`).
    pub fn moss_image() -> Self {
        Self::moss_flux2()
    }

    /// Channel widths used by the decoder stages in ascending spatial-resolution order
    /// (i.e. reversed relative to `decoder.up_blocks.{0..}`).
    #[inline]
    pub fn effective_decoder_block_out_channels(&self) -> &[u64] {
        self.decoder_block_out_channels
            .as_deref()
            .unwrap_or(&self.block_out_channels)
    }

    #[inline]
    pub fn spatial_scale_factor(&self) -> u32 {
        1u32 << self.block_out_channels.len().saturating_sub(1)
    }

    #[inline]
    pub fn decoder_spatial_scale_factor(&self) -> u32 {
        1u32 << self
            .effective_decoder_block_out_channels()
            .len()
            .saturating_sub(1)
    }

    #[inline]
    pub fn packed_latent_channels(&self) -> u64 {
        self.latent_channels * ((self.patch_size * self.patch_size) as u64)
    }

    /// Infer exact [`VaeConfig`] from a `tensorfs::format::Component` (`component = "vae"`).
    pub fn from_component(component: &Component) -> Result<Self> {
        let json: serde_json::Value = component
            .config_as()
            .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        Self::from_manifest(
            Some(component.class.name.as_str()),
            Some(&json),
            component
                .tensors
                .iter()
                .map(|t| (t.key.as_str(), t.shape.as_slice())),
        )
    }

    /// Infer exact [`VaeConfig`] from any `(key, shape)` tensor manifest plus optional class name
    /// and Diffusers JSON config. Automatically detects asymmetric `decoder_block_out_channels`
    /// (e.g. MOSS-Image's `[96, 192, 384, 384]` decoder paired with `[128, 256, 512, 512]` encoder).
    pub fn from_manifest<'a>(
        class_name: Option<&str>,
        config_json: Option<&serde_json::Value>,
        tensors: impl IntoIterator<Item = (&'a str, &'a [u64])>,
    ) -> Result<Self> {
        let mut has_bn = false;
        let mut has_quant = false;
        let mut has_post_quant = false;
        let mut has_encoder_tensors = false;
        let mut enc_in_c: Option<u64> = None;
        let mut dec_out_c: Option<u64> = None;
        let mut dec_conv_in_z: Option<u64> = None;
        let mut enc_conv_out_2z: Option<u64> = None;
        let mut enc_down_ch: BTreeMap<usize, u64> = BTreeMap::new();
        let mut dec_up_ch: BTreeMap<usize, u64> = BTreeMap::new();
        let mut enc_max_resnet: Option<usize> = None;
        let mut dec_max_resnet: Option<usize> = None;

        for (key, shape) in tensors {
            if key == "bn.running_mean" || key == "bn.running_var" {
                has_bn = true;
            }
            if key == "quant_conv.weight" {
                has_quant = true;
            }
            if key == "post_quant_conv.weight" {
                has_post_quant = true;
            }
            if key.starts_with("encoder.") {
                has_encoder_tensors = true;
            }
            match (key, shape) {
                ("encoder.conv_in.weight", &[_, ic, _, _]) => enc_in_c = Some(ic),
                ("encoder.conv_out.weight", &[two_z, _, _, _]) => enc_conv_out_2z = Some(two_z),
                ("decoder.conv_in.weight", &[_, z, _, _]) => dec_conv_in_z = Some(z),
                ("decoder.conv_out.weight", &[oc, _, _, _]) => dec_out_c = Some(oc),
                _ => {}
            }
            if let Some(rest) = key.strip_prefix("encoder.down_blocks.")
                && let Some((stage_s, tail)) = rest.split_once(".resnets.")
                && let Ok(stage) = stage_s.parse::<usize>()
                && let Some((res_s, leaf)) = tail.split_once('.')
                && let Ok(res_idx) = res_s.parse::<usize>()
                && leaf == "conv1.weight"
                && shape.len() == 4
            {
                if res_idx == 0 {
                    enc_down_ch.insert(stage, shape[0]);
                }
                if stage == 0 {
                    enc_max_resnet = Some(enc_max_resnet.map_or(res_idx, |m| m.max(res_idx)));
                }
            }
            if let Some(rest) = key.strip_prefix("decoder.up_blocks.")
                && let Some((stage_s, tail)) = rest.split_once(".resnets.")
                && let Ok(stage) = stage_s.parse::<usize>()
                && let Some((res_s, leaf)) = tail.split_once('.')
                && let Ok(res_idx) = res_s.parse::<usize>()
                && leaf == "conv1.weight"
                && shape.len() == 4
            {
                if res_idx == 0 {
                    dec_up_ch.insert(stage, shape[0]);
                }
                if stage == 0 {
                    dec_max_resnet = Some(dec_max_resnet.map_or(res_idx, |m| m.max(res_idx)));
                }
            }
        }

        let inferred_z = dec_conv_in_z.or_else(|| enc_conv_out_2z.map(|v| v / 2));
        let is_flux2 = class_name == Some("AutoencoderKLFlux2") || has_bn || inferred_z == Some(32);
        let mut cfg = if is_flux2 { Self::flux2() } else { Self::sdxl() };
        cfg.has_batch_norm = has_bn;
        cfg.has_post_quant_conv = has_post_quant;
        if has_encoder_tensors || has_quant {
            cfg.has_quant_conv = has_quant;
        }
        if let Some(ic) = enc_in_c {
            cfg.in_channels = ic;
        }
        if let Some(oc) = dec_out_c {
            cfg.out_channels = oc;
        }
        if let Some(z) = inferred_z {
            cfg.latent_channels = z;
        }
        if let Some(max_r) = enc_max_resnet {
            cfg.layers_per_block = max_r + 1;
        } else if let Some(max_r) = dec_max_resnet
            && max_r >= 1
        {
            cfg.layers_per_block = max_r;
        }

        let enc_ch: Vec<u64> = enc_down_ch.into_values().collect();
        let dec_ch: Vec<u64> = dec_up_ch.into_values().rev().collect();
        if !enc_ch.is_empty() {
            cfg.block_out_channels = enc_ch;
        }
        if !dec_ch.is_empty() {
            if dec_ch != cfg.block_out_channels {
                cfg.decoder_block_out_channels = Some(dec_ch);
            } else {
                cfg.decoder_block_out_channels = None;
            }
        }

        if let Some(json) = config_json {
            if enc_in_c.is_none()
                && let Some(v) = json.get("in_channels").and_then(serde_json::Value::as_u64)
            {
                cfg.in_channels = v;
            }
            if let Some(z) = json
                .get("latent_channels")
                .and_then(serde_json::Value::as_u64)
            {
                cfg.latent_channels = z;
            }
            if dec_out_c.is_none()
                && let Some(v) = json.get("out_channels").and_then(serde_json::Value::as_u64)
            {
                cfg.out_channels = v;
            }
            if let Some(arr) = json
                .get("block_out_channels")
                .and_then(serde_json::Value::as_array)
            {
                let parsed: Vec<u64> = arr.iter().filter_map(serde_json::Value::as_u64).collect();
                if !parsed.is_empty() {
                    cfg.block_out_channels = parsed;
                    if cfg.decoder_block_out_channels.as_deref()
                        == Some(cfg.block_out_channels.as_slice())
                    {
                        cfg.decoder_block_out_channels = None;
                    }
                }
            }
            if let Some(arr) = json
                .get("decoder_block_out_channels")
                .and_then(serde_json::Value::as_array)
            {
                let parsed: Vec<u64> = arr.iter().filter_map(serde_json::Value::as_u64).collect();
                if !parsed.is_empty() {
                    cfg.decoder_block_out_channels = if parsed == cfg.block_out_channels {
                        None
                    } else {
                        Some(parsed)
                    };
                }
            }
            if let Some(v) = json
                .get("layers_per_block")
                .and_then(serde_json::Value::as_u64)
            {
                cfg.layers_per_block = v as usize;
            }
            if let Some(v) = json
                .get("norm_num_groups")
                .and_then(serde_json::Value::as_u64)
            {
                cfg.norm_num_groups = v as usize;
            }
            if let Some(v) = json
                .get("scaling_factor")
                .and_then(serde_json::Value::as_f64)
            {
                cfg.scaling_factor = v;
            }
            if let Some(v) = json.get("shift_factor").and_then(serde_json::Value::as_f64) {
                cfg.shift_factor = v;
            }
            if let Some(v) = json
                .get("batch_norm_eps")
                .and_then(serde_json::Value::as_f64)
            {
                cfg.batch_norm_eps = v as f32;
            }
        }

        if cfg.block_out_channels.is_empty()
            || cfg.block_out_channels.contains(&0)
            || cfg.effective_decoder_block_out_channels().is_empty()
            || cfg.effective_decoder_block_out_channels().contains(&0)
            || cfg.latent_channels == 0
            || cfg.in_channels == 0
            || cfg.out_channels == 0
        {
            return Err(Error::Config(
                "invalid AutoencoderKL dimensions in VAE manifest".into(),
            ));
        }
        Ok(cfg)
    }
}

/// Exact FLUX.2 / FLUX.3 / MOSS 2x2 spatial patchify + batch-norm normalization (exact inverse of
/// [`flux2_unpatchify_bn_f32`]): converts `[1, z_channels, rows*2, cols*2]` NCHW into packed
/// `[rows * cols, z_channels * 4]` tokens normalized by `(z - bn.running_mean) / sqrt(bn.running_var + bn_eps)`.
pub fn flux2_patchify_bn_f32(
    nchw: &[f32],
    running_mean: Option<&[f32]>,
    running_var: Option<&[f32]>,
    rows: usize,
    cols: usize,
    z_channels: usize,
    bn_eps: f32,
) -> Vec<f32> {
    let packed_c = z_channels * 4;
    let h_in = rows * 2;
    let w_in = cols * 2;
    let expected = z_channels * h_in * w_in;
    assert_eq!(
        nchw.len(),
        expected,
        "flux2_patchify_bn_f32 input length {} != expected {expected} ([1, {z_channels}, {h_in}, {w_in}])",
        nchw.len()
    );
    let mut out = vec![0.0f32; rows * cols * packed_c];
    for row in 0..rows {
        for col in 0..cols {
            let tok_base = (row * cols + col) * packed_c;
            for c in 0..z_channels {
                for ph in 0..2 {
                    for pw in 0..2 {
                        let cp = (c << 2) | (ph << 1) | pw;
                        let mut v = nchw[(c * h_in + (row * 2 + ph)) * w_in + (col * 2 + pw)];
                        if let Some(mean) = running_mean {
                            v -= mean[cp];
                        }
                        if let Some(var) = running_var {
                            v /= (var[cp] + bn_eps).sqrt();
                        }
                        out[tok_base + cp] = v;
                    }
                }
            }
        }
    }
    out
}

/// Exact FLUX.2 2x2 unpatchify + batch-norm denormalization matching `flux2_unpatchify_bn_bf16_kernel`:
/// converts packed `[rows * cols, z_channels * 4]` tokens into `[1, z_channels, rows*2, cols*2]` NCHW.
pub fn flux2_unpatchify_bn_f32(
    tokens: &[f32],
    running_mean: Option<&[f32]>,
    running_var: Option<&[f32]>,
    rows: usize,
    cols: usize,
    z_channels: usize,
    bn_eps: f32,
) -> Vec<f32> {
    let packed_c = z_channels * 4;
    let h_out = rows * 2;
    let w_out = cols * 2;
    let mut out = vec![0.0f32; z_channels * h_out * w_out];
    for (idx, &raw_v) in tokens.iter().enumerate() {
        let cp = idx % packed_c;
        let tok = idx / packed_c;
        let col = tok % cols;
        let row = tok / cols;
        let pw = cp & 1;
        let ph = (cp >> 1) & 1;
        let c = cp >> 2;
        let mut v = raw_v;
        if let Some(var) = running_var {
            v *= (var[cp] + bn_eps).sqrt();
        }
        if let Some(mean) = running_mean {
            v += mean[cp];
        }
        out[(c * h_out + (row * 2 + ph)) * w_out + (col * 2 + pw)] = v;
    }
    out
}

/// Pixels per packed FLUX.2 latent token (VAE 8× spatial downsample × 2×2 patchify).
const FLUX2_PATCH_PX: u32 = 16;

/// Minimum allowed side length in pixels (`MIN_SIDE`).
const FLUX2_MIN_SIDE: u32 = 64;

/// Maximum aspect ratio (longer / shorter side) before center-cropping reference images (`8:1`).
const FLUX2_MAX_REFERENCE_ASPECT: u32 = 8;

/// BFL reference pixel-area cap when a single reference is supplied (`2024²`).
const FLUX2_SINGLE_REFERENCE_PIXELS: u64 = 2024 * 2024;

/// BFL reference pixel-area cap per image when multiple references are supplied (`1024²`).
const FLUX2_MULTI_REFERENCE_PIXELS: u64 = 1024 * 1024;

/// Intermediate and final geometry computed by [`plan_reference_prep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferencePrepPlan {
    /// Center-crop dimensions after enforcing max `8:1` aspect ratio.
    pub aspect_crop: (u32, u32),
    /// Dimensions after upscaling small sides so `min(w, h) >= 64` and enforcing the area cap
    /// (`2024²` for 1 reference, `1024²` for multiple references).
    pub resized: (u32, u32),
    /// Final dimensions after center-cropping onto the `16`-pixel grid.
    pub final_size: (u32, u32),
}

/// Compute the exact BFL `default_prep` geometry for a reference image of `(width, height)`
/// given `num_references` total reference images in the request:
/// 1. Center-crop to at most `8:1` aspect ratio.
/// 2. Scale up proportionally if `min(w, h) < 64`.
/// 3. Scale down proportionally if `w * h > limit` (`2024²` when `num_references <= 1`, `1024²` otherwise).
/// 4. Center-crop to a multiple of `16`.
pub fn plan_reference_prep(
    width: u32,
    height: u32,
    num_references: usize,
) -> Result<ReferencePrepPlan> {
    if width == 0 || height == 0 {
        return Err(Error::Config(format!(
            "reference image dimensions must be non-zero, got {width}x{height}"
        )));
    }

    // 1. Center-crop max 8:1 aspect ratio.
    let crop_w = width.min(height.saturating_mul(FLUX2_MAX_REFERENCE_ASPECT));
    let crop_h = height.min(width.saturating_mul(FLUX2_MAX_REFERENCE_ASPECT));

    // 2. Scale up if min(w, h) < 64.
    let (mut cur_w, mut cur_h) = (crop_w, crop_h);
    let min_dim = cur_w.min(cur_h);
    if min_dim < FLUX2_MIN_SIDE {
        let scale = f64::from(FLUX2_MIN_SIDE) / f64::from(min_dim);
        cur_w = ((f64::from(cur_w) * scale).round() as u32).max(FLUX2_MIN_SIDE);
        cur_h = ((f64::from(cur_h) * scale).round() as u32).max(FLUX2_MIN_SIDE);
    }

    // 3. Area cap: 2024² for 1 reference, 1024² per image for multiple references.
    let limit = if num_references <= 1 {
        FLUX2_SINGLE_REFERENCE_PIXELS
    } else {
        FLUX2_MULTI_REFERENCE_PIXELS
    };
    let area = u64::from(cur_w) * u64::from(cur_h);
    if area > limit {
        let scale = (limit as f64 / area as f64).sqrt();
        cur_w = ((f64::from(cur_w) * scale).floor() as u32).max(FLUX2_PATCH_PX);
        cur_h = ((f64::from(cur_h) * scale).floor() as u32).max(FLUX2_PATCH_PX);
    }

    // 4. Center-crop to multiple of 16.
    let final_w = (cur_w / FLUX2_PATCH_PX) * FLUX2_PATCH_PX;
    let final_h = (cur_h / FLUX2_PATCH_PX) * FLUX2_PATCH_PX;
    if final_w == 0 || final_h == 0 {
        return Err(Error::Config(format!(
            "reference image {width}x{height} collapsed below {FLUX2_PATCH_PX}px grid"
        )));
    }

    Ok(ReferencePrepPlan {
        aspect_crop: (crop_w, crop_h),
        resized: (cur_w, cur_h),
        final_size: (final_w, final_h),
    })
}

/// Apply BFL `default_prep` preprocessing to an RGB8 reference image:
/// 1. Center-crop max `8:1` aspect ratio.
/// 2. Lanczos-3 upscale if `min(w, h) < 64`, and Lanczos-3 downscale if area exceeds
///    `2024²` (1 ref) or `1024²` (multiple refs).
/// 3. Center-crop onto the `16`-pixel grid.
pub fn prepare_reference_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    num_references: usize,
) -> Result<(Vec<u8>, u32, u32)> {
    let plan = plan_reference_prep(width, height, num_references)?;
    let cropped = center_crop_rgb_u8(rgb, width, height, plan.aspect_crop.0, plan.aspect_crop.1)
        .map_err(map_media_err)?;
    let resized = resize_lanczos3_rgb8(
        &cropped,
        plan.aspect_crop.0 as usize,
        plan.aspect_crop.1 as usize,
        plan.resized.0 as usize,
        plan.resized.1 as usize,
        RoundingMode::HalfAwayFromZero,
    )
    .map_err(map_media_err)?;
    let aligned = center_crop_rgb_u8(
        &resized,
        plan.resized.0,
        plan.resized.1,
        plan.final_size.0,
        plan.final_size.1,
    )
    .map_err(map_media_err)?;
    Ok((aligned, plan.final_size.0, plan.final_size.1))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};
    use super::*;

    fn load_family_vae_keys(family: &str) -> BTreeMap<String, Vec<u64>> {
        let path = format!(
            "{}/../tensorfs-tools/families/{family}.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let spec: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let mut map = BTreeMap::new();
        for item in spec["components"]["vae"]["keys"].as_array().unwrap() {
            let k = item[0].as_str().unwrap().to_owned();
            let shape: Vec<u64> = item[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            map.insert(k, shape);
        }
        map
    }

    fn make_vae_component(class: &str, map: BTreeMap<String, Vec<u64>>) -> Component {
        Component {
            name: "vae".into(),
            class: ClassRef::new("diffusers", "0.36.0", class),
            config: Config::new(),
            tensors: map
                .into_iter()
                .map(|(key, shape)| TfTensor {
                    key,
                    dtype: Dtype::BF16,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: Dtype::BF16.byte_len(&shape).unwrap_or(0),
                    }),
                    shape,
                })
                .collect(),
            assets: BTreeMap::new(),
            config_file: None,
        }
    }

    #[test]
    fn config_is_inferred_from_the_checkpoint_tensors() {
        let moss_keys = load_family_vae_keys("moss");
        let component = make_vae_component("AutoencoderKLFlux2", moss_keys.clone());
        assert_eq!(VaeConfig::from_component(&component).unwrap(), VaeConfig::moss_flux2());
        let from_manifest = VaeConfig::from_manifest(
            Some("AutoencoderKLFlux2"),
            None,
            moss_keys.iter().map(|(k, s)| (k.as_str(), s.as_slice())),
        )
        .unwrap();
        assert_eq!(from_manifest, VaeConfig::moss_flux2());
        assert_eq!(from_manifest.effective_decoder_block_out_channels(), &[96, 192, 384, 384]);

        // Weight shapes win over a stale config.json.
        let mut rgba = load_family_vae_keys("flux-2");
        rgba.insert("encoder.conv_in.weight".into(), vec![128, 4, 3, 3]);
        rgba.insert("decoder.conv_out.weight".into(), vec![4, 128, 3, 3]);
        rgba.insert("decoder.conv_out.bias".into(), vec![4]);
        let stale_json = serde_json::json!({ "in_channels": 3, "out_channels": 3 });
        let inferred = VaeConfig::from_manifest(
            Some("AutoencoderKLFlux2"),
            Some(&stale_json),
            rgba.iter().map(|(k, s)| (k.as_str(), s.as_slice())),
        )
        .unwrap();
        assert_eq!((inferred.in_channels, inferred.out_channels), (4, 4));
    }

    #[test]
    fn flux2_patchify_and_unpatchify_bn_are_exact_inverses() {
        let (rows, cols, z_ch) = (3, 4, 8);
        let packed_c = z_ch * 4;
        let h = rows * 2;
        let w = cols * 2;

        // Distinct non-symmetric value at every (c, y, x) coordinate to catch any index permutation.
        let nchw: Vec<f32> = (0..(z_ch * h * w))
            .map(|i| ((i as f32) * 0.25) - 17.5)
            .collect();

        // 1. Bit-exact round-trip with power-of-two std (var=4.0, eps=0.0 => std=2.0) and exact mean.
        let exact_mean: Vec<f32> = (0..packed_c).map(|c| (c as f32) * 0.5 - 3.0).collect();
        let exact_var: Vec<f32> = (0..packed_c)
            .map(|c| if c % 2 == 0 { 4.0 } else { 1.0 })
            .collect();
        let tokens = flux2_patchify_bn_f32(
            &nchw,
            Some(&exact_mean),
            Some(&exact_var),
            rows,
            cols,
            z_ch,
            0.0,
        );
        assert_eq!(tokens.len(), rows * cols * packed_c);
        let roundtrip = flux2_unpatchify_bn_f32(
            &tokens,
            Some(&exact_mean),
            Some(&exact_var),
            rows,
            cols,
            z_ch,
            0.0,
        );
        assert_eq!(roundtrip, nchw, "power-of-two BN round-trip must be bit-exact");

        // 2. Inverse in the opposite direction (tokens -> NCHW -> tokens) is also bit-exact.
        let tokens_rt = flux2_patchify_bn_f32(
            &roundtrip,
            Some(&exact_mean),
            Some(&exact_var),
            rows,
            cols,
            z_ch,
            0.0,
        );
        assert_eq!(tokens_rt, tokens, "reverse round-trip must be bit-exact");

        // 3. Realistic FLUX.2 bn_eps=1e-4 with arbitrary mean & var.
        let mean: Vec<f32> = (0..packed_c).map(|c| ((c as f32) * 0.13).sin()).collect();
        let var: Vec<f32> = (0..packed_c).map(|c| 0.25 + (c as f32) * 0.07).collect();
        let eps = 1e-4_f32;
        let tok_eps = flux2_patchify_bn_f32(&nchw, Some(&mean), Some(&var), rows, cols, z_ch, eps);
        let rec_eps =
            flux2_unpatchify_bn_f32(&tok_eps, Some(&mean), Some(&var), rows, cols, z_ch, eps);
        for (i, (&orig, &rec)) in nchw.iter().zip(rec_eps.iter()).enumerate() {
            assert!(
                (orig - rec).abs() < 1e-5,
                "idx {i}: orig={orig} rec={rec} diff={}",
                (orig - rec).abs()
            );
        }
    }
}
