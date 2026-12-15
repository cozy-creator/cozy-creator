//! Ideogram 4.6 dev (`ideogram-ai/Ideogram-4.6-dev`) configuration, hardcoded `(ph, pw, C=32)`
//! `LATENT_SHIFT`/`LATENT_SCALE` tables, `V4_6_TURBO_12` logit-normal Euler schedule,
//! checkpoint inspection, 529-tensor (Diffusers split) / 461-tensor (Comfy fused) manifest
//! verification, quantization lane helpers, and [`DitArchitecture`] implementation.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::internal::graph::BlockGraphSpec;
use strassen::internal::kernels::{BlockKernelOp, QuantLane};
use strassen::internal::models::{
    BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor,
};
use strassen::weights::{WeightLoader, WeightManifest};
use strassen::{Error, Result};
use strassen_components::manifest::ComponentInspector;
use tensorfs::format::Component;

use crate::dit::Ideogram46Transformer;

/// Canonical tensor count of `Ideogram46Transformer2DModel` (Diffusers split Q/K/V/O layout).
pub const IDEOGRAM46_EXPECTED_TRANSFORMER_TENSORS: usize = 529;

/// Canonical tensor count of `Ideogram4_6Transformer` (Comfy / native fused QKV + O layout).
pub const IDEOGRAM46_EXPECTED_TRANSFORMER_FUSED_TENSORS: usize = 461;

/// Canonical tensor count of the shared `AutoencoderKLFlux2` VAE (`ideogram-4-6.json`).
pub const IDEOGRAM46_EXPECTED_VAE_TENSORS: usize = 251;

/// Transformer hidden dimension (`18 * 256 = 4608`).
pub const IDEOGRAM46_EMB_DIM: usize = 4608;

/// Transformer block count (`layers.0..33`).
pub const IDEOGRAM46_NUM_LAYERS: usize = 34;

/// Multi-head self-attention head count (`18`, `head_dim = 256`).
pub const IDEOGRAM46_NUM_HEADS: usize = 18;

/// SwiGLU FFN intermediate width (`12288`).
pub const IDEOGRAM46_INTERMEDIATE_SIZE: usize = 12288;

/// AdaLN bottleneck dimension (`512`).
pub const IDEOGRAM46_ADALN_DIM: usize = 512;

/// Raw Flux2 KL VAE latent channel count (`32`).
pub const IDEOGRAM46_VAE_CHANNELS: usize = 32;

/// Flux2 KL VAE spatial downsampling factor (`8`).
pub const IDEOGRAM46_VAE_SCALE_FACTOR: u32 = 8;

/// Spatial patch size for output image tokens (`2x2` latent patches -> `16px` per token).
pub const IDEOGRAM46_PATCH_SIZE: usize = 2;

/// Output token feature width (`32 * 2 * 2 = 128`, packed in `(ph, pw, C)` order).
pub const IDEOGRAM46_IN_CHANNELS: usize = 128;

/// Pixels per output image token (`8 * 2 = 16`).
pub const IDEOGRAM46_PIXEL_STRIDE: u32 = 16;

/// Spatial patch size for reference image tokens (`4x4` latent patches -> `32px` per token).
pub const IDEOGRAM46_REF_PATCH_SIZE: usize = 4;

/// Reference token feature width (`32 * 4 * 4 = 512`, packed in `(ph, pw, C)` order).
pub const IDEOGRAM46_REF_IN_CHANNELS: usize = 512;

/// Pixels per reference image token (`8 * 4 = 32`).
pub const IDEOGRAM46_REF_PIXEL_STRIDE: u32 = 32;

/// Qwen3-VL-8B-Instruct per-layer hidden width (`4096`).
pub const IDEOGRAM46_LLM_LAYER_DIM: usize = 4096;

/// Exact 13 0-based Qwen3-VL-8B-Instruct decoder layer output indices (`l_out-{idx}`,
/// before final norm) extracted and interleaved via `HiddenStatePacking::GemmaInterleaved`.
pub const IDEOGRAM46_QWEN3_VL_ACTIVATION_LAYERS: [usize; 13] =
    [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];

/// Total Qwen3-VL-8B text feature width (`4096 * 13 = 53248`).
pub const IDEOGRAM46_LLM_FEATURES_DIM: usize =
    IDEOGRAM46_LLM_LAYER_DIM * IDEOGRAM46_QWEN3_VL_ACTIVATION_LAYERS.len();

/// MRoPE base theta (`5_000_000.0`).
pub const IDEOGRAM46_ROPE_THETA: f64 = 5_000_000.0;

/// MRoPE interleaved axis section counts `(T=24, H=20, W=20)`.
pub const IDEOGRAM46_MROPE_SECTION: [usize; 3] = [24, 20, 20];

/// Output image grid coordinate offset (`65536`) keeping image positions disjoint from text/refs.
pub const IDEOGRAM46_IMAGE_POSITION_OFFSET: i64 = 65536;

/// Block & QK RMSNorm epsilon (`1e-5`).
pub const IDEOGRAM46_NORM_EPS: f32 = 1e-5;

/// `llm_cond_norm` RMSNorm epsilon (`1e-6`).
pub const IDEOGRAM46_LLM_NORM_EPS: f32 = 1e-6;

/// `final_layer` non-affine LayerNorm epsilon (`1e-6`).
pub const IDEOGRAM46_FINAL_NORM_EPS: f32 = 1e-6;

/// Indicator value for sequence padding slots (`-1`).
pub const SEQUENCE_PADDING_INDICATOR: i64 = -1;

/// Indicator value for output image (noise/velocity) token slots (`2`).
pub const OUTPUT_IMAGE_INDICATOR: i64 = 2;

/// Indicator value for Qwen3-VL text token slots (`3`).
pub const LLM_TOKEN_INDICATOR: i64 = 3;

/// Indicator value for 4×4 reference image latent token slots (`5`).
pub const INPUT_IMAGE_LATENT_INDICATOR: i64 = 5;

/// Minimum supported image side (`256px`).
pub const IDEOGRAM46_MIN_IMAGE_SIDE: u32 = 256;

/// Maximum supported image side (`8192px`).
pub const IDEOGRAM46_MAX_IMAGE_SIDE: u32 = 8192;

/// Maximum supported output image pixel area (`4096 * 4096`).
pub const IDEOGRAM46_MAX_IMAGE_PIXELS: u64 = 4096 * 4096;

/// Maximum supported aspect ratio (`6:1`).
pub const IDEOGRAM46_MAX_ASPECT_RATIO: f64 = 6.0;

/// Maximum text prompt tokens (`2048`).
pub const IDEOGRAM46_MAX_TEXT_TOKENS: usize = 2048;

/// Maximum total reference image tokens across all references (`20480`).
pub const IDEOGRAM46_MAX_REFERENCE_TOKENS: usize = 20480;

/// Maximum pixel area per reference image before downscaling (`4096 * 4096`).
pub const IDEOGRAM46_MAX_REFERENCE_PIXELS: u64 = 4096 * 4096;

/// `V4_6_TURBO_12` default step count (`12`, CFG-free single pass per step).
pub const IDEOGRAM46_DEFAULT_STEPS: usize = 12;

/// `V4_6_TURBO_12` default base mean `mu = 1.25`.
pub const IDEOGRAM46_DEFAULT_MU: f64 = 1.25;

/// `V4_6_TURBO_12` default standard deviation `std = 2.25`.
pub const IDEOGRAM46_DEFAULT_STD: f64 = 2.25;

/// `V4_6_TURBO_12` default resolution-shift slope `alpha = 0.25`.
pub const IDEOGRAM46_DEFAULT_ALPHA: f64 = 0.25;

/// Logit-normal schedule minimum log-SNR clamp (`-15.0` -> `t_max ≈ 0.9994472`).
pub const IDEOGRAM46_LOGSNR_MIN: f64 = -15.0;

/// Logit-normal schedule maximum log-SNR clamp (`18.0` -> `t_min ≈ 0.0001234`).
pub const IDEOGRAM46_LOGSNR_MAX: f64 = 18.0;

/// Reference resolution for resolution-aware schedule mean shift (`512x512`).
pub const IDEOGRAM46_KNOWN_RESOLUTION: (u32, u32) = (512, 512);

/// Hardcoded 128-element latent shift in `(ph=2, pw=2, C=32)` order (`ideogram4/latent_norm.py`).
pub const IDEOGRAM46_LATENT_SHIFT: [f32; 128] = [
    0.01984364, 0.10149707, 0.29689495, 0.27188619, -0.21445648, -0.15979549, 0.05021099,
    -0.15083604, -0.15360136, -0.20131799, 0.01922352, 0.0622626, 0.10140969, -0.06739428,
    0.3758261, -0.233712, 0.35164491, -0.02590912, -0.0271935, -0.10833897, -0.1476848,
    -0.01130957, -0.2298372, 0.23526423, -0.10893522, 0.11957631, 0.04047799, 0.3134589,
    -0.17225064, -0.18646109, -0.34691978, -0.03571246, 0.02583857, 0.10190072, 0.28402294,
    0.26952152, -0.21634675, -0.17938656, 0.04358909, -0.15007621, -0.1548502, -0.18971131,
    0.02710861, 0.05609494, 0.10697846, -0.06854968, 0.38167698, -0.24269937, 0.35705471,
    -0.03063305, -0.02946109, -0.11244286, -0.14336038, -0.01362137, -0.21863696, 0.23228983,
    -0.11739769, 0.11693044, 0.02563311, 0.31356594, -0.17420591, -0.19006285, -0.34905377,
    -0.04025005, 0.01924137, 0.07652984, 0.2995608, 0.2628057, -0.22011674, -0.12715361,
    0.04879879, -0.14075719, -0.15935895, -0.2123584, 0.01974813, 0.05523547, 0.10011992,
    -0.06428964, 0.37781868, -0.21491644, 0.34254215, -0.03153528, -0.0310082, -0.10761415,
    -0.14730405, -0.02475182, -0.2285588, 0.2515081, -0.10445128, 0.12446, 0.07062869, 0.30880162,
    -0.18016875, -0.18869164, -0.34533499, -0.0129177, 0.02578168, 0.07993659, 0.28642181,
    0.26038408, -0.22459419, -0.14820155, 0.04059549, -0.14043529, -0.16111187, -0.2020305,
    0.02602069, 0.04852717, 0.10432153, -0.06309942, 0.38402443, -0.22397003, 0.34814481,
    -0.03774432, -0.03381438, -0.11245691, -0.14128767, -0.02853208, -0.21752016, 0.24872463,
    -0.11399775, 0.1222687, 0.05620835, 0.309178, -0.18065738, -0.19401479, -0.34495114,
    -0.01760592,
];

/// Hardcoded 128-element latent scale in `(ph=2, pw=2, C=32)` order (`ideogram4/latent_norm.py`).
pub const IDEOGRAM46_LATENT_SCALE: [f32; 128] = [
    1.63933691, 1.70204478, 1.73642566, 1.90004803, 1.6675316, 1.69059584, 1.56853198, 1.62314944,
    1.89106626, 1.58086668, 1.60822129, 1.60962993, 1.63322129, 1.56074359, 1.73419528, 1.7919265,
    1.64040632, 1.66802808, 1.60390303, 1.75480492, 1.63187587, 1.64334594, 1.61722884, 1.60146046,
    1.63459219, 1.55291476, 1.68771497, 1.68415657, 1.78966054, 1.66631641, 1.65626686, 1.65976433,
    1.63487607, 1.69513249, 1.72933756, 1.91310663, 1.67035057, 1.72286863, 1.56719251, 1.61934825,
    1.88628859, 1.56911539, 1.59455129, 1.60829869, 1.62470611, 1.56052853, 1.73677003, 1.77563606,
    1.63732541, 1.66370527, 1.59508952, 1.75153949, 1.63029275, 1.64517667, 1.61659342, 1.59722044,
    1.64103121, 1.5408531, 1.68610394, 1.67772755, 1.78998563, 1.66621713, 1.65458955, 1.66041308,
    1.64710857, 1.68163503, 1.74000294, 1.92784786, 1.67411194, 1.67395548, 1.57406532, 1.62199356,
    1.87618195, 1.5584375, 1.57438785, 1.61711053, 1.63094305, 1.55644029, 1.73124302, 1.80666627,
    1.6463621, 1.65932006, 1.60816188, 1.75682671, 1.64695873, 1.63121722, 1.61380832, 1.60478651,
    1.63396035, 1.53505068, 1.65534289, 1.67132281, 1.80317197, 1.6767314, 1.65700938, 1.68426259,
    1.65339716, 1.67540638, 1.73298504, 1.94067348, 1.67893609, 1.70635117, 1.5730906, 1.61928553,
    1.87148809, 1.56244866, 1.56697152, 1.61584394, 1.62759496, 1.55480378, 1.73484107, 1.79055143,
    1.64688773, 1.66121492, 1.60135887, 1.75254572, 1.64798332, 1.62989921, 1.61381592, 1.60792883,
    1.63939668, 1.53075757, 1.65371318, 1.66801185, 1.80029087, 1.67591476, 1.65655173, 1.68533454,
];

/// Format a prompt for Qwen3-VL-8B-Instruct tokenization matching `pipeline_ideogram4_6.py:500-507`.
///
/// - T2I (`has_references == false`): `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`
/// - I2I (`has_references == true`):  `<|im_start|>user\n{prompt}<|im_end|>\n` (NO generation prompt!)
pub fn ideogram46_format_prompt(prompt: &str, has_references: bool) -> String {
    if has_references {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n")
    } else {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
    }
}

/// Validate `(width, height)` against Ideogram 4.6's supported size bounds.
pub fn check_image_size(name: &str, width: u32, height: u32) -> Result<()> {
    let min_side = width.min(height);
    let max_side = width.max(height);
    let pixels = u64::from(width) * u64::from(height);
    if min_side < IDEOGRAM46_MIN_IMAGE_SIDE
        || max_side > IDEOGRAM46_MAX_IMAGE_SIDE
        || pixels > IDEOGRAM46_MAX_IMAGE_PIXELS
        || (max_side as f64) > IDEOGRAM46_MAX_ASPECT_RATIO * (min_side as f64)
    {
        return Err(Error::Config(format!(
            "{name} is {width}x{height} (width x height), outside supported Ideogram 4.6 bounds \
             (each side in {IDEOGRAM46_MIN_IMAGE_SIDE}..={IDEOGRAM46_MAX_IMAGE_SIDE}, \
             <= {IDEOGRAM46_MAX_IMAGE_PIXELS} pixels, aspect <= {IDEOGRAM46_MAX_ASPECT_RATIO}:1)"
        )));
    }
    Ok(())
}

/// Snap a reference image `(width, height)` to multiples of `32` (`ae_scale_factor * ref_patch_size`)
/// and cap pixel area to `IDEOGRAM46_MAX_REFERENCE_PIXELS` (`4096 * 4096`), matching
/// `pipeline_ideogram4_6.py::_snap_reference_size`.
pub fn snap_reference_size(width: u32, height: u32) -> (u32, u32) {
    let p = IDEOGRAM46_REF_PIXEL_STRIDE;
    let pixels = (f64::from(width) * f64::from(height)).max(1.0);
    let scale = (1.0_f64).min(((IDEOGRAM46_MAX_REFERENCE_PIXELS as f64) / pixels).sqrt());
    let nw = (((f64::from(width) * scale) as u32) / p * p).max(p);
    let nh = (((f64::from(height) * scale) as u32) / p * p).max(p);
    (nw, nh)
}

/// Standard normal inverse CDF $\Phi^{-1}(u)$ (`torch.special.ndtri`) in FP64 using
/// Peter Acklam's rational approximation (max relative error `< 1.15e-9` on `(0, 1)`).
pub fn ndtri_f64(u: f64) -> f64 {
    if u.is_nan() {
        return f64::NAN;
    }
    if u <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if u >= 1.0 {
        return f64::INFINITY;
    }

    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if u < P_LOW {
        let q = (-2.0 * u.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if u <= P_HIGH {
        let q = u - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - u).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Resolution-aware logit-normal flow-matching schedule (`ideogram4/scheduler.py`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogitNormalSchedule {
    pub mean: f64,
    pub std: f64,
    pub logsnr_min: f64,
    pub logsnr_max: f64,
}

impl LogitNormalSchedule {
    /// Resolution-aware `V4_6_TURBO_12` schedule (`mean = mu + alpha * ln((H*W) / 512^2)`).
    pub fn for_resolution(width: u32, height: u32, mu: f64, std: f64, alpha: f64) -> Self {
        let num_pixels = (f64::from(width) * f64::from(height)).max(1.0);
        let known_pixels =
            f64::from(IDEOGRAM46_KNOWN_RESOLUTION.0) * f64::from(IDEOGRAM46_KNOWN_RESOLUTION.1);
        let mean = mu + alpha * (num_pixels / known_pixels).ln();
        Self {
            mean,
            std,
            logsnr_min: IDEOGRAM46_LOGSNR_MIN,
            logsnr_max: IDEOGRAM46_LOGSNR_MAX,
        }
    }

    /// Default `V4_6_TURBO_12` schedule (`mu = 1.25, std = 2.25, alpha = 0.25`).
    pub fn v4_6_turbo_12(width: u32, height: u32) -> Self {
        Self::for_resolution(
            width,
            height,
            IDEOGRAM46_DEFAULT_MU,
            IDEOGRAM46_DEFAULT_STD,
            IDEOGRAM46_DEFAULT_ALPHA,
        )
    }

    /// Lower flow-time clamp `1 / (1 + exp(0.5 * logsnr_max))` (`~0.00012339458`).
    pub fn t_min(&self) -> f64 {
        1.0 / (1.0 + (0.5 * self.logsnr_max).exp())
    }

    /// Upper flow-time clamp `1 / (1 + exp(0.5 * logsnr_min))` (`~0.9994472`).
    pub fn t_max(&self) -> f64 {
        1.0 / (1.0 + (0.5 * self.logsnr_min).exp())
    }

    /// Evaluate `schedule(u)` in FP64 and cast to FP32, matching `LogitNormalSchedule.__call__`.
    pub fn eval(&self, u: f64) -> f32 {
        let z = ndtri_f64(u);
        let y = self.mean + self.std * z;
        // expit(y) = 1 / (1 + exp(-y)); 1 - expit(y) = 1 / (1 + exp(y)) (numerically stable).
        let t_raw = if y.is_infinite() {
            if y.is_sign_positive() { 0.0 } else { 1.0 }
        } else if y >= 0.0 {
            let e = (-y).exp();
            e / (1.0 + e)
        } else {
            1.0 / (1.0 + y.exp())
        };
        t_raw.clamp(self.t_min(), self.t_max()) as f32
    }
}

/// Build the `num_steps + 1` monotonically increasing flow-matching timesteps from noise
/// (`t[0] ≈ 0.0001234`) to clean image (`t[num_steps] ≈ 0.9994472`) in exact execution order,
/// matching `pipeline_ideogram4_6.py:929-931` (`for i in range(num_steps - 1, -1, -1)`).
pub fn v4_6_turbo_12_timesteps(
    width: u32,
    height: u32,
    num_steps: usize,
    mu: f64,
    std: f64,
    alpha: f64,
) -> Vec<f32> {
    let steps = num_steps.max(1);
    let sched = LogitNormalSchedule::for_resolution(width, height, mu, std, alpha);
    // `step_intervals = linspace(0.0, 1.0, steps + 1)` evaluated in reverse (`u = 1.0 -> 0.0`),
    // matching `t_val = sched(intervals[i + 1])`, `s_val = sched(intervals[i])`.
    let mut ts = Vec::with_capacity(steps + 1);
    for k in 0..=steps {
        let interval_idx = steps - k;
        let u = f64::from((interval_idx as f32) / (steps as f32));
        ts.push(sched.eval(u));
    }
    ts
}

/// Ideogram 4.6 checkpoint variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Ideogram46Variant {
    /// Canonical `ideogram-ai/Ideogram-4.6-dev` (Diffusers 529-tensor split Q/K/V/O layout).
    Dev,
    /// `ideogram-ai/Ideogram-4.6-dev-Comfy` / native 461-tensor fused QKV + O layout.
    DevFused,
    /// Synthetic / tiny test dimensions.
    Custom,
}

/// Complete architectural configuration for [`Ideogram46Transformer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ideogram46Config {
    pub variant: Ideogram46Variant,
    pub emb_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub adaln_dim: usize,
    pub in_channels: usize,
    pub ref_in_channels: usize,
    pub llm_features_dim: usize,
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
    pub norm_eps: f32,
    pub llm_norm_eps: f32,
    pub final_norm_eps: f32,
    /// `false` = Diffusers split `to_q`/`to_k`/`to_v`/`to_out.0` (529 tensors);
    /// `true` = Comfy / native fused `qkv`/`o` (461 tensors).
    pub fused_qkv: bool,
}

impl Ideogram46Config {
    /// Canonical production `ideogram-ai/Ideogram-4.6-dev` (529-tensor Diffusers split layout).
    pub fn dev() -> Self {
        Self {
            variant: Ideogram46Variant::Dev,
            emb_dim: IDEOGRAM46_EMB_DIM,
            num_layers: IDEOGRAM46_NUM_LAYERS,
            num_heads: IDEOGRAM46_NUM_HEADS,
            intermediate_size: IDEOGRAM46_INTERMEDIATE_SIZE,
            adaln_dim: IDEOGRAM46_ADALN_DIM,
            in_channels: IDEOGRAM46_IN_CHANNELS,
            ref_in_channels: IDEOGRAM46_REF_IN_CHANNELS,
            llm_features_dim: IDEOGRAM46_LLM_FEATURES_DIM,
            rope_theta: IDEOGRAM46_ROPE_THETA,
            mrope_section: IDEOGRAM46_MROPE_SECTION,
            norm_eps: IDEOGRAM46_NORM_EPS,
            llm_norm_eps: IDEOGRAM46_LLM_NORM_EPS,
            final_norm_eps: IDEOGRAM46_FINAL_NORM_EPS,
            fused_qkv: false,
        }
    }

    /// Canonical production `ideogram-ai/Ideogram-4.6-dev-Comfy` (461-tensor fused QKV layout).
    pub fn dev_fused() -> Self {
        Self {
            variant: Ideogram46Variant::DevFused,
            fused_qkv: true,
            ..Self::dev()
        }
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.emb_dim / self.num_heads
    }

    /// Validate architectural invariants.
    pub fn validate(&self) -> Result<()> {
        if self.emb_dim == 0 || self.num_heads == 0 || !self.emb_dim.is_multiple_of(self.num_heads)
        {
            return Err(Error::Config(format!(
                "Ideogram46Config emb_dim ({}) must be a positive multiple of num_heads ({})",
                self.emb_dim, self.num_heads
            )));
        }
        let hd = self.head_dim();
        if hd == 0 || !hd.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "Ideogram46Config head_dim ({hd}) must be positive and even"
            )));
        }
        if self.num_layers == 0
            || self.intermediate_size == 0
            || self.adaln_dim == 0
            || self.in_channels == 0
            || self.ref_in_channels == 0
            || self.llm_features_dim == 0
        {
            return Err(Error::Config(
                "Ideogram46Config dimensions and num_layers must be positive".into(),
            ));
        }
        Ok(())
    }

    /// Infer [`Ideogram46Config`] from a TensorFS `"transformer"` [`Component`], supporting both
    /// 529-tensor Diffusers split (`to_q/k/v/to_out.0`) and 461-tensor Comfy fused (`qkv/o`).
    pub fn from_component(component: &Component) -> Result<Self> {
        let insp = ComponentInspector::new(component);
        let mut cfg = Self::dev();

        if let Some((out_d, in_d)) = insp.shape_2d("input_proj.weight") {
            cfg.emb_dim = out_d;
            cfg.in_channels = in_d;
        }
        if let Some((_, ref_in)) = insp.shape_2d("ref_latent_proj.weight") {
            cfg.ref_in_channels = ref_in;
        }
        if let Some((_, llm_in)) = insp.shape_2d("llm_cond_proj.weight") {
            cfg.llm_features_dim = llm_in;
        }
        if let Some((adaln_d, _)) = insp.shape_2d("adaln_proj.weight") {
            cfg.adaln_dim = adaln_d;
        }
        if let Some((ff_d, _)) = insp.shape_2d("layers.0.feed_forward.w1.weight") {
            cfg.intermediate_size = ff_d;
        }
        if let Some(hd) = insp.shape_1d("layers.0.attention.norm_q.weight")
            && hd > 0
            && cfg.emb_dim.is_multiple_of(hd)
        {
            cfg.num_heads = cfg.emb_dim / hd;
        }
        if let Some(layer_count) = insp.count_indexed_prefix("layers.")
            && layer_count > 0
        {
            cfg.num_layers = layer_count;
        }
        cfg.fused_qkv = insp.tensor_shape("layers.0.attention.qkv.weight").is_some();

        if let Some(theta) = insp.get_f64("rope_theta") {
            cfg.rope_theta = theta;
        }
        if let Some(eps) = insp.get_f64("norm_eps") {
            cfg.norm_eps = eps as f32;
        }

        let is_canonical = cfg.emb_dim == IDEOGRAM46_EMB_DIM
            && cfg.num_layers == IDEOGRAM46_NUM_LAYERS
            && cfg.num_heads == IDEOGRAM46_NUM_HEADS
            && cfg.intermediate_size == IDEOGRAM46_INTERMEDIATE_SIZE
            && cfg.adaln_dim == IDEOGRAM46_ADALN_DIM
            && cfg.in_channels == IDEOGRAM46_IN_CHANNELS
            && cfg.ref_in_channels == IDEOGRAM46_REF_IN_CHANNELS
            && cfg.llm_features_dim == IDEOGRAM46_LLM_FEATURES_DIM;
        cfg.variant = if !is_canonical {
            Ideogram46Variant::Custom
        } else if cfg.fused_qkv {
            Ideogram46Variant::DevFused
        } else {
            Ideogram46Variant::Dev
        };

        cfg.validate()?;
        Ok(cfg)
    }
}

/// Structural heuristic identifying an Ideogram 4.6 dev transformer component (split or fused).
///
/// Requires `ref_latent_proj.weight` + `reference_latent_indicator.weight` so Ideogram 4.6 never
/// collides with Ideogram 4 (which lacks reference conditioning tensors).
pub fn looks_like_ideogram46_component(component: &Component) -> bool {
    if matches!(
        component.class.name.as_str(),
        "Ideogram46Transformer2DModel" | "Ideogram4_6Transformer"
    ) {
        return true;
    }
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("ref_latent_proj.weight")
        && has("reference_latent_indicator.weight")
        && has("embed_image_indicator.weight")
        && has("llm_cond_proj.weight")
        && has("final_layer.adaln_modulation.weight")
}

/// Per-tensor quantization lane assignment for Ideogram 4.6 dev (`bf16`, `int8.convrot`, `fp8`).
///
/// Both `emb_dim = 4608` (`18 * 256`) and `intermediate_size = 12288` (`48 * 256`) are exact
/// multiples of ConvRot group size `256`, so all 34 blocks' attention (`to_q`/`to_k`/`to_v`/
/// `to_out.0` or `qkv`/`o`) and SwiGLU FFN (`w1`/`w2`/`w3`) weights quantize cleanly under
/// `int8.convrot` and `fp8.rowwise`, while embedders, `adaln_modulation`, norms, and `final_layer`
/// remain BF16.
pub fn ideogram46_tensor_lane(checkpoint_lane: QuantLane, key: &str) -> QuantLane {
    if !key.ends_with(".weight") {
        return QuantLane::Bf16;
    }
    let is_block_linear = key.starts_with("layers.")
        && (key.ends_with(".attention.to_q.weight")
            || key.ends_with(".attention.to_k.weight")
            || key.ends_with(".attention.to_v.weight")
            || key.ends_with(".attention.to_out.0.weight")
            || key.ends_with(".attention.qkv.weight")
            || key.ends_with(".attention.o.weight")
            || key.ends_with(".feed_forward.w1.weight")
            || key.ends_with(".feed_forward.w2.weight")
            || key.ends_with(".feed_forward.w3.weight"));
    match checkpoint_lane {
        QuantLane::Bf16 | QuantLane::Fp16 => QuantLane::Bf16,
        other if is_block_linear => other,
        _ => QuantLane::Bf16,
    }
}

/// Verify bijective tensor-key + shape equality between `model.expected_tensors()` and the
/// canonical 529-tensor `"transformer"` definition in `crates/tensorfs/families/ideogram-4-6.json`.
pub fn verify_manifest_bijection(
    model: &Ideogram46Model,
    family_json: &str,
) -> std::result::Result<usize, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(family_json).map_err(|e| format!("parse ideogram-4-6.json: {e}"))?;
    let keys_arr = parsed
        .get("components")
        .and_then(|c| c.get("transformer"))
        .and_then(|t| t.get("keys"))
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "ideogram-4-6.json missing components.transformer.keys".to_owned())?;

    let mut manifest_map: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for entry in keys_arr {
        let arr = entry
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or_else(|| "invalid key entry in ideogram-4-6.json".to_owned())?;
        let key = arr[0]
            .as_str()
            .ok_or_else(|| "non-string key in ideogram-4-6.json".to_owned())?
            .to_owned();
        let shape: Vec<u64> = arr[1]
            .as_array()
            .ok_or_else(|| format!("non-array shape for {key}"))?
            .iter()
            .map(|v| v.as_u64().ok_or_else(|| format!("non-u64 dim for {key}")))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        manifest_map.insert(key, shape);
    }

    verify_map_bijection(&manifest_map, &model.expected_tensors(), "canonical")
}

/// Verify bijective tensor-key + shape equality between a fused `Ideogram46Model::dev_fused()`
/// and the 461-tensor `"fused"` form in `crates/tensorfs/families/ideogram-4-6.json`.
pub fn verify_manifest_bijection_fused(
    model: &Ideogram46Model,
    family_json: &str,
) -> std::result::Result<usize, String> {
    let parsed: serde_json::Value =
        serde_json::from_str(family_json).map_err(|e| format!("parse ideogram-4-6.json: {e}"))?;
    let keys_arr = parsed
        .get("components")
        .and_then(|c| c.get("transformer"))
        .and_then(|t| t.get("keys"))
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "ideogram-4-6.json missing components.transformer.keys".to_owned())?;

    let mut manifest_map: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for entry in keys_arr {
        let arr = entry
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or_else(|| "invalid key entry in ideogram-4-6.json".to_owned())?;
        let key = arr[0]
            .as_str()
            .ok_or_else(|| "non-string key in ideogram-4-6.json".to_owned())?
            .to_owned();
        let shape: Vec<u64> = arr[1]
            .as_array()
            .ok_or_else(|| format!("non-array shape for {key}"))?
            .iter()
            .map(|v| v.as_u64().ok_or_else(|| format!("non-u64 dim for {key}")))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        manifest_map.insert(key, shape);
    }

    let fused = parsed
        .get("forms")
        .and_then(|f| f.get("fused"))
        .ok_or_else(|| "ideogram-4-6.json missing forms.fused".to_owned())?;
    if let Some(drops) = fused.get("drop").and_then(serde_json::Value::as_array) {
        let suffixes: Vec<&str> = drops
            .iter()
            .filter_map(|v| v.as_str()?.strip_prefix("layers.*"))
            .collect();
        manifest_map.retain(|k, _| {
            !(k.starts_with("layers.") && suffixes.iter().any(|s| k.ends_with(s)))
        });
    }
    if let Some(adds) = fused.get("add").and_then(serde_json::Value::as_array) {
        for entry in adds {
            let arr = entry
                .as_array()
                .filter(|a| a.len() == 2)
                .ok_or_else(|| "invalid forms.fused.add entry".to_owned())?;
            let key = arr[0]
                .as_str()
                .ok_or_else(|| "non-string add key".to_owned())?
                .to_owned();
            let shape: Vec<u64> = arr[1]
                .as_array()
                .ok_or_else(|| format!("non-array add shape for {key}"))?
                .iter()
                .map(|v| v.as_u64().ok_or_else(|| format!("non-u64 add dim for {key}")))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            manifest_map.insert(key, shape);
        }
    }

    verify_map_bijection(&manifest_map, &model.expected_tensors(), "fused")
}

fn verify_map_bijection(
    manifest_map: &BTreeMap<String, Vec<u64>>,
    expected: &[ExpectedTensor],
    label: &str,
) -> std::result::Result<usize, String> {
    let mut expected_map: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for t in expected {
        if expected_map.insert(t.key.clone(), t.shape.clone()).is_some() {
            return Err(format!("duplicate expected tensor key: {}", t.key));
        }
    }
    let missing: Vec<&String> = manifest_map
        .keys()
        .filter(|k| !expected_map.contains_key(*k))
        .collect();
    let extra: Vec<&String> = expected_map
        .keys()
        .filter(|k| !manifest_map.contains_key(*k))
        .collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(format!(
            "ideogram-4-6 {label} manifest bijection failed: missing={} ({:?}), extra={} ({:?})",
            missing.len(),
            &missing[..missing.len().min(5)],
            extra.len(),
            &extra[..extra.len().min(5)]
        ));
    }
    for (k, m_shape) in manifest_map {
        let e_shape = &expected_map[k];
        if m_shape != e_shape {
            return Err(format!(
                "shape mismatch for {k}: manifest={m_shape:?} != expected={e_shape:?}"
            ));
        }
    }
    Ok(expected_map.len())
}

/// [`DitArchitecture`] implementation for Ideogram 4.6 dev (`ModelFamily::Ideogram46`).
#[derive(Debug, Clone)]
pub struct Ideogram46Model {
    pub config: Ideogram46Config,
}

impl Ideogram46Model {
    pub fn new(config: Ideogram46Config) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn dev() -> Self {
        Self {
            config: Ideogram46Config::dev(),
        }
    }

    pub fn dev_fused() -> Self {
        Self {
            config: Ideogram46Config::dev_fused(),
        }
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Self::new(Ideogram46Config::from_component(component)?)
    }

    /// Single-source-of-truth [`WeightManifest`] generated by running
    /// [`Ideogram46Transformer::load`] over `WeightLoader::manifest()`.
    pub fn weight_manifest(&self) -> WeightManifest {
        let w = WeightLoader::manifest();
        let _ = Ideogram46Transformer::load(&self.config, &w)
            .expect("valid Ideogram46Config manifest load");
        w.finish_manifest()
    }
}

impl DitArchitecture for Ideogram46Model {
    fn family(&self) -> &'static str {
        "ideogram-4-6"
    }

    fn variant_name(&self) -> String {
        match self.config.variant {
            Ideogram46Variant::Dev => "ideogram-4-6-dev".to_owned(),
            Ideogram46Variant::DevFused => "ideogram-4-6-dev-fused".to_owned(),
            Ideogram46Variant::Custom => format!(
                "ideogram-4-6-custom-{}d-{}l",
                self.config.emb_dim, self.config.num_layers
            ),
        }
    }

    fn component_name(&self) -> &'static str {
        "transformer"
    }

    fn class_names(&self) -> &'static [&'static str] {
        &[
            "Ideogram46Transformer2DModel",
            "Ideogram4_6Transformer",
            "Ideogram46Pipeline",
            "Ideogram4_6Pipeline",
        ]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weight_manifest().to_expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.weight_manifest().to_block_group_specs()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let img_tokens = geom.latent_tokens(IDEOGRAM46_PIXEL_STRIDE);
        let ref_tokens = geom.reference_tokens as usize;
        let text_tokens = (geom.text_tokens as usize).min(IDEOGRAM46_MAX_TEXT_TOKENS);
        let total_seq = (img_tokens + ref_tokens + text_tokens) * (geom.batch.max(1) as usize);
        let d = self.config.emb_dim as u64;
        let ff = self.config.intermediate_size as u64;
        let stream_bytes = (total_seq as u64) * d * 2;
        let ffn_bytes = (total_seq as u64) * ff * 2 * 2;
        stream_bytes * 10 + ffn_bytes + 64 * 1024 * 1024
    }

    fn default_schedule(&self, geom: &DenoiseGeometry, steps: usize, _turbo: bool) -> Vec<f64> {
        let ts = v4_6_turbo_12_timesteps(
            geom.width.max(IDEOGRAM46_PIXEL_STRIDE),
            geom.height.max(IDEOGRAM46_PIXEL_STRIDE),
            steps.max(1),
            IDEOGRAM46_DEFAULT_MU,
            IDEOGRAM46_DEFAULT_STD,
            IDEOGRAM46_DEFAULT_ALPHA,
        );
        ts.into_iter().take(steps.max(1)).map(f64::from).collect()
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let seq_len = geom.total_sequence_tokens(IDEOGRAM46_PIXEL_STRIDE);
        let block_name = format!("layers.{block_index}");
        let d = self.config.emb_dim;
        let ff = self.config.intermediate_size;
        let heads = self.config.num_heads;
        let head_dim = self.config.head_dim();
        let fused_norm = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);
        let blk_lane = ideogram46_tensor_lane(lane, &format!("{block_name}.feed_forward.w1.weight"));
        let lin = |label: &str, suf: &str, inf: usize, outf: usize, l: QuantLane| {
            BlockKernelOp::Linear {
                label: label.into(),
                weight_key: format!("{block_name}.{suf}"),
                in_features: inf,
                out_features: outf,
                lane: l,
            }
        };

        let mut ops = vec![BlockKernelOp::ModulatedNorm {
            label: "attention_norm1_adaln".into(),
            hidden_dim: d,
            fused_with_quant: fused_norm,
        }];
        if self.config.fused_qkv {
            ops.push(lin("attn_qkv", "attention.qkv.weight", d, 3 * d, blk_lane));
        } else {
            ops.push(lin("attn_q", "attention.to_q.weight", d, d, blk_lane));
            ops.push(lin("attn_k", "attention.to_k.weight", d, d, blk_lane));
            ops.push(lin("attn_v", "attention.to_v.weight", d, d, blk_lane));
        }
        ops.push(BlockKernelOp::QkRmsNormRope {
            label: "qk_rms_mrope_splithalf".into(),
            heads,
            head_dim,
            interleaved: false,
        });
        ops.push(BlockKernelOp::Attention {
            label: "mha_sdpa".into(),
            heads,
            head_dim,
            seq_len,
        });
        let out_suf = if self.config.fused_qkv {
            "attention.o.weight"
        } else {
            "attention.to_out.0.weight"
        };
        ops.push(lin("attn_out", out_suf, d, d, blk_lane));
        ops.push(BlockKernelOp::ModulatedNorm {
            label: "ffn_norm1_adaln".into(),
            hidden_dim: d,
            fused_with_quant: fused_norm,
        });
        ops.push(lin("ff_w1", "feed_forward.w1.weight", d, ff, blk_lane));
        ops.push(lin("ff_w3", "feed_forward.w3.weight", d, ff, blk_lane));
        ops.push(BlockKernelOp::GatedMlpResidual {
            label: "swiglu_tanh_sandwich_res".into(),
            hidden_dim: d,
            ff_dim: ff,
        });
        ops.push(lin("ff_w2", "feed_forward.w2.weight", ff, d, blk_lane));

        let linear_elems = (4 * d * d + 3 * d * ff) as u64;
        let bpe = match blk_lane {
            QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise | QuantLane::Nvfp4 => 1,
            _ => 2,
        };
        let region_bytes = linear_elems * bpe + (4 * d * self.config.adaln_dim * 2) as u64;

        BlockGraphSpec {
            block_index,
            name: block_name,
            region_bytes,
            estimated_ms: 8.0,
            ops,
        }
    }
}
