//! LTX-2.5 1,227-tensor strict-FP32 BigVGAN + Bandwidth Extension Vocoder (`LTX2VocoderWithBWE`)
//! built cleanly on `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Architecture (exact 1,227/1,227 bijection with `crates/tensorfs-tools/vectors/ltx-2.5-headers/lightricks-ltx-2.5-0.1.0-bf16.inspect.json`
//! and Diffusers `LTX2Vocoder` + `LTX2VocoderWithBWE`):
//! - **Strict FP32 throughout (`DType::F32` enforced loudly):** all 1,227 checkpoint tensors and
//!   all intermediate activations execute in `F32` natively on CUDA (`conv1d_f32`,
//!   `conv_transpose1d_f32`, `kaiser_sinc_resample1d_f32`, `snake_beta_f32`, `pad_1d_replicate`,
//!   `add_f32_inplace`, `scale_f32_inplace`, `clamp_f32_inplace`) and CPU with clean fallback.
//! - **Stage 1 (`vocoder`, `667` tensors):** 16 kHz BigVGAN vocoder taking stereo log-mel
//!   `[B, 2, T_mel, 64]` -> flatten `[B, 128, T_mel]` -> `conv_in(128 -> 1536, k=7)` ->
//!   6 `ConvTranspose1d` upsampling stages (`factors = [5, 2, 2, 2, 2, 2]`, product `160`,
//!   `kernels = [11, 4, 4, 4, 4, 4]`), each followed by 3 parallel anti-aliased `SnakeBeta`
//!   `ResBlock`s (`k = [3, 7, 11]`, `d = [1, 3, 5]`, 2× Kaiser-sinc `k=12` up/down) averaged ->
//!   `act_out` -> bias-free `conv_out(24 -> 2, k=7)` -> `[B, 2, T_mel * 160]` at 16 kHz.
//! - **Stage 2 (`mel_stft`, `3` tensors):** causal left-padded STFT (`forward_basis [514, 1, 512]`,
//!   `hop = 80`, `left_pad = 432`; `inverse_basis [514, 1, 512]` declared in manifest for exact
//!   checkpoint bijection) -> magnitude -> `mel_basis [64, 257]` -> `ln(max(mel, 1e-5))`.
//! - **Stage 3 (`bwe_generator`, `557` tensors):** 16 kHz -> 48 kHz residual BigVGAN generator
//!   (`in = 128`, `hidden = 512`, `factors = [6, 5, 2, 2, 2]`, product `240 = 3 * 80`,
//!   `kernels = [12, 11, 4, 4, 4]`, 3 parallel anti-aliased `SnakeBeta` `ResBlock`s per stage) ->
//!   `[B, 2, 3 * samples_padded]`.
//! - **Stage 4 (`resampler`, analytical non-persistent `UpSample1d(ratio=3, window="hann")`):**
//!   3× Hann-windowed sinc skip connection (`pad = 7`, `kernel = 43`, `pad_left = 42`,
//!   `pad_right = 40`) uploaded once via `WeightLoader::from_host_bytes_on_engine` ->
//!   `clamp(residual + skip, -1.0, 1.0)[..., :num_samples * 3]` at 48 kHz stereo F32 PCM.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{
    Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, PadMode1d, UnaryOp,
    add_in_place, broadcast_channel_add_in_place, cat, clamp_in_place, contiguous, copy_into,
    kaiser_sinc_resample1d, pad_1d_replicate, scale_in_place, snake_beta, unary,
};
use strassen::tensor::{DType, DimVec, Layout, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightManifest, WeightTensor};
use tensorfs::format::Component;

use crate::{Ltx25Error, Ltx25ExpectedTensor, Result};

pub const LTX25_VOCODER_WITH_BWE_TENSOR_COUNT: usize = 1227;
pub const LTX25_VOCODER_BASE_TENSOR_COUNT: usize = 667;
pub const LTX25_VOCODER_BWE_TENSOR_COUNT: usize = 557;
pub const LTX25_VOCODER_MEL_STFT_TENSOR_COUNT: usize = 3;
pub const LTX25_VOCODER_INPUT_SAMPLE_RATE: u32 = 16_000;
pub const LTX25_VOCODER_OUTPUT_SAMPLE_RATE: u32 = 48_000;
pub const LTX25_VOCODER_MEL_LOG_CLAMP_MIN: f64 = 1e-5;

// ============================================================================
// Configuration & Component Inspection
// ============================================================================

/// Activation function inside `LTX2Vocoder` resblocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocoderActFn {
    SnakeBeta,
    Snake,
    LeakyRelu,
}

impl VocoderActFn {
    fn from_str_name(name: &str) -> Result<Self> {
        match name {
            "snakebeta" => Ok(Self::SnakeBeta),
            "snake" => Ok(Self::Snake),
            "leaky_relu" => Ok(Self::LeakyRelu),
            other => Err(Ltx25Error::Config(format!(
                "unsupported vocoder act_fn {other:?} (expected snakebeta, snake, or leaky_relu)"
            ))),
        }
    }
}

/// Optional final activation on `LTX2Vocoder` output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocoderFinalActFn {
    None,
    Tanh,
    Clamp,
}

impl VocoderFinalActFn {
    fn from_opt_str(name: Option<&str>) -> Result<Self> {
        match name {
            None | Some("none") => Ok(Self::None),
            Some("tanh") => Ok(Self::Tanh),
            Some("clamp") => Ok(Self::Clamp),
            Some(other) => Err(Ltx25Error::Config(format!(
                "unsupported vocoder final_act_fn {other:?} (expected null, tanh, or clamp)"
            ))),
        }
    }
}

/// Configuration for a single `LTX2Vocoder` generator (used for both stage-1 `vocoder` and stage-2 `bwe_generator`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25VocoderConfig {
    pub in_channels: usize,
    pub hidden_channels: usize,
    pub out_channels: usize,
    pub upsample_kernel_sizes: Vec<usize>,
    pub upsample_factors: Vec<usize>,
    pub resnet_kernel_sizes: Vec<usize>,
    pub resnet_dilations: Vec<Vec<usize>>,
    pub act_fn: VocoderActFn,
    pub leaky_relu_negative_slope: f32,
    pub antialias: bool,
    pub antialias_ratio: usize,
    pub antialias_kernel_size: usize,
    pub final_act_fn: VocoderFinalActFn,
    pub final_bias: bool,
    pub output_sampling_rate: u32,
}

impl Ltx25VocoderConfig {
    /// Canonical stage-1 LTX-2.5 16 kHz vocoder configuration (`667` FP32 tensors).
    pub fn ltx25_base() -> Self {
        Self {
            in_channels: 128,
            hidden_channels: 1536,
            out_channels: 2,
            upsample_kernel_sizes: vec![11, 4, 4, 4, 4, 4],
            upsample_factors: vec![5, 2, 2, 2, 2, 2],
            resnet_kernel_sizes: vec![3, 7, 11],
            resnet_dilations: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
            act_fn: VocoderActFn::SnakeBeta,
            leaky_relu_negative_slope: 0.1,
            antialias: true,
            antialias_ratio: 2,
            antialias_kernel_size: 12,
            final_act_fn: VocoderFinalActFn::None,
            final_bias: false,
            output_sampling_rate: LTX25_VOCODER_INPUT_SAMPLE_RATE,
        }
    }

    /// Canonical stage-2 LTX-2.5 16 kHz -> 48 kHz BWE generator configuration (`557` FP32 tensors).
    pub fn ltx25_bwe() -> Self {
        Self {
            in_channels: 128,
            hidden_channels: 512,
            out_channels: 2,
            upsample_kernel_sizes: vec![12, 11, 4, 4, 4],
            upsample_factors: vec![6, 5, 2, 2, 2],
            resnet_kernel_sizes: vec![3, 7, 11],
            resnet_dilations: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
            act_fn: VocoderActFn::SnakeBeta,
            leaky_relu_negative_slope: 0.1,
            antialias: true,
            antialias_ratio: 2,
            antialias_kernel_size: 12,
            final_act_fn: VocoderFinalActFn::None,
            final_bias: false,
            output_sampling_rate: LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
        }
    }

    /// Total temporal upsampling factor (`prod(upsample_factors)`).
    pub fn total_upsample_factor(&self) -> Result<usize> {
        self.upsample_factors
            .iter()
            .try_fold(1usize, |acc, &f| {
                acc.checked_mul(f).ok_or_else(|| {
                    Ltx25Error::Config("vocoder upsample_factors product overflow".into())
                })
            })
    }

    /// Output channel width after the final upsampling stage (`hidden_channels / 2^num_stages`).
    pub fn final_hidden_channels(&self) -> Result<usize> {
        let div = 1usize
            .checked_shl(self.upsample_factors.len() as u32)
            .ok_or_else(|| Ltx25Error::Config("too many vocoder upsample stages".into()))?;
        Ok(self.hidden_channels / div)
    }

    /// Validate all structural invariants loudly.
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0 || self.hidden_channels == 0 || self.out_channels == 0 {
            return Err(Ltx25Error::Config(
                "Ltx25VocoderConfig channel counts must all be > 0".into(),
            ));
        }
        if self.output_sampling_rate == 0 {
            return Err(Ltx25Error::Config(
                "Ltx25VocoderConfig output_sampling_rate must be > 0".into(),
            ));
        }
        if self.upsample_factors.is_empty()
            || self.upsample_factors.len() != self.upsample_kernel_sizes.len()
        {
            return Err(Ltx25Error::Config(format!(
                "upsample_factors ({}) and upsample_kernel_sizes ({}) must have equal non-zero length",
                self.upsample_factors.len(),
                self.upsample_kernel_sizes.len()
            )));
        }
        let div = 1usize
            .checked_shl(self.upsample_factors.len() as u32)
            .ok_or_else(|| Ltx25Error::Config("too many vocoder upsample stages".into()))?;
        if !self.hidden_channels.is_multiple_of(div) || self.hidden_channels / div == 0 {
            return Err(Ltx25Error::Config(format!(
                "vocoder hidden_channels ({}) must be a positive multiple of 2^{} ({div})",
                self.hidden_channels,
                self.upsample_factors.len()
            )));
        }
        for (&stride, &kernel) in self
            .upsample_factors
            .iter()
            .zip(self.upsample_kernel_sizes.iter())
        {
            if stride == 0 || kernel < stride || !(kernel - stride).is_multiple_of(2) {
                return Err(Ltx25Error::Config(format!(
                    "vocoder upsample kernel ({kernel}) and factor ({stride}) must satisfy kernel >= factor and even (kernel - factor)"
                )));
            }
        }
        let _ = self.total_upsample_factor()?;

        if self.resnet_kernel_sizes.is_empty()
            || self.resnet_kernel_sizes.len() != self.resnet_dilations.len()
        {
            return Err(Ltx25Error::Config(format!(
                "resnet_kernel_sizes ({}) and resnet_dilations ({}) must have equal non-zero length",
                self.resnet_kernel_sizes.len(),
                self.resnet_dilations.len()
            )));
        }
        for (&k, dils) in self
            .resnet_kernel_sizes
            .iter()
            .zip(self.resnet_dilations.iter())
        {
            if k == 0 {
                return Err(Ltx25Error::Config(
                    "vocoder resnet kernel size must be > 0".into(),
                ));
            }
            if dils.is_empty() || dils.contains(&0) {
                return Err(Ltx25Error::Config(
                    "vocoder resnet dilations must be non-empty and positive".into(),
                ));
            }
        }
        if (self.antialias
            || matches!(self.act_fn, VocoderActFn::SnakeBeta | VocoderActFn::Snake))
            && (self.antialias_ratio == 0 || self.antialias_kernel_size < self.antialias_ratio)
        {
            return Err(Ltx25Error::Config(format!(
                "vocoder antialias params invalid: ratio={}, kernel_size={}",
                self.antialias_ratio, self.antialias_kernel_size
            )));
        }
        if !self.leaky_relu_negative_slope.is_finite() {
            return Err(Ltx25Error::Config(
                "vocoder leaky_relu_negative_slope must be finite".into(),
            ));
        }
        Ok(())
    }
}

/// Complete configuration for LTX-2.5 1,227-tensor `LTX2VocoderWithBWE`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25VocoderWithBweConfig {
    pub vocoder: Ltx25VocoderConfig,
    pub bwe_generator: Ltx25VocoderConfig,
    pub filter_length: usize,
    pub hop_length: usize,
    pub window_length: usize,
    pub num_mel_channels: usize,
    pub input_sampling_rate: u32,
    pub output_sampling_rate: u32,
}

impl Default for Ltx25VocoderWithBweConfig {
    fn default() -> Self {
        Self::ltx25()
    }
}

impl Ltx25VocoderWithBweConfig {
    /// Canonical LTX-2.5 1,227-tensor `LTX2VocoderWithBWE` configuration (16 kHz -> 48 kHz)
    /// matching `lightricks-ltx-2.5-0.1.0-bf16.inspect.json` 1,227/1,227.
    pub fn ltx25() -> Self {
        Self {
            vocoder: Ltx25VocoderConfig::ltx25_base(),
            bwe_generator: Ltx25VocoderConfig::ltx25_bwe(),
            filter_length: 512,
            hop_length: 80,
            window_length: 512,
            num_mel_channels: 64,
            input_sampling_rate: LTX25_VOCODER_INPUT_SAMPLE_RATE,
            output_sampling_rate: LTX25_VOCODER_OUTPUT_SAMPLE_RATE,
        }
    }

    /// Tiny synthetic `LTX2VocoderWithBWE` configuration with full 4-stage pipeline
    /// (stage-1 BigVGAN -> causal MelSTFT -> BWE BigVGAN -> 3× Hann sinc skip resampler)
    /// for fast CPU unit tests.
    pub fn tiny_for_test() -> Self {
        // Stage 1: stereo 8 mel bins (in=16) -> upsample [2, 2] (factor 4) -> 16 kHz stereo.
        // MelSTFT: filter_length=16, hop_length=4, window_length=16, num_mel_channels=8 (in=16 for BWE).
        // BWE: upsample [3, 4] (factor 12 = 3 * hop_length=4) -> 48 kHz stereo (3×).
        Self {
            vocoder: Ltx25VocoderConfig {
                in_channels: 16,
                hidden_channels: 16,
                out_channels: 2,
                upsample_kernel_sizes: vec![4, 4],
                upsample_factors: vec![2, 2],
                resnet_kernel_sizes: vec![3],
                resnet_dilations: vec![vec![1, 3]],
                act_fn: VocoderActFn::SnakeBeta,
                leaky_relu_negative_slope: 0.1,
                antialias: true,
                antialias_ratio: 2,
                antialias_kernel_size: 12,
                final_act_fn: VocoderFinalActFn::None,
                final_bias: false,
                output_sampling_rate: 16_000,
            },
            bwe_generator: Ltx25VocoderConfig {
                in_channels: 16,
                hidden_channels: 16,
                out_channels: 2,
                upsample_kernel_sizes: vec![6, 4],
                upsample_factors: vec![6, 2],
                resnet_kernel_sizes: vec![3],
                resnet_dilations: vec![vec![1, 3]],
                act_fn: VocoderActFn::SnakeBeta,
                leaky_relu_negative_slope: 0.1,
                antialias: true,
                antialias_ratio: 2,
                antialias_kernel_size: 12,
                final_act_fn: VocoderFinalActFn::None,
                final_bias: false,
                output_sampling_rate: 48_000,
            },
            filter_length: 16,
            hop_length: 4,
            window_length: 16,
            num_mel_channels: 8,
            input_sampling_rate: 16_000,
            output_sampling_rate: 48_000,
        }
    }

    /// BWE upsampling ratio (`output_sampling_rate / input_sampling_rate` = 3 in canonical LTX-2.5).
    #[inline]
    pub fn bwe_ratio(&self) -> usize {
        (self.output_sampling_rate / self.input_sampling_rate.max(1)) as usize
    }

    /// Number of STFT frequency bins (`filter_length / 2 + 1` = 257 in canonical LTX-2.5).
    #[inline]
    pub fn n_freqs(&self) -> usize {
        self.filter_length / 2 + 1
    }

    /// Validate all BWE vocoder invariants loudly.
    pub fn validate(&self) -> Result<()> {
        self.vocoder.validate()?;
        self.bwe_generator.validate()?;
        if self.filter_length < 2 || !self.filter_length.is_multiple_of(2) {
            return Err(Ltx25Error::Config(format!(
                "LTX2VocoderWithBWE filter_length ({}) must be a positive even integer >= 2",
                self.filter_length
            )));
        }
        if self.hop_length == 0 || self.window_length == 0 || self.num_mel_channels == 0 {
            return Err(Ltx25Error::Config(
                "LTX2VocoderWithBWE hop_length, window_length, and num_mel_channels must be > 0"
                    .into(),
            ));
        }
        if self.window_length != self.filter_length {
            return Err(Ltx25Error::Config(format!(
                "LTX2VocoderWithBWE window_length ({}) must equal filter_length ({})",
                self.window_length, self.filter_length
            )));
        }
        if self.filter_length < self.hop_length {
            return Err(Ltx25Error::Config(format!(
                "LTX2VocoderWithBWE filter_length ({}) must be >= hop_length ({})",
                self.filter_length, self.hop_length
            )));
        }
        if self.input_sampling_rate == 0
            || self.output_sampling_rate == 0
            || !self.output_sampling_rate.is_multiple_of(self.input_sampling_rate)
        {
            return Err(Ltx25Error::Config(format!(
                "LTX2VocoderWithBWE output_sampling_rate ({}) must be a positive integer multiple of input_sampling_rate ({})",
                self.output_sampling_rate, self.input_sampling_rate
            )));
        }
        let ratio = self.bwe_ratio();
        let expected_bwe_in = self
            .vocoder
            .out_channels
            .checked_mul(self.num_mel_channels)
            .ok_or_else(|| Ltx25Error::Config("bwe_in_channels overflow".into()))?;
        if self.bwe_generator.in_channels != expected_bwe_in {
            return Err(Ltx25Error::Config(format!(
                "LTX2VocoderWithBWE bwe_generator.in_channels ({}) != vocoder.out_channels ({}) * num_mel_channels ({})",
                self.bwe_generator.in_channels, self.vocoder.out_channels, self.num_mel_channels
            )));
        }
        if self.bwe_generator.out_channels != self.vocoder.out_channels {
            return Err(Ltx25Error::Config(format!(
                "LTX2VocoderWithBWE bwe_generator.out_channels ({}) != vocoder.out_channels ({})",
                self.bwe_generator.out_channels, self.vocoder.out_channels
            )));
        }
        let bwe_up = self.bwe_generator.total_upsample_factor()?;
        let expected_bwe_up = self
            .hop_length
            .checked_mul(ratio)
            .ok_or_else(|| Ltx25Error::Config("hop_length * ratio overflow".into()))?;
        if bwe_up != expected_bwe_up {
            return Err(Ltx25Error::Config(format!(
                "LTX2VocoderWithBWE bwe_generator total upsample factor ({bwe_up}) != hop_length ({}) * bwe_ratio ({ratio})",
                self.hop_length
            )));
        }
        Ok(())
    }

    /// Infer configuration from a `tensorfs` `vocoder` [`Component`].
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::ltx25();
        let json: serde_json::Value = component
            .config_as()
            .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        for t in &component.tensors {
            let key = strassen::weights::canonical_component_tensor_key(component, &t.key);
            match key.as_ref() {
                "vocoder.conv_in.weight" if t.shape.len() == 3 => {
                    cfg.vocoder.hidden_channels = t.shape[0] as usize;
                    cfg.vocoder.in_channels = t.shape[1] as usize;
                }
                "vocoder.conv_out.weight" if t.shape.len() == 3 => {
                    cfg.vocoder.out_channels = t.shape[0] as usize;
                }
                "bwe_generator.conv_in.weight" if t.shape.len() == 3 => {
                    cfg.bwe_generator.hidden_channels = t.shape[0] as usize;
                    cfg.bwe_generator.in_channels = t.shape[1] as usize;
                }
                "bwe_generator.conv_out.weight" if t.shape.len() == 3 => {
                    cfg.bwe_generator.out_channels = t.shape[0] as usize;
                }
                _ => {}
            }
        }

        let get_usize = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        let get_u32 = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as u32);
        let get_f32 = |k: &str| json.get(k).and_then(serde_json::Value::as_f64).map(|v| v as f32);
        let get_bool = |k: &str| json.get(k).and_then(serde_json::Value::as_bool);
        let get_str = |k: &str| json.get(k).and_then(serde_json::Value::as_str);
        let get_usize_vec = |k: &str| -> Result<Option<Vec<usize>>> {
            let Some(val) = json.get(k) else {
                return Ok(None);
            };
            let arr = val.as_array().ok_or_else(|| {
                Ltx25Error::Config(format!("vocoder config {k:?} must be a JSON array"))
            })?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let n = item.as_u64().ok_or_else(|| {
                    Ltx25Error::Config(format!("vocoder config {k:?} entries must be integers"))
                })?;
                out.push(n as usize);
            }
            Ok(Some(out))
        };
        let get_nested_usize_vec = |k: &str| -> Result<Option<Vec<Vec<usize>>>> {
            let Some(val) = json.get(k) else {
                return Ok(None);
            };
            let arr = val.as_array().ok_or_else(|| {
                Ltx25Error::Config(format!("vocoder config {k:?} must be a nested JSON array"))
            })?;
            let mut out = Vec::with_capacity(arr.len());
            for row in arr {
                let inner = row.as_array().ok_or_else(|| {
                    Ltx25Error::Config(format!("vocoder config {k:?} rows must be arrays"))
                })?;
                let mut v = Vec::with_capacity(inner.len());
                for item in inner {
                    let n = item.as_u64().ok_or_else(|| {
                        Ltx25Error::Config(format!("vocoder config {k:?} values must be integers"))
                    })?;
                    v.push(n as usize);
                }
                out.push(v);
            }
            Ok(Some(out))
        };

        // Stage 1 vocoder fields
        if let Some(v) = get_usize("in_channels") {
            cfg.vocoder.in_channels = v;
        }
        if let Some(v) = get_usize("hidden_channels") {
            cfg.vocoder.hidden_channels = v;
        }
        if let Some(v) = get_usize("out_channels") {
            cfg.vocoder.out_channels = v;
        }
        if let Some(v) = get_usize_vec("upsample_kernel_sizes")? {
            cfg.vocoder.upsample_kernel_sizes = v;
        }
        if let Some(v) = get_usize_vec("upsample_factors")? {
            cfg.vocoder.upsample_factors = v;
        }
        if let Some(v) = get_usize_vec("resnet_kernel_sizes")? {
            cfg.vocoder.resnet_kernel_sizes = v;
        }
        if let Some(v) = get_nested_usize_vec("resnet_dilations")? {
            cfg.vocoder.resnet_dilations = v;
        }
        if let Some(s) = get_str("act_fn") {
            cfg.vocoder.act_fn = VocoderActFn::from_str_name(s)?;
        }
        if let Some(v) = get_f32("leaky_relu_negative_slope") {
            cfg.vocoder.leaky_relu_negative_slope = v;
        }
        if let Some(v) = get_bool("antialias") {
            cfg.vocoder.antialias = v;
        }
        if let Some(v) = get_usize("antialias_ratio") {
            cfg.vocoder.antialias_ratio = v;
        }
        if let Some(v) = get_usize("antialias_kernel_size") {
            cfg.vocoder.antialias_kernel_size = v;
        }
        if json.get("final_act_fn").is_some() {
            cfg.vocoder.final_act_fn = VocoderFinalActFn::from_opt_str(get_str("final_act_fn"))?;
        }
        if let Some(v) = get_bool("final_bias") {
            cfg.vocoder.final_bias = v;
        }

        // Stage 2 BWE generator fields
        if let Some(v) = get_usize("bwe_in_channels") {
            cfg.bwe_generator.in_channels = v;
        }
        if let Some(v) = get_usize("bwe_hidden_channels") {
            cfg.bwe_generator.hidden_channels = v;
        }
        if let Some(v) = get_usize("bwe_out_channels") {
            cfg.bwe_generator.out_channels = v;
        }
        if let Some(v) = get_usize_vec("bwe_upsample_kernel_sizes")? {
            cfg.bwe_generator.upsample_kernel_sizes = v;
        }
        if let Some(v) = get_usize_vec("bwe_upsample_factors")? {
            cfg.bwe_generator.upsample_factors = v;
        }
        if let Some(v) = get_usize_vec("bwe_resnet_kernel_sizes")? {
            cfg.bwe_generator.resnet_kernel_sizes = v;
        }
        if let Some(v) = get_nested_usize_vec("bwe_resnet_dilations")? {
            cfg.bwe_generator.resnet_dilations = v;
        }
        if let Some(s) = get_str("bwe_act_fn") {
            cfg.bwe_generator.act_fn = VocoderActFn::from_str_name(s)?;
        }
        if let Some(v) = get_f32("bwe_leaky_relu_negative_slope") {
            cfg.bwe_generator.leaky_relu_negative_slope = v;
        }
        if let Some(v) = get_bool("bwe_antialias") {
            cfg.bwe_generator.antialias = v;
        }
        if let Some(v) = get_usize("bwe_antialias_ratio") {
            cfg.bwe_generator.antialias_ratio = v;
        }
        if let Some(v) = get_usize("bwe_antialias_kernel_size") {
            cfg.bwe_generator.antialias_kernel_size = v;
        }
        if json.get("bwe_final_act_fn").is_some() {
            cfg.bwe_generator.final_act_fn =
                VocoderFinalActFn::from_opt_str(get_str("bwe_final_act_fn"))?;
        }
        if let Some(v) = get_bool("bwe_final_bias") {
            cfg.bwe_generator.final_bias = v;
        }

        // MelSTFT & sample rates
        if let Some(v) = get_usize("filter_length") {
            cfg.filter_length = v;
        }
        if let Some(v) = get_usize("hop_length") {
            cfg.hop_length = v;
        }
        if let Some(v) = get_usize("window_length") {
            cfg.window_length = v;
        }
        if let Some(v) = get_usize("num_mel_channels") {
            cfg.num_mel_channels = v;
        }
        if let Some(v) = get_u32("input_sampling_rate") {
            cfg.input_sampling_rate = v;
            cfg.vocoder.output_sampling_rate = v;
        }
        if let Some(v) = get_u32("output_sampling_rate") {
            cfg.output_sampling_rate = v;
            cfg.bwe_generator.output_sampling_rate = v;
        }

        cfg.validate()?;
        Ok(cfg)
    }

    /// Dry-run declarative manifest produced by [`LTX2VocoderWithBWE::load`].
    pub fn manifest(&self) -> Result<WeightManifest> {
        let loader = WeightLoader::manifest();
        let model = LTX2VocoderWithBWE::load(self.clone(), &loader)?;
        Ok(model.manifest)
    }

    /// Expected tensor table derived directly from the single-source-of-truth [`WeightManifest`].
    pub fn expected_tensors(&self) -> Result<Vec<Ltx25ExpectedTensor>> {
        let manifest = self.manifest()?;
        Ok(manifest
            .weights
            .iter()
            .map(|w| Ltx25ExpectedTensor {
                key: w.key.clone(),
                shape: w.shape.to_u64_vec(),
                quantizable: w.quantizable,
                optional: w.optional,
            })
            .collect())
    }
}

/// Returns `true` if `component` looks like an LTX-2.5 `LTX2VocoderWithBWE` component.
pub fn looks_like_ltx25_vocoder_component(component: &Component) -> bool {
    let has = |k: &str| {
        component
            .tensors
            .iter()
            .any(|t| strassen::weights::canonical_component_tensor_key(component, &t.key) == k)
    };
    has("vocoder.conv_in.weight")
        && has("vocoder.conv_out.weight")
        && has("bwe_generator.conv_in.weight")
        && has("bwe_generator.conv_out.weight")
        && has("mel_stft.mel_basis")
        && has("mel_stft.stft_fn.forward_basis")
}

// ============================================================================
// Strict-FP32 Primitives & Analytical Hann Sinc Resampler
// ============================================================================

fn enforce_strict_f32(t: &Tensor, label: &str) -> Result<()> {
    if t.dtype() != DType::F32 {
        return Err(Ltx25Error::Config(format!(
            "LTX2VocoderWithBWE {label} requires strict DType::F32 (got {}; never downcasts FP32 audio)",
            t.dtype()
        )));
    }
    Ok(())
}

fn to_strassen_err(e: Ltx25Error) -> strassen::Error {
    match e {
        Ltx25Error::Dit(se) => se,
        other => strassen::Error::Config(other.to_string()),
    }
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn leaky_relu_f32(ctx: &StepCtx, x: &Tensor, negative_slope: f32) -> Result<Tensor> {
    enforce_strict_f32(x, "leaky_relu_f32")?;
    Ok(unary(ctx, x, UnaryOp::LeakyRelu(negative_slope))?)
}

fn tanh_f32(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    enforce_strict_f32(x, "tanh_f32")?;
    let numel = x.numel();
    if numel == 0 {
        return Ok(contiguous(ctx, x)?);
    }
    let out = ctx.scoped_out(x.dim_vec(), DType::F32, |s, dst| {
        // Exact identity: tanh(x) = 2 * sigmoid(2 * x) - 1.
        let mut two_x = s.alloc_like(x)?;
        copy_into(s, x, &mut two_x)?;
        scale_in_place(s, &mut two_x, 2.0)?;
        let two_sig = unary(s, &two_x, UnaryOp::TwoSigmoid)?;
        let mut flat = two_sig.view([1, 1, numel, 1])?.with_layout(Layout::Nhwc);
        let neg_one = s.from_host_f32(&[-1.0_f32], [1, 1])?;
        broadcast_channel_add_in_place(s, &mut flat, &neg_one)?;
        let shaped = flat.view(x.dim_vec())?.with_layout(x.layout());
        copy_into(s, &shaped, dst)
    })?;
    Ok(out.with_layout(x.layout()))
}

/// Analytical Hann-windowed sinc filter matching Diffusers `UpSample1d(window_type="hann")`.
///
/// Returns `(filter_1d, pad, pad_left, pad_right)` where `filter_1d.len() == 2 * width * ratio + 1`.
pub fn hann_upsample_sinc_filter1d(ratio: usize) -> Result<(Vec<f32>, usize, usize, usize)> {
    if ratio == 0 {
        return Err(Ltx25Error::Config(
            "hann_upsample_sinc_filter1d ratio must be > 0".into(),
        ));
    }
    let rolloff = 0.99f64;
    let lowpass_filter_width = 6usize;
    let width = ((lowpass_filter_width as f64) / rolloff).ceil() as usize; // 7
    let kernel_size = 2 * width * ratio + 1;
    let pad = width;
    let pad_left = 2 * width * ratio;
    let pad_right = kernel_size - ratio;

    let lfw = lowpass_filter_width as f64;
    let mut filter = Vec::with_capacity(kernel_size);
    for k in 0..kernel_size {
        let t = ((k as f64) / (ratio as f64) - (width as f64)) * rolloff;
        let t_clamped = t.clamp(-lfw, lfw);
        let c = (t_clamped * PI / lfw / 2.0).cos();
        let window = c * c;
        let sinc = if t == 0.0 {
            1.0
        } else {
            let pt = PI * t;
            pt.sin() / pt
        };
        filter.push((sinc * window * rolloff / (ratio as f64)) as f32);
    }
    Ok((filter, pad, pad_left, pad_right))
}

/// Non-persistent analytical `UpSample1d(ratio, window_type="hann", padding_mode="replicate")`
/// used as the residual skip resampler in `LTX2VocoderWithBWE`.
///
/// Uploads its tiny depthwise `[channels, 1, kernel_size]` F32 filter ONCE onto `ctx.engine()`
/// via `WeightLoader::from_host_bytes_on_engine`, executing natively via `pad_1d_replicate` +
/// `ConvTranspose1d` + `scale_in_place` + `narrow` on both CUDA and CPU.
#[derive(Debug, Clone)]
struct HannUpSample1d {
    ratio: usize,
    channels: usize,
    pad: usize,
    pad_left: usize,
    pad_right: usize,
    filter_1d: Vec<f32>,
    bound_conv: Arc<OnceLock<PinnedModule<ConvTranspose1d>>>,
}

impl HannUpSample1d {
    fn new(ratio: usize, channels: usize) -> Result<Self> {
        let (filter_1d, pad, pad_left, pad_right) = hann_upsample_sinc_filter1d(ratio)?;
        Ok(Self {
            ratio,
            channels,
            pad,
            pad_left,
            pad_right,
            filter_1d,
            bound_conv: Arc::new(OnceLock::new()),
        })
    }

    fn get_or_bind_conv(&self, ctx: &StepCtx) -> Result<&PinnedModule<ConvTranspose1d>> {
        if let Some(pinned) = self.bound_conv.get() {
            return Ok(pinned);
        }
        let k = self.filter_1d.len();
        let mut replicated = Vec::with_capacity(self.channels * k);
        for _ in 0..self.channels {
            replicated.extend_from_slice(&self.filter_1d);
        }
        let mut host_map: BTreeMap<String, (Vec<u8>, DimVec, DType)> = BTreeMap::new();
        host_map.insert(
            "resampler.filter.weight".to_string(),
            (
                f32_to_le_bytes(&replicated),
                DimVec::from_slice(&[self.channels, 1, k])?,
                DType::F32,
            ),
        );
        let loader = WeightLoader::from_host_bytes_on_engine(Arc::clone(ctx.engine()), host_map)?;
        let cfg = ConvTranspose1dConfig::new(self.channels, self.channels, k)
            .with_stride(self.ratio)
            .with_padding(0)
            .with_groups(self.channels)
            .with_bias(false)
            .with_dtype(DType::F32);
        let pinned = loader.pinned_group("vocoder_hann_resampler", |w| {
            w.conv_transpose1d("resampler.filter", cfg)
        })?;
        let _ = self.bound_conv.set(pinned);
        Ok(self.bound_conv.get().expect("initialized OnceLock"))
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        enforce_strict_f32(x, "HannUpSample1d input")?;
        if self.ratio == 1 {
            return Ok(contiguous(ctx, x)?);
        }
        let (b, c, l_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        if c != self.channels {
            return Err(Ltx25Error::Config(format!(
                "HannUpSample1d channels ({c}) != configured ({})",
                self.channels
            )));
        }
        let l_out = l_in
            .checked_mul(self.ratio)
            .ok_or_else(|| Ltx25Error::Config("HannUpSample1d output length overflow".into()))?;
        let conv = self.get_or_bind_conv(ctx)?;
        conv.with_pinned(ctx, |conv_inner| {
            ctx.scoped_out([b, c, l_out], DType::F32, |s, out| {
                let padded = pad_1d_replicate(s, x, self.pad, self.pad)?;
                let mut up = conv_inner.forward(s, &padded)?;
                scale_in_place(s, &mut up, self.ratio as f32)?;
                let full_len = up.dim(2)?;
                let keep = full_len.saturating_sub(self.pad_left + self.pad_right);
                let trimmed = up.narrow(2, self.pad_left, keep)?.contiguous(s)?;
                copy_into(s, &trimmed, out)
            })
        })
        .map_err(Ltx25Error::from)
    }
}

// ============================================================================
// BigVGAN Layers (`VocoderAct`, `VocoderResBlock`, `Ltx25Vocoder`, `MelSTFT`)
// ============================================================================

#[derive(Debug, Clone)]
struct AntiAliasSnakeParams {
    ratio: usize,
    alpha: WeightTensor,
    beta: Option<WeightTensor>,
    up_filter: WeightTensor,
    down_filter: WeightTensor,
}

#[derive(Debug, Clone)]
struct AntiAliasLeakyReluParams {
    ratio: usize,
    negative_slope: f32,
    up_filter: WeightTensor,
    down_filter: WeightTensor,
}

#[derive(Debug, Clone)]
enum VocoderAct {
    AntiAliasSnake(Box<AntiAliasSnakeParams>),
    PlainSnake {
        alpha: Box<WeightTensor>,
        beta: Option<Box<WeightTensor>>,
    },
    AntiAliasLeakyRelu(Box<AntiAliasLeakyReluParams>),
    PlainLeakyRelu {
        negative_slope: f32,
    },
}

impl VocoderAct {
    fn load(
        w: &WeightLoader,
        channels: usize,
        act_fn: VocoderActFn,
        leaky_relu_negative_slope: f32,
        antialias: bool,
        antialias_ratio: usize,
        antialias_kernel_size: usize,
    ) -> strassen::Result<Self> {
        match (act_fn, antialias) {
            (VocoderActFn::SnakeBeta, true) => {
                let up_filter =
                    w.tensor_dtype("upsample.filter", [1, 1, antialias_kernel_size], DType::F32)?;
                let alpha = w.tensor_dtype("act.alpha", [channels], DType::F32)?;
                let beta = w.tensor_dtype("act.beta", [channels], DType::F32)?;
                let down_filter =
                    w.tensor_dtype("downsample.filter", [1, 1, antialias_kernel_size], DType::F32)?;
                Ok(Self::AntiAliasSnake(Box::new(AntiAliasSnakeParams {
                    ratio: antialias_ratio,
                    alpha,
                    beta: Some(beta),
                    up_filter,
                    down_filter,
                })))
            }
            (VocoderActFn::Snake, true) => {
                let up_filter =
                    w.tensor_dtype("upsample.filter", [1, 1, antialias_kernel_size], DType::F32)?;
                let alpha = w.tensor_dtype("act.alpha", [channels], DType::F32)?;
                let down_filter =
                    w.tensor_dtype("downsample.filter", [1, 1, antialias_kernel_size], DType::F32)?;
                Ok(Self::AntiAliasSnake(Box::new(AntiAliasSnakeParams {
                    ratio: antialias_ratio,
                    alpha,
                    beta: None,
                    up_filter,
                    down_filter,
                })))
            }
            (VocoderActFn::SnakeBeta, false) => {
                let alpha = w.tensor_dtype("alpha", [channels], DType::F32)?;
                let beta = w.tensor_dtype("beta", [channels], DType::F32)?;
                Ok(Self::PlainSnake {
                    alpha: Box::new(alpha),
                    beta: Some(Box::new(beta)),
                })
            }
            (VocoderActFn::Snake, false) => {
                let alpha = w.tensor_dtype("alpha", [channels], DType::F32)?;
                Ok(Self::PlainSnake {
                    alpha: Box::new(alpha),
                    beta: None,
                })
            }
            (VocoderActFn::LeakyRelu, true) => {
                let up_filter =
                    w.tensor_dtype("upsample.filter", [1, 1, antialias_kernel_size], DType::F32)?;
                let down_filter =
                    w.tensor_dtype("downsample.filter", [1, 1, antialias_kernel_size], DType::F32)?;
                Ok(Self::AntiAliasLeakyRelu(Box::new(AntiAliasLeakyReluParams {
                    ratio: antialias_ratio,
                    negative_slope: leaky_relu_negative_slope,
                    up_filter,
                    down_filter,
                })))
            }
            (VocoderActFn::LeakyRelu, false) => Ok(Self::PlainLeakyRelu {
                negative_slope: leaky_relu_negative_slope,
            }),
        }
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        enforce_strict_f32(x, "VocoderAct input")?;
        match self {
            Self::AntiAliasSnake(p) => {
                let (b, c, l) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
                let beta_t = p.beta.as_ref().unwrap_or(&p.alpha).as_tensor();
                ctx.scoped_out([b, c, l], DType::F32, |s, out| {
                    let up = kaiser_sinc_resample1d(s, x, p.up_filter.as_tensor(), p.ratio, true)?;
                    let act = snake_beta(s, &up, p.alpha.as_tensor(), beta_t, true)?;
                    let down =
                        kaiser_sinc_resample1d(s, &act, p.down_filter.as_tensor(), p.ratio, false)?;
                    copy_into(s, &down, out)
                })
                .map_err(Ltx25Error::from)
            }
            Self::PlainSnake { alpha, beta } => {
                let beta_t = beta.as_deref().unwrap_or(alpha.as_ref()).as_tensor();
                Ok(snake_beta(ctx, x, alpha.as_tensor(), beta_t, true)?)
            }
            Self::AntiAliasLeakyRelu(p) => {
                let (b, c, l) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
                ctx.scoped_out([b, c, l], DType::F32, |s, out| {
                    let up = kaiser_sinc_resample1d(s, x, p.up_filter.as_tensor(), p.ratio, true)?;
                    let act = leaky_relu_f32(s, &up, p.negative_slope).map_err(to_strassen_err)?;
                    let down =
                        kaiser_sinc_resample1d(s, &act, p.down_filter.as_tensor(), p.ratio, false)?;
                    copy_into(s, &down, out)
                })
                .map_err(Ltx25Error::from)
            }
            Self::PlainLeakyRelu { negative_slope } => leaky_relu_f32(ctx, x, *negative_slope),
        }
    }
}

/// BigVGAN dilated residual block (`ResBlock`):
/// for each dilation: `x = x + conv2(act2(conv1(act1(x))))`.
#[derive(Debug, Clone)]
struct VocoderResBlock {
    acts1: Vec<VocoderAct>,
    convs1: Vec<Conv1d>,
    acts2: Vec<VocoderAct>,
    convs2: Vec<Conv1d>,
}

impl VocoderResBlock {
    #[allow(clippy::too_many_arguments)]
    fn load(
        w: &WeightLoader,
        channels: usize,
        kernel_size: usize,
        dilations: &[usize],
        act_fn: VocoderActFn,
        leaky_relu_negative_slope: f32,
        antialias: bool,
        antialias_ratio: usize,
        antialias_kernel_size: usize,
    ) -> strassen::Result<Self> {
        let mut convs1 = Vec::with_capacity(dilations.len());
        let mut acts1 = Vec::with_capacity(dilations.len());
        let mut convs2 = Vec::with_capacity(dilations.len());
        let mut acts2 = Vec::with_capacity(dilations.len());

        let c1_w = w.pp("convs1");
        let a1_w = w.pp("acts1");
        let c2_w = w.pp("convs2");
        let a2_w = w.pp("acts2");

        for (i, &dilation) in dilations.iter().enumerate() {
            let total_pad_1 = dilation * kernel_size.saturating_sub(1);
            let pad_l1 = total_pad_1 / 2;
            let pad_r1 = total_pad_1 - pad_l1;
            convs1.push(c1_w.conv1d(
                &i.to_string(),
                Conv1dConfig::new(channels, channels, kernel_size)
                    .with_dilation(dilation)
                    .with_asymmetric_padding(pad_l1, pad_r1)
                    .with_pad_mode(PadMode1d::Zero)
                    .with_bias(true)
                    .with_dtype(DType::F32),
            )?);
            acts1.push(VocoderAct::load(
                &a1_w.pp(i.to_string()),
                channels,
                act_fn,
                leaky_relu_negative_slope,
                antialias,
                antialias_ratio,
                antialias_kernel_size,
            )?);

            let total_pad_2 = kernel_size.saturating_sub(1);
            let pad_l2 = total_pad_2 / 2;
            let pad_r2 = total_pad_2 - pad_l2;
            convs2.push(c2_w.conv1d(
                &i.to_string(),
                Conv1dConfig::new(channels, channels, kernel_size)
                    .with_dilation(1)
                    .with_asymmetric_padding(pad_l2, pad_r2)
                    .with_pad_mode(PadMode1d::Zero)
                    .with_bias(true)
                    .with_dtype(DType::F32),
            )?);
            acts2.push(VocoderAct::load(
                &a2_w.pp(i.to_string()),
                channels,
                act_fn,
                leaky_relu_negative_slope,
                antialias,
                antialias_ratio,
                antialias_kernel_size,
            )?);
        }

        Ok(Self {
            acts1,
            convs1,
            acts2,
            convs2,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let shape = x.dim_vec();
        ctx.scoped_out(shape, DType::F32, |stage_ctx, final_out| {
            let mut h = stage_ctx.alloc(shape, DType::F32)?;
            copy_into(stage_ctx, x, &mut h)?;
            for i in 0..self.convs1.len() {
                stage_ctx.scope(|s| {
                    let xt = self.acts1[i].forward(s, &h).map_err(to_strassen_err)?;
                    let xt = self.convs1[i].forward(s, &xt)?;
                    let xt = self.acts2[i].forward(s, &xt).map_err(to_strassen_err)?;
                    let xt = self.convs2[i].forward(s, &xt)?;
                    add_in_place(s, &mut h, &xt)
                })?;
            }
            copy_into(stage_ctx, &h, final_out)
        })
        .map_err(Ltx25Error::from)
    }
}

/// Core BigVGAN generator (`LTX2Vocoder`) used for both stage-1 `vocoder` and stage-2 `bwe_generator`.
#[derive(Debug, Clone)]
struct Ltx25VocoderCore {
    config: Ltx25VocoderConfig,
    conv_in: Conv1d,
    upsamplers: Vec<ConvTranspose1d>,
    resnets: Vec<VocoderResBlock>,
    act_out: VocoderAct,
    conv_out: Conv1d,
}

impl Ltx25VocoderCore {
    fn load(w: &WeightLoader, config: &Ltx25VocoderConfig) -> strassen::Result<Self> {
        let conv_in = w.conv1d(
            "conv_in",
            Conv1dConfig::new(config.in_channels, config.hidden_channels, 7)
                .with_padding(3)
                .with_bias(true)
                .with_dtype(DType::F32),
        )?;

        let up_w = w.pp("upsamplers");
        let res_w = w.pp("resnets");
        let mut upsamplers = Vec::with_capacity(config.upsample_factors.len());
        let mut resnets =
            Vec::with_capacity(config.upsample_factors.len() * config.resnet_kernel_sizes.len());

        let mut input_channels = config.hidden_channels;
        for (stage_i, (&stride, &kernel_size)) in config
            .upsample_factors
            .iter()
            .zip(config.upsample_kernel_sizes.iter())
            .enumerate()
        {
            let output_channels = input_channels / 2;
            upsamplers.push(up_w.conv_transpose1d(
                &stage_i.to_string(),
                ConvTranspose1dConfig::new(input_channels, output_channels, kernel_size)
                    .with_stride(stride)
                    .with_padding((kernel_size - stride) / 2)
                    .with_bias(true)
                    .with_dtype(DType::F32),
            )?);

            for (r_idx, (&rk, dils)) in config
                .resnet_kernel_sizes
                .iter()
                .zip(config.resnet_dilations.iter())
                .enumerate()
            {
                let global_r = stage_i * config.resnet_kernel_sizes.len() + r_idx;
                resnets.push(VocoderResBlock::load(
                    &res_w.pp(global_r.to_string()),
                    output_channels,
                    rk,
                    dils,
                    config.act_fn,
                    config.leaky_relu_negative_slope,
                    config.antialias,
                    config.antialias_ratio,
                    config.antialias_kernel_size,
                )?);
            }
            input_channels = output_channels;
        }

        // Diffusers `LTX2Vocoder.__init__` lines 363-369:
        // For snake/snakebeta, `act_out` ALWAYS uses AntiAliasAct1d(SnakeBeta(use_beta=True)).
        // For leaky_relu, uses nn.LeakyReLU() default negative_slope = 0.01 (not self.negative_slope).
        let act_out = match config.act_fn {
            VocoderActFn::SnakeBeta | VocoderActFn::Snake => VocoderAct::load(
                &w.pp("act_out"),
                input_channels,
                VocoderActFn::SnakeBeta,
                config.leaky_relu_negative_slope,
                true,
                config.antialias_ratio,
                config.antialias_kernel_size,
            )?,
            VocoderActFn::LeakyRelu => VocoderAct::PlainLeakyRelu {
                negative_slope: 0.01,
            },
        };

        let conv_out = w.conv1d(
            "conv_out",
            Conv1dConfig::new(input_channels, config.out_channels, 7)
                .with_padding(3)
                .with_bias(config.final_bias)
                .with_dtype(DType::F32),
        )?;

        Ok(Self {
            config: config.clone(),
            conv_in,
            upsamplers,
            resnets,
            act_out,
            conv_out,
        })
    }

    /// Forward over 4D stereo log-mel `[B, C, T, M]` (when `time_last == false`) or
    /// `[B, C, M, T]` (when `time_last == true`) -> `[B, out_channels, T * total_upsample_factor]`.
    fn forward(&self, ctx: &StepCtx, mel_spec: &Tensor, time_last: bool) -> Result<Tensor> {
        mel_spec.validate_live()?;
        enforce_strict_f32(mel_spec, "Ltx25VocoderCore input")?;
        if mel_spec.ndim() != 4 {
            return Err(Ltx25Error::Config(format!(
                "Ltx25VocoderCore expects 4D mel spectrogram, got {:?}",
                mel_spec.shape()
            )));
        }
        let (b, c, d2, d3) = (
            mel_spec.dim(0)?,
            mel_spec.dim(1)?,
            mel_spec.dim(2)?,
            mel_spec.dim(3)?,
        );
        let (mels, frames) = if time_last { (d2, d3) } else { (d3, d2) };
        let flat_c = c
            .checked_mul(mels)
            .ok_or_else(|| Ltx25Error::Config("vocoder flattened channels overflow".into()))?;
        if flat_c != self.config.in_channels {
            return Err(Ltx25Error::Config(format!(
                "vocoder flattened input channels ({flat_c} = {c} * {mels}) != configured in_channels ({})",
                self.config.in_channels
            )));
        }
        if b == 0 || frames == 0 {
            return Err(Ltx25Error::Config(format!(
                "vocoder requires non-empty batch ({b}) and frames ({frames})"
            )));
        }

        let total_up = self.config.total_upsample_factor()?;
        let out_samples = frames
            .checked_mul(total_up)
            .ok_or_else(|| Ltx25Error::Config("vocoder output samples overflow".into()))?;
        let resnets_per_stage = self.config.resnet_kernel_sizes.len();

        ctx.scoped_out([b, self.config.out_channels, out_samples], DType::F32, |s, out| {
            let x_cmt = if time_last {
                contiguous(s, mel_spec)?
            } else {
                contiguous(s, mel_spec)?.permute(&[0, 1, 3, 2])?.contiguous(s)?
            };
            let x_flat = x_cmt.view([b, flat_c, frames])?;
            let mut h = self.conv_in.forward(s, &x_flat)?;

            for (stage_i, upsampler) in self.upsamplers.iter().enumerate() {
                if self.config.act_fn == VocoderActFn::LeakyRelu {
                    h = leaky_relu_f32(s, &h, self.config.leaky_relu_negative_slope)
                        .map_err(to_strassen_err)?;
                }
                let stage_in = upsampler.forward(s, &h)?;
                let stage_shape = stage_in.dim_vec();

                // Run all parallel resnets at this stage and mean-pool into a single buffer
                // so scratch stays bounded across all 6 stages.
                h = s.scoped_out(stage_shape, DType::F32, |rs_ctx, stage_out| {
                    let start = stage_i * resnets_per_stage;
                    let mut acc = self.resnets[start]
                        .forward(rs_ctx, &stage_in)
                        .map_err(to_strassen_err)?;
                    for r_off in 1..resnets_per_stage {
                        rs_ctx.scope(|inner| {
                            let r_out = self.resnets[start + r_off]
                                .forward(inner, &stage_in)
                                .map_err(to_strassen_err)?;
                            add_in_place(inner, &mut acc, &r_out)
                        })?;
                    }
                    if resnets_per_stage > 1 {
                        scale_in_place(rs_ctx, &mut acc, 1.0 / (resnets_per_stage as f32))?;
                    }
                    copy_into(rs_ctx, &acc, stage_out)
                })?;
            }

            let h = self.act_out.forward(s, &h).map_err(to_strassen_err)?;
            let mut y = self.conv_out.forward(s, &h)?;
            match self.config.final_act_fn {
                VocoderFinalActFn::None => {}
                VocoderFinalActFn::Tanh => {
                    y = tanh_f32(s, &y).map_err(to_strassen_err)?;
                }
                VocoderFinalActFn::Clamp => {
                    clamp_in_place(s, &mut y, -1.0, 1.0)?;
                }
            }
            copy_into(s, &y, out)
        })
        .map_err(Ltx25Error::from)
    }
}

/// Checkpoint-backed causal `MelSTFT` bridging stage-1 16 kHz vocoder output into the stage-2
/// 48 kHz BWE generator (`3` F32 checkpoint tensors: `mel_basis`, `forward_basis`, `inverse_basis`).
#[derive(Debug, Clone)]
struct VocoderMelStft {
    forward_conv: Conv1d,
    #[allow(dead_code)]
    inverse_basis: WeightTensor,
    mel_basis: WeightTensor,
    n_freqs: usize,
    num_mel_channels: usize,
}

impl VocoderMelStft {
    fn load(
        w: &WeightLoader,
        filter_length: usize,
        hop_length: usize,
        window_length: usize,
        num_mel_channels: usize,
    ) -> strassen::Result<Self> {
        let n_freqs = filter_length / 2 + 1;
        let left_pad = window_length.saturating_sub(hop_length);
        let mel_basis = w.tensor_dtype("mel_basis", [num_mel_channels, n_freqs], DType::F32)?;
        let stft_w = w.pp("stft_fn");
        let forward_basis =
            stft_w.tensor_dtype("forward_basis", [n_freqs * 2, 1, filter_length], DType::F32)?;
        let inverse_basis =
            stft_w.tensor_dtype("inverse_basis", [n_freqs * 2, 1, filter_length], DType::F32)?;
        let lora_target = forward_basis.key.clone();
        let forward_conv = Conv1d {
            weight: forward_basis,
            bias: None,
            config: Conv1dConfig::new(1, n_freqs * 2, filter_length)
                .with_stride(hop_length)
                .with_asymmetric_padding(left_pad, 0)
                .with_pad_mode(PadMode1d::Zero)
                .with_bias(false)
                .with_dtype(DType::F32),
            lora_target,
        };
        Ok(Self {
            forward_conv,
            inverse_basis,
            mel_basis,
            n_freqs,
            num_mel_channels,
        })
    }

    /// Compute causal log-mel spectrogram `[N, num_mel_channels, num_frames]` from `[N, 1, samples]`.
    fn forward_log_mel(&self, ctx: &StepCtx, waveform_mono: &Tensor) -> Result<Tensor> {
        enforce_strict_f32(waveform_mono, "VocoderMelStft input")?;
        let spec = self.forward_conv.forward(ctx, waveform_mono)?; // [N, 2 * n_freqs, frames]
        let (n, two_f, frames) = (spec.dim(0)?, spec.dim(1)?, spec.dim(2)?);
        debug_assert_eq!(two_f, self.n_freqs * 2);

        let spec_vals = ctx.to_host_f32(&contiguous(ctx, &spec)?)?;
        let mel_basis_vals = ctx.to_host_f32(self.mel_basis.as_tensor())?;

        // Magnitude sqrt(re^2 + im^2) -> mel_basis [M, F] @ mag [F, T] -> ln(max(mel, 1e-5)).
        let mut mag = vec![0.0f64; self.n_freqs * frames];
        let mut out = vec![0.0f32; n * self.num_mel_channels * frames];
        let stride_n = two_f * frames;
        let imag_off = self.n_freqs * frames;

        for bi in 0..n {
            let base = bi * stride_n;
            for f in 0..self.n_freqs {
                let re_row = &spec_vals[base + f * frames..base + (f + 1) * frames];
                let im_row =
                    &spec_vals[base + imag_off + f * frames..base + imag_off + (f + 1) * frames];
                let m_row = &mut mag[f * frames..(f + 1) * frames];
                for t in 0..frames {
                    let re = f64::from(re_row[t]);
                    let im = f64::from(im_row[t]);
                    m_row[t] = (re * re + im * im).sqrt();
                }
            }

            let out_base = bi * self.num_mel_channels * frames;
            for m in 0..self.num_mel_channels {
                let fb_row = &mel_basis_vals[m * self.n_freqs..(m + 1) * self.n_freqs];
                let dst = &mut out[out_base + m * frames..out_base + (m + 1) * frames];
                for (t, slot) in dst.iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    for f in 0..self.n_freqs {
                        acc += f64::from(fb_row[f]) * mag[f * frames + t];
                    }
                    *slot = acc.max(LTX25_VOCODER_MEL_LOG_CLAMP_MIN).ln() as f32;
                }
            }
        }

        Ok(ctx.from_host_f32(&out, [n, self.num_mel_channels, frames])?)
    }
}

// ============================================================================
// Top-Level `LTX2VocoderWithBWE` (1,227 Tensors)
// ============================================================================

#[derive(Debug)]
struct VocoderWithBweInner {
    vocoder: Ltx25VocoderCore,
    mel_stft: VocoderMelStft,
    bwe_generator: Ltx25VocoderCore,
}

/// LTX-2.5 1,227-tensor strict-FP32 BigVGAN + Bandwidth Extension Vocoder (`LTX2VocoderWithBWE`).
#[derive(Debug)]
pub struct LTX2VocoderWithBWE {
    config: Ltx25VocoderWithBweConfig,
    weights: PinnedModule<VocoderWithBweInner>,
    resampler: HannUpSample1d,
    manifest: WeightManifest,
}

impl LTX2VocoderWithBWE {
    /// Load all 1,227 strict-F32 tensors via `WeightLoader` (exact bijection with LTX-2.5 checkpoint).
    pub fn load(config: Ltx25VocoderWithBweConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let resampler = HannUpSample1d::new(config.bwe_ratio(), config.vocoder.out_channels)?;

        let weights = loader.pinned_group("vocoder", |w| {
            let vocoder = Ltx25VocoderCore::load(&w.pp("vocoder"), &config.vocoder)?;
            let mel_stft = VocoderMelStft::load(
                &w.pp("mel_stft"),
                config.filter_length,
                config.hop_length,
                config.window_length,
                config.num_mel_channels,
            )?;
            let bwe_generator =
                Ltx25VocoderCore::load(&w.pp("bwe_generator"), &config.bwe_generator)?;
            Ok(VocoderWithBweInner {
                vocoder,
                mel_stft,
                bwe_generator,
            })
        })?;

        let manifest = loader.finish_manifest();
        Ok(Self {
            config,
            weights,
            resampler,
            manifest,
        })
    }

    /// Construct and upload all 1,227 strict-FP32 weights directly onto `ctx.engine()` via
    /// [`WeightLoader::from_host_bytes_on_engine`], validating every key and shape loudly.
    pub fn from_f32_weights(
        config: Ltx25VocoderWithBweConfig,
        weights: &BTreeMap<String, Vec<f32>>,
        ctx: &StepCtx,
    ) -> Result<Self> {
        config.validate()?;
        let manifest = config.manifest()?;
        let mut host_map: BTreeMap<String, (Vec<u8>, DimVec, DType)> = BTreeMap::new();
        for entry in &manifest.weights {
            let vals = weights.get(&entry.key).ok_or_else(|| {
                Ltx25Error::Config(format!(
                    "LTX2VocoderWithBWE checkpoint missing required F32 tensor {:?}",
                    entry.key
                ))
            })?;
            let expected = entry.shape.numel()?;
            if vals.len() != expected {
                return Err(Ltx25Error::Config(format!(
                    "LTX2VocoderWithBWE tensor {:?} has {} elements, expected {} (shape {:?})",
                    entry.key,
                    vals.len(),
                    expected,
                    entry.shape
                )));
            }
            host_map.insert(
                entry.key.clone(),
                (f32_to_le_bytes(vals), entry.shape, DType::F32),
            );
        }
        let loader = WeightLoader::from_host_bytes_on_engine(Arc::clone(ctx.engine()), host_map)?;
        Self::load(config, &loader)
    }

    #[inline]
    pub fn config(&self) -> &Ltx25VocoderWithBweConfig {
        &self.config
    }

    #[inline]
    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    /// Run only stage-1 base vocoder (`[B, 2, T_mel, 64]` -> `[B, 2, T_mel * 160]` at 16 kHz).
    pub fn forward_base(&self, ctx: &StepCtx, mel_spec: &Tensor) -> Result<Tensor> {
        self.weights
            .with_pinned(ctx, |w| w.vocoder.forward(ctx, mel_spec, false).map_err(to_strassen_err))
            .map_err(Ltx25Error::from)
    }

    /// Full LTX-2.5 vocoder + bandwidth extension pipeline:
    /// `[B, 2, T_mel, 64]` (`DType::F32`) -> 48 kHz stereo PCM `[B, 2, T_mel * 160 * 3]` clamped
    /// to `[-1.0, 1.0]`.
    pub fn forward(&self, ctx: &StepCtx, mel_spec: &Tensor) -> Result<Tensor> {
        mel_spec.validate_live()?;
        enforce_strict_f32(mel_spec, "LTX2VocoderWithBWE::forward input")?;
        if mel_spec.ndim() != 4 {
            return Err(Ltx25Error::Config(format!(
                "LTX2VocoderWithBWE::forward expects 4D [B, C, T, M], got {:?}",
                mel_spec.shape()
            )));
        }
        let (batch, in_c, frames, mels) = (
            mel_spec.dim(0)?,
            mel_spec.dim(1)?,
            mel_spec.dim(2)?,
            mel_spec.dim(3)?,
        );
        if batch == 0 || frames == 0 {
            return Err(Ltx25Error::Config(format!(
                "LTX2VocoderWithBWE::forward requires non-empty batch ({batch}) and frames ({frames})"
            )));
        }
        let flat_c = in_c
            .checked_mul(mels)
            .ok_or_else(|| Ltx25Error::Config("vocoder flattened channels overflow".into()))?;
        if flat_c != self.config.vocoder.in_channels {
            return Err(Ltx25Error::Config(format!(
                "LTX2VocoderWithBWE::forward flattened input channels ({flat_c} = {in_c} * {mels}) != configured in_channels ({})",
                self.config.vocoder.in_channels
            )));
        }

        let num_channels = self.config.vocoder.out_channels;
        let base_up = self.config.vocoder.total_upsample_factor()?;
        let num_samples = frames
            .checked_mul(base_up)
            .ok_or_else(|| Ltx25Error::Config("LTX2VocoderWithBWE stage-1 samples overflow".into()))?;
        let ratio = self.config.bwe_ratio();
        let output_samples = num_samples
            .checked_mul(ratio)
            .ok_or_else(|| Ltx25Error::Config("LTX2VocoderWithBWE output_samples overflow".into()))?;

        self.weights
            .with_pinned(ctx, |w| {
                ctx.scoped_out([batch, num_channels, output_samples], DType::F32, |s, out| {
                    // 1. Stage-1 vocoder -> low sampling rate waveform [B, C, num_samples] (16 kHz),
                    // scoped inside `s` so stage-1 PCM does not persist in caller scratch.
                    let x = w
                        .vocoder
                        .forward(s, mel_spec, false)
                        .map_err(to_strassen_err)?;

                    // Right-zero-pad to an exact multiple of `hop_length` (80) for exact mel frame alignment.
                    let rem = num_samples % self.config.hop_length;
                    let x_padded = if rem != 0 {
                        let pad_r = self.config.hop_length - rem;
                        let z_len = batch
                            .checked_mul(num_channels)
                            .and_then(|v| v.checked_mul(pad_r))
                            .ok_or_else(|| {
                                strassen::Error::Config("vocoder hop padding overflow".into())
                            })?;
                        let zeros =
                            s.from_host_f32(&vec![0.0f32; z_len], [batch, num_channels, pad_r])?;
                        cat(s, &[&x, &zeros], 2)?
                    } else {
                        x
                    };
                    let padded_samples = x_padded.dim(2)?;

                    // 2. Causal MelSTFT over flattened [B * C, 1, padded_samples] -> [B, C, num_mels, frames].
                    let x_mono = x_padded.view([batch * num_channels, 1, padded_samples])?;
                    let mel_flat = w
                        .mel_stft
                        .forward_log_mel(s, &x_mono)
                        .map_err(to_strassen_err)?;
                    let bwe_frames = mel_flat.dim(2)?;
                    let mel_4d = mel_flat.view([
                        batch,
                        num_channels,
                        self.config.num_mel_channels,
                        bwe_frames,
                    ])?;

                    // 3. Stage-2 BWE generator residual [B, C, padded_samples * ratio] (48 kHz).
                    let mut residual = w
                        .bwe_generator
                        .forward(s, &mel_4d, true)
                        .map_err(to_strassen_err)?;

                    // 4. Residual skip via 3× Hann-windowed sinc resampler -> clamp[-1, 1] -> trim.
                    let skip = self
                        .resampler
                        .forward(s, &x_padded)
                        .map_err(to_strassen_err)?;
                    add_in_place(s, &mut residual, &skip)?;
                    clamp_in_place(s, &mut residual, -1.0, 1.0)?;
                    let trimmed = residual.narrow(2, 0, output_samples)?.contiguous(s)?;
                    copy_into(s, &trimmed, out)
                })
            })
            .map_err(Ltx25Error::from)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use strassen::{QuantLane, SmArch};
    use strassen::engine::Engine;
    use tensorfs::format::{Body, ClassRef, Config, Dtype as TfsDtype, Location, Tensor as TfsTensor};

    #[test]
    fn canonical_vocoder_with_bwe_manifest_exact_1227_bijection_with_inspect_json() {
        let inspect: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tensorfs-tools/vectors/ltx-2.5-headers/lightricks-ltx-2.5-0.1.0-bf16.inspect.json"
        ))
        .expect("valid lightricks-ltx-2.5-0.1.0-bf16.inspect.json");

        let entry = inspect["components"]
            .as_array()
            .expect("components array")
            .iter()
            .find(|c| c["name"].as_str() == Some("vocoder"))
            .expect("vocoder component in inspect.json");

        let config_map: Config =
            serde_json::from_value(entry["config"].clone()).expect("valid vocoder Config map");
        let tfs_tensors: Vec<TfsTensor> = entry["tensors"]
            .as_array()
            .expect("tensors array")
            .iter()
            .map(|t| {
                let dtype = match t["dtype"].as_str().expect("dtype") {
                    "F32" => TfsDtype::F32,
                    "BF16" => TfsDtype::BF16,
                    "F16" => TfsDtype::F16,
                    other => panic!("unexpected dtype {other}"),
                };
                let shape: Vec<u64> = t["shape"]
                    .as_array()
                    .expect("shape")
                    .iter()
                    .map(|v| v.as_u64().expect("dim"))
                    .collect();
                let length = dtype.byte_len(&shape).unwrap_or(0);
                TfsTensor {
                    key: t["key"].as_str().expect("key").to_string(),
                    dtype,
                    shape,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length,
                    }),
                }
            })
            .collect();

        assert_eq!(tfs_tensors.len(), LTX25_VOCODER_WITH_BWE_TENSOR_COUNT);

        let comp = Component {
            name: "vocoder".into(),
            class: ClassRef::new("diffusers", "0.40.0.dev0", "LTX2VocoderWithBWE"),
            config: config_map,
            tensors: tfs_tensors.clone(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert!(looks_like_ltx25_vocoder_component(&comp));

        let inferred = Ltx25VocoderWithBweConfig::from_component(&comp).expect("from_component");
        assert_eq!(inferred, Ltx25VocoderWithBweConfig::ltx25());

        let manifest = inferred.manifest().expect("manifest");
        assert_eq!(manifest.weights.len(), LTX25_VOCODER_WITH_BWE_TENSOR_COUNT);

        let base_count = manifest
            .weights
            .iter()
            .filter(|w| w.key.starts_with("vocoder."))
            .count();
        let bwe_count = manifest
            .weights
            .iter()
            .filter(|w| w.key.starts_with("bwe_generator."))
            .count();
        let stft_count = manifest
            .weights
            .iter()
            .filter(|w| w.key.starts_with("mel_stft."))
            .count();
        assert_eq!(base_count, LTX25_VOCODER_BASE_TENSOR_COUNT);
        assert_eq!(bwe_count, LTX25_VOCODER_BWE_TENSOR_COUNT);
        assert_eq!(stft_count, LTX25_VOCODER_MEL_STFT_TENSOR_COUNT);

        let expected: BTreeMap<String, Vec<u64>> = tfs_tensors
            .iter()
            .map(|t| (t.key.clone(), t.shape.clone()))
            .collect();
        let actual: BTreeMap<String, Vec<u64>> = manifest
            .weights
            .iter()
            .map(|w| {
                assert_eq!(w.dtype, DType::F32, "key {} must be strict F32", w.key);
                (w.key.clone(), w.shape.to_u64_vec())
            })
            .collect();

        assert_eq!(actual.len(), expected.len());
        for (k, exp_shape) in &expected {
            let act_shape = actual
                .get(k)
                .unwrap_or_else(|| panic!("manifest missing vocoder key {k:?}"));
            assert_eq!(act_shape, exp_shape, "shape mismatch for key {k:?}");
        }
        for k in actual.keys() {
            assert!(expected.contains_key(k), "unexpected extra vocoder key {k:?}");
        }

        // Cross-check identical 1,227/1,227 bijection against `crates/tensorfs-tools/families/ltx-2-5.json`.
        let family_json: serde_json::Value =
            serde_json::from_str(include_str!("../../../tensorfs-tools/families/ltx-2-5.json"))
                .expect("valid ltx-2-5.json family spec");
        let family_map: BTreeMap<String, Vec<u64>> = family_json["components"]["vocoder"]["keys"]
            .as_array()
            .expect("vocoder family keys")
            .iter()
            .map(|entry| {
                let pair = entry.as_array().unwrap();
                let name = pair[0].as_str().unwrap().to_owned();
                let shape: Vec<u64> = pair[1]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                (name, shape)
            })
            .collect();
        assert_eq!(actual, family_map);
    }

    #[test]
    fn hann_upsample_sinc_filter_preserves_dc_constant_signal() {
        let (filter, pad, pad_left, pad_right) =
            hann_upsample_sinc_filter1d(3).expect("hann filter ratio=3");
        assert_eq!(filter.len(), 43);
        assert_eq!(pad, 7);
        assert_eq!(pad_left, 42);
        assert_eq!(pad_right, 40);

        // Exact numerical parity against PyTorch `UpSample1d(ratio=3, window_type="hann")`.
        let expected_center = [0.135_346_f32, 0.271_942_7, 0.33, 0.271_942_7, 0.135_346];
        for (off, &exp) in expected_center.iter().enumerate() {
            let got = filter[19 + off];
            assert!(
                (got - exp).abs() < 1e-6,
                "hann filter[{}]: got {got}, expected {exp}",
                19 + off
            );
        }

        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 2 * 1024 * 1024).expect("ctx");
        let resampler = HannUpSample1d::new(3, 2).expect("resampler");

        // Constant stereo signal [1, 2, 32] with ch0 = 0.5, ch1 = -0.25.
        let mut x_vals = Vec::with_capacity(64);
        x_vals.extend(std::iter::repeat_n(0.5f32, 32));
        x_vals.extend(std::iter::repeat_n(-0.25f32, 32));
        let x = ctx.from_host_f32(&x_vals, [1, 2, 32]).unwrap();
        let y = resampler.forward(&ctx, &x).expect("hann upsample");
        assert_eq!(y.shape(), &[1, 2, 96]);
        let y_vals = ctx.to_host_f32(&y).unwrap();
        for &v in &y_vals[0..96] {
            assert!((v - 0.5).abs() < 1e-2, "ch0 DC drift: {v}");
        }
        for &v in &y_vals[96..192] {
            assert!((v + 0.25).abs() < 1e-2, "ch1 DC drift: {v}");
        }
    }

    #[test]
    fn tiny_vocoder_with_bwe_end_to_end_forward_and_from_f32_weights_cpu() {
        let cfg = Ltx25VocoderWithBweConfig::tiny_for_test();
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).expect("ctx");

        // Test `from_f32_weights` (which exercises `WeightLoader::from_host_bytes_on_engine`).
        let manifest = cfg.manifest().expect("tiny manifest");
        let mut raw_weights: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for entry in &manifest.weights {
            let n = entry.shape.numel().unwrap();
            let vals: Vec<f32> = if entry.key.ends_with(".filter") {
                // Proper Kaiser-sinc filter for anti-alias resample stability
                crate::mel::kaiser_sinc_filter1d(0.25, 0.3, n).unwrap()
            } else {
                (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect()
            };
            raw_weights.insert(entry.key.clone(), vals);
        }
        let vocoder = LTX2VocoderWithBWE::from_f32_weights(cfg.clone(), &raw_weights, &ctx)
            .expect("from_f32_weights");

        // Stereo log-mel [B=1, C=2, T=5, M=8]:
        // Stage 1: upsample factor 4 -> [1, 2, 20] (exact multiple of hop=4).
        // Stage 2+3+4: BWE 3× -> [1, 2, 60], clamped to [-1, 1].
        let mel_vals: Vec<f32> = (0..(2 * 5 * 8))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        let mel = ctx.from_host_f32(&mel_vals, [1, 2, 5, 8]).unwrap();

        let base_wav = vocoder.forward_base(&ctx, &mel).expect("forward_base");
        assert_eq!(base_wav.shape(), &[1, 2, 20]);
        assert_eq!(base_wav.dtype(), DType::F32);

        let cursor_before_full = ctx.scratch().cursor();
        let full_wav = vocoder.forward(&ctx, &mel).expect("forward full BWE");
        let retained_full_bytes = ctx.scratch().cursor() - cursor_before_full;
        assert_eq!(full_wav.shape(), &[1, 2, 60]);
        assert_eq!(full_wav.dtype(), DType::F32);
        // Only the final `[1, 2, 60]` F32 output (480 B -> 512 B aligned) should remain in outer scratch.
        assert!(
            retained_full_bytes <= 512,
            "LTX2VocoderWithBWE::forward leaked stage-1/intermediate scratch: retained {retained_full_bytes} B"
        );

        let wav_vals = ctx.to_host_f32(&full_wav).unwrap();
        assert!(wav_vals.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));

        // Also test the full end-to-end mel -> audio_vae (encode -> normalize -> denormalize -> decode)
        // -> vocoder_with_bwe chain, plus non-multiple-of-hop right-pad & trim path.
        let mut mel_cfg = crate::mel::Ltx25MelConfig::ltx25();
        mel_cfg.n_fft = 64;
        mel_cfg.win_length = 64;
        mel_cfg.hop_length = 16;
        mel_cfg.n_mels = 16;
        let sine: Vec<f32> = (0..128)
            .map(|i| (2.0 * PI * 440.0 * (i as f64) / 16_000.0).sin() as f32)
            .collect();
        let mel_in = crate::mel::waveform_to_log_mel_tensor(&ctx, &sine, 1, 16_000, &mel_cfg)
            .expect("mel frontend");
        assert_eq!(mel_in.shape(), &[1, 2, 9, 16]);

        let vae_cfg = crate::audio_vae::Ltx25AudioVaeConfig::tiny_for_test();
        let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17);
        let vae = crate::audio_vae::AutoencoderKLLTX2Audio::load(vae_cfg, &vae_loader)
            .expect("load tiny vae");
        let packed_norm = vae.encode_mode_normalized(&ctx, &mel_in).expect("encode_mode_normalized");
        let decoded_mel = vae.decode_packed_normalized(&ctx, &packed_norm).expect("decode_packed_normalized");
        assert_eq!(decoded_mel.shape(), &[1, 2, 9, 16]);

        // Slice decoded mel to 8 mel bins and test vocoder BWE when base samples (9*2 = 18)
        // is NOT a multiple of hop_length = 4 (exercises right-pad + trim path!).
        let mut non_mult_cfg = Ltx25VocoderWithBweConfig::tiny_for_test();
        non_mult_cfg.vocoder.upsample_factors = vec![2, 1];
        non_mult_cfg.vocoder.upsample_kernel_sizes = vec![4, 3];
        let nm_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 23);
        let nm_voc = LTX2VocoderWithBWE::load(non_mult_cfg, &nm_loader).expect("load nm vocoder");
        let mel_8 = decoded_mel.narrow(3, 0, 8).unwrap().contiguous(&ctx).unwrap();
        let pcm_48k = nm_voc.forward(&ctx, &mel_8).expect("non-multiple hop forward");
        assert_eq!(pcm_48k.shape(), &[1, 2, 9 * 2 * 3]);
        assert!(ctx.to_host_f32(&pcm_48k).unwrap().iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
    }

    #[test]
    fn vocoder_rejects_invalid_configs_and_non_f32_inputs() {
        // Non-multiple output/input sample rates rejected.
        let mut bad_sr = Ltx25VocoderWithBweConfig::tiny_for_test();
        bad_sr.output_sampling_rate = 44_100;
        assert!(bad_sr.validate().is_err());

        // BWE upsample factor mismatch with hop_length * ratio rejected.
        let mut bad_up = Ltx25VocoderWithBweConfig::tiny_for_test();
        bad_up.hop_length = 8;
        assert!(bad_up.validate().is_err());

        // Odd (kernel - stride) rejected.
        let mut bad_k = Ltx25VocoderWithBweConfig::tiny_for_test();
        bad_k.vocoder.upsample_kernel_sizes[0] = 5;
        assert!(bad_k.validate().is_err());

        // window_length != filter_length rejected.
        let mut bad_win = Ltx25VocoderWithBweConfig::tiny_for_test();
        bad_win.window_length = 8;
        assert!(bad_win.validate().is_err());

        // filter_length < hop_length rejected.
        let mut bad_flt = Ltx25VocoderWithBweConfig::tiny_for_test();
        bad_flt.filter_length = 2;
        bad_flt.window_length = 2;
        assert!(bad_flt.validate().is_err());

        // BF16 input rejected loudly (strict F32).
        let cfg = Ltx25VocoderWithBweConfig::tiny_for_test();
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 9);
        let vocoder = LTX2VocoderWithBWE::load(cfg, &loader).expect("load");
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).expect("ctx");

        let bf16_in = ctx.from_host_f32_as_bf16(&vec![0.0; 2 * 5 * 8], [1, 2, 5, 8]).unwrap();
        assert!(vocoder.forward(&ctx, &bf16_in).is_err());

        // Wrong mel_bins rejected.
        let bad_mel = ctx.from_host_f32(&vec![0.0; 2 * 5 * 7], [1, 2, 5, 7]).unwrap();
        assert!(vocoder.forward(&ctx, &bad_mel).is_err());
    }

    #[test]
    fn leaky_relu_f32_and_tanh_f32_match_scalar_reference() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 1024 * 1024).expect("ctx");
        let vals = vec![-12.0_f32, -2.5, -0.25, 0.0, 0.25, 2.5, 12.0, -0.001];
        let x = ctx.from_host_f32(&vals, [1, 2, 4]).expect("x");

        let lr = ctx
            .to_host_f32(&leaky_relu_f32(&ctx, &x, 0.1).expect("leaky_relu"))
            .expect("host lr");
        for (i, (&got, &v)) in lr.iter().zip(vals.iter()).enumerate() {
            let expected = if v < 0.0 { v * 0.1 } else { v };
            assert!(
                (got - expected).abs() <= 1e-6,
                "leaky_relu_f32 mismatch at {i}: {got} vs {expected}"
            );
        }

        let th = ctx
            .to_host_f32(&tanh_f32(&ctx, &x).expect("tanh"))
            .expect("host th");
        for (i, (&got, &v)) in th.iter().zip(vals.iter()).enumerate() {
            let expected = v.tanh();
            assert!(
                (got - expected).abs() <= 1e-6,
                "tanh_f32 mismatch at {i}: {got} vs {expected}"
            );
        }
    }
}
