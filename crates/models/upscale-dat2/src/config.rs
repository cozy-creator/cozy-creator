//! DAT2 architecture configuration and checkpoint shape inference (`spandrel` `DATArch.load` parity).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::weights::{WeightLoader, WeightManifest};
use strassen::{Error, Result};

/// Default single-component checkpoint namespace (`file.safetensors:model`).
pub const COMPONENT_NAME: &str = "model";

/// Default DAT2 model identifier for illustrations / drawings (`se-151`).
pub const ART_MODEL_ID: &str = "the-database/illustrationjanai-v3detail-dat2@0.1.0";

/// Default DAT2 model identifier for photographs (`se-151`).
pub const PHOTO_MODEL_ID: &str = "phhofm/4xbhi-dat2-real@0.1.0";

/// Residual connection tail used at the end of each `ResidualGroup` and `conv_after_body`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResiConnection {
    /// Single 3×3 convolution (`conv.weight`, `conv_after_body.weight`).
    OneConv,
    /// Three-layer bottleneck (`3×3 -> LeakyReLU(0.2) -> 1×1 -> LeakyReLU(0.2) -> 3×3`).
    ThreeConv,
}

/// Reconstruction tail head (`pixelshuffle` vs lightweight `pixelshuffledirect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Upsampler {
    /// Classical SR head: `conv_before_upsample` + `LeakyReLU(0.01)` + 2×/3× `PixelShuffle` stages + `conv_last`.
    PixelShuffle,
    /// Lightweight SR head: single `upsample.0` (`embed_dim -> scale^2 * in_chans`) + `PixelShuffle(scale)`.
    PixelShuffleDirect,
}

/// Complete hyperparameters for a Dual Aggregation Transformer (DAT / DAT2) network.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dat2Config {
    /// Training patch resolution used for precomputed shift-window masks (defaults to `64`).
    pub img_size: usize,
    /// Input and output image channel count (typically `3` for RGB).
    pub in_chans: usize,
    /// Transformer embedding dimension (`180` for canonical DAT2).
    pub embed_dim: usize,
    /// Intermediate feature channels before `PixelShuffle` (`64` for canonical DAT2).
    pub num_feat: usize,
    /// Spatial attention window `(H_sp, W_sp)` with `H_sp <= W_sp` (e.g. `(8, 32)` for DAT2).
    pub split_size: (usize, usize),
    /// Number of alternating DSTB/DCTB blocks in each `ResidualGroup`.
    pub depth: Vec<usize>,
    /// Attention head count in each `ResidualGroup` (must be even and divide `embed_dim`).
    pub num_heads: Vec<usize>,
    /// SGFN hidden expansion multiplier (`2.0` for canonical DAT2, `4.0` for DAT).
    pub expansion_factor: f64,
    /// Whether QKV projections include additive biases.
    pub qkv_bias: bool,
    /// Residual group & body tail convolution style (`1conv` or `3conv`).
    pub resi_connection: ResiConnection,
    /// Reconstruction upsampler style (`pixelshuffle` or `pixelshuffledirect`).
    pub upsampler: Upsampler,
    /// Spatial upscale factor (`1`, `2`, `3`, `4`, `8`, ...; power of 2 or 3).
    pub scale: usize,
    /// Input/output intensity scale (`1.0` for `[0, 1]` images).
    pub img_range: f32,
}

impl Dat2Config {
    /// Canonical DAT2 4× super-resolution configuration (`illustrationjanai-v3detail-dat2`, `4xbhi-dat2-real`).
    pub fn canonical_dat2() -> Self {
        Self {
            img_size: 64,
            in_chans: 3,
            embed_dim: 180,
            num_feat: 64,
            split_size: (8, 32),
            depth: vec![6; 6],
            num_heads: vec![6; 6],
            expansion_factor: 2.0,
            qkv_bias: true,
            resi_connection: ResiConnection::OneConv,
            upsampler: Upsampler::PixelShuffle,
            scale: 4,
            img_range: 1.0,
        }
    }

    /// Compact valid DAT2 configuration for deterministic CPU unit tests.
    ///
    /// Exercises both even and odd residual groups, unshifted and shifted DSTB windows,
    /// DCTB channel attention, SGFN spatial gating, and 2× `PixelShuffle` reconstruction.
    pub fn tiny_test() -> Self {
        Self {
            img_size: 8,
            in_chans: 3,
            embed_dim: 32,
            num_feat: 16,
            split_size: (2, 4),
            depth: vec![4, 2],
            num_heads: vec![2, 2],
            expansion_factor: 2.0,
            qkv_bias: true,
            resi_connection: ResiConnection::OneConv,
            upsampler: Upsampler::PixelShuffle,
            scale: 2,
            img_range: 1.0,
        }
    }

    /// Number of residual groups (`layers`).
    #[inline]
    pub fn num_layers(&self) -> usize {
        self.depth.len()
    }

    /// SGFN `fc1` hidden width (`int(embed_dim * expansion_factor)`).
    #[inline]
    pub fn ffn_hidden_dim(&self) -> usize {
        ((self.embed_dim as f64) * self.expansion_factor) as usize
    }

    /// Hidden width inside `DynamicPosBias` (`(embed_dim / 2) / 4 / 4`, matching `spandrel` `DAT.py`).
    #[inline]
    pub fn pos_dim(&self) -> usize {
        (self.embed_dim / 2) / 4 / 4
    }

    /// Cyclic shift size for shifted DSTB windows (`(H_sp / 2, W_sp / 2)`).
    #[inline]
    pub fn shift_size(&self) -> (usize, usize) {
        (self.split_size.0 / 2, self.split_size.1 / 2)
    }

    /// Whether DSTB block `(rg_idx, b_idx)` applies cyclic window shifting + `-100.0` masking.
    ///
    /// Matches `DAT.py`:
    /// `(rg_idx % 2 == 0 and b_idx > 0 and (b_idx - 2) % 4 == 0) or (rg_idx % 2 != 0 and b_idx % 4 == 0)`.
    #[inline]
    pub fn is_shifted_dstb(rg_idx: usize, b_idx: usize) -> bool {
        (rg_idx.is_multiple_of(2) && b_idx > 0 && (b_idx - 2).is_multiple_of(4))
            || (!rg_idx.is_multiple_of(2) && b_idx.is_multiple_of(4))
    }

    /// Validate all structural invariants required by the DAT2 forward graph.
    pub fn validate(&self) -> Result<()> {
        if self.in_chans == 0 {
            return Err(Error::Config("DAT2 in_chans must be >= 1".into()));
        }
        if self.embed_dim < 32 || !self.embed_dim.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "DAT2 embed_dim must be even and >= 32 (needed for DynamicPosBias & AIM bottlenecks), got {}",
                self.embed_dim
            )));
        }
        if self.pos_dim() == 0 || self.embed_dim / 8 == 0 || self.embed_dim / 16 == 0 {
            return Err(Error::Config(format!(
                "DAT2 embed_dim {} is too small for DynamicPosBias/AIM intermediate channels",
                self.embed_dim
            )));
        }
        if self.resi_connection == ResiConnection::ThreeConv && self.embed_dim / 4 == 0 {
            return Err(Error::Config(format!(
                "DAT2 3conv requires embed_dim >= 4, got {}",
                self.embed_dim
            )));
        }
        if self.depth.is_empty() {
            return Err(Error::Config("DAT2 depth must be non-empty".into()));
        }
        if self.depth.len() != self.num_heads.len() {
            return Err(Error::Config(format!(
                "DAT2 depth len ({}) != num_heads len ({})",
                self.depth.len(),
                self.num_heads.len()
            )));
        }
        for (rg, (&d, &h)) in self.depth.iter().zip(self.num_heads.iter()).enumerate() {
            if d == 0 {
                return Err(Error::Config(format!(
                    "DAT2 layers.{rg} depth must be >= 1"
                )));
            }
            if h < 2 || !h.is_multiple_of(2) || !self.embed_dim.is_multiple_of(h) {
                return Err(Error::Config(format!(
                    "DAT2 layers.{rg} num_heads ({h}) must be even, >= 2, and divide embed_dim ({})",
                    self.embed_dim
                )));
            }
        }
        if self.split_size.0 < 2 || self.split_size.1 < 2 {
            return Err(Error::Config(format!(
                "DAT2 split_size {:?} dimensions must both be >= 2",
                self.split_size
            )));
        }
        let min_sp = self.split_size.0.min(self.split_size.1);
        let max_sp = self.split_size.0.max(self.split_size.1);
        if !max_sp.is_multiple_of(min_sp) {
            return Err(Error::Config(format!(
                "DAT2 split_size {:?} must satisfy max(split_size) % min(split_size) == 0 so orthogonal windows tile padded feature maps cleanly",
                self.split_size
            )));
        }
        let ffn_hidden = self.ffn_hidden_dim();
        if !self.expansion_factor.is_finite()
            || self.expansion_factor <= 0.0
            || ffn_hidden < 2
            || !ffn_hidden.is_multiple_of(2)
        {
            return Err(Error::Config(format!(
                "DAT2 expansion_factor {} produces invalid SGFN hidden dim {ffn_hidden} (must be even and >= 2)",
                self.expansion_factor
            )));
        }
        if self.scale == 0 || (self.scale != 3 && !self.scale.is_power_of_two()) {
            return Err(Error::Config(format!(
                "DAT2 scale {} is unsupported (supported scales: 2^n and 3)",
                self.scale
            )));
        }
        if self.upsampler == Upsampler::PixelShuffle && self.num_feat == 0 {
            return Err(Error::Config(
                "DAT2 pixelshuffle requires num_feat >= 1".into(),
            ));
        }
        if !self.img_range.is_finite() || self.img_range <= 0.0 {
            return Err(Error::Config(format!(
                "DAT2 img_range must be positive and finite, got {}",
                self.img_range
            )));
        }
        Ok(())
    }

    /// Strictly verify stored `layers.0.blocks.0.attn.attns.0.rpe_biases[-1] + 1 == split_size`.
    ///
    /// Refuses transposed windows loudly: a checkpoint trained with `(W_sp, H_sp)` would slice
    /// every spatial attention window across the grain it was trained on.
    pub fn verify_rpe_biases_last(&self, last_row: [f32; 2]) -> Result<()> {
        if !last_row[0].is_finite() || !last_row[1].is_finite() {
            return Err(Error::Config(format!(
                "DAT2 rpe_biases[-1] contains non-finite value: {last_row:?}"
            )));
        }
        let raw_h = f64::from(last_row[0]) + 1.0;
        let raw_w = f64::from(last_row[1]) + 1.0;
        let rh = raw_h.round();
        let rw = raw_w.round();
        if rh < 1.0 || rw < 1.0 || (raw_h - rh).abs() > 1e-3 || (raw_w - rw).abs() > 1e-3 {
            return Err(Error::Config(format!(
                "DAT2 rpe_biases[-1] + 1 ({raw_h}, {raw_w}) is not a valid positive integer window"
            )));
        }
        let observed = (rh as usize, rw as usize);
        if observed != self.split_size {
            if observed == (self.split_size.1, self.split_size.0) {
                return Err(Error::Config(format!(
                    "DAT2 checkpoint window is transposed: rpe_biases[-1] + 1 = {:?}, expected {:?} (shorter side first)",
                    observed, self.split_size
                )));
            }
            return Err(Error::Config(format!(
                "DAT2 checkpoint window mismatch: rpe_biases[-1] + 1 = {:?}, expected {:?}",
                observed, self.split_size
            )));
        }
        Ok(())
    }

    /// Infer [`Dat2Config`] from a `strassen::v1::weights::WeightManifest`.
    pub fn from_manifest(manifest: &WeightManifest) -> Result<Self> {
        let mut shapes = BTreeMap::new();
        for w in &manifest.weights {
            shapes.insert(w.key.clone(), w.shape.as_slice().to_vec());
        }
        Self::from_shapes(&shapes)
    }

    /// Infer [`Dat2Config`] from a [`WeightManifest`] and strictly verify `rpe_biases[-1]`.
    pub fn from_manifest_with_rpe_last(
        manifest: &WeightManifest,
        rpe_biases_last: [f32; 2],
    ) -> Result<Self> {
        let cfg = Self::from_manifest(manifest)?;
        cfg.verify_rpe_biases_last(rpe_biases_last)?;
        Ok(cfg)
    }

    /// Infer [`Dat2Config`] from a tensor key -> shape map (matching `spandrel` `DATArch.load`
    /// and `upscale_models/model.py`).
    ///
    /// Accepts either bare keys (`"conv_first.weight"`) or `"model."`-prefixed keys
    /// (`"model.conv_first.weight"`).
    pub fn from_shapes(shapes: &BTreeMap<String, Vec<usize>>) -> Result<Self> {
        let prefix = if shapes.contains_key("conv_first.weight") {
            ""
        } else if shapes.contains_key(&format!("{COMPONENT_NAME}.conv_first.weight")) {
            "model."
        } else {
            return Err(Error::Config(
                "not a DAT network: checkpoint has no conv_first.weight (DAT2 is the only architecture supported here)"
                    .into(),
            ));
        };

        let get = |key: &str| -> Option<&[usize]> {
            if prefix.is_empty() {
                shapes.get(key).map(Vec::as_slice)
            } else {
                shapes
                    .get(&format!("{prefix}{key}"))
                    .map(Vec::as_slice)
            }
        };
        let require = |key: &str| -> Result<&[usize]> {
            get(key)
                .ok_or_else(|| Error::Config(format!("DAT checkpoint is missing required key {key:?}")))
        };

        let first = require("conv_first.weight")?;
        if first.len() != 4 {
            return Err(Error::Config(format!(
                "DAT conv_first.weight must be 4D [embed_dim, in_chans, 3, 3], got {first:?}"
            )));
        }
        if get("before_RG.1.weight").is_none() {
            return Err(Error::Config(
                "not a DAT network: checkpoint has no before_RG.1.weight".into(),
            ));
        }
        let embed_dim = first[0];
        let in_chans = first[1];

        let mut num_layers = 0usize;
        while get(&format!("layers.{num_layers}.blocks.0.norm1.weight")).is_some() {
            num_layers += 1;
        }
        if num_layers == 0 {
            return Err(Error::Config(
                "DAT checkpoint has zero residual groups (layers.0.blocks.0.norm1.weight missing)"
                    .into(),
            ));
        }

        let mut depth = Vec::with_capacity(num_layers);
        let mut num_heads = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let mut d = 0usize;
            while get(&format!("layers.{i}.blocks.{d}.norm1.weight")).is_some() {
                d += 1;
            }
            depth.push(d);

            let heads = if d >= 2 {
                let temp = require(&format!("layers.{i}.blocks.1.attn.temperature"))?;
                if temp.is_empty() {
                    return Err(Error::Config(format!(
                        "DAT layers.{i}.blocks.1.attn.temperature has empty shape"
                    )));
                }
                temp[0]
            } else {
                let pos3 = require(&format!(
                    "layers.{i}.blocks.0.attn.attns.0.pos.pos3.2.weight"
                ))?;
                if pos3.is_empty() {
                    return Err(Error::Config(format!(
                        "DAT layers.{i}.blocks.0.attn.attns.0.pos.pos3.2.weight has empty shape"
                    )));
                }
                pos3[0] * 2
            };
            num_heads.push(heads);
        }

        let resi_connection = if get("conv_after_body.weight").is_some() {
            ResiConnection::OneConv
        } else if get("conv_after_body.4.weight").is_some() {
            ResiConnection::ThreeConv
        } else {
            return Err(Error::Config(
                "DAT checkpoint has neither conv_after_body.weight (1conv) nor conv_after_body.4.weight (3conv)"
                    .into(),
            ));
        };

        let direct = get("conv_last.weight").is_none();
        let (upsampler, scale, num_feat) = if direct {
            let up = require("upsample.0.weight")?;
            if up.len() != 4 || in_chans == 0 || !up[0].is_multiple_of(in_chans) {
                return Err(Error::Config(format!(
                    "DAT pixelshuffledirect upsample.0.weight has invalid shape {up:?} for in_chans={in_chans}"
                )));
            }
            let ratio = up[0] / in_chans;
            let s = ratio.isqrt();
            if s * s != ratio || s == 0 {
                return Err(Error::Config(format!(
                    "DAT pixelshuffledirect upsample.0.weight out_channels {} is not scale^2 * in_chans ({in_chans})",
                    up[0]
                )));
            }
            (Upsampler::PixelShuffleDirect, s, up[1])
        } else {
            let mut s = 1usize;
            for i in (0..10).step_by(2) {
                let Some(step) = get(&format!("upsample.{i}.weight")) else {
                    break;
                };
                if step.len() != 4 || step[1] == 0 || !step[0].is_multiple_of(step[1]) {
                    return Err(Error::Config(format!(
                        "DAT pixelshuffle upsample.{i}.weight has invalid shape {step:?}"
                    )));
                }
                let ratio = step[0] / step[1];
                let factor = ratio.isqrt();
                if factor * factor != ratio || factor == 0 {
                    return Err(Error::Config(format!(
                        "DAT pixelshuffle upsample.{i}.weight channel ratio {ratio} is not a perfect square"
                    )));
                }
                s = s.checked_mul(factor).ok_or_else(|| {
                    Error::Config("DAT pixelshuffle scale overflow".into())
                })?;
            }
            let nf = if let Some(before) = get("conv_before_upsample.0.weight") {
                if before.len() != 4 {
                    return Err(Error::Config(format!(
                        "DAT conv_before_upsample.0.weight must be 4D, got {before:?}"
                    )));
                }
                before[0]
            } else {
                let last = require("conv_last.weight")?;
                if last.len() != 4 {
                    return Err(Error::Config(format!(
                        "DAT conv_last.weight must be 4D, got {last:?}"
                    )));
                }
                last[1]
            };
            (Upsampler::PixelShuffle, s, nf)
        };

        let fc1 = require("layers.0.blocks.0.ffn.fc1.weight")?;
        if fc1.len() != 2 || embed_dim == 0 {
            return Err(Error::Config(format!(
                "DAT layers.0.blocks.0.ffn.fc1.weight must be 2D, got {fc1:?}"
            )));
        }
        let expansion_factor = (fc1[0] as f64) / (embed_dim as f64);
        let qkv_bias = get("layers.0.blocks.0.attn.qkv.bias").is_some();

        let img_size = match get("layers.0.blocks.2.attn.attn_mask_0") {
            Some(mask) if mask.len() >= 2 => mask[0]
                .checked_mul(mask[1])
                .ok_or_else(|| Error::Config("DAT attn_mask_0 size overflow".into()))?
                .isqrt(),
            _ => 64,
        };

        let split_size = infer_split_size(
            get("layers.0.blocks.0.attn.attns.0.rpe_biases"),
            get("layers.0.blocks.0.attn.attns.0.relative_position_index"),
        )?;

        let cfg = Self {
            img_size,
            in_chans,
            embed_dim,
            num_feat,
            split_size,
            depth,
            num_heads,
            expansion_factor,
            qkv_bias,
            resi_connection,
            upsampler,
            scale,
            img_range: 1.0,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Infer [`Dat2Config`] from shapes AND strictly verify `rpe_biases[-1] + 1 == split_size`.
    pub fn from_shapes_with_rpe_last(
        shapes: &BTreeMap<String, Vec<usize>>,
        rpe_biases_last: [f32; 2],
    ) -> Result<Self> {
        let cfg = Self::from_shapes(shapes)?;
        cfg.verify_rpe_biases_last(rpe_biases_last)?;
        Ok(cfg)
    }

    /// Canonical weight manifest for this configuration (pinned group `upscale_dat2`).
    pub fn canonical_manifest(&self) -> Result<WeightManifest> {
        let specs = self.weight_specs()?;
        let wl = WeightLoader::manifest();
        wl.pinned_group("upscale_dat2", |g| {
            for (key, shape, dtype) in &specs {
                let _ = g.tensor_dtype(key, shape.as_slice(), *dtype)?;
            }
            Ok(())
        })?;
        Ok(wl.finish_manifest())
    }

    /// Declarative list of `(key, shape, dtype)` for every weight tensor belonging to this DAT2
    /// architecture (single source of truth for checkpoint manifest registration and test fixtures).
    pub fn weight_specs(&self) -> Result<Vec<(String, Vec<usize>, strassen::DType)>> {
        use strassen::DType;
        self.validate()?;
        let dim = self.embed_dim;
        let ffn_hidden = self.ffn_hidden_dim();
        let half_ffn = ffn_hidden / 2;
        let half_c = dim / 2;
        let pos_dim = self.pos_dim();
        let ci_mid = dim / 8;
        let si_mid = dim / 16;

        let mut specs = Vec::new();
        let push_conv = |specs: &mut Vec<(String, Vec<usize>, DType)>,
                         name: &str,
                         out_c: usize,
                         in_c_per_g: usize,
                         kh: usize,
                         kw: usize| {
            specs.push((format!("{name}.weight"), vec![out_c, in_c_per_g, kh, kw], DType::F32));
            specs.push((format!("{name}.bias"), vec![out_c], DType::F32));
        };
        let push_ln = |specs: &mut Vec<(String, Vec<usize>, DType)>, name: &str, d: usize| {
            specs.push((format!("{name}.weight"), vec![d], DType::F32));
            specs.push((format!("{name}.bias"), vec![d], DType::F32));
        };
        let push_bn = |specs: &mut Vec<(String, Vec<usize>, DType)>, name: &str, c: usize| {
            specs.push((format!("{name}.weight"), vec![c], DType::F32));
            specs.push((format!("{name}.bias"), vec![c], DType::F32));
            specs.push((format!("{name}.running_mean"), vec![c], DType::F32));
            specs.push((format!("{name}.running_var"), vec![c], DType::F32));
        };
        let push_linear = |specs: &mut Vec<(String, Vec<usize>, DType)>,
                           name: &str,
                           out_f: usize,
                           in_f: usize,
                           bias: bool| {
            specs.push((format!("{name}.weight"), vec![out_f, in_f], DType::F32));
            if bias {
                specs.push((format!("{name}.bias"), vec![out_f], DType::F32));
            }
        };

        // Shallow conv + pre-body LayerNorm
        push_conv(&mut specs, "conv_first", dim, self.in_chans, 3, 3);
        push_ln(&mut specs, "before_RG.1", dim);

        // Residual groups
        for rg in 0..self.num_layers() {
            let heads = self.num_heads[rg];
            for b in 0..self.depth[rg] {
                let p = format!("layers.{rg}.blocks.{b}");
                push_ln(&mut specs, &format!("{p}.norm1"), dim);
                push_linear(&mut specs, &format!("{p}.attn.qkv"), dim * 3, dim, self.qkv_bias);
                push_linear(&mut specs, &format!("{p}.attn.proj"), dim, dim, true);

                if b.is_multiple_of(2) {
                    let branch_heads = heads / 2;
                    for (branch_idx, (h_sp, w_sp)) in [
                        (self.split_size.0, self.split_size.1),
                        (self.split_size.1, self.split_size.0),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let bp = format!("{p}.attn.attns.{branch_idx}");
                        let num_rpe = (2 * h_sp - 1) * (2 * w_sp - 1);
                        let win_n = h_sp * w_sp;
                        push_linear(&mut specs, &format!("{bp}.pos.pos_proj"), pos_dim, 2, true);
                        push_ln(&mut specs, &format!("{bp}.pos.pos1.0"), pos_dim);
                        push_linear(&mut specs, &format!("{bp}.pos.pos1.2"), pos_dim, pos_dim, true);
                        push_ln(&mut specs, &format!("{bp}.pos.pos2.0"), pos_dim);
                        push_linear(&mut specs, &format!("{bp}.pos.pos2.2"), pos_dim, pos_dim, true);
                        push_ln(&mut specs, &format!("{bp}.pos.pos3.0"), pos_dim);
                        push_linear(&mut specs, &format!("{bp}.pos.pos3.2"), branch_heads, pos_dim, true);
                        specs.push((format!("{bp}.rpe_biases"), vec![num_rpe, 2], DType::F32));
                        specs.push((
                            format!("{bp}.relative_position_index"),
                            vec![win_n, win_n],
                            DType::I64,
                        ));
                    }
                } else {
                    specs.push((format!("{p}.attn.temperature"), vec![heads, 1, 1], DType::F32));
                }

                // AIM branch (shared across DSTB and DCTB)
                push_conv(&mut specs, &format!("{p}.attn.dwconv.0"), dim, 1, 3, 3);
                push_bn(&mut specs, &format!("{p}.attn.dwconv.1"), dim);
                push_conv(&mut specs, &format!("{p}.attn.channel_interaction.1"), ci_mid, dim, 1, 1);
                push_bn(&mut specs, &format!("{p}.attn.channel_interaction.2"), ci_mid);
                push_conv(&mut specs, &format!("{p}.attn.channel_interaction.4"), dim, ci_mid, 1, 1);
                push_conv(&mut specs, &format!("{p}.attn.spatial_interaction.0"), si_mid, dim, 1, 1);
                push_bn(&mut specs, &format!("{p}.attn.spatial_interaction.1"), si_mid);
                push_conv(&mut specs, &format!("{p}.attn.spatial_interaction.3"), 1, si_mid, 1, 1);

                // SGFN
                push_ln(&mut specs, &format!("{p}.norm2"), dim);
                push_linear(&mut specs, &format!("{p}.ffn.fc1"), ffn_hidden, dim, true);
                push_ln(&mut specs, &format!("{p}.ffn.sg.norm"), half_ffn);
                push_conv(&mut specs, &format!("{p}.ffn.sg.conv"), half_ffn, 1, 3, 3);
                push_linear(&mut specs, &format!("{p}.ffn.fc2"), dim, half_ffn, true);
            }

            match self.resi_connection {
                ResiConnection::OneConv => {
                    push_conv(&mut specs, &format!("layers.{rg}.conv"), dim, dim, 3, 3)
                }
                ResiConnection::ThreeConv => {
                    let mid = dim / 4;
                    push_conv(&mut specs, &format!("layers.{rg}.conv.0"), mid, dim, 3, 3);
                    push_conv(&mut specs, &format!("layers.{rg}.conv.2"), mid, mid, 1, 1);
                    push_conv(&mut specs, &format!("layers.{rg}.conv.4"), dim, mid, 3, 3);
                }
            }
        }

        // Body tail
        push_ln(&mut specs, "norm", dim);
        match self.resi_connection {
            ResiConnection::OneConv => push_conv(&mut specs, "conv_after_body", dim, dim, 3, 3),
            ResiConnection::ThreeConv => {
                let mid = dim / 4;
                push_conv(&mut specs, "conv_after_body.0", mid, dim, 3, 3);
                push_conv(&mut specs, "conv_after_body.2", mid, mid, 1, 1);
                push_conv(&mut specs, "conv_after_body.4", dim, mid, 3, 3);
            }
        }

        // Upsample head
        let _ = half_c;
        match self.upsampler {
            Upsampler::PixelShuffle => {
                let nf = self.num_feat;
                push_conv(&mut specs, "conv_before_upsample.0", nf, dim, 3, 3);
                if self.scale.is_power_of_two() {
                    let num_stages = self.scale.trailing_zeros() as usize;
                    for k in 0..num_stages {
                        push_conv(&mut specs, &format!("upsample.{}", k * 2), 4 * nf, nf, 3, 3);
                    }
                } else if self.scale == 3 {
                    push_conv(&mut specs, "upsample.0", 9 * nf, nf, 3, 3);
                }
                push_conv(&mut specs, "conv_last", self.in_chans, nf, 3, 3);
            }
            Upsampler::PixelShuffleDirect => {
                let out_c = self.scale * self.scale * self.in_chans;
                push_conv(&mut specs, "upsample.0", out_c, dim, 3, 3);
            }
        }

        Ok(specs)
    }
}

/// Infer `(H_sp, W_sp)` (`H_sp <= W_sp`) from `rpe_biases` shape `[(2h-1)(2w-1), 2]` and
/// `relative_position_index` shape `[h*w, h*w]`.
fn infer_split_size(
    rpe_biases_shape: Option<&[usize]>,
    rel_pos_index_shape: Option<&[usize]>,
) -> Result<(usize, usize)> {
    let (offsets, index) = match (rpe_biases_shape, rel_pos_index_shape) {
        (Some(o), Some(i)) if o.len() == 2 && o[1] == 2 && i.len() == 2 && i[0] == i[1] => (o, i),
        (Some(o), Some(i)) => {
            return Err(Error::Config(format!(
                "DAT rpe_biases ({o:?}) must have shape [M, 2] and relative_position_index ({i:?}) must have square shape [P, P]"
            )));
        }
        _ => {
            return Err(Error::Config(
                "DAT network without rpe_biases and relative_position_index is not supported"
                    .into(),
            ));
        }
    };
    let product = index[0];
    let offsets_len = offsets[0];
    let four_prod_plus_one = product
        .checked_mul(4)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| Error::Config("DAT window size arithmetic overflow".into()))?;
    if four_prod_plus_one < offsets_len || !(four_prod_plus_one - offsets_len).is_multiple_of(2) {
        return Err(Error::Config(format!(
            "DAT window from rpe_biases={offsets:?} and relative_position_index={index:?} is not integral"
        )));
    }
    let total = (four_prod_plus_one - offsets_len) / 2; // h + w
    let total_sq = total
        .checked_mul(total)
        .ok_or_else(|| Error::Config("DAT window discriminant overflow".into()))?;
    let four_prod = product
        .checked_mul(4)
        .ok_or_else(|| Error::Config("DAT window discriminant overflow".into()))?;
    if total_sq < four_prod {
        return Err(Error::Config(format!(
            "DAT window from rpe_biases={offsets:?} and relative_position_index={index:?} has negative discriminant"
        )));
    }
    let disc = total_sq - four_prod;
    let root = disc.isqrt();
    if root * root != disc || total < root || !(total - root).is_multiple_of(2) {
        return Err(Error::Config(format!(
            "DAT window from rpe_biases={offsets:?} and relative_position_index={index:?} is not whole"
        )));
    }
    let h = (total - root) / 2;
    let w = (total + root) / 2;
    if h == 0 || w == 0 || h * w != product || (2 * h - 1) * (2 * w - 1) != offsets_len {
        return Err(Error::Config(format!(
            "DAT window ({h}, {w}) failed consistency check for rpe_biases={offsets:?} and relative_position_index={index:?}"
        )));
    }
    Ok((h, w))
}

/// Structural heuristic identifying a Dual Aggregation Transformer v2 (`upscale-dat2`) component.
pub fn looks_like_upscale_dat2_component(component: &tensorfs::format::Component) -> bool {
    let has = |bare: &str| {
        let prefixed = format!("{COMPONENT_NAME}.{bare}");
        component
            .tensors
            .iter()
            .any(|t| t.key == bare || t.key == prefixed)
    };
    has("conv_first.weight")
        && has("before_RG.1.weight")
        && has("layers.0.blocks.0.norm1.weight")
}

/// Infer [`Dat2Config`] and tensor key prefix (`""` or `"model."`) from a `cozytensors/1` component.
pub fn infer_dat2_config_from_component(
    component: &tensorfs::format::Component,
) -> Result<(Dat2Config, String)> {
    let mut shapes = BTreeMap::new();
    for t in &component.tensors {
        shapes.insert(
            t.key.clone(),
            t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
        );
    }
    let key_prefix = if shapes.contains_key("conv_first.weight") {
        String::new()
    } else if shapes.contains_key("model.conv_first.weight") {
        "model.".to_owned()
    } else {
        return Err(Error::Config(
            "upscale-dat2 component is missing conv_first.weight".into(),
        ));
    };
    let config = Dat2Config::from_shapes(&shapes)?;
    Ok((config, key_prefix))
}
