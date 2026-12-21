//! Alibaba PAI Fun Acc 4-Step PDD Turbo (`alibaba-pai/qwen-image-2.1-fun-acc@0.1.1`),
//! Restore LoRA (`ausboss/restore@0.1.0`), and stacked `Qwen2AdapterStack` domain math for
//! Qwen-Image 2.1.
//!
//! Pure domain rules only — zero `PinnedModule`, zero `StepCtx`, zero hand-rolled safetensors
//! parser, zero `#[cfg(feature = "cuda")]`. Execution binds directly into `strassen::author::Net`
//! named slots (`lora_*` and `pdd_*`) via `runner::Qwen2WeightStore`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::adapter::{
    LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, LoraTensorRole, SafetensorsArchive,
    canonicalize_module_key, f16_bits_to_f32, parse_lora_key,
};
use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use tensorfs::format::Dtype as TensorFsDtype;
use tensorfs::store::Checkpoint;

use crate::{
    PddPlan, QWEN2_FUN_ACC_SIGMAS, QwenImage2Config, QwenImage2Error, Result, read_pdd_plan,
};

/// Default Hub reference for Alibaba PAI's 4-step PDD Turbo overlay.
pub const QWEN2_FUN_ACC_DEFAULT_REF: &str = "alibaba-pai/qwen-image-2.1-fun-acc@0.1.1";

/// Default Hub reference for ausboss's Qwen-Image-2.1 Restore LoRA.
pub const QWEN2_RESTORE_LORA_DEFAULT_REF: &str = "ausboss/restore@0.1.0";

/// Canonical Fun Acc LoRA rank (`64`).
pub const QWEN2_FUN_ACC_LORA_RANK: usize = 64;

/// Canonical number of LoRA sites adapted by Fun Acc on base Qwen-Image 2.1 (`7 + 32 * 7 = 231`).
pub const QWEN2_FUN_ACC_SITE_COUNT: usize = 231;

/// Canonical PDD output projection shape `[out_channels, hidden_dim]` (`PROJ_OUT = (64, 4096)`).
pub const QWEN2_PDD_PROJ_OUT_SHAPE: [usize; 2] = [64, 4096];

/// Canonical tensor key for Fun Acc per-step output heads (`[4, 64, 4096]`).
pub const QWEN2_PDD_HEADS_KEY: &str = "transformer.proj_out.heads";

/// Descriptor for one adaptable linear site in Qwen-Image 2.1 (`model.py::SITES`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen2LoraSiteSpec {
    pub module_path: String,
    pub in_features: usize,
    pub out_features: usize,
}

/// Enumerate all canonical LoRA sites for a [`QwenImage2Config`] (`7 + num_layers * 7` sites;
/// **231** sites for `QwenImage2Config::base_21()`), excluding `proj_out` which PDD replaces per step.
pub fn qwen2_lora_sites(cfg: &QwenImage2Config) -> Vec<Qwen2LoraSiteSpec> {
    let d = cfg.hidden_dim() as usize;
    let ff = cfg.mlp_hidden_dim() as usize;
    let in_c = cfg.packed_in_channels() as usize;
    let ctx_c = cfg.context_in_dim as usize;
    let t_c = cfg.timestep_embed_dim as usize;

    let mut sites = Vec::with_capacity(7 + cfg.num_layers * 7);
    for (path, inf, outf) in [
        ("img_in", in_c, d),
        ("txt_in.in_layer", ctx_c, d),
        ("txt_in.out_layer", d, d),
        ("modulation.1", d, 4 * d),
        ("time_text_embed.timestep_embedder.linear_1", t_c, d),
        ("time_text_embed.timestep_embedder.linear_2", d, d),
        ("norm_out.linear", d, d),
    ] {
        sites.push(Qwen2LoraSiteSpec {
            module_path: path.to_owned(),
            in_features: inf,
            out_features: outf,
        });
    }

    let block_sites: [(&str, usize, usize); 7] = [
        ("attn.to_q", d, d),
        ("attn.to_k", d, d),
        ("attn.to_v", d, d),
        ("attn.to_out.0", d, d),
        ("img_mlp.gate_layer", d, ff),
        ("img_mlp.proj", d, ff),
        ("img_mlp.out", ff, d),
    ];
    for i in 0..cfg.num_layers {
        for (suffix, inf, outf) in block_sites {
            sites.push(Qwen2LoraSiteSpec {
                module_path: format!("transformer_blocks.{i}.{suffix}"),
                in_features: inf,
                out_features: outf,
            });
        }
    }
    sites
}

/// Lookup map from canonical module path to `(in_features, out_features)`.
pub fn qwen2_lora_site_map(cfg: &QwenImage2Config) -> BTreeMap<String, (usize, usize)> {
    qwen2_lora_sites(cfg)
        .into_iter()
        .map(|s| (s.module_path, (s.in_features, s.out_features)))
        .collect()
}

// ============================================================================
// PDD Per-Step Output Heads (`transformer.proj_out.heads`, `[steps, out_c, D]`)
// ============================================================================

/// Per-step output projection weights (`transformer.proj_out.heads`, shape
/// `[steps, out_channels, hidden_dim]`, canonical `[4, 64, 4096]`) for Parallel Decoding Distillation.
#[derive(Debug, Clone, PartialEq)]
pub struct PddOutputHeads {
    pub steps: usize,
    pub out_channels: usize,
    pub hidden_dim: usize,
    weights_f32: Vec<f32>,
}

impl PddOutputHeads {
    pub fn from_f32(
        steps: usize,
        out_channels: usize,
        hidden_dim: usize,
        weights_f32: Vec<f32>,
    ) -> Result<Self> {
        if steps == 0 || out_channels == 0 || hidden_dim == 0 {
            return Err(QwenImage2Error::Pdd(format!(
                "invalid PddOutputHeads dimensions [{steps}, {out_channels}, {hidden_dim}]"
            )));
        }
        let expected = steps
            .checked_mul(out_channels)
            .and_then(|v| v.checked_mul(hidden_dim))
            .ok_or_else(|| QwenImage2Error::Pdd("PddOutputHeads element count overflow".into()))?;
        if weights_f32.len() != expected {
            return Err(QwenImage2Error::Pdd(format!(
                "PddOutputHeads weight len {} != [{steps}, {out_channels}, {hidden_dim}] ({expected})",
                weights_f32.len()
            )));
        }
        if weights_f32.iter().any(|v| !v.is_finite()) {
            return Err(QwenImage2Error::Pdd(
                "PddOutputHeads contains non-finite weights".into(),
            ));
        }
        Ok(Self {
            steps,
            out_channels,
            hidden_dim,
            weights_f32,
        })
    }

    pub fn synthetic(steps: usize, out_channels: usize, hidden_dim: usize, seed: u64) -> Result<Self> {
        let count = steps
            .checked_mul(out_channels)
            .and_then(|v| v.checked_mul(hidden_dim))
            .ok_or_else(|| QwenImage2Error::Pdd("synthetic PddOutputHeads size overflow".into()))?;
        let scale = 1.0 / (hidden_dim.max(1) as f32).sqrt();
        let mut state = seed ^ 0xD6E8_FEB8_6659_FD93;
        let mut vals = Vec::with_capacity(count);
        for _ in 0..count {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let x = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            vals.push(bf16_bits_to_f32(f32_to_bf16_bits(u * scale)));
        }
        Self::from_f32(steps, out_channels, hidden_dim, vals)
    }

    /// Parse `transformer.proj_out.heads` (or `proj_out.heads`) using `strassen::adapter::SafetensorsArchive`.
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self> {
        let archive = SafetensorsArchive::from_bytes(bytes)
            .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;
        let key = if archive.get(QWEN2_PDD_HEADS_KEY).is_some() {
            QWEN2_PDD_HEADS_KEY
        } else if archive.get("proj_out.heads").is_some() {
            "proj_out.heads"
        } else {
            return Err(QwenImage2Error::Pdd(format!(
                "safetensors archive missing required PDD output heads tensor ({QWEN2_PDD_HEADS_KEY:?} or \"proj_out.heads\")"
            )));
        };
        let (shape, values) = archive
            .read_f32(key)
            .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;
        if shape.len() != 3 {
            return Err(QwenImage2Error::Pdd(format!(
                "{key:?}: expected 3D [steps, out_channels, hidden_dim], got shape {shape:?}"
            )));
        }
        Self::from_f32(shape[0], shape[1], shape[2], values)
    }

    pub fn head_slice(&self, step: usize) -> Result<&[f32]> {
        if step >= self.steps {
            return Err(QwenImage2Error::Pdd(format!(
                "PDD step index {step} out of range for {} heads",
                self.steps
            )));
        }
        let stride = self.out_channels * self.hidden_dim;
        Ok(&self.weights_f32[step * stride..(step + 1) * stride])
    }

    pub fn head_bf16_bytes(&self, step: usize) -> Result<Vec<u8>> {
        let slice = self.head_slice(step)?;
        let mut out = Vec::with_capacity(slice.len() * 2);
        for &v in slice {
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        Ok(out)
    }

    /// Host reference projection `F.linear(normed, heads[step]).float()` over `[tokens, hidden_dim]`.
    pub fn project_step_f32(&self, step: usize, normed: &[f32], tokens: usize) -> Result<Vec<f32>> {
        let expected_in = tokens
            .checked_mul(self.hidden_dim)
            .ok_or_else(|| QwenImage2Error::Pdd("PDD input token count overflow".into()))?;
        if normed.len() != expected_in {
            return Err(QwenImage2Error::Pdd(format!(
                "PDD project_step_f32 input len {} != [{tokens}, {}] ({expected_in})",
                normed.len(),
                self.hidden_dim
            )));
        }
        let w = self.head_slice(step)?;
        let mut out = vec![0.0_f32; tokens * self.out_channels];
        for tok in 0..tokens {
            let x_row = &normed[tok * self.hidden_dim..(tok + 1) * self.hidden_dim];
            let y_row = &mut out[tok * self.out_channels..(tok + 1) * self.out_channels];
            for o in 0..self.out_channels {
                let w_row = &w[o * self.hidden_dim..(o + 1) * self.hidden_dim];
                let mut acc = 0.0_f64;
                for i in 0..self.hidden_dim {
                    acc += f64::from(x_row[i]) * f64::from(w_row[i]);
                }
                y_row[o] = acc as f32;
            }
        }
        Ok(out)
    }

    pub(crate) fn content_digest(&self) -> String {
        let mut raw = Vec::with_capacity(24 + self.weights_f32.len() * 4);
        raw.extend_from_slice(&(self.steps as u64).to_le_bytes());
        raw.extend_from_slice(&(self.out_channels as u64).to_le_bytes());
        raw.extend_from_slice(&(self.hidden_dim as u64).to_le_bytes());
        for &v in &self.weights_f32 {
            raw.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        tensorfs::sha256::hex_digest(&raw)
    }
}

// ============================================================================
// Fun Acc 4-Step PDD Overlay (`alibaba-pai/qwen-image-2.1-fun-acc@0.1.1`)
// ============================================================================

/// Complete Alibaba PAI Fun Acc 4-Step PDD Turbo overlay (`pdd_config.json` + 231-site LoRA + heads).
#[derive(Debug, Clone)]
pub struct FunAccPddOverlay {
    pub model_ref: String,
    pub plan: PddPlan,
    pub lora: LoraAdapter,
    pub heads: PddOutputHeads,
}

impl FunAccPddOverlay {
    pub fn new(
        model_ref: impl Into<String>,
        plan: PddPlan,
        lora: LoraAdapter,
        heads: PddOutputHeads,
    ) -> Result<Self> {
        if plan.steps == 0 || plan.sigmas.len() != plan.steps + 1 {
            return Err(QwenImage2Error::Pdd(format!(
                "invalid PddPlan: {} sigmas for {} steps",
                plan.sigmas.len(),
                plan.steps
            )));
        }
        if heads.steps != plan.steps {
            return Err(QwenImage2Error::Pdd(format!(
                "PDD heads step count ({}) != plan steps ({})",
                heads.steps, plan.steps
            )));
        }
        for target in lora.target_modules() {
            if target == "proj_out" {
                return Err(QwenImage2Error::Pdd(
                    "FunAccPddOverlay LoRA must not target \"proj_out\" (replaced per step by proj_out.heads)"
                        .into(),
                ));
            }
        }
        Ok(Self {
            model_ref: model_ref.into(),
            plan,
            lora,
            heads,
        })
    }

    pub fn from_safetensors_and_config(
        name: impl Into<String>,
        safetensors_bytes: &[u8],
        pdd_config_json: &[u8],
        strength: f32,
    ) -> Result<Self> {
        let name = name.into();
        let plan = read_pdd_plan(pdd_config_json)?;
        let heads = PddOutputHeads::from_safetensors_bytes(safetensors_bytes)?;
        let lora = LoraAdapter::from_safetensors_bytes(name, safetensors_bytes, strength)?;
        Self::new(QWEN2_FUN_ACC_DEFAULT_REF, plan, lora, heads)
    }

    pub fn from_checkpoint(ck: &Checkpoint, strength: f32) -> Result<Self> {
        let mut plan = read_pdd_plan_from_checkpoint(ck)?;
        let heads = read_pdd_heads_from_checkpoint(ck)?;
        plan.heads_shape = [heads.steps, heads.out_channels, heads.hidden_dim];
        let lora = load_qwen2_lora_from_checkpoint_inner(ck, "fun_acc_pdd", strength, true)?;
        Self::new(QWEN2_FUN_ACC_DEFAULT_REF, plan, lora, heads)
    }

    pub fn validate_for_config(
        &self,
        cfg: &QwenImage2Config,
        expected_rank: Option<usize>,
    ) -> Result<usize> {
        let expected_out = cfg.packed_out_channels() as usize;
        let expected_d = cfg.hidden_dim() as usize;
        if self.heads.out_channels != expected_out || self.heads.hidden_dim != expected_d {
            return Err(QwenImage2Error::Pdd(format!(
                "PDD heads shape [{}, {}, {}] does not match model proj_out [{expected_out}, {expected_d}]",
                self.heads.steps, self.heads.out_channels, self.heads.hidden_dim
            )));
        }
        let sites = qwen2_lora_sites(cfg);
        for site in &sites {
            let layer = self.lora.get(&site.module_path).ok_or_else(|| {
                QwenImage2Error::Pdd(format!(
                    "Fun Acc overlay missing required LoRA site {:?}",
                    site.module_path
                ))
            })?;
            if let Some(rank) = expected_rank
                && layer.rank != rank
            {
                return Err(QwenImage2Error::Pdd(format!(
                    "Fun Acc site {:?}: got rank {}, expected rank {rank}",
                    site.module_path, layer.rank
                )));
            }
            if layer.in_features != site.in_features || layer.out_features != site.out_features {
                return Err(QwenImage2Error::Pdd(format!(
                    "Fun Acc site {:?}: got [{}, {}], expected [{}, {}]",
                    site.module_path,
                    layer.out_features,
                    layer.in_features,
                    site.out_features,
                    site.in_features
                )));
            }
        }
        Ok(sites.len())
    }

    pub fn synthetic(
        cfg: &QwenImage2Config,
        rank: usize,
        alpha: f32,
        strength: f32,
        seed: u64,
    ) -> Result<Self> {
        let lora = build_synthetic_qwen2_lora("fun_acc_pdd", cfg, rank, alpha, strength, seed)?;
        let out_c = cfg.packed_out_channels() as usize;
        let d = cfg.hidden_dim() as usize;
        let plan = PddPlan {
            steps: 4,
            sigmas: QWEN2_FUN_ACC_SIGMAS.to_vec(),
            heads_shape: [4, out_c, d],
        };
        let heads = PddOutputHeads::synthetic(4, out_c, d, seed ^ 0x517C_C1B7_2722_0A95)?;
        Self::new(QWEN2_FUN_ACC_DEFAULT_REF, plan, lora, heads)
    }
}

pub fn build_synthetic_qwen2_lora(
    name: impl Into<String>,
    cfg: &QwenImage2Config,
    rank: usize,
    alpha: f32,
    strength: f32,
    seed: u64,
) -> Result<LoraAdapter> {
    let sites = qwen2_lora_sites(cfg);
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_f32 = |scale: f32| -> f32 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let x = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        u * scale
    };
    let mut layers = Vec::with_capacity(sites.len());
    for site in sites {
        let a_scale = 0.05 / (site.in_features.max(1) as f32).sqrt();
        let b_scale = 0.05 / (rank.max(1) as f32).sqrt();
        let down: Vec<f32> = (0..rank * site.in_features)
            .map(|_| next_f32(a_scale))
            .collect();
        let up: Vec<f32> = (0..site.out_features * rank)
            .map(|_| next_f32(b_scale))
            .collect();
        layers.push(LoraLayerDelta::new(
            site.module_path,
            site.in_features,
            site.out_features,
            rank,
            alpha,
            down,
            up,
            None,
            LoraFormat::StandardLora,
        )?);
    }
    Ok(LoraAdapter::from_layers(
        name,
        LoraFormat::StandardLora,
        strength,
        layers,
    ))
}

// ============================================================================
// Restore LoRA (`ausboss/restore@0.1.0`) & Unfit Target Warning
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
pub struct PeftLoraConfig {
    pub r: usize,
    pub lora_alpha: Option<f32>,
    pub target_modules: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct RestoreLoraOverlay {
    pub model_ref: String,
    pub adapter: LoraAdapter,
    pub unfit: Vec<String>,
    pub warnings: Vec<String>,
}

impl RestoreLoraOverlay {
    pub fn from_peft_config_and_safetensors(
        name: impl Into<String>,
        model_ref: impl Into<String>,
        peft_config_json: &[u8],
        safetensors_bytes: &[u8],
        cfg: &QwenImage2Config,
        strength: f32,
    ) -> Result<Self> {
        let name = name.into();
        let raw_val: Value = serde_json::from_slice(peft_config_json)?;
        let section_val = raw_val
            .get("transformer")
            .filter(|v| v.is_object())
            .cloned()
            .unwrap_or(raw_val);
        let peft: PeftLoraConfig = serde_json::from_value(section_val)?;
        let lora_alpha = peft.lora_alpha.ok_or_else(|| {
            QwenImage2Error::Config(
                "the LoRA's modules state their own alpha (no single lora_alpha), which this slot doesn't read"
                    .into(),
            )
        })?;
        if peft.r == 0 || !lora_alpha.is_finite() {
            return Err(QwenImage2Error::Config(format!(
                "invalid PEFT LoRA config: r={}, lora_alpha={lora_alpha}",
                peft.r
            )));
        }

        let site_map = qwen2_lora_site_map(cfg);
        let mut unfit = Vec::new();
        let mut matched_sites = BTreeSet::new();
        for target in &peft.target_modules {
            let mut found = false;
            for site_path in site_map.keys() {
                if site_path == target || site_path.ends_with(&format!(".{target}")) {
                    matched_sites.insert(site_path.clone());
                    found = true;
                }
            }
            if !found {
                unfit.push(target.clone());
            }
        }
        if matched_sites.is_empty() {
            let preview: Vec<&str> = peft.target_modules.iter().take(3).map(String::as_str).collect();
            return Err(QwenImage2Error::Config(format!(
                "no module of the LoRA is a Qwen Image 2.1 DiT linear the slot arms ({})",
                preview.join(", ")
            )));
        }

        let raw_adapter = LoraAdapter::from_safetensors_bytes(name.clone(), safetensors_bytes, strength)?;
        let mut filtered_layers = Vec::with_capacity(matched_sites.len());
        for site_path in &matched_sites {
            if let Some(layer) = raw_adapter.get(site_path) {
                let (exp_in, exp_out) = site_map[site_path];
                if layer.in_features != exp_in || layer.out_features != exp_out {
                    return Err(QwenImage2Error::Config(format!(
                        "Restore LoRA site {site_path:?} shape [{}, {}] != expected [{exp_out}, {exp_in}]",
                        layer.out_features, layer.in_features
                    )));
                }
                let mut cloned = layer.clone();
                if cloned.rank == peft.r {
                    cloned.alpha = lora_alpha;
                }
                filtered_layers.push(cloned);
            }
        }
        if filtered_layers.is_empty() {
            return Err(QwenImage2Error::Config(format!(
                "Restore LoRA {name:?} safetensors contained none of the {} matched SITES",
                matched_sites.len()
            )));
        }

        let warnings = build_unfit_warnings(&unfit);
        Ok(Self {
            model_ref: model_ref.into(),
            adapter: LoraAdapter::from_layers(name, raw_adapter.format, strength, filtered_layers),
            unfit,
            warnings,
        })
    }

    pub fn from_adapter_filtered(
        model_ref: impl Into<String>,
        adapter: LoraAdapter,
        cfg: &QwenImage2Config,
    ) -> Result<Self> {
        let site_map = qwen2_lora_site_map(cfg);
        let mut unfit = Vec::new();
        let mut kept = Vec::new();
        for target in adapter.target_modules() {
            let canon = canonicalize_module_key(target);
            if let Some(&(exp_in, exp_out)) = site_map.get(&canon) {
                let layer = adapter.get(&canon).expect("present");
                if layer.in_features != exp_in || layer.out_features != exp_out {
                    return Err(QwenImage2Error::Config(format!(
                        "LoRA site {canon:?} shape [{}, {}] != expected [{exp_out}, {exp_in}]",
                        layer.out_features, layer.in_features
                    )));
                }
                kept.push(layer.clone());
            } else {
                unfit.push(canon);
            }
        }
        if kept.is_empty() {
            return Err(QwenImage2Error::Config(format!(
                "no module of LoRA {:?} matches Qwen Image 2.1 SITES (unfit: {})",
                adapter.name,
                unfit.join(", ")
            )));
        }
        let warnings = build_unfit_warnings(&unfit);
        Ok(Self {
            model_ref: model_ref.into(),
            adapter: LoraAdapter::from_layers(adapter.name, adapter.format, adapter.strength, kept),
            unfit,
            warnings,
        })
    }
}

fn build_unfit_warnings(unfit: &[String]) -> Vec<String> {
    if unfit.is_empty() {
        return Vec::new();
    }
    vec![format!(
        "the LoRA's {} isn't armed: only the linears Turbo adapts are",
        unfit.join(", ")
    )]
}

// ============================================================================
// Simultaneous Stacked Adapter Composition (`turbo_lora` + `restore_lora` + caller)
// ============================================================================

#[derive(Debug, Clone, Default)]
pub struct Qwen2AdapterStack {
    pub turbo_lora: Option<FunAccPddOverlay>,
    pub restore_lora: Option<RestoreLoraOverlay>,
    pub caller_loras: Vec<LoraAdapter>,
}

impl Qwen2AdapterStack {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn with_turbo(mut self, overlay: FunAccPddOverlay) -> Self {
        self.turbo_lora = Some(overlay);
        self
    }

    pub fn set_fun_acc(&mut self, overlay: FunAccPddOverlay) {
        self.turbo_lora = Some(overlay);
    }

    pub fn push_caller_lora(&mut self, adapter: LoraAdapter) {
        self.caller_loras.push(adapter);
    }

    pub fn with_restore(mut self, restore: RestoreLoraOverlay) -> Self {
        self.restore_lora = Some(restore);
        self
    }

    pub fn with_caller_lora(mut self, adapter: LoraAdapter) -> Self {
        self.caller_loras.push(adapter);
        self
    }

    pub fn with_caller_loras(mut self, adapters: impl IntoIterator<Item = LoraAdapter>) -> Self {
        self.caller_loras.extend(adapters);
        self
    }

    pub fn warnings(&self) -> Vec<String> {
        self.restore_lora
            .as_ref()
            .map(|r| r.warnings.clone())
            .unwrap_or_default()
    }

    /// Ordered iterator of active LoRA adapters (`turbo_lora` -> `restore_lora` -> `caller_loras`).
    pub fn ordered_adapters(&self) -> Vec<&LoraAdapter> {
        let mut out = Vec::with_capacity(2 + self.caller_loras.len());
        if let Some(ref turbo) = self.turbo_lora {
            out.push(&turbo.lora);
        }
        if let Some(ref restore) = self.restore_lora {
            out.push(&restore.adapter);
        }
        for caller in &self.caller_loras {
            out.push(caller);
        }
        out
    }

    pub fn compose_lora_set(&self) -> Arc<LoraSet> {
        let mut set = LoraSet::empty();
        for adapter in self.ordered_adapters() {
            set.push(adapter.clone());
        }
        Arc::new(set)
    }

    pub fn pdd_heads(&self) -> Option<&PddOutputHeads> {
        self.turbo_lora.as_ref().map(|t| &t.heads)
    }

    pub fn pdd_plan(&self) -> Option<&PddPlan> {
        self.turbo_lora.as_ref().map(|t| &t.plan)
    }

    pub fn is_empty(&self) -> bool {
        self.turbo_lora.is_none() && self.restore_lora.is_none() && self.caller_loras.is_empty()
    }

    /// Deterministic version digest covering every active adapter's order, targets, strengths,
    /// and PDD output heads (feeds `PrefixCacheKey::adapter_version`).
    pub(crate) fn version_digest(&self) -> String {
        if self.is_empty() {
            return "none".to_owned();
        }
        let mut buf = Vec::new();
        for adapter in self.ordered_adapters() {
            buf.extend_from_slice(adapter.name.as_bytes());
            buf.push(0);
            buf.extend_from_slice(&adapter.strength.to_bits().to_le_bytes());
            for target in adapter.target_modules() {
                if let Some(layer) = adapter.get(target) {
                    buf.extend_from_slice(target.as_bytes());
                    buf.push(0);
                    buf.extend_from_slice(&(layer.rank as u64).to_le_bytes());
                    buf.extend_from_slice(&layer.alpha.to_bits().to_le_bytes());
                    for &v in &layer.down {
                        buf.extend_from_slice(&v.to_bits().to_le_bytes());
                    }
                    for &v in &layer.up {
                        buf.extend_from_slice(&v.to_bits().to_le_bytes());
                    }
                    for &v in layer.dora_magnitude.iter().flatten() {
                        buf.extend_from_slice(&v.to_bits().to_le_bytes());
                    }
                }
            }
        }
        if let Some(heads) = self.pdd_heads() {
            buf.extend_from_slice(b"pdd:");
            buf.extend_from_slice(heads.content_digest().as_bytes());
        }
        tensorfs::sha256::hex_digest(&buf)
    }
}

// ============================================================================
// TensorFS Checkpoint LoRA & Composed View Loaders
// ============================================================================

pub fn load_qwen2_lora_from_checkpoint(
    ck: &Checkpoint,
    name: impl Into<String>,
    strength: f32,
) -> Result<LoraAdapter> {
    load_qwen2_lora_from_checkpoint_inner(ck, name, strength, false)
}

#[derive(Debug, Deserialize)]
struct ComposedAdapterGraph {
    #[serde(default)]
    layers: Vec<ComposedAdapterLayer>,
    #[serde(default)]
    adapters: Vec<ComposedAdapterRef>,
}

#[derive(Debug, Deserialize)]
struct ComposedAdapterLayer {
    component: String,
    target: String,
    adapter: String,
    rank: usize,
    alpha: f64,
    strength: f64,
    #[serde(default)]
    dora: bool,
    #[serde(default)]
    kron: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct ComposedAdapterRef {
    #[serde(rename = "ref", default)]
    reference: String,
    #[serde(default)]
    scale: f64,
    #[serde(default)]
    component: String,
    #[serde(default)]
    pdd: bool,
}

pub fn load_composed_view_adapters(ck: &Checkpoint) -> Result<Qwen2AdapterStack> {
    let comp = ck.component("transformer").map_err(|e| {
        QwenImage2Error::Pdd(format!(
            "composed adapter view missing required `transformer` component: {e}"
        ))
    })?;
    let graph_bytes = ck
        .asset("transformer", strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET)
        .map_err(|e| {
            QwenImage2Error::Pdd(format!(
                "composed adapter view missing `transformer/{}`: {e}",
                strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET
            ))
        })?;
    let graph: ComposedAdapterGraph = serde_json::from_slice(&graph_bytes).map_err(|e| {
        QwenImage2Error::Pdd(format!("invalid `model_adapters.json` in composed view: {e}"))
    })?;

    let has_pdd_heads = comp
        .tensors
        .iter()
        .any(|t| t.key == "proj_out.heads" || t.key == QWEN2_PDD_HEADS_KEY);
    let has_pdd_config = comp.assets.contains_key("pdd_config.json")
        || comp.assets.contains_key("transformer/pdd_config.json");
    let has_pdd_overlay = has_pdd_heads || has_pdd_config;

    let mut layers_by_alias: BTreeMap<String, Vec<&ComposedAdapterLayer>> = BTreeMap::new();
    for layer in &graph.layers {
        if layer.component != "transformer" {
            continue;
        }
        if layer.kron.is_some() {
            return Err(QwenImage2Error::Pdd(format!(
                "Qwen-Image 2.1 composed view layer {:?} ({}) uses LoKr which is not supported by QwenImage2Pipeline",
                layer.target, layer.adapter
            )));
        }
        layers_by_alias
            .entry(layer.adapter.clone())
            .or_default()
            .push(layer);
    }

    let tensor_meta: BTreeMap<&str, &tensorfs::format::Tensor> = comp
        .tensors
        .iter()
        .map(|t| (t.key.as_str(), t))
        .collect();

    let mut ordered_aliases: Vec<(String, String, bool, f32)> = Vec::new();
    for (idx, ad) in graph.adapters.iter().enumerate() {
        if !ad.component.is_empty() && ad.component != "transformer" {
            continue;
        }
        let alias = format!("adapter_{idx}");
        if layers_by_alias.contains_key(&alias) {
            ordered_aliases.push((alias, ad.reference.clone(), ad.pdd, ad.scale as f32));
        }
    }
    for alias in layers_by_alias.keys() {
        if !ordered_aliases.iter().any(|(a, _, _, _)| a == alias) {
            let strength = layers_by_alias[alias]
                .first()
                .map_or(1.0, |l| l.strength as f32);
            ordered_aliases.push((alias.clone(), alias.clone(), false, strength));
        }
    }

    let mut pdd_alias: Option<String> = ordered_aliases
        .iter()
        .find(|(_, _, is_pdd, _)| *is_pdd)
        .map(|(alias, _, _, _)| alias.clone());
    if has_pdd_overlay && pdd_alias.is_none() {
        let candidates: Vec<&str> = ordered_aliases
            .iter()
            .filter(|(alias, _, _, _)| {
                layers_by_alias
                    .get(alias)
                    .is_some_and(|ls| !ls.iter().any(|l| l.target == "proj_out"))
            })
            .map(|(alias, _, _, _)| alias.as_str())
            .collect();
        if candidates.len() == 1 {
            pdd_alias = Some(candidates[0].to_owned());
        }
    }

    let mut stack = Qwen2AdapterStack::empty();
    for (alias, reference, _, fallback_strength) in ordered_aliases {
        let is_pdd = pdd_alias.as_deref() == Some(alias.as_str());
        let Some(entries) = layers_by_alias.get(&alias) else {
            continue;
        };
        let strength = entries
            .first()
            .map_or(fallback_strength, |l| l.strength as f32);
        if !strength.is_finite() {
            return Err(QwenImage2Error::Pdd(format!(
                "composed adapter {alias:?} has non-finite strength {strength}"
            )));
        }
        let mut layer_deltas = Vec::with_capacity(entries.len());
        let mut adapter_format = LoraFormat::StandardLora;
        for entry in entries {
            if is_pdd && entry.target == "proj_out" {
                continue;
            }
            let a_key = format!("{}.lora_A.{alias}.weight", entry.target);
            let b_key = format!("{}.lora_B.{alias}.weight", entry.target);
            let a_t = tensor_meta.get(a_key.as_str()).ok_or_else(|| {
                QwenImage2Error::Pdd(format!("composed view missing grafted tensor {a_key:?}"))
            })?;
            let b_t = tensor_meta.get(b_key.as_str()).ok_or_else(|| {
                QwenImage2Error::Pdd(format!("composed view missing grafted tensor {b_key:?}"))
            })?;
            let a_raw = ck.read("transformer", &a_key).map_err(|e| {
                QwenImage2Error::Pdd(format!("read composed tensor {a_key:?}: {e}"))
            })?;
            let b_raw = ck.read("transformer", &b_key).map_err(|e| {
                QwenImage2Error::Pdd(format!("read composed tensor {b_key:?}: {e}"))
            })?;
            let (a_shape, a_vals) =
                decode_checkpoint_tensor_f32(&a_key, &a_t.dtype, &a_t.shape, &a_raw)?;
            let (b_shape, b_vals) =
                decode_checkpoint_tensor_f32(&b_key, &b_t.dtype, &b_t.shape, &b_raw)?;
            if a_shape.len() != 2 || b_shape.len() != 2 {
                return Err(QwenImage2Error::Pdd(format!(
                    "composed LoRA target {:?} ({alias}): expected 2D A/B shapes, got {a_shape:?} and {b_shape:?}",
                    entry.target
                )));
            }
            let (rank, in_features, out_features) = (a_shape[0], a_shape[1], b_shape[0]);
            if b_shape[1] != rank || (entry.rank > 0 && entry.rank != rank) {
                return Err(QwenImage2Error::Pdd(format!(
                    "composed LoRA target {:?} ({alias}): rank mismatch A={a_shape:?} B={b_shape:?} declared={}",
                    entry.target, entry.rank
                )));
            }
            let dora_mag = if entry.dora {
                let m_key = format!("{}.lora_magnitude_vector.{alias}.weight", entry.target);
                let m_t = tensor_meta.get(m_key.as_str()).ok_or_else(|| {
                    QwenImage2Error::Pdd(format!(
                        "composed DoRA view missing magnitude tensor {m_key:?}"
                    ))
                })?;
                let m_raw = ck.read("transformer", &m_key).map_err(|e| {
                    QwenImage2Error::Pdd(format!("read composed DoRA tensor {m_key:?}: {e}"))
                })?;
                let (_, m_vals) =
                    decode_checkpoint_tensor_f32(&m_key, &m_t.dtype, &m_t.shape, &m_raw)?;
                adapter_format = LoraFormat::Dora;
                Some(m_vals)
            } else {
                None
            };
            let layer_fmt = if dora_mag.is_some() {
                LoraFormat::Dora
            } else {
                LoraFormat::StandardLora
            };
            let delta = LoraLayerDelta::new(
                entry.target.clone(),
                in_features,
                out_features,
                rank,
                entry.alpha as f32,
                a_vals,
                b_vals,
                dora_mag,
                layer_fmt,
            )
            .map_err(|e| {
                QwenImage2Error::Pdd(format!(
                    "composed LoRA target {:?} ({alias}): {e}",
                    entry.target
                ))
            })?;
            layer_deltas.push(delta);
        }

        let adapter_name = if reference.is_empty() {
            format!("composed:{alias}")
        } else {
            format!("composed:{alias}:{reference}")
        };
        let lora = LoraAdapter::from_layers(adapter_name, adapter_format, strength, layer_deltas);
        if is_pdd {
            let mut plan = read_pdd_plan_from_checkpoint(ck)?;
            let heads = read_pdd_heads_from_checkpoint(ck)?;
            plan.heads_shape = [heads.steps, heads.out_channels, heads.hidden_dim];
            let overlay = FunAccPddOverlay::new(
                if reference.is_empty() {
                    QWEN2_FUN_ACC_DEFAULT_REF.to_owned()
                } else {
                    reference
                },
                plan,
                lora,
                heads,
            )?;
            stack.set_fun_acc(overlay);
        } else {
            stack.push_caller_lora(lora);
        }
    }

    if has_pdd_overlay && stack.turbo_lora.is_none() {
        return Err(QwenImage2Error::Pdd(
            "composed view carries PDD overlay markers (`proj_out.heads` / `pdd_config.json`) but no matching PDD LoRA adapter could be resolved"
                .into(),
        ));
    }

    Ok(stack)
}

fn read_pdd_heads_from_checkpoint(ck: &Checkpoint) -> Result<PddOutputHeads> {
    let comp = ck.component("transformer").map_err(|e| {
        QwenImage2Error::Pdd(format!(
            "Fun Acc PDD checkpoint missing required `transformer` component: {e}"
        ))
    })?;
    let heads_tensor = comp
        .tensors
        .iter()
        .find(|t| t.key == "proj_out.heads" || t.key == QWEN2_PDD_HEADS_KEY)
        .ok_or_else(|| {
            QwenImage2Error::Pdd(format!(
                "Fun Acc PDD checkpoint `transformer` component missing required PDD heads tensor ({QWEN2_PDD_HEADS_KEY:?} or \"proj_out.heads\")"
            ))
        })?;
    let raw_heads = ck.read("transformer", &heads_tensor.key).map_err(|e| {
        QwenImage2Error::Pdd(format!("read PDD heads {:?}: {e}", heads_tensor.key))
    })?;
    let (heads_shape, heads_vals) = decode_checkpoint_tensor_f32(
        &heads_tensor.key,
        &heads_tensor.dtype,
        &heads_tensor.shape,
        &raw_heads,
    )?;
    if heads_shape.len() != 3 {
        return Err(QwenImage2Error::Pdd(format!(
            "{:?}: expected 3D [steps, out_channels, hidden_dim], got shape {heads_shape:?}",
            heads_tensor.key
        )));
    }
    PddOutputHeads::from_f32(heads_shape[0], heads_shape[1], heads_shape[2], heads_vals)
}

fn read_pdd_plan_from_checkpoint(ck: &Checkpoint) -> Result<PddPlan> {
    for candidate in ["pdd_config.json", "transformer/pdd_config.json"] {
        if let Ok(raw) = ck.asset("transformer", candidate) {
            return read_pdd_plan(&raw);
        }
    }
    for comp in ck.components() {
        for candidate in ["pdd_config.json", "transformer/pdd_config.json"] {
            if comp.assets.contains_key(candidate) {
                let raw = ck.asset(&comp.name, candidate).map_err(|e| {
                    QwenImage2Error::Pdd(format!("read asset `{}/{candidate}`: {e}", comp.name))
                })?;
                return read_pdd_plan(&raw);
            }
        }
    }
    Err(QwenImage2Error::Pdd(
        "Fun Acc PDD checkpoint missing required asset `transformer/pdd_config.json`".into(),
    ))
}

fn load_qwen2_lora_from_checkpoint_inner(
    ck: &Checkpoint,
    name: impl Into<String>,
    strength: f32,
    exclude_proj_out: bool,
) -> Result<LoraAdapter> {
    let name = name.into();
    if !strength.is_finite() {
        return Err(QwenImage2Error::Pdd(format!(
            "Qwen-Image 2.1 LoRA {name:?}: non-finite strength {strength}"
        )));
    }
    let comp = ck.component("transformer").map_err(|e| {
        QwenImage2Error::Pdd(format!(
            "Qwen-Image 2.1 LoRA {name:?} missing required `transformer` component: {e}"
        ))
    })?;
    let raw_cfg: Value = serde_json::from_slice(&tensorfs::format::config_json(&comp.config))
        .unwrap_or_else(|_| Value::Object(Default::default()));
    let cfg_section = raw_cfg
        .get("transformer")
        .filter(|v| v.is_object())
        .unwrap_or(&raw_cfg);
    let config_r = match cfg_section.get("r").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    QwenImage2Error::Config(format!(
                        "Qwen-Image 2.1 LoRA {name:?}: invalid config `r`: {v}"
                    ))
                })?,
        ),
    };
    let config_alpha = match cfg_section.get("lora_alpha").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(
            v.as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite())
                .ok_or_else(|| {
                    QwenImage2Error::Config(format!(
                        "Qwen-Image 2.1 LoRA {name:?}: invalid config `lora_alpha`: {v}"
                    ))
                })?,
        ),
    };

    struct Partial {
        down: Option<(Vec<usize>, Vec<f32>)>,
        up: Option<(Vec<usize>, Vec<f32>)>,
        alpha: Option<f32>,
        dora_magnitude: Option<Vec<f32>>,
        format: LoraFormat,
    }

    let mut partials: BTreeMap<String, Partial> = BTreeMap::new();
    let mut adapter_format = LoraFormat::StandardLora;

    for t in &comp.tensors {
        if t.key == "proj_out.heads" || t.key == QWEN2_PDD_HEADS_KEY {
            continue;
        }
        let Some(parsed) = parse_lora_key(&t.key) else {
            continue;
        };
        if exclude_proj_out && parsed.target_module == "proj_out" {
            continue;
        }
        let raw = ck.read("transformer", &t.key).map_err(|e| {
            QwenImage2Error::Pdd(format!("read LoRA tensor {:?}: {e}", t.key))
        })?;
        let (shape, vals) = decode_checkpoint_tensor_f32(&t.key, &t.dtype, &t.shape, &raw)?;
        adapter_format = parsed.format;
        let entry = partials.entry(parsed.target_module).or_insert(Partial {
            down: None,
            up: None,
            alpha: None,
            dora_magnitude: None,
            format: parsed.format,
        });
        match parsed.role {
            LoraTensorRole::Down => entry.down = Some((shape, vals)),
            LoraTensorRole::Up => entry.up = Some((shape, vals)),
            LoraTensorRole::Alpha if vals.len() == 1 => entry.alpha = Some(vals[0]),
            LoraTensorRole::DoraMagnitude => {
                entry.dora_magnitude = Some(vals);
                entry.format = LoraFormat::Dora;
                adapter_format = LoraFormat::Dora;
            }
            _ => {}
        }
    }

    if partials.is_empty() {
        return Err(QwenImage2Error::Pdd(format!(
            "Qwen-Image 2.1 LoRA {name:?}: `transformer` component has no LoRA factor pairs"
        )));
    }

    let mut layers = Vec::with_capacity(partials.len());
    for (target, p) in partials {
        let (down_shape, down) = p.down.ok_or_else(|| {
            QwenImage2Error::Pdd(format!(
                "Qwen-Image 2.1 LoRA {name:?} site {target:?} is missing lora_A factor"
            ))
        })?;
        let (up_shape, up) = p.up.ok_or_else(|| {
            QwenImage2Error::Pdd(format!(
                "Qwen-Image 2.1 LoRA {name:?} site {target:?} is missing lora_B factor"
            ))
        })?;
        if down_shape.len() != 2 || up_shape.len() != 2 || down_shape[0] != up_shape[1] {
            return Err(QwenImage2Error::Pdd(format!(
                "Qwen-Image 2.1 LoRA {name:?} site {target:?} has invalid factor shapes down={down_shape:?} up={up_shape:?}"
            )));
        }
        let (rank, in_features, out_features) = (down_shape[0], down_shape[1], up_shape[0]);
        if let Some(expected_r) = config_r
            && rank != expected_r
        {
            return Err(QwenImage2Error::Pdd(format!(
                "Qwen-Image 2.1 LoRA {name:?} site {target:?} rank {rank} disagrees with config r={expected_r}"
            )));
        }
        let alpha = p.alpha.or(config_alpha).unwrap_or(rank as f32);
        layers.push(LoraLayerDelta::new(
            target,
            in_features,
            out_features,
            rank,
            alpha,
            down,
            up,
            p.dora_magnitude,
            p.format,
        )?);
    }

    Ok(LoraAdapter::from_layers(name, adapter_format, strength, layers))
}

fn decode_checkpoint_tensor_f32(
    key: &str,
    dtype: &TensorFsDtype,
    shape: &[u64],
    raw: &[u8],
) -> Result<(Vec<usize>, Vec<f32>)> {
    let usize_shape: Vec<usize> = shape
        .iter()
        .map(|&d| {
            usize::try_from(d)
                .map_err(|_| QwenImage2Error::Pdd(format!("tensor {key:?} shape dim overflow")))
        })
        .collect::<Result<Vec<_>>>()?;
    let vals: Vec<f32> = match dtype {
        TensorFsDtype::F32 if raw.len().is_multiple_of(4) => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        TensorFsDtype::BF16 if raw.len().is_multiple_of(2) => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect(),
        TensorFsDtype::F16 if raw.len().is_multiple_of(2) => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16_bits_to_f32(u16::from_le_bytes(b)))
            .collect(),
        other => {
            return Err(QwenImage2Error::Pdd(format!(
                "tensor {key:?}: unsupported dtype {other:?} or misaligned byte length {}",
                raw.len()
            )));
        }
    };
    let expected: usize = usize_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| QwenImage2Error::Pdd(format!("tensor {key:?} shape overflow")))?;
    if vals.len() != expected {
        return Err(QwenImage2Error::Pdd(format!(
            "tensor {key:?}: decoded {} elements != shape {usize_shape:?} ({expected})",
            vals.len()
        )));
    }
    Ok((usize_shape, vals))
}

#[cfg(test)]
mod tests {
    use strassen::{DType, SmArch};
    use strassen::author::{
        MemoryWeightResolver, Net, decode_f32_slice, encode_f32_slice,
    };
    use strassen::exec::{
        CudaExecBackend, ExecBackend, HardwareBudget, OomStepDownRunner, TensorDesc,
        compile_plan_ladder,
    };
    use strassen_components::fixture::f32_to_bf16_bytes as bf16_bytes;

    use super::*;
    use crate::{QwenImage2Model, QwenImage2Variant};

    fn tiny_cfg() -> QwenImage2Config {
        QwenImage2Config {
            variant: QwenImage2Variant::Custom,
            patch_size: 1,
            in_channels: 8,
            out_channels: 8,
            num_layers: 2,
            num_attention_heads: 2,
            attention_head_dim: 16,
            context_in_dim: 32,
            timestep_embed_dim: 16,
            mlp_ratio: 2,
            axes_dims_rope: [4, 6, 6],
            eps: 1e-6,
            causal_condition: true,
        }
    }

    fn build_safetensors(tensors: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for &(name, dtype, shape, raw) in tensors {
            let start = payload.len();
            payload.extend_from_slice(raw);
            let end = payload.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn fun_acc_231_sites_match_base_21_manifest_and_exclude_proj_out() {
        let cfg = QwenImage2Config::base_21();
        let sites = qwen2_lora_sites(&cfg);
        assert_eq!(sites.len(), QWEN2_FUN_ACC_SITE_COUNT);
        assert_eq!(sites.len(), 231);
        assert!(!sites.iter().any(|s| s.module_path == "proj_out"));

        let manifest = QwenImage2Model::base_21().manifest();
        let weight_shapes: BTreeMap<String, Vec<usize>> = manifest
            .weights
            .iter()
            .map(|w| (w.key.clone(), w.shape.as_slice().to_vec()))
            .collect();
        for site in &sites {
            let key = format!("{}.weight", site.module_path);
            let shape = weight_shapes
                .get(&key)
                .unwrap_or_else(|| panic!("site {key:?} missing from QwenImage2Model manifest"));
            assert_eq!(
                shape,
                &vec![site.out_features, site.in_features],
                "shape mismatch on {key}"
            );
        }
    }

    #[test]
    fn pdd_heads_per_step_selection_and_f32_euler_update_are_exact() {
        let (steps, out_c, d) = (4usize, 4usize, 8usize);
        let mut weights = vec![0.0_f32; steps * out_c * d];
        for s in 0..steps {
            for o in 0..out_c {
                weights[(s * out_c + o) * d + o] = (s + 1) as f32;
            }
        }
        let heads = PddOutputHeads::from_f32(steps, out_c, d, weights).unwrap();

        let raw_bf16 = bf16_bytes(&heads.weights_f32);
        let st = build_safetensors(&[(QWEN2_PDD_HEADS_KEY, "BF16", &[steps, out_c, d], &raw_bf16)]);
        assert_eq!(PddOutputHeads::from_safetensors_bytes(&st).unwrap(), heads);

        // Execute per-step PDD heads through `strassen::author::Net` + `CudaExecBackend`!
        let mut resolver = MemoryWeightResolver::new();
        let mut backend = CudaExecBackend::new(strassen::Engine::cpu(SmArch::Sm89));
        for s in 0..steps {
            let key = format!("pdd_head.{s}.weight");
            resolver.insert_bf16("pdd", &key, vec![out_c, d]).unwrap();
            backend.insert_weight_bytes("pdd", &key, heads.head_bf16_bytes(s).unwrap());
        }

        let normed_vals = vec![
            1.0_f32, 2.0, -3.0, 0.5, 9.0, 9.0, 9.0, 9.0,
            -1.0, 0.25, 4.0, -2.0, 7.0, 7.0, 7.0, 7.0,
        ];
        let normed_bytes = encode_f32_slice(&normed_vals, DType::Bf16).unwrap();
        let mut latents_f32 = vec![1.0001_f32, 2.0002, 3.0003, 4.0004, -1.0001, -2.0002, 0.0003, 0.5005];
        let mut ref_lat = latents_f32.clone();
        let budget = HardwareBudget {
            usable_vram_bytes: 64 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps,
            block_compute_ms_hint: 5.0,
        };

        for (step, win) in QWEN2_FUN_ACC_SIGMAS.windows(2).enumerate() {
            let dt = (win[1] - win[0]) as f32;
            let graph = Net::record(
                &[("normed", TensorDesc::contiguous(vec![2, d], DType::Bf16))],
                &resolver,
                |net, ins| net.slot("pdd")?.linear(&format!("pdd_head.{step}"), ins[0], out_c),
            )
            .unwrap();
            let ladder = compile_plan_ladder(&graph, backend.target(), &budget).unwrap();
            let mut inputs = BTreeMap::new();
            inputs.insert(graph.inputs[0], normed_bytes.clone());
            let (out, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs).unwrap();
            assert_eq!(out.allocations_during_run, 0);
            let pred_f32 = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::Bf16).unwrap();
            let pred_ref = heads.project_step_f32(step, &normed_vals, 2).unwrap();
            for (a, b) in pred_f32.iter().zip(pred_ref.iter()) {
                assert!((a - b).abs() < 1e-2, "step {step}: {a} vs {b}");
            }
            for (x, v) in latents_f32.iter_mut().zip(pred_f32.iter()) {
                *x += dt * *v;
            }
            for (x, v) in ref_lat.iter_mut().zip(pred_ref.iter()) {
                *x += dt * *v;
            }
        }
        for (a, b) in latents_f32.iter().zip(ref_lat.iter()) {
            assert!((a - b).abs() < 1e-2, "F32 Euler drift: {a} vs {b}");
        }
        assert!(heads.head_slice(4).is_err());
    }

    #[test]
    fn restore_lora_warns_on_unfit_proj_out_and_stacks_with_fun_acc_and_caller() {
        let cfg = tiny_cfg();
        let d = cfg.hidden_dim() as usize;
        let out_c = cfg.packed_out_channels() as usize;
        let r = 4usize;

        let fun_acc = FunAccPddOverlay::synthetic(&cfg, r, r as f32, 1.0, 11).unwrap();
        assert_eq!(fun_acc.validate_for_config(&cfg, Some(r)).unwrap(), 21);

        let peft_cfg = serde_json::json!({
            "r": 2,
            "lora_alpha": 4.0,
            "target_modules": ["to_q", "proj_out"]
        });
        let a_q = bf16_bytes(&vec![0.1_f32; 2 * d]);
        let b_q = bf16_bytes(&vec![0.2_f32; d * 2]);
        let a_out = bf16_bytes(&vec![0.1_f32; 2 * d]);
        let b_out = bf16_bytes(&vec![0.2_f32; out_c * 2]);
        let st = build_safetensors(&[
            ("transformer.transformer_blocks.0.attn.to_q.lora_A.weight", "BF16", &[2, d], &a_q),
            ("transformer.transformer_blocks.0.attn.to_q.lora_B.weight", "BF16", &[d, 2], &b_q),
            ("transformer.transformer_blocks.1.attn.to_q.lora_A.weight", "BF16", &[2, d], &a_q),
            ("transformer.transformer_blocks.1.attn.to_q.lora_B.weight", "BF16", &[d, 2], &b_q),
            ("transformer.proj_out.lora_A.weight", "BF16", &[2, d], &a_out),
            ("transformer.proj_out.lora_B.weight", "BF16", &[out_c, 2], &b_out),
        ]);
        let restore = RestoreLoraOverlay::from_peft_config_and_safetensors(
            "restore",
            QWEN2_RESTORE_LORA_DEFAULT_REF,
            &serde_json::to_vec(&peft_cfg).unwrap(),
            &st,
            &cfg,
            1.0,
        )
        .unwrap();
        assert_eq!(restore.unfit, vec!["proj_out".to_owned()]);
        assert_eq!(restore.warnings.len(), 1);
        assert!(restore.warnings[0].contains("proj_out"));
        assert!(restore.adapter.get("proj_out").is_none());
        assert_eq!(restore.adapter.len(), 2);
        assert_eq!(
            restore.adapter.get("transformer_blocks.0.attn.to_q").unwrap().alpha,
            4.0
        );

        let wrapped_cfg = serde_json::json!({ "transformer": peft_cfg });
        let restore_wrapped = RestoreLoraOverlay::from_peft_config_and_safetensors(
            "restore",
            QWEN2_RESTORE_LORA_DEFAULT_REF,
            &serde_json::to_vec(&wrapped_cfg).unwrap(),
            &st,
            &cfg,
            1.0,
        )
        .unwrap();
        assert_eq!(restore_wrapped.unfit, restore.unfit);
        assert_eq!(restore_wrapped.adapter.len(), restore.adapter.len());

        let bad_peft = serde_json::json!({ "r": 2, "target_modules": ["to_q"] });
        assert!(
            RestoreLoraOverlay::from_peft_config_and_safetensors(
                "restore",
                QWEN2_RESTORE_LORA_DEFAULT_REF,
                &serde_json::to_vec(&bad_peft).unwrap(),
                &st,
                &cfg,
                1.0,
            )
            .is_err()
        );

        let caller = LoraAdapter::from_layers(
            "caller_style",
            LoraFormat::StandardLora,
            0.5,
            vec![
                LoraLayerDelta::new(
                    "transformer_blocks.0.attn.to_q",
                    d,
                    d,
                    2,
                    2.0,
                    vec![0.3_f32; 2 * d],
                    vec![0.4_f32; d * 2],
                    None,
                    LoraFormat::StandardLora,
                )
                .unwrap(),
            ],
        );

        let stack = Qwen2AdapterStack::empty()
            .with_turbo(fun_acc)
            .with_restore(restore)
            .with_caller_lora(caller);
        assert_eq!(stack.warnings().len(), 1);
        let lora_set = stack.compose_lora_set();
        assert_eq!(lora_set.len(), 3);
        let q0_deltas = lora_set.deltas_for("transformer_blocks.0.attn.to_q");
        assert_eq!(q0_deltas.len(), 3);
        assert_eq!(q0_deltas[0].adapter_name, "fun_acc_pdd");
        assert_eq!(q0_deltas[1].adapter_name, "restore");
        assert_eq!(q0_deltas[2].adapter_name, "caller_style");
        assert!((q0_deltas[1].effective_scale - 2.0).abs() < 1e-6);
        assert!((q0_deltas[2].effective_scale - 0.5).abs() < 1e-6);
        assert!(lora_set.deltas_for("proj_out").is_empty());
    }

    #[test]
    fn fun_acc_pdd_overlay_from_checkpoint_loads_plan_heads_config_alpha_and_excludes_proj_out() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfDtype, Header, Location, Metadata,
            Tensor as TfTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let (steps, out_c, d, r) = (4usize, 8usize, 32usize, 4usize);
        let heads_vals: Vec<f32> = (0..steps * out_c * d)
            .map(|i| bf16_bits_to_f32(f32_to_bf16_bits(((i % 13) as f32 - 6.0) * 0.05)))
            .collect();
        let a_q_vals = vec![0.25_f32; r * d];
        let b_q_vals = vec![-0.5_f32; d * r];
        let a_proj_vals = vec![0.125_f32; r * d];
        let b_proj_vals = vec![0.125_f32; out_c * r];

        let mut chunk = Vec::new();
        let mut push_bf16 = |vals: &[f32]| -> (u64, u64) {
            let rem = chunk.len() % 4096;
            if rem != 0 {
                chunk.resize(chunk.len() + (4096 - rem), 0);
            }
            let off = chunk.len() as u64;
            let raw = bf16_bytes(vals);
            chunk.extend_from_slice(&raw);
            (off, raw.len() as u64)
        };
        let (h_off, h_len) = push_bf16(&heads_vals);
        let (aq_off, aq_len) = push_bf16(&a_q_vals);
        let (bq_off, bq_len) = push_bf16(&b_q_vals);
        let (ap_off, ap_len) = push_bf16(&a_proj_vals);
        let (bp_off, bp_len) = push_bf16(&b_proj_vals);

        let chunk_obj = store.put_bytes(&chunk).unwrap();
        let pdd_cfg_json = serde_json::json!({
            "pdd_num_steps": 4,
            "pdd_block_size": 1,
            "pdd_sigmas": [1.0, 0.9, 0.7, 0.4, 0.0],
        });
        let pdd_asset_obj = store
            .put_bytes(&serde_json::to_vec(&pdd_cfg_json).unwrap())
            .unwrap();

        let mut comp_cfg = Config::new();
        comp_cfg.insert("r".into(), serde_json::json!(r));
        comp_cfg.insert("lora_alpha".into(), serde_json::json!(8.0));

        let mut assets = BTreeMap::new();
        assets.insert("pdd_config.json".into(), pdd_asset_obj);

        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("qwenimage21.lora", "1", "FunAccPdd"),
            config: comp_cfg.clone(),
            tensors: vec![
                TfTensor {
                    key: "proj_out.heads".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![steps as u64, out_c as u64, d as u64],
                    body: Body::Data(Location { chunk: 0, offset: h_off, length: h_len }),
                },
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_A.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![r as u64, d as u64],
                    body: Body::Data(Location { chunk: 0, offset: aq_off, length: aq_len }),
                },
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_B.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![d as u64, r as u64],
                    body: Body::Data(Location { chunk: 0, offset: bq_off, length: bq_len }),
                },
                TfTensor {
                    key: "proj_out.lora_A.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![r as u64, d as u64],
                    body: Body::Data(Location { chunk: 0, offset: ap_off, length: ap_len }),
                },
                TfTensor {
                    key: "proj_out.lora_B.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![out_c as u64, r as u64],
                    body: Body::Data(Location { chunk: 0, offset: bp_off, length: bp_len }),
                },
            ],
            assets,
            ..Default::default()
        };
        let hdr = Header::new(vec![chunk_obj.clone()], None, vec![comp], Metadata::new()).unwrap();
        let hdr_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint_by_digest(&hdr_ref.sha256).unwrap();

        let overlay = FunAccPddOverlay::from_checkpoint(&ck, 1.0).expect("load FunAccPddOverlay");
        assert_eq!(overlay.plan.steps, 4);
        assert_eq!(overlay.plan.sigmas, vec![1.0, 0.9, 0.7, 0.4, 0.0]);
        assert_eq!(overlay.heads.steps, 4);
        assert_eq!(overlay.heads.out_channels, out_c);
        assert_eq!(overlay.heads.hidden_dim, d);
        assert_eq!(overlay.heads.head_slice(0).unwrap(), &heads_vals[..out_c * d]);
        assert_eq!(overlay.lora.len(), 1);
        let q0 = overlay.lora.get("transformer_blocks.0.attn.to_q").unwrap();
        assert_eq!(q0.rank, r);
        assert_eq!(q0.alpha, 8.0);
        assert!(overlay.lora.get("proj_out").is_none());

        let mut stack = Qwen2AdapterStack::empty();
        stack.set_fun_acc(overlay);
        assert_eq!(stack.pdd_plan().unwrap().sigmas, vec![1.0, 0.9, 0.7, 0.4, 0.0]);
        assert!(stack.pdd_heads().is_some());

        let std_lora = load_qwen2_lora_from_checkpoint(&ck, "std", 0.75).unwrap();
        assert_eq!(std_lora.len(), 2);
        assert_eq!(std_lora.strength, 0.75);
        assert_eq!(std_lora.get("transformer_blocks.0.attn.to_q").unwrap().alpha, 8.0);

        let missing_cfg_comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("qwenimage21.lora", "1", "FunAccPdd"),
            config: comp_cfg,
            tensors: vec![TfTensor {
                key: "proj_out.heads".into(),
                dtype: TfDtype::BF16,
                shape: vec![steps as u64, out_c as u64, d as u64],
                body: Body::Data(Location { chunk: 0, offset: h_off, length: h_len }),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let bad_hdr =
            Header::new(vec![chunk_obj], None, vec![missing_cfg_comp], Metadata::new()).unwrap();
        let bad_ref = store.put_bytes(&bad_hdr.to_cbor().unwrap()).unwrap();
        let bad_ck = store.checkpoint_by_digest(&bad_ref.sha256).unwrap();
        let err = FunAccPddOverlay::from_checkpoint(&bad_ck, 1.0).unwrap_err();
        assert!(err.to_string().contains("pdd_config.json"), "{err}");
    }
}
