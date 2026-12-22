//! Slim Qwen-Image 2.1 Fun-Acc 4-Step PDD Turbo & adapter checkpoint loader (`~90%` deleted vs.
//! the legacy host-side PDD stack).
//!
//! Generic TensorFS LoRA/DoRA & composed-view (`model_adapters.json`) reading, non-destructive
//! stacking (`push_adapter`), native quantized/dense baking (`BakedWeightCache`), and per-step
//! PDD head binding (`bind_dim0_slices`) are all owned by `strassen::author::weights` and
//! `strassen_model::HostAuthorSession`.

#![forbid(unsafe_code)]

use std::sync::Arc;

use strassen::adapter::LoraSet;
use strassen::author::{
    decode_checkpoint_tensor_f32, load_checkpoint_lora_component, load_composed_checkpoint_loras,
};
use strassen::prelude::{DType, HostTensor};
use tensorfs::store::Checkpoint;

use crate::{PddPlan, QwenImage2Error, Result, read_pdd_plan};

/// Canonical tensor key for Fun-Acc per-step PDD output heads (`[4, 64, 4096]`).
pub const QWEN2_PDD_HEADS_KEY: &str = "transformer.proj_out.heads";

/// Weight slot name holding per-step bound PDD output heads (`pdd_head.0..{steps-1}.weight`).
pub const QWEN2_PDD_SLOT: &str = "pdd";

/// Loaded Fun-Acc PDD Turbo overlay: `heads` binds via `store.bind_dim0_slices(QWEN2_PDD_SLOT,
/// "pdd_head", &heads)` and `lora` pushes via `host.push_adapter(...)`.
#[derive(Debug, Clone)]
pub struct LoadedPddOverlay {
    pub plan: PddPlan,
    pub heads: HostTensor,
    pub lora: Arc<LoraSet>,
}

/// Loaded composed adapter view (`model_adapters.json`): optional PDD overlay + ordered LoRAs.
#[derive(Debug, Clone, Default)]
pub struct LoadedComposedAdapters {
    pub pdd: Option<LoadedPddOverlay>,
    pub loras: Vec<(String, Arc<LoraSet>)>,
}

/// Load a Fun-Acc 4-step PDD overlay (`pdd_config.json` + `proj_out.heads` + LoRA excluding
/// `proj_out`) from a TensorFS [`Checkpoint`].
pub fn load_pdd_overlay_from_checkpoint(
    ck: &Checkpoint,
    name: impl Into<String>,
    strength: f32,
) -> Result<LoadedPddOverlay> {
    let mut plan = read_pdd_plan_from_checkpoint(ck)?;
    let heads = read_pdd_heads_from_checkpoint(ck)?;
    let shape = heads.shape();
    if shape[0] != plan.steps {
        return Err(QwenImage2Error::Pdd(format!(
            "PDD heads step count ({}) != plan steps ({})",
            shape[0], plan.steps
        )));
    }
    plan.heads_shape = [shape[0], shape[1], shape[2]];
    let adapter = load_checkpoint_lora_component(ck, "transformer", name, strength, &["proj_out"])
        .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;
    Ok(LoadedPddOverlay {
        plan,
        heads,
        lora: Arc::new(LoraSet::empty().with_adapter(adapter)),
    })
}

/// Load a standard LoRA or DoRA adapter from a TensorFS [`Checkpoint`]'s `transformer` component.
pub fn load_lora_from_checkpoint(
    ck: &Checkpoint,
    name: impl Into<String>,
    strength: f32,
) -> Result<Arc<LoraSet>> {
    let adapter = load_checkpoint_lora_component(ck, "transformer", name, strength, &[])
        .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;
    Ok(Arc::new(LoraSet::empty().with_adapter(adapter)))
}

/// Load grafted LoRA/DoRA adapters (and optional PDD Turbo overlay) from a composed TensorFS view.
pub fn load_composed_view_adapters(ck: &Checkpoint) -> Result<LoadedComposedAdapters> {
    let comp = ck.component("transformer").map_err(|e| {
        QwenImage2Error::Pdd(format!(
            "composed view missing `transformer` component: {e}"
        ))
    })?;
    let has_pdd_markers = comp
        .tensors
        .iter()
        .any(|t| t.key == "proj_out.heads" || t.key == QWEN2_PDD_HEADS_KEY)
        || comp.assets.contains_key("pdd_config.json")
        || comp.assets.contains_key("transformer/pdd_config.json");

    let loaded = load_composed_checkpoint_loras(ck, "transformer", has_pdd_markers)
        .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;

    let mut out = LoadedComposedAdapters::default();
    for item in loaded {
        let lora = Arc::new(LoraSet::empty().with_adapter(item.adapter));
        if item.is_pdd {
            let mut plan = read_pdd_plan_from_checkpoint(ck)?;
            let heads = read_pdd_heads_from_checkpoint(ck)?;
            let hs = heads.shape();
            if hs[0] != plan.steps {
                return Err(QwenImage2Error::Pdd(format!(
                    "PDD heads step count ({}) != plan steps ({})",
                    hs[0], plan.steps
                )));
            }
            plan.heads_shape = [hs[0], hs[1], hs[2]];
            out.pdd = Some(LoadedPddOverlay { plan, heads, lora });
        } else {
            out.loras.push((item.name, lora));
        }
    }
    if has_pdd_markers && out.pdd.is_none() {
        return Err(QwenImage2Error::Pdd(
            "composed view carries PDD markers but no matching PDD LoRA adapter could be resolved"
                .into(),
        ));
    }
    Ok(out)
}

fn read_pdd_heads_from_checkpoint(ck: &Checkpoint) -> Result<HostTensor> {
    let comp = ck
        .component("transformer")
        .map_err(|e| QwenImage2Error::Pdd(format!("PDD checkpoint missing `transformer`: {e}")))?;
    let t = comp
        .tensors
        .iter()
        .find(|t| t.key == "proj_out.heads" || t.key == QWEN2_PDD_HEADS_KEY)
        .ok_or_else(|| {
            QwenImage2Error::Pdd(format!(
                "PDD checkpoint missing heads tensor ({QWEN2_PDD_HEADS_KEY:?} or \"proj_out.heads\")"
            ))
        })?;
    let raw = ck
        .read("transformer", &t.key)
        .map_err(|e| QwenImage2Error::Pdd(format!("read PDD heads {:?}: {e}", t.key)))?;
    let (shape, vals) = decode_checkpoint_tensor_f32(&t.key, &t.dtype, &t.shape, &raw)
        .map_err(|e| QwenImage2Error::Pdd(e.to_string()))?;
    if shape.len() != 3 || shape.contains(&0) {
        return Err(QwenImage2Error::Pdd(format!(
            "{:?}: expected non-empty 3D [steps, out_c, hidden_dim], got {shape:?}",
            t.key
        )));
    }
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(QwenImage2Error::Pdd(
            "PDD output heads contain non-finite weights".into(),
        ));
    }
    HostTensor::from_f32_as(&vals, shape, DType::Bf16)
        .map_err(|e| QwenImage2Error::Pdd(e.to_string()))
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
                    QwenImage2Error::Pdd(format!("read `{}/{candidate}`: {e}", comp.name))
                })?;
                return read_pdd_plan(&raw);
            }
        }
    }
    Err(QwenImage2Error::Pdd(
        "PDD checkpoint missing required asset `transformer/pdd_config.json`".into(),
    ))
}
