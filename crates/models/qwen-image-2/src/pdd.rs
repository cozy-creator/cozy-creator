//! Slim Qwen-Image 2.1 Fun-Acc 4-Step PDD Turbo & adapter checkpoint helpers.
//!
//! Generic PDD overlay parsing, LoRA/DoRA/composed-view loading, and atomic head+adapter binding
//! live in `strassen_model::adapters` and `strassen::author::weights`.

#![forbid(unsafe_code)]

use std::sync::Arc;

use strassen::adapter::LoraSet;
use strassen_model::load_checkpoint_lora_component;
use tensorfs::store::Checkpoint;

pub use strassen_model::{
    LoadedComposedPddAdapters as LoadedComposedAdapters, LoadedPddOverlay,
    PDD_HEADS_KEY as QWEN2_PDD_HEADS_KEY, PDD_SLOT as QWEN2_PDD_SLOT, PddPlan,
    checkpoint_has_pdd_markers,
};

use crate::{QwenImage2Error, Result};

/// Load a Fun-Acc 4-step PDD overlay (`pdd_config.json` + `proj_out.heads` + LoRA excluding
/// `proj_out`) from a TensorFS [`Checkpoint`].
pub fn load_pdd_overlay_from_checkpoint(
    ck: &Checkpoint,
    name: impl Into<String>,
    strength: f32,
) -> Result<LoadedPddOverlay> {
    strassen_model::load_pdd_overlay_from_checkpoint(ck, name, strength)
        .map_err(|e| QwenImage2Error::Pdd(e.to_string()))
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
    strassen_model::load_composed_pdd_adapters(ck)
        .map_err(|e| QwenImage2Error::Pdd(e.to_string()))
}
