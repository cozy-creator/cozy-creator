//! What a request brings, and where the checkpoint goes.

use std::any::Any;
use std::sync::Arc;

use cozy_model_catalog::models::sam3::{SPEC, SegmentInput};
use strassen::adapter::ModelWorkload;
use strassen::tokenizer::Tokenizer;
use strassen_model::{
    BoundaryWirePolicy, EntrypointMountPlan, EntrypointPrepareHints, EntrypointSlotMount, ModelError, Result as ModelResult, SlotMountKind, TypedEntrypointPackage, TypedPrepareCtx, WeightSlots,
};
use tensorfs::format::COZY_ARCH_SAM3;

use crate::config::Sam3Config;
use crate::segment::SEGMENT_REGISTRATION;

pub(crate) const MODEL: &str = "model";
/// The names' tokenizer, a [`Tokenizer`].
pub(crate) const TOKENIZER: &str = "tokenizer";

pub(crate) fn picture_id(n: usize) -> String {
    format!("picture{n}")
}

fn prepare_segment(input: &SegmentInput, ctx: &TypedPrepareCtx<'_>) -> ModelResult<EntrypointPrepareHints> {
    if input.what.iter().any(|name| name.trim().is_empty()) {
        return Err(ModelError::InvalidInput("SAM 3 needs a name for each thing to look for, such as \"bottle\"".into()));
    }
    let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
    if ctx.is_staged {
        for (n, image) in input.images.iter().enumerate() {
            hints.stage_image(&picture_id(n), image)?;
        }
    }
    hints.steps_hint = input.images.len() as u32;
    Ok(hints)
}

fn mount_plan(weights: &WeightSlots) -> EntrypointMountPlan {
    let slot = |name: &str, kind| EntrypointSlotMount { slot_name: name.into(), weight_slot: MODEL.into(), fallback_weight_slots: vec!["primary".into()], required: true, kind };
    let tokenizer = SlotMountKind::Custom {
        mount: Arc::new(|_, _, weights, _, resources| {
            let missing = |why: String| ModelError::Weights(format!("SAM 3's tokenizer: {why}"));
            let (checkpoint, _) = weights.checkpoint_and_component_by_leaf(MODEL).or_else(|| weights.checkpoint_and_component_by_leaf("primary")).ok_or_else(|| missing("no checkpoint".into()))?;
            let file = checkpoint.asset(MODEL, "tokenizer.json").map_err(|e| missing(e.to_string()))?;
            let tokenizer = Tokenizer::from_json_bytes(&file).map_err(|e| missing(e.to_string()))?;
            resources.insert(TOKENIZER.into(), Arc::new(tokenizer) as Arc<dyn Any + Send + Sync>);
            Ok(())
        }),
    };
    EntrypointMountPlan {
        default_slot: MODEL.into(),
        slots: vec![
            EntrypointSlotMount::checkpoint_component(MODEL, COZY_ARCH_SAM3).with_fallbacks(&["primary"]).with_align_dense_float(Sam3Config::weight_dtype).with_config_extractor(Sam3Config::from_component),
            slot(TOKENIZER, tokenizer),
        ],
        declared_roles: vec![MODEL.into()],
        ..EntrypointMountPlan::default()
    }
    .with_warm_key_from_slots(weights)
}

pub fn package() -> TypedEntrypointPackage {
    TypedEntrypointPackage::new(&SPEC)
        .with_entrypoint(&SEGMENT_REGISTRATION, prepare_segment)
        .with_workload(ModelWorkload::VaeOrDecoder)
        .with_wire_policy(BoundaryWirePolicy::strict())
        .with_mount_plan(|weights, _| Ok(mount_plan(weights)))
}
