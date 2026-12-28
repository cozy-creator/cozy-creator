//! Checkpoint selection, plate / ORB360 LoRA resolution, unified slot mounting, and warm
//! per-request adapter stack resolution for MiniMax-H3 (`_/minimax-h3` + `_/orbit`).

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use strassen::adapter::LoraSet;
use strassen::author::{CheckpointWeightStore, WeightResolver};
use strassen::engine::Engine;
use strassen::prelude::*;
use strassen::{Error, Result};
use strassen_model::{
    EntrypointPrepareHints, HeldAdapters, INVOKE_STRENGTHS_RESOURCE_KEY, INVOKE_UNBOUND_RESOURCE_KEY, ModelError,
    ResolvedRequestAdapters, Result as ModelResult, VARIANT_NAME_RESOURCE_KEY, WeightSlots,
    prefetch_checkpoint_needs,
    validate_lora_adapter_against_component,
};
use tensorfs::store::Checkpoint;

use super::{
    H3_ADAPTER_BUNDLE_RESOURCE_KEY, H3_LATENT_UPSCALER_RESOURCE_KEY, H3_VIDEO_META_RESOURCE_KEY, LATENT_UPSCALER_SLOT,
    VAE_DECODER_SLOT, VAE_ENCODER_SLOT,
};
use crate::audio_vae::{H3_AUDIO_VAE_SLOT, H3AudioVaeConfig, mount_h3_audio_vae_checkpoint};
use crate::checkpoints::{
    H3ReferenceMemo, LoadedUpscale2kOverlay, extract_pdd8_component_safetensors, h3_trunk_need_set,
    load_base_adaln_tables_from_checkpoint, load_orb360_lora_from_checkpoint,
    load_side_file_adaln_tables, load_upscale_2k_overlay_from_checkpoint, mount_h3_dit_on_store, upscale_2k_layout,
    mount_h3_vae_on_store, parse_pdd8_adaln_tables_from_safetensors, resolve_effective_trunk,
};
use crate::pdd::{AdalnPrunedHostTables, Pdd8TurboOverlay, PddOutputHeads};
use crate::plates::{
    H3_ORB360_DEFAULT_STRENGTH, H3AdalnCurveStack, H3AdapterKind, H3AdapterStack, H3LoadedAdapter, H3ResolvedAdapterStack,
    PlateMode, load_h3_adapter_from_checkpoint_all,
};
use crate::plugin_video_req::MinimaxH3PreparedRequest;
use crate::runner::{detect_outlier_key_blocks, load_h3_block_norm_weights_from_store};
use crate::upscale::{Upscale2kPlan, mount_latent_resizer_3d};
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoderConfig};
use crate::video_vae::encoder::H3VaeEncoderConfig;
use crate::{
    H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, MinimaxH3Config, MinimaxH3Error, MinimaxH3Modulation,
    MinimaxH3Variant,
};

// ============================================================================
// Companion Checkpoints, Plate / ORB360 Resolution & Adapter Stack
// ============================================================================

/// Companion checkpoints discovered for a MiniMax-H3 invocation.
#[derive(Clone, Default)]
pub struct MinimaxH3Checkpoints {
    pub primary: Option<Arc<Checkpoint>>,
    pub plate_lora: Option<Arc<Checkpoint>>,
    pub video_vae: Option<Arc<Checkpoint>>,
    pub audio_vae: Option<Arc<Checkpoint>>,
    pub pdd8_checkpoint: Option<Arc<Checkpoint>>,
    pub upscale_lora: Option<Arc<Checkpoint>>,
}

/// Select the active MiniMax-H3 checkpoints for `trunk` from `WeightSlots`.
pub fn select_minimax_h3_checkpoints_from_weights(
    weights: &WeightSlots,
    trunk: MinimaxH3Variant,
) -> MinimaxH3Checkpoints {
    let base_primary = weights
        .checkpoint("primary")
        .or_else(|| weights.checkpoint("transformer"))
        .map(Arc::clone);
    let base_pdd8 = weights
        .checkpoint("pdd8")
        .or_else(|| weights.checkpoint("fl2va_turbo"))
        .or_else(|| weights.checkpoint("ref2va_turbo"))
        .or_else(|| weights.checkpoint_by_leaf("turbo_lora"))
        .map(Arc::clone);
    let base_vae = weights.checkpoint("vae").map(Arc::clone);
    let base_audio_vae = weights.checkpoint("audio_vae").map(Arc::clone);

    let (primary, pdd8) = if trunk == MinimaxH3Variant::Ref2va {
        let ref_base = weights
            .checkpoint_by_leaf("ref2va_segment_base_model")
            .map(Arc::clone)
            .or_else(|| base_primary.clone());
        let ref_pdd8 = weights
            .checkpoint_by_leaf("ref2va_segment_turbo_lora")
            .map(Arc::clone)
            .or(base_pdd8);
        (ref_base, ref_pdd8)
    } else {
        (base_primary.clone(), base_pdd8)
    };

    let distinct_ref_base = trunk == MinimaxH3Variant::Ref2va
        && primary
            .as_ref()
            .zip(base_primary.as_ref())
            .is_some_and(|(p, bp)| p.id().sha256 != bp.id().sha256);

    let video_vae = if distinct_ref_base
        && let Some(ref p) = primary
        && p.header().component("vae").is_some()
        && base_vae
            .as_ref()
            .zip(base_primary.as_ref())
            .is_some_and(|(v, bp)| v.id().sha256 == bp.id().sha256)
    {
        Some(Arc::clone(p))
    } else {
        base_vae
    };

    let audio_vae = if distinct_ref_base
        && let Some(ref p) = primary
        && p.header().component("audio_vae").is_some()
        && base_audio_vae
            .as_ref()
            .zip(base_primary.as_ref())
            .is_some_and(|(a, bp)| a.id().sha256 == bp.id().sha256)
    {
        Some(Arc::clone(p))
    } else {
        base_audio_vae
    };

    let upscale_lora = weights
        .checkpoint("regenerate_lora")
        .or_else(|| weights.checkpoint("fl2va_regenerate"))
        .or_else(|| weights.checkpoint_by_leaf("regenerate_lora"))
        .map(Arc::clone);

    MinimaxH3Checkpoints {
        primary,
        plate_lora: None,
        video_vae,
        audio_vae,
        pdd8_checkpoint: pdd8,
        upscale_lora,
    }
}

/// Resolve the per-invoke H3 edit plate LoRA checkpoint strictly from per-invoke sources.
pub fn resolve_h3_plate_lora_from_weights(
    weights: &WeightSlots,
    mode: Option<PlateMode>,
) -> Result<Option<Arc<Checkpoint>>> {
    let Some(mode) = mode else {
        return Ok(None);
    };
    let slot = mode.as_str();
    let full = format!("edit.models.{slot}");

    if let Some(unbound) =
        weights.resource::<BTreeMap<String, (String, String)>>(INVOKE_UNBOUND_RESOURCE_KEY)
        && let Some((code, reason)) = unbound.get(slot).or_else(|| unbound.get(&full))
    {
        return Err(Error::Weights(format!(
            "H3 edit adapter {slot:?} is unbound ({code}): {reason}"
        )));
    }

    let direct_ck = weights.checkpoint(&format!("invoke_source.{slot}"));
    let full_ck = weights.checkpoint(&format!("invoke_source.{full}"));
    match (direct_ck, full_ck) {
        (Some(a), Some(b)) if a.id().sha256 != b.id().sha256 => Err(Error::Weights(format!(
            "conflicting H3 edit adapter sources for {slot:?}"
        ))),
        (Some(ck), _) | (_, Some(ck)) => Ok(Some(Arc::clone(ck))),
        (None, None) => Err(Error::Weights(format!(
            "missing H3 edit adapter source {slot:?}"
        ))),
    }
}

/// How strongly the request wants the LoRA of one of its slots, the first of `names` that it says something of.
fn strength_asked(weights: &WeightSlots, names: &[&str]) -> Option<f32> {
    let asked = weights.resource::<BTreeMap<String, f64>>(INVOKE_STRENGTHS_RESOURCE_KEY)?;
    names.iter().find_map(|name| asked.get(*name)).map(|strength| *strength as f32)
}

/// Resolve the bound `matlowai/orb360` LoRA checkpoint from per-invoke sources or active slots.
pub fn resolve_orbit_orb360_lora_from_weights(weights: &WeightSlots) -> Result<Arc<Checkpoint>> {
    for candidate in [
        "invoke_source.lora",
        "invoke_source.orb360",
        "invoke_source.orb360_lora",
        "invoke_source.orbit.models.lora",
    ] {
        if let Some(ck) = weights.checkpoint(candidate) {
            return Ok(Arc::clone(ck));
        }
    }
    for leaf in ["lora", "orb360", "orb360_lora"] {
        if let Some(ck) = weights.checkpoint_by_leaf(leaf) {
            return Ok(Arc::clone(ck));
        }
    }
    Err(Error::Config(
        "orbit GPU execution requires a bound `matlowai/orb360` LoRA (`Invoke.sources[\"lora\"]` or `loaded.slots[\"lora\"]`); refusing to silently render a non-orbit video"
            .into(),
    ))
}

/// Resolved `(video_vae_checkpoint, video_vae_component, optional_audio_vae_checkpoint)`.
pub type ResolvedMinimaxH3Vaes<'a> = (&'a Arc<Checkpoint>, &'static str, Option<&'a Arc<Checkpoint>>);

/// Resolve Video VAE `(checkpoint, component_name)` and optional/required Audio VAE checkpoint.
pub fn resolve_minimax_h3_vaes(
    checkpoints: &MinimaxH3Checkpoints,
    require_audio_vae: bool,
) -> Result<ResolvedMinimaxH3Vaes<'_>> {
    let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
        Error::Config("MiniMax-H3 GPU invoke missing primary DiT checkpoint".into())
    })?;
    if !primary_ck.header().is_v2() {
        return Err(Error::Weights(tensorfs::format::V2_REQUIRED_ERROR.into()));
    }
    let vae_ck = checkpoints
        .video_vae
        .as_ref()
        .or_else(|| {
            (primary_ck.header().component("vae").is_some()
                || primary_ck.header().component("video_vae").is_some())
            .then_some(primary_ck)
        })
        .ok_or_else(|| {
            Error::Config(
                "MiniMax-H3 GPU invoke missing required Video VAE checkpoint (`video_vae` / `vae` component)".into(),
            )
        })?;
    if !vae_ck.header().is_v2() {
        return Err(Error::Weights(tensorfs::format::V2_REQUIRED_ERROR.into()));
    }
    let vae_comp_name = if vae_ck.header().component("video_vae").is_some() {
        "video_vae"
    } else {
        "vae"
    };
    let audio_vae_ck = checkpoints.audio_vae.as_ref().or_else(|| {
        primary_ck
            .header()
            .component("audio_vae")
            .is_some()
            .then_some(primary_ck)
    });
    if let Some(ck) = audio_vae_ck
        && !ck.header().is_v2()
    {
        return Err(Error::Weights(tensorfs::format::V2_REQUIRED_ERROR.into()));
    }
    if require_audio_vae && audio_vae_ck.is_none() {
        return Err(Error::Config(
            "MiniMax-H3 GPU invoke missing required `audio_vae` checkpoint component; refusing silent zero-audio fallback".into(),
        ));
    }
    Ok((vae_ck, vae_comp_name, audio_vae_ck))
}

/// Guard invoked before GPU load/execution when `turbo == true`.
pub fn ensure_h3_turbo_overlay_present(turbo: bool, has_pdd8_checkpoint: bool) -> Result<()> {
    if turbo && !has_pdd8_checkpoint {
        return Err(Error::Config(
            "minimax-h3 turbo mode (default) requires a bound turbo_lora / PDD-8 overlay; bind turbo_lora or pass turbo=false"
                .into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct BoundH3Plate<'a> {
    pub(super) mode: PlateMode,
    pub(super) checkpoint: &'a Checkpoint,
    pub(super) primary: &'a Checkpoint,
    pub(super) strength: f32,
}

impl BoundH3Plate<'_> {
    fn name(self) -> String {
        format!("{}:sha256:{}", self.mode.as_str(), self.checkpoint.id().sha256)
    }

    /// At strength 0 there is nothing to apply, and nothing of it is read.
    pub(super) fn push(self, stack: &mut H3AdapterStack) -> Result<()> {
        if self.strength == 0.0 {
            return Ok(());
        }
        let adapter_name = self.name();
        let loaded = load_h3_adapter_from_checkpoint_all(
            &adapter_name,
            H3AdapterKind::Plate(self.mode),
            self.checkpoint,
            self.strength,
            "H3 edit LoRA",
        )
        .map_err(|e| match e {
            MinimaxH3Error::Strassen(err) => err,
            other => Error::Weights(format!("H3 edit LoRA {adapter_name:?}: {other}")),
        })?;
        if loaded.adapter.is_empty() && loaded.adaln_curves.is_empty() {
            return Err(Error::Weights(format!(
                "H3 edit LoRA {adapter_name:?}: checkpoint has no LoRA factors"
            )));
        }
        let trunk = self
            .primary
            .component("transformer_ref")
            .map_err(|e| Error::Weights(format!("missing H3 reference trunk: {e}")))?;
        validate_lora_adapter_against_component(&loaded.adapter, trunk)?;
        stack.push(loaded);
        Ok(())
    }

    fn receipt(
        self,
        set: Option<&LoraSet>,
        curves: Option<&H3AdalnCurveStack>,
    ) -> Result<Value> {
        let name = self.name();
        let linear = set.and_then(|set| set.adapters().iter().find(|a| a.name == name));
        let (curve_targets, curve_strength) = curves
            .map(|c| c.targets_for(&name))
            .unwrap_or((0, None));
        let targets = linear.map_or(0, |a| a.len()) + curve_targets;
        let left_out = (self.strength == 0.0).then_some(0.0);
        let strength = left_out
            .or(linear.map(|a| a.strength))
            .or(curve_strength)
            .ok_or_else(|| {
                Error::Weights(format!("H3 edit adapter {name} absent from active stack"))
            })?;
        Ok(json!({
            "slot": self.mode.as_str(),
            "header": format!("sha256:{}", self.checkpoint.id().sha256),
            "strength": strength,
            "targets": targets,
        }))
    }
}

fn load_h3_trunk_config(
    primary_ck: &Checkpoint,
    trunk_name: &str,
    prefetch: bool,
) -> ModelResult<MinimaxH3Config> {
    if !primary_ck.header().is_v2() {
        return Err(ModelError::Weights(
            tensorfs::format::V2_REQUIRED_ERROR.into(),
        ));
    }
    let comp = primary_ck
        .component(trunk_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let mut cfg = MinimaxH3Config::from_config(comp)
        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
    if let Some(needs) = h3_trunk_need_set(primary_ck, trunk_name)? {
        if prefetch {
            prefetch_checkpoint_needs(primary_ck, &needs)?;
        }
        cfg.modulation = MinimaxH3Modulation::AdalnPruned;
    }
    Ok(cfg)
}

#[derive(Default)]
struct LoadedPdd8OverlayMeta {
    heads: Option<Arc<PddOutputHeads>>,
    adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    manifest_sha256: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn load_pdd8_turbo_into_stack(
    primary_ck: &Checkpoint,
    trunk_name: &str,
    trunk: MinimaxH3Variant,
    cfg: &MinimaxH3Config,
    pdd8_checkpoint: Option<&Checkpoint>,
    turbo: bool,
    stack: &mut H3AdapterStack,
    applied_names: &mut Vec<String>,
) -> Result<LoadedPdd8OverlayMeta> {
    let mut meta = if turbo {
        let ck = pdd8_checkpoint.ok_or_else(|| {
            Error::Config(
                "minimax-h3 turbo mode (default) requires a bound turbo_lora / PDD-8 overlay; bind turbo_lora or pass turbo=false"
                    .into(),
            )
        })?;
        let (bytes, ck_layout) = extract_pdd8_component_safetensors(ck, trunk)?;
        let layout = match ck_layout {
            Some(l) => l,
            None => crate::pdd::Pdd8Schedule::canonical()
                .and_then(|s| s.default_table_layout(false, true))
                .map_err(|e| Error::Config(e.to_string()))?,
        };
        let mut overlay = Pdd8TurboOverlay::from_safetensors_bytes(trunk, &bytes, layout, 1.0)
            .map_err(|e| match e {
                MinimaxH3Error::Strassen(Error::Unsupported(msg)) => Error::Unsupported(msg),
                other => Error::Config(format!("invalid PDD-8 Turbo overlay: {other}")),
            })?;
        let adaln_tables = parse_pdd8_adaln_tables_from_safetensors(
            &bytes,
            trunk,
            overlay.adaln_layout,
            cfg,
        )?;
        let digest = &ck.id().sha256;
        applied_names.push(overlay.lora.name.clone());
        overlay.lora.name = format!("{}:{digest}", overlay.lora.name);
        let strength = overlay.lora.strength;
        // When this PDD-8 overlay already provides its own baked `adaln_tables`, omit its own
        // `adaln_curves` to prevent double-applying `base + 2 * curve`; separate adapters stacked
        // later (e.g. Plate / ORB360 curves) still compose cleanly onto these tables (`cr-712`).
        let adaln_curves = if adaln_tables.is_some() {
            BTreeMap::new()
        } else {
            overlay.adaln_curves
        };
        stack.push(H3LoadedAdapter {
            name: overlay.lora.name.clone(),
            kind: H3AdapterKind::Pdd8Turbo,
            strength,
            adapter: overlay.lora,
            adaln_curves,
        });
        LoadedPdd8OverlayMeta {
            heads: Some(Arc::new(overlay.heads)),
            adaln_tables,
            manifest_sha256: Some(format!("sha256:{digest}")),
        }
    } else {
        LoadedPdd8OverlayMeta::default()
    };
    if turbo && meta.adaln_tables.is_none() {
        meta.adaln_tables = load_side_file_adaln_tables(primary_ck, trunk_name, "turbo", cfg)?;
    }
    // The trunk's own tables cover the full schedule, not Turbo's: one that has its weights too computes them.
    if meta.adaln_tables.is_none()
        && (!turbo || cfg.modulation == MinimaxH3Modulation::AdalnPruned)
    {
        meta.adaln_tables = load_base_adaln_tables_from_checkpoint(primary_ck, trunk_name, cfg)?;
    }
    Ok(meta)
}

/// Turbo brings output layers of its own, so what a LoRA changes in the model's is never read. Says so for the run; a LoRA that
/// changes nothing else is refused.
pub(super) fn turbo_leaves_out(loras: &LoraSet) -> AuthorResult<Option<String>> {
    let mut left_out = false;
    for lora in loras.adapters() {
        let outputs = lora.target_modules().filter(|t| matches!(*t, "proj_out" | "audio_proj_out")).count();
        if outputs > 0 && outputs == lora.len() {
            return Err(AuthorError::Refused("A LoRA changes only the model's output layers, and Turbo has its own. Turn Turbo off to use it.".into()));
        }
        left_out |= outputs > 0;
    }
    Ok(left_out.then(|| "What a LoRA changes in the model's output layers was left out, as Turbo has its own. Turn Turbo off to use all of it.".into()))
}

pub(super) fn finish_h3_adapter_resolution(
    fingerprint: Vec<String>,
    loras: Arc<LoraSet>,
    adaln_curves: Option<Arc<H3AdalnCurveStack>>,
    mut bundle: H3RequestAdapterBundle,
    cfg: &MinimaxH3Config,
) -> ModelResult<Option<ResolvedRequestAdapters>> {
    if loras.has_dora() {
        return Err(ModelError::Strassen(Error::Unsupported(
            "runtime MiniMax-H3 adapter contains DoRA magnitude requiring offline weight baking"
                .into(),
        )));
    }
    if let Some(curves) = adaln_curves.filter(|c| !c.is_empty()) {
        curves
            .validate_against_model(cfg.num_layers, cfg.hidden_size as usize)
            .map_err(|e| ModelError::Strassen(Error::Config(e.to_string())))?;
        if let Some(ref tables) = bundle.adaln_tables {
            let baked = tables
                .with_adaln_curves(&curves)
                .map_err(|e| ModelError::Strassen(Error::Config(e.to_string())))?;
            bundle.adaln_tables = Some(Arc::new(baked));
            bundle.adaln_curves = None;
        } else {
            bundle.adaln_curves = Some(curves);
        }
    }
    let mut resources: BTreeMap<String, Arc<dyn Any + Send + Sync>> = BTreeMap::new();
    resources.insert(H3_ADAPTER_BUNDLE_RESOURCE_KEY.to_owned(), Arc::new(bundle));
    Ok(Some(ResolvedRequestAdapters {
        fingerprint,
        loras,
        resources,
    }))
}

// ============================================================================
// Unified Host Session Metadata, Custom Mounting & Warm Adapter Resolution
// ============================================================================

/// Immutable per-session metadata populated ONCE by [`mount_h3_video_slots`] on ONE unified
/// `CheckpointWeightStore` (0 bytes GPU VRAM at mount; ZERO `dit_host`/`aux_host` split!).
pub(crate) struct H3VideoSessionMeta {
    pub(crate) model_cfg: MinimaxH3Config,
    pub(crate) fallback_variant: String,
    pub(crate) outlier_key_blocks: Vec<bool>,
    pub(crate) block_norm_weights: Option<Vec<(Vec<f32>, Vec<f32>)>>,
    pub(crate) video_enc_cfg: H3VaeEncoderConfig,
    pub(crate) video_enc_dtype: DType,
    pub(crate) video_dec_cfg: H3ViTDecoderConfig,
    pub(crate) video_dec_dtype: DType,
    pub(crate) has_decoder_proj_in: bool,
    pub(crate) audio_cfg: H3AudioVaeConfig,
    pub(crate) has_audio_vae: bool,
    pub(crate) vae_identity: String,
    pub(crate) is_cuda: bool,
    pub(crate) reference_memo: Mutex<H3ReferenceMemo>,
}

/// Per-request resolved custom adapter bundle (PDD-8 heads, AdaLN pruned tables, receipts)
/// populated by [`resolve_h3_request_adapters`] and cached across warm requests when the
/// requested adapter fingerprint is unchanged!
#[derive(Clone, Default)]
pub(crate) struct H3RequestAdapterBundle {
    pub(crate) pdd8_heads: Option<Arc<PddOutputHeads>>,
    pub(crate) adaln_tables: Option<Arc<AdalnPrunedHostTables>>,
    pub(crate) adaln_curves: Option<Arc<H3AdalnCurveStack>>,
    pub(crate) pdd8_manifest_sha256: Option<String>,
    pub(crate) applied_names: Vec<String>,
    pub(crate) plate_adapter_receipt: Option<Value>,
}

/// Mount MiniMax-H3's `model`, `vae_encoder`, `vae_decoder` and optional `audio_vae` onto ONE single unified [`CheckpointWeightStore`] at 0 bytes GPU
/// VRAM (only CPU metadata & TensorFS slices are indexed at mount time).
pub(crate) fn mount_h3_video_slots(
    requested_trunk: MinimaxH3Variant,
    require_audio_vae: bool,
    engine: &Arc<Engine>,
    store: &CheckpointWeightStore,
    weights: &WeightSlots,
    _slot_configs: &mut BTreeMap<String, Value>,
    resources: &mut BTreeMap<String, Arc<dyn Any + Send + Sync>>,
) -> ModelResult<()> {
    let checkpoints = select_minimax_h3_checkpoints_from_weights(weights, requested_trunk);
    let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
        ModelError::Weights("MiniMax-H3 GPU invoke missing primary DiT checkpoint".into())
    })?;
    let (trunk_name, _effective_trunk) = resolve_effective_trunk(primary_ck, requested_trunk);
    let (vae_ck, vae_comp_name, audio_vae_ck) =
        resolve_minimax_h3_vaes(&checkpoints, require_audio_vae)?;
    if let Some(ck) = audio_vae_ck {
        ck.component("audio_vae")
            .map_err(|e| ModelError::Weights(format!("missing `audio_vae` component: {e}")))?;
    }

    let cfg = load_h3_trunk_config(primary_ck, trunk_name, true)?;

    // Mount DiT + Video VAE encoder/decoder + optional Audio VAE
    // onto ONE unified `CheckpointWeightStore`!
    mount_h3_dit_on_store(store, "model", Arc::clone(primary_ck), trunk_name)?;
    let outlier_key_blocks = detect_outlier_key_blocks(store, "model", cfg.num_layers);
    let block_norm_weights =
        load_h3_block_norm_weights_from_store(store, "model", cfg.num_layers, cfg.hidden_size as usize);

    let video_enc_dtype =
        mount_h3_vae_on_store(store, VAE_ENCODER_SLOT, Arc::clone(vae_ck), vae_comp_name, H3DecoderMode::Video3d)
            .map_err(|e| ModelError::Weights(format!("mount H3VaeEncoder: {e}")))?;
    let video_dec_dtype =
        mount_h3_vae_on_store(store, VAE_DECODER_SLOT, Arc::clone(vae_ck), vae_comp_name, H3DecoderMode::Video3d)
            .map_err(|e| ModelError::Weights(format!("mount H3ViTDecoder: {e}")))?;
    let has_decoder_proj_in = store.contains(VAE_DECODER_SLOT, "decoder.proj_in.weight");
    let video_dec_comp = vae_ck
        .component(vae_comp_name)
        .map_err(|e| ModelError::Weights(e.to_string()))?;
    let video_dec_cfg = H3ViTDecoderConfig::from_config(video_dec_comp, H3DecoderMode::Video3d)
        .map_err(|e| ModelError::InvalidInput(format!("H3ViTDecoder config: {e}")))?;

    let (audio_cfg, has_audio_vae) = if let Some(ck) = audio_vae_ck {
        let audio_comp = ck
            .component("audio_vae")
            .map_err(|e| ModelError::Weights(e.to_string()))?;
        let audio_cfg = H3AudioVaeConfig::from_config(audio_comp)
            .map_err(|e| ModelError::InvalidInput(format!("H3AudioVae config: {e}")))?;
        mount_h3_audio_vae_checkpoint(&audio_cfg, ck, store, H3_AUDIO_VAE_SLOT)
            .map_err(|e| ModelError::Weights(format!("mount H3AudioVae: {e}")))?;
        (audio_cfg, true)
    } else {
        (H3AudioVaeConfig::canonical(), false)
    };

    let fallback_variant = weights
        .resource::<String>(VARIANT_NAME_RESOURCE_KEY)
        .map(|s| (*s).clone())
        .unwrap_or_else(|| "minimax-h3-fl2va".to_owned());
    let vae_identity = format!("{}:{vae_comp_name}", vae_ck.id().sha256);

    resources.insert(
        H3_VIDEO_META_RESOURCE_KEY.to_owned(),
        Arc::new(H3VideoSessionMeta {
            model_cfg: cfg,
            fallback_variant,
            outlier_key_blocks,
            block_norm_weights,
            video_enc_cfg: H3VaeEncoderConfig::canonical(),
            video_enc_dtype,
            video_dec_cfg,
            video_dec_dtype,
            has_decoder_proj_in,
            audio_cfg,
            has_audio_vae,
            vae_identity,
            is_cuda: engine.is_cuda(),
            reference_memo: Mutex::new(H3ReferenceMemo::default_bounded()),
        }),
    );
    Ok(())
}

/// Mounts the latent upscaler that only an upscale brings, and leaves its config and dtype for it.
pub(crate) fn mount_h3_latent_upscaler(
    store: &CheckpointWeightStore,
    weights: &WeightSlots,
    resources: &mut BTreeMap<String, Arc<dyn Any + Send + Sync>>,
) -> ModelResult<()> {
    let Some(checkpoint) = weights.checkpoint(LATENT_UPSCALER_SLOT).or_else(|| weights.checkpoint_by_leaf(LATENT_UPSCALER_SLOT)) else {
        return Ok(());
    };
    let component = ["upscaler", "latent_upsampler", "upsampler"]
        .into_iter()
        .find(|c| checkpoint.header().component(c).is_some())
        .ok_or_else(|| ModelError::Weights("the latent upscaler's checkpoint has no upscaler".into()))?;
    let config = mount_latent_resizer_3d(checkpoint, component, store, LATENT_UPSCALER_SLOT)
        .map_err(|e| ModelError::Weights(format!("mount LatentResizer3D: {e}")))?;
    let first = checkpoint.component(component).ok().and_then(|c| c.tensors.iter().find(|t| t.key == "conv_in.weight"));
    let dtype = match first.map(|t| &t.dtype) {
        Some(tensorfs::format::Dtype::F32) => DType::F32,
        Some(tensorfs::format::Dtype::F16) => DType::Fp16,
        _ => DType::Bf16,
    };
    resources.insert(H3_LATENT_UPSCALER_RESOURCE_KEY.to_owned(), Arc::new((config, dtype)));
    Ok(())
}

/// Resolve custom MiniMax-H3 / Orbit / Regenerate-2K request adapter overlays with deterministic
/// fingerprint short-circuiting so warm sessions reuse already-baked GPU LoRA weights (`8.7 ms`
/// warm PDD-8 path — ZERO duplicate safetensors parses or 18.4 GiB re-bakes!).
pub(crate) fn resolve_h3_request_adapters(
    hints: &EntrypointPrepareHints,
    weights: &WeightSlots,
    held: &mut HeldAdapters<'_>,
) -> ModelResult<Option<ResolvedRequestAdapters>> {
    let prepared = hints
        .prepared_state::<MinimaxH3PreparedRequest>()
        .ok_or_else(|| {
            ModelError::Execution("missing prepared MinimaxH3PreparedRequest in hints".into())
        })?;

    match prepared.as_ref() {
        MinimaxH3PreparedRequest::Standard(req) => {
            let req = req.as_ref();
            let trunk = req.target_trunk();
            let mut checkpoints = select_minimax_h3_checkpoints_from_weights(weights, trunk);
            checkpoints.plate_lora = resolve_h3_plate_lora_from_weights(weights, req.plate)?;
            let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
                ModelError::Weights("MiniMax-H3 GPU invoke missing primary DiT checkpoint".into())
            })?;
            let (trunk_name, effective_trunk) = resolve_effective_trunk(primary_ck, trunk);
            let plate = match (req.plate, checkpoints.plate_lora.as_deref()) {
                (Some(mode), Some(checkpoint)) => Some(BoundH3Plate {
                    mode,
                    checkpoint,
                    primary: primary_ck,
                    strength: strength_asked(weights, &[mode.as_str(), &format!("edit.models.{}", mode.as_str())])
                        .unwrap_or(mode.default_strength()),
                }),
                (Some(mode), None) => {
                    return Err(ModelError::Weights(format!(
                        "missing H3 edit adapter for {}",
                        mode.as_str()
                    )));
                }
                (None, _) => None,
            };
            ensure_h3_turbo_overlay_present(req.turbo, checkpoints.pdd8_checkpoint.is_some())?;

            let mut fingerprint = vec![format!("standard:{effective_trunk:?}:turbo={}", req.turbo)];
            if req.turbo
                && let Some(ck) = checkpoints.pdd8_checkpoint.as_ref()
            {
                fingerprint.push(format!(
                    "pdd8:{effective_trunk:?}|checkpoint:{}|pdd8_overlay|{}",
                    ck.id().sha256,
                    1.0_f32.to_bits()
                ));
            }
            if let Some(p) = plate {
                fingerprint.push(format!(
                    "{}|{}|plate_lora|{}",
                    p.mode.as_str(),
                    p.checkpoint.id().sha256,
                    p.strength.to_bits()
                ));
            }
            if held.serve(&fingerprint) {
                return Ok(None);
            }

            let cfg = load_h3_trunk_config(primary_ck, trunk_name, false)?;
            let mut stack = H3AdapterStack::new();
            let mut applied_names = Vec::new();
            let pdd8_meta = load_pdd8_turbo_into_stack(
                primary_ck,
                trunk_name,
                effective_trunk,
                &cfg,
                checkpoints.pdd8_checkpoint.as_deref(),
                req.turbo,
                &mut stack,
                &mut applied_names,
            )?;
            if let Some(p) = plate {
                if effective_trunk != MinimaxH3Variant::Ref2va {
                    return Err(ModelError::Strassen(Error::Config(
                        "H3 edit adapter requires the matching Ref2VA mode".into(),
                    )));
                }
                p.push(&mut stack)?;
                if p.strength != 0.0 {
                    applied_names.push(p.mode.as_str().to_owned());
                }
            }
            let H3ResolvedAdapterStack {
                lora_set,
                adaln_curves,
            } = stack.into_parts();
            let adaln_curves = (!adaln_curves.is_empty()).then(|| Arc::new(adaln_curves));
            let lora_set = (!lora_set.is_empty()).then(|| Arc::new(lora_set));
            let plate_adapter_receipt = plate
                .map(|p| p.receipt(lora_set.as_deref(), adaln_curves.as_deref()))
                .transpose()?;
            finish_h3_adapter_resolution(
                fingerprint,
                lora_set.unwrap_or_else(LoraSet::empty_arc),
                adaln_curves,
                H3RequestAdapterBundle {
                    pdd8_heads: pdd8_meta.heads,
                    adaln_tables: pdd8_meta.adaln_tables,
                    adaln_curves: None,
                    pdd8_manifest_sha256: pdd8_meta.manifest_sha256,
                    applied_names,
                    plate_adapter_receipt,
                },
                &cfg,
            )
        }
        MinimaxH3PreparedRequest::Orbit(orbit_req) => {
            let checkpoints =
                select_minimax_h3_checkpoints_from_weights(weights, MinimaxH3Variant::Ref2va);
            let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
                ModelError::Weights("MiniMax-H3 Orbit missing primary DiT checkpoint".into())
            })?;
            let (trunk_name, effective_trunk) =
                resolve_effective_trunk(primary_ck, MinimaxH3Variant::Ref2va);
            let orb_ck = resolve_orbit_orb360_lora_from_weights(weights)?;
            let orb_strength = strength_asked(weights, &["lora", "orbit.models.lora"]).unwrap_or(H3_ORB360_DEFAULT_STRENGTH);
            ensure_h3_turbo_overlay_present(orbit_req.turbo, checkpoints.pdd8_checkpoint.is_some())?;
            let pdd8_sha = checkpoints
                .pdd8_checkpoint
                .as_ref()
                .map_or("none", |ck| ck.id().sha256.as_str());
            let fingerprint = vec![
                format!("orbit:{effective_trunk:?}:turbo={}", orbit_req.turbo),
                format!("pdd8:{pdd8_sha}"),
                format!("orb360:{}|{}", orb_ck.id().sha256, orb_strength.to_bits()),
            ];
            if held.serve(&fingerprint) {
                return Ok(None);
            }

            let cfg = load_h3_trunk_config(primary_ck, trunk_name, false)?;
            let mut stack = H3AdapterStack::new();
            let mut applied_names = Vec::new();
            let pdd8_meta = load_pdd8_turbo_into_stack(
                primary_ck,
                trunk_name,
                effective_trunk,
                &cfg,
                checkpoints.pdd8_checkpoint.as_deref(),
                orbit_req.turbo,
                &mut stack,
                &mut applied_names,
            )?;
            if orb_strength != 0.0 {
                let mut loaded_orb = load_orb360_lora_from_checkpoint(&orb_ck, orb_strength)?;
                applied_names.push(loaded_orb.name.clone());
                loaded_orb.adapter.name = format!("orb360:{}", orb_ck.id().sha256);
                stack.push(loaded_orb);
            }
            let H3ResolvedAdapterStack {
                lora_set,
                adaln_curves,
            } = stack.into_parts();
            let adaln_curves = (!adaln_curves.is_empty()).then(|| Arc::new(adaln_curves));
            finish_h3_adapter_resolution(
                fingerprint,
                Arc::new(lora_set),
                adaln_curves,
                H3RequestAdapterBundle {
                    pdd8_heads: pdd8_meta.heads,
                    adaln_tables: pdd8_meta.adaln_tables,
                    adaln_curves: None,
                    pdd8_manifest_sha256: pdd8_meta.manifest_sha256,
                    applied_names,
                    plate_adapter_receipt: None,
                },
                &cfg,
            )
        }
        MinimaxH3PreparedRequest::Upscale(up_req) => {
            let checkpoints =
                select_minimax_h3_checkpoints_from_weights(weights, MinimaxH3Variant::Fl2va);
            let primary_ck = checkpoints.primary.as_ref().ok_or_else(|| {
                ModelError::Weights(
                    "minimax-h3/upscale GPU invoke missing primary FL2VA DiT checkpoint".into(),
                )
            })?;
            let trunk_name = if primary_ck.header().component("transformer").is_some() {
                "transformer"
            } else {
                return Err(ModelError::Weights(
                    "minimax-h3/upscale requires the FL2VA `transformer` component".into(),
                ));
            };
            let reg_sha = checkpoints
                .upscale_lora
                .as_ref()
                .map_or("none", |c| c.id().sha256.as_str());
            // The same LoRA serves every size. Only one without a table of its own steps has one made for this start.
            let start = match &checkpoints.upscale_lora {
                Some(ck) if upscale_2k_layout(ck)?.is_some() => None,
                _ => Some(up_req.strength.to_bits()),
            };
            let fingerprint = vec![format!("upscale:{reg_sha}:{start:?}")];
            if held.serve(&fingerprint) {
                return Ok(None);
            }

            let cfg = load_h3_trunk_config(primary_ck, trunk_name, false)?;
            let mut prebuilt_overlay = if let Some(ref reg_ck) = checkpoints.upscale_lora {
                let fallback_plan = Upscale2kPlan::build(
                    2,
                    (H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH),
                    up_req.resolution,
                    up_req.strength,
                    up_req.preset,
                )
                .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                Some(load_upscale_2k_overlay_from_checkpoint(
                    reg_ck,
                    &cfg,
                    &fallback_plan.adaln_layout,
                )?)
            } else {
                None
            };
            if prebuilt_overlay
                .as_ref()
                .is_none_or(|ov| ov.adaln_tables.is_none())
                && let Some(base_tables) =
                    load_base_adaln_tables_from_checkpoint(primary_ck, trunk_name, &cfg)?
            {
                if let Some(ref mut ov) = prebuilt_overlay {
                    ov.adaln_tables = Some(base_tables);
                } else {
                    prebuilt_overlay = Some(LoadedUpscale2kOverlay {
                        adapter_name: String::new(),
                        lora_set: None,
                        adaln_tables: Some(base_tables),
                        adaln_curves: None,
                    });
                }
            }
            let (loras, adaln_tables, adaln_curves, applied_names) = if let Some(ov) = prebuilt_overlay {
                let names = (!ov.adapter_name.is_empty())
                    .then_some(ov.adapter_name)
                    .into_iter()
                    .collect();
                (
                    ov.lora_set.unwrap_or_else(LoraSet::empty_arc),
                    ov.adaln_tables,
                    ov.adaln_curves,
                    names,
                )
            } else {
                (LoraSet::empty_arc(), None, None, Vec::new())
            };
            finish_h3_adapter_resolution(
                fingerprint,
                loras,
                adaln_curves,
                H3RequestAdapterBundle {
                    adaln_tables,
                    applied_names,
                    ..Default::default()
                },
                &cfg,
            )
        }
    }
}
