//! Runtime-owned typed wire boundary (`Owner decision 2026-12-22`, `cr-455`).
//!
//! Owns 100% of request JSON normalization, retired-field refusal, runtime override extraction,
//! single-pass `ModelInputs` decoding (with scoped `cr-359` raw-path deferral), and in-place
//! `StagedInputs` resolution so model crates NEVER import or parse raw `serde_json::Value` for
//! requests and NEVER suffer quadruple JSON parsing.

#![forbid(unsafe_code)]

use std::any::Any;
use std::sync::{Arc, Mutex};

use cozy_plugin_spec::{ModelSpec, SchemaError, StagedInputs, with_deferred_unstageable_media};
use serde_json::Value;
use strassen::author::registry::OperationRegistration;

use crate::entrypoint_pkg::PrepareMeta;
use crate::error::{ModelError, Result};
use crate::prepare::{normalize_request_for_spec, take_wire_field};

/// Declarative runtime-boundary wire options handled ONCE by `cozy-runtime` / `strassen-model`
/// before decoding the entrypoint's typed `ModelInputs` struct — keeping 100% of request JSON
/// parsing out of model crates while preserving exact published `ModelSpec` / `WireSchema` hashes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BoundaryWirePolicy {
    /// Extract optional `width` / `height` pixel overrides on non-upscale entrypoints.
    pub allow_dimensions: bool,
    /// Extract optional `steps` override on `generate_turbo` when the catalog type omits `steps`.
    pub allow_turbo_steps_override: bool,
    /// Accept `num_images` / `batch_size` on `generate`, enforcing `1..=16` and refusing `> 1`
    /// on single-image output schemas (`cl-1453`).
    pub enforce_single_image_count: bool,
}

impl BoundaryWirePolicy {
    /// Strict catalog-only wire decoding with zero runtime-boundary overrides.
    pub const fn strict() -> Self {
        Self {
            allow_dimensions: false,
            allow_turbo_steps_override: false,
            enforce_single_image_count: false,
        }
    }

    /// Standard Image DiT boundary (`width`/`height` overrides + `generate_turbo` `steps` override).
    pub const fn image_dit() -> Self {
        Self {
            allow_dimensions: true,
            allow_turbo_steps_override: true,
            enforce_single_image_count: false,
        }
    }

    /// Single-image Image DiT boundary (`width`/`height` overrides + `num_images`/`batch_size` guard).
    pub const fn image_dit_single() -> Self {
        Self {
            allow_dimensions: true,
            allow_turbo_steps_override: false,
            enforce_single_image_count: true,
        }
    }
}

/// Typed runtime-boundary overrides extracted ONCE before decoding the entrypoint's `ModelInputs`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BoundaryOverrides {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub steps: Option<i64>,
}

/// Borrowed reference to an already-decoded, staged-resolved concrete `#[entrypoint]` input.
pub struct TypedInput<'a>(&'a (dyn Any + Send + Sync));

impl<'a> TypedInput<'a> {
    #[inline]
    pub fn new(inner: &'a (dyn Any + Send + Sync)) -> Self {
        Self(inner)
    }

    /// Downcast to the entrypoint's concrete typed `ModelInputs` struct.
    pub fn downcast_ref<I: 'static>(&self) -> Result<&'a I> {
        self.0.downcast_ref::<I>().ok_or_else(|| {
            ModelError::Execution(format!(
                "typed entrypoint input mismatch: expected `{}`",
                std::any::type_name::<I>()
            ))
        })
    }
}

/// Move-once handle carrying an already-decoded concrete `#[entrypoint]` input from
/// `PrepareRequest` -> `Invoke` (in-place `resolve_staged`) -> `OperationRegistry::dispatch_decoded`
/// with **zero** JSON re-parsing and zero `Clone` requirement on `I` (`cr-455`).
#[derive(Clone, Default)]
pub struct PreparedInput(Arc<Mutex<Option<Box<dyn Any + Send + Sync>>>>);

impl std::fmt::Debug for PreparedInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let present = self.0.lock().unwrap_or_else(|e| e.into_inner()).is_some();
        f.debug_struct("PreparedInput")
            .field("present", &present)
            .finish()
    }
}

impl PreparedInput {
    pub fn new(boxed: Box<dyn Any + Send + Sync>) -> Self {
        Self(Arc::new(Mutex::new(Some(boxed))))
    }

    pub fn is_present(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    pub fn with_ref<R>(&self, f: impl FnOnce(&(dyn Any + Send + Sync)) -> Result<R>) -> Result<R> {
        let guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let boxed = guard
            .as_deref()
            .ok_or_else(|| ModelError::Execution("decoded entrypoint input already consumed".into()))?;
        f(boxed)
    }

    pub fn with_mut<R>(
        &self,
        f: impl FnOnce(&mut (dyn Any + Send + Sync)) -> Result<R>,
    ) -> Result<R> {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let boxed = guard
            .as_deref_mut()
            .ok_or_else(|| ModelError::Execution("decoded entrypoint input already consumed".into()))?;
        f(boxed)
    }

    pub fn take(&self) -> Option<Box<dyn Any + Send + Sync>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

/// Pure typed context passed into a model's typed prepare callback — ZERO raw `serde_json::Value`!
#[derive(Debug, Clone, Copy)]
pub struct TypedPrepareCtx<'a> {
    pub target_package: &'static str,
    pub entrypoint: &'a str,
    pub meta: &'a PrepareMeta,
    pub overrides: &'a BoundaryOverrides,
    /// `true` once `Invoke` staged inputs have been resolved in-place onto `&Input`;
    /// `false` during `PrepareRequest`.
    pub is_staged: bool,
    /// Optional staged inputs map (populated when `is_staged == true`) for dynamic batch/history
    /// payloads (`prompts: Vec<Value>`, `messages: Vec<Value>`) carrying nested image/video refs.
    pub staged: Option<&'a StagedInputs>,
}

/// Live decoded boundary state retained between `PrepareRequest` and `Invoke` so staged media
/// resolution mutates the decoded `ModelInputs` IN PLACE with zero JSON re-parsing.
pub struct PreparedBoundaryState {
    pub spec: &'static ModelSpec,
    pub canonical_entrypoint: String,
    pub registration: &'static OperationRegistration,
    pub meta: PrepareMeta,
    pub overrides: BoundaryOverrides,
    pub decoded_input: PreparedInput,
}

/// Normalize, validate, extract declarative [`BoundaryOverrides`], and decode the entrypoint's
/// typed `ModelInputs` struct **ONCE** at the runtime boundary (`cr-455`).
pub fn decode_boundary_request(
    spec: &'static ModelSpec,
    registration: &'static OperationRegistration,
    policy: BoundaryWirePolicy,
    payload: Value,
    meta: &PrepareMeta,
) -> Result<PreparedBoundaryState> {
    let ep = registration.name;
    let mut norm = normalize_request_for_spec(spec, ep, payload)?;
    let mut overrides = BoundaryOverrides::default();

    if policy.allow_dimensions && ep != "upscale" {
        overrides.width = take_wire_field(&mut norm, ep, "width", &[])?;
        overrides.height = take_wire_field(&mut norm, ep, "height", &[])?;
    }
    if policy.allow_turbo_steps_override && ep == "generate_turbo" {
        overrides.steps = take_wire_field(&mut norm, ep, "steps", &[])?;
    }
    if policy.enforce_single_image_count && ep == "generate" {
        let provided_num_images = norm
            .get("num_images")
            .or_else(|| norm.get("batch_size"))
            .is_some();
        let num_images = take_wire_field::<u32>(&mut norm, ep, "num_images", &["batch_size"])?;
        if provided_num_images && num_images.is_none() {
            return Err(SchemaError::InvalidType {
                field: "num_images".into(),
                message: "expected a count".into(),
            }
            .into());
        }
        let num_images = num_images.unwrap_or(1);
        if !(1..=16).contains(&num_images) {
            return Err(SchemaError::OutOfRangeI64 {
                field: "num_images".into(),
                value: num_images.into(),
                min: 1,
                max: 16,
            }
            .into());
        }
        if num_images > 1 {
            let reason = if meta.single_image_output {
                format!(
                    "entrypoint {ep:?} declares a single-image output schema and cannot return num_images={num_images}"
                )
            } else {
                format!(
                    "{} entrypoint {ep:?} produces a single image and cannot return num_images={num_images}",
                    spec.title
                )
            };
            return Err(ModelError::InvalidInput(reason));
        }
    }

    let boxed = with_deferred_unstageable_media(|| (registration.decode_input)(norm))?;

    Ok(PreparedBoundaryState {
        spec,
        canonical_entrypoint: ep.to_owned(),
        registration,
        meta: meta.clone(),
        overrides,
        decoded_input: PreparedInput::new(boxed),
    })
}

/// Resolve all staged media references IN PLACE on an already-decoded [`PreparedBoundaryState`]
/// — **zero** JSON re-parsing, preserving `cr-359` `UnresolvedStagedMedia` refusal even against
/// poisoned [`StagedInputs`] (`cr-455`).
pub fn resolve_boundary_staged(
    state: &mut PreparedBoundaryState,
    staged: &StagedInputs,
) -> Result<()> {
    let resolve_fn = state.registration.resolve_staged;
    state
        .decoded_input
        .with_mut(|any| Ok((resolve_fn)(any, staged)?))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use cozy_plugin_spec::{
        MediaKind, ModelInputs as _, ModelSpec, OutputKind, PromptingSpec, ResolvedStagedMedia,
        RuntimeKind, StagedMedia, entrypoint_spec,
    };
    use serde_json::json;
    use strassen::author::CheckpointWeightStore;
    use strassen::prelude::{ModelInputs, Request, entrypoint};
    use strassen::{Engine, SmArch};

    use super::*;
    use crate::{
        EntrypointPrepareHints, HostAuthorSession, LocalRunHarness, TypedEntrypointPackage,
        staged_media_digest,
    };

    #[derive(Debug, PartialEq, ModelInputs)]
    #[cozy(entrypoint = "render", summary = "Boundary single-parse proof")]
    struct BoundaryProbeInput {
        #[cozy(default = "")]
        prompt: String,
        #[cozy(staged_media(image))]
        image: Option<StagedMedia>,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct PreparedTag {
        label: String,
        digest: String,
    }

    #[entrypoint(package = "_/boundary-probe")]
    async fn render(req: &mut Request<'_>, input: BoundaryProbeInput) -> strassen::prelude::Result<String> {
        let BoundaryProbeInputFields { prompt, image } = input.into_fields();
        let tag = req.prepared::<PreparedTag>().expect("typed prepared state");
        let resolved_ok = image.as_ref().is_some_and(StagedMedia::is_resolved);
        Ok(format!("{prompt}|{}|{}|{resolved_ok}", tag.label, tag.digest))
    }

    const PROBE_EPS: &[cozy_plugin_spec::EntrypointSpec] =
        &[entrypoint_spec::<BoundaryProbeInput>(OutputKind::Text)];

    const PROBE_SPEC: ModelSpec = ModelSpec {
        id: "_/boundary-probe",
        aliases: &[],
        release: "0.30.0",
        revision: 1,
        updated_at: "2026-12-22",
        title: "Boundary Probe",
        summary: "Proves single-parse + in-place staged resolution + req.prepared",
        runtime: RuntimeKind::Strassen,
        family: "boundary-probe",
        application: "boundary_probe:app",
        entrypoints: PROBE_EPS,
        slots: &[],
        parallel_degrees: &[1],
        canvas: None,
        prompting: PromptingSpec::NONE,
        prompting_profiles: &[],
        prompt_guide: None,
        recipes: &[],
        retired_fields: &[],
        capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
    };

    #[test]
    fn typed_boundary_decodes_once_resolves_in_place_reuses_sha256_and_dispatches_typed() {
        let pkg = TypedEntrypointPackage::new(&PROBE_SPEC)
            .with_entrypoint(&RENDER_REGISTRATION, |input: &BoundaryProbeInput, ctx| {
                let digest = input
                    .image
                    .as_ref()
                    .filter(|_| ctx.is_staged)
                    .map(staged_media_digest)
                    .unwrap_or_default();
                let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
                hints.set_prepared_state(PreparedTag {
                    label: format!("w={:?}", ctx.overrides.width),
                    digest,
                });
                Ok(hints)
            })
            .with_wire_policy(BoundaryWirePolicy::image_dit());

        let (mut state, pre_hints) = pkg
            .begin_prepare(
                "render",
                json!({ "prompt": "sunrise", "image": "img0", "width": 768 }),
                &PrepareMeta::default(),
            )
            .expect("PrepareRequest decodes once");
        assert!(pre_hints.resolved_slot_configs.is_empty());
        assert_eq!(
            pre_hints.prepared_state::<PreparedTag>().unwrap().label,
            "w=Some(768)"
        );

        // Provide precomputed sha256 on a non-existent path: proves zero disk I/O for digest!
        let mut staged = StagedInputs::new();
        let mut item =
            ResolvedStagedMedia::from_path("img0", MediaKind::Image, PathBuf::from("/no/such/file.png"));
        item.sha256 = Some("a".repeat(64));
        staged.insert(item);

        let post_hints = pkg
            .resolve_staged_prepare(&mut state, &staged)
            .expect("in-place staged resolution succeeds without JSON re-parse");
        let tag = post_hints.prepared_state::<PreparedTag>().unwrap();
        assert_eq!(tag.digest, format!("sha256:{}", "a".repeat(64)));
        assert!(post_hints.decoded_input.is_present());

        let reg = pkg.build_registry().unwrap();
        let engine = Engine::cpu(SmArch::Sm120);
        let mut host =
            HostAuthorSession::open_cpu(Arc::clone(&engine), Arc::new(CheckpointWeightStore::new()))
                .unwrap();
        let mut harness = LocalRunHarness::new().with_engine(engine);
        let mut env = harness.env();
        let outcome = host
            .run_entrypoint(
                &mut env,
                &reg,
                "_/boundary-probe",
                "render",
                Some(RENDER.schema_hash()),
                &post_hints,
                Default::default(),
            )
            .expect("zero-reparse dispatch_decoded succeeds");
        assert_eq!(
            outcome.value,
            json!(format!("sunrise|w=Some(768)|sha256:{}|true", "a".repeat(64)))
        );
        // Decoded input was moved once (not cloned or re-parsed).
        assert!(!post_hints.decoded_input.is_present());
    }
}
