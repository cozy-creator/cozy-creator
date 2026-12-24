//! Authoritative multi-GPU Ulysses Sequence Parallelism capability registry (`cozy-creator#4651`,
//! `cl-1444`, `cl-1499`, Owner decision 2026-12-24).
//!
//! All multi-GPU execution runs under Option B (one worker process per GPU, `ProcessGroup::from_rank_comm`
//! over `NcclProcessRankComm`, scheduled exclusively by `Engine::NodeScheduler`).
//!
//! `Hello::parallel_capabilities` is derived strictly from [`PluginRegistry::operations()`]
//! (`OperationDescriptor::ranks` emitted by `#[entrypoint(ranks = [...])]`), gated by CUDA
//! compilation and the startup NCCL `ncclCommRevoke` probe — zero hardcoded family allowlists.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use executor_api::ParallelCapability;

use crate::plugin_host::PluginRegistry;

fn builtin_plugin_registry() -> &'static PluginRegistry {
    static REGISTRY: OnceLock<PluginRegistry> = OnceLock::new();
    REGISTRY.get_or_init(PluginRegistry::default_builtin)
}

/// Default minimum packed sequence token count before engaging Ulysses on NVLink/NVSwitch.
pub const DEFAULT_MIN_TOKENS_NVLINK: usize = 10_000;

/// Default minimum packed sequence token count before engaging Ulysses on PCIe Gen4/5.
pub const DEFAULT_MIN_TOKENS_PCIE: usize = 24_000;

/// Return `true` iff CUDA is compiled in AND the cached startup NCCL probe confirms `libnccl.so.2`
/// loaded cleanly and exports `ncclCommRevoke` (NCCL >= 2.28).
///
/// Logs once when CUDA is compiled in but multi-GPU degrees are disabled due to missing NCCL or
/// missing `ncclCommRevoke`.
pub fn nccl_multi_gpu_ready() -> bool {
    #[cfg(feature = "cuda")]
    {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        let probe = strassen::internal::nccl_ffi::probe_nccl();
        if !probe.supports_multi_gpu() {
            LOGGED.call_once(|| {
                let reason = probe
                    .unavailable_reason
                    .as_deref()
                    .unwrap_or("NCCL or ncclCommRevoke unavailable");
                tracing::warn!(
                    nccl_available = probe.available,
                    nccl_version = ?probe.version,
                    has_comm_revoke = probe.has_comm_revoke,
                    "disabling multi-GPU Ulysses degrees (>1); advertising only [1]: {reason}"
                );
            });
            return false;
        }
        true
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Return the truthful, compiled-in multi-GPU [`ParallelCapability`] list advertised in `Hello`.
///
/// - Strictly returns an empty list when compiled without `--features cuda` (fail closed).
/// - Under `--features cuda`, derives per-family/entrypoint degrees directly from registered
///   `#[entrypoint(ranks = [...])]` operations in [`PluginRegistry::operations()`], advertising
///   degrees `> 1` ONLY when the cached startup NCCL probe reports `libnccl.so.2` loaded AND
///   `has_comm_revoke() == true`; otherwise advertises only `[1]`.
pub fn compiled_parallel_capabilities() -> Vec<ParallelCapability> {
    parallel_capabilities_for_probe(cfg!(feature = "cuda"), nccl_multi_gpu_ready())
}

/// Deterministic capability registry builder parameterized by `cuda_compiled` (for offline tests).
pub fn parallel_capabilities_for(cuda_compiled: bool) -> Vec<ParallelCapability> {
    parallel_capabilities_for_probe(cuda_compiled, cuda_compiled)
}

/// Deterministic capability registry builder parameterized by `(cuda_compiled, nccl_revoke_ready)`.
pub fn parallel_capabilities_for_probe(
    cuda_compiled: bool,
    nccl_revoke_ready: bool,
) -> Vec<ParallelCapability> {
    parallel_capabilities_for_registry(builtin_plugin_registry(), cuda_compiled, nccl_revoke_ready)
}

/// Derive [`ParallelCapability`] entries directly from `registry.operations()` (`OperationDescriptor::ranks`),
/// gated by `(cuda_compiled, nccl_revoke_ready)` with zero hardcoded family allowlists (`cl-1499`).
pub fn parallel_capabilities_for_registry(
    registry: &PluginRegistry,
    cuda_compiled: bool,
    nccl_revoke_ready: bool,
) -> Vec<ParallelCapability> {
    if !cuda_compiled {
        return Vec::new();
    }
    let mut grouped: BTreeMap<(String, Vec<u32>), Vec<String>> = BTreeMap::new();
    for desc in registry.operations().describe_all() {
        let mut raw_degrees: Vec<u32> = desc
            .ranks
            .iter()
            .copied()
            .filter_map(|d| u32::try_from(d).ok().filter(|&v| v >= 1))
            .collect();
        raw_degrees.sort_unstable();
        raw_degrees.dedup();
        if !raw_degrees.iter().any(|&d| d > 1) {
            continue;
        }
        let supported_degrees = if nccl_revoke_ready {
            raw_degrees
        } else {
            vec![1]
        };
        let family = registry
            .resolve(desc.package)
            .map(|pkg| normalize_parallel_family(pkg.spec().family_name()).to_owned())
            .unwrap_or_else(|| normalize_parallel_family(desc.package).to_owned());
        let eps = grouped.entry((family, supported_degrees)).or_default();
        if !eps.iter().any(|ep| ep == desc.name) {
            eps.push(desc.name.to_owned());
        }
    }
    grouped
        .into_iter()
        .map(|((family, supported_degrees), entrypoints)| ParallelCapability {
            family,
            entrypoints,
            supported_degrees,
            min_tokens_nvlink: DEFAULT_MIN_TOKENS_NVLINK,
            min_tokens_pcie: DEFAULT_MIN_TOKENS_PCIE,
        })
        .collect()
}

/// Normalize external package/family slugs (`"_/minimax-h3"`, `"ltx-2.5"`) to canonical runtime family.
pub fn normalize_parallel_family(family: &str) -> &str {
    let trimmed = family.trim();
    if let Some(spec) = cozy_model_catalog::find_spec(trimmed) {
        return spec.family_name();
    }
    let leaf = trimmed.rsplit('/').next().unwrap_or(trimmed);
    cozy_model_catalog::shared::canonical_catalog_family(leaf)
}

/// Look up compiled-in multi-GPU capability for `(family, entrypoint)`.
pub fn lookup_parallel_capability(family: &str, entrypoint: &str) -> Option<ParallelCapability> {
    lookup_parallel_capability_in(&compiled_parallel_capabilities(), family, entrypoint)
}

/// Look up multi-GPU capability for `(family, entrypoint)` inside an explicit capability slice.
pub fn lookup_parallel_capability_in(
    caps: &[ParallelCapability],
    family: &str,
    entrypoint: &str,
) -> Option<ParallelCapability> {
    let norm = normalize_parallel_family(family);
    caps.iter()
        .find(|cap| {
            normalize_parallel_family(&cap.family) == norm
                && (cap.entrypoints.is_empty()
                    || cap.entrypoints.iter().any(|ep| ep == entrypoint))
        })
        .cloned()
}

/// Return `true` iff this runtime binary supports executing `(family, entrypoint)` at `degree`.
pub fn supports_multi_gpu_target(family: &str, entrypoint: &str, degree: usize) -> bool {
    if degree <= 1 {
        return true;
    }
    let Ok(deg_u32) = u32::try_from(degree) else {
        return false;
    };
    lookup_parallel_capability(family, entrypoint)
        .is_some_and(|cap| cap.supported_degrees.contains(&deg_u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_capabilities_derived_directly_from_entrypoint_ranks() {
        assert!(parallel_capabilities_for(false).is_empty());

        let caps = parallel_capabilities_for(true);
        assert_eq!(caps.len(), 1);
        let h3 = &caps[0];
        assert_eq!(h3.family, "minimax-h3");
        assert_eq!(h3.supported_degrees, vec![1, 2, 4, 7, 8]);

        // All 8 MiniMax-H3 + Orbit #[entrypoint(ranks = [1, 2, 4, 7, 8])] ops are advertised.
        for ep in [
            "generate",
            "fl2va_segment",
            "ref2va_segment",
            "edit",
            "retake",
            "upscale",
            "regenerate_shot",
            "orbit",
        ] {
            assert!(
                lookup_parallel_capability_in(&caps, "minimax-h3", ep).is_some(),
                "expected minimax-h3/{ep} in parallel_capabilities"
            );
        }

        // Single-GPU models & undeclared entrypoints stay strictly absent (fail closed!).
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3", "latent_upscale").is_none());
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3-image", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "p-h3-image", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "flux3-klein", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "qwen-image-2", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "birefnet", "remove_background").is_none());
        assert!(lookup_parallel_capability_in(&caps, "upscale-dat2", "upscale_image").is_none());
    }

    #[test]
    fn compiled_parallel_capabilities_agrees_with_plugin_registry_and_nccl_gating() {
        let caps_ready = parallel_capabilities_for_probe(true, true);
        let caps_no_nccl = parallel_capabilities_for_probe(true, false);
        assert_eq!(caps_ready.len(), caps_no_nccl.len());
        for cap in &caps_no_nccl {
            assert_eq!(
                cap.supported_degrees,
                vec![1],
                "{} must clamp to [1] without NCCL revoke",
                cap.family
            );
        }

        let registry = PluginRegistry::default_builtin();
        let spec_deg = |s: &cozy_plugin_spec::ModelSpec| {
            s.parallel_degrees
                .iter()
                .map(|&d| d as u32)
                .collect::<Vec<_>>()
        };
        for cap in &caps_ready {
            let pkg = registry
                .resolve(&cap.family)
                .expect("advertised family must be registered in PluginRegistry");
            assert_eq!(
                cap.supported_degrees,
                spec_deg(pkg.spec()),
                "family {} advertised degrees must equal spec parallel_degrees",
                cap.family
            );
        }

        assert_eq!(
            compiled_parallel_capabilities(),
            parallel_capabilities_for_probe(cfg!(feature = "cuda"), nccl_multi_gpu_ready())
        );
    }

    #[test]
    fn custom_entrypoint_ranks_advertise_automatically_without_runtime_allowlist() {
        use cozy_plugin_spec::{
            EntrypointCapabilities, EntrypointSpec, ModelInputs, ModelSpec, OutputKind,
            PromptingSpec, RuntimeKind, entrypoint_spec,
        };
        use strassen::prelude::*;
        use strassen_model::{EntrypointPrepareHints, TypedEntrypointPackage};

        #[derive(Debug, PartialEq, ModelInputs)]
        #[cozy(entrypoint = "render", summary = "Custom multi-GPU test op")]
        struct CustomInputs {
            prompt: String,
        }

        #[entrypoint(package = "_/custom-ulysses-test", ranks = [1, 2, 4])]
        async fn render(_req: &mut Request<'_>, _input: CustomInputs) -> AuthorResult<Image> {
            Err(AuthorError::InvalidOp {
                op: "render".into(),
                detail: "test only".into(),
            })
        }

        const EPS: &[EntrypointSpec] = &[entrypoint_spec::<CustomInputs>(OutputKind::Image)];
        const SPEC: ModelSpec = ModelSpec {
            id: "_/custom-ulysses-test",
            aliases: &[],
            release: "0.1.0",
            revision: 1,
            updated_at: "2026-12-24",
            title: "Custom Ulysses Test",
            summary: "Verifies zero-allowlist parallel_capabilities derivation",
            runtime: RuntimeKind::Strassen,
            family: "custom-ulysses",
            application: "custom_ulysses:app",
            entrypoints: EPS,
            slots: &[],
            parallel_degrees: &[1, 2, 4],
            canvas: None,
            prompting: PromptingSpec::NONE,
            prompting_profiles: &[],
            prompt_guide: None,
            recipes: &[],
            retired_fields: &[],
            capabilities: EntrypointCapabilities::DEFAULT,
        };

        let mut reg = PluginRegistry::new();
        reg.register_package(TypedEntrypointPackage::new(&SPEC).with_entrypoint(
            &RENDER_REGISTRATION,
            |_i: &CustomInputs, ctx| Ok(EntrypointPrepareHints::typed(ctx.entrypoint)),
        ))
        .unwrap();

        let caps = parallel_capabilities_for_registry(&reg, true, true);
        let found = lookup_parallel_capability_in(&caps, "custom-ulysses", "render")
            .expect("custom #[entrypoint(ranks = [1, 2, 4])] must auto-advertise");
        assert_eq!(found.supported_degrees, vec![1, 2, 4]);
    }
}
