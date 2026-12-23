//! Authoritative multi-GPU Ulysses Sequence Parallelism capability registry (`cozy-creator#4651`,
//! `cl-1444`, Owner decision D2).
//!
//! All multi-GPU execution runs under Option B (one worker process per GPU, `ProcessGroup::from_rank_comm`
//! over `NcclProcessRankComm`, scheduled exclusively by `Engine::NodeScheduler`). This module is
//! strictly the single-source-of-truth capability registry deriving compiled-in parallel degrees
//! from `cozy_model_catalog::ALL_SPECS`, `PluginRegistry`, and the startup NCCL probe.

use std::sync::OnceLock;

use executor_api::ParallelCapability;

use crate::plugin_host::PluginRegistry;

/// Wired multi-GPU Ulysses `(family, entrypoints)` pairs.
///
/// Supported parallelism degrees for each wired family are derived strictly from the single
/// authoritative catalog [`cozy_model_catalog::ALL_SPECS`] `spec.parallel_degrees` (which
/// [`strassen_model::ModelPlugin::parallel_degrees`] inherits verbatim without diverging).
const ULYSSES_WIRED_FAMILIES: &[(&str, &[&str])] = &[
    (
        "minimax-h3",
        &[
            "generate",
            "fl2va_segment",
            "ref2va_segment",
            "edit",
            "retake",
            "upscale",
            "regenerate_shot",
            "orbit",
        ],
    ),
    ("minimax-h3-image", &["generate", "edit"]),
    ("ltx25", &["generate", "retake"]),
    ("kandinsky-6", &["generate"]),
];

fn builtin_plugin_registry() -> &'static PluginRegistry {
    static REGISTRY: OnceLock<PluginRegistry> = OnceLock::new();
    REGISTRY.get_or_init(PluginRegistry::default_builtin)
}

fn supported_degrees_for_wired_family(family: &str, nccl_revoke_ready: bool) -> Vec<u32> {
    if !nccl_revoke_ready {
        return vec![1];
    }
    let norm = normalize_parallel_family(family);
    let raw_degrees: &'static [usize] = cozy_model_catalog::ALL_SPECS
        .iter()
        .find(|spec| normalize_parallel_family(spec.family) == norm)
        .map(|spec| spec.parallel_degrees)
        .or_else(|| {
            builtin_plugin_registry()
                .resolve(family)
                .map(|plugin| plugin.parallel_degrees())
        })
        .unwrap_or(&[1]);
    let mut degrees: Vec<u32> = raw_degrees
        .iter()
        .copied()
        .filter_map(|d| u32::try_from(d).ok().filter(|&v| v >= 1))
        .collect();
    degrees.sort_unstable();
    degrees.dedup();
    if degrees.is_empty() {
        degrees.push(1);
    }
    degrees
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
/// - Under `--features cuda`, derives per-family degrees from [`PluginRegistry`] /
///   [`cozy_model_catalog::ALL_SPECS`] (restricted to families with wired Ulysses multi-rank
///   support) and advertises degrees `> 1` ONLY when the cached startup NCCL probe reports
///   `libnccl.so.2` loaded AND `has_comm_revoke() == true`; otherwise advertises only `[1]`.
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
    if !cuda_compiled {
        return Vec::new();
    }
    ULYSSES_WIRED_FAMILIES
        .iter()
        .map(|&(family, entrypoints)| ParallelCapability {
            family: family.to_owned(),
            entrypoints: entrypoints.iter().map(|&ep| ep.to_owned()).collect(),
            supported_degrees: supported_degrees_for_wired_family(family, nccl_revoke_ready),
            min_tokens_nvlink: DEFAULT_MIN_TOKENS_NVLINK,
            min_tokens_pcie: DEFAULT_MIN_TOKENS_PCIE,
        })
        .collect()
}

/// Normalize external package/family slugs (`"ltx-2.5"` -> `"ltx25"`) to canonical runtime family.
pub fn normalize_parallel_family(family: &str) -> &str {
    let leaf = family.rsplit('/').next().unwrap_or(family);
    match leaf {
        "ltx-2.5" => "ltx25",
        other => other,
    }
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
            cap.family == norm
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
    fn parallel_capabilities_registry_truthfully_gates_four_flagship_models() {
        assert!(parallel_capabilities_for(false).is_empty());

        let caps = parallel_capabilities_for(true);
        assert_eq!(caps.len(), 4);

        // 4 wired flagship models & allowed entrypoints
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3", "generate").is_some());
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3", "ref2va_segment").is_some());
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3", "upscale").is_some());
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3", "regenerate_shot").is_some());
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3", "orbit").is_some());
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3-image", "generate").is_some());
        assert!(lookup_parallel_capability_in(&caps, "ltx25", "generate").is_some());
        assert!(lookup_parallel_capability_in(&caps, "ltx-2.5", "retake").is_some());
        assert!(lookup_parallel_capability_in(&caps, "kandinsky-6", "generate").is_some());

        // Single-GPU models & non-Ulysses entrypoints stay strictly absent (fail closed!)
        assert!(lookup_parallel_capability_in(&caps, "minimax-h3", "latent_upscale").is_none());
        assert!(lookup_parallel_capability_in(&caps, "hunyuan-image-3", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "flux2", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "sdxl", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "qwen-image-2", "generate").is_none());
        assert!(lookup_parallel_capability_in(&caps, "birefnet", "remove_background").is_none());
    }

    #[test]
    fn compiled_parallel_capabilities_agrees_with_plugin_registry_and_catalog_specs() {
        let caps_ready = parallel_capabilities_for_probe(true, true);
        let caps_no_nccl = parallel_capabilities_for_probe(true, false);
        assert_eq!(caps_ready.len(), ULYSSES_WIRED_FAMILIES.len());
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
        // Every registered primary EntrypointPackage MUST inherit the catalog's `parallel_degrees`
        // verbatim; companion specs sharing a family must declare only degrees supported by the
        // owning package.
        for &spec in cozy_model_catalog::ALL_SPECS {
            if let Some(pkg) = registry.resolve(spec.family) {
                if spec.id == pkg.spec().id {
                    assert_eq!(
                        pkg.parallel_degrees(),
                        spec.parallel_degrees,
                        "package for {} diverged from catalog parallel_degrees",
                        spec.family
                    );
                } else {
                    assert!(
                        spec.parallel_degrees
                            .iter()
                            .all(|d| pkg.parallel_degrees().contains(d)),
                        "companion spec {} ({}) parallel_degrees {:?} not supported by package {:?}",
                        spec.id,
                        spec.family,
                        spec.parallel_degrees,
                        pkg.parallel_degrees()
                    );
                }
            }
        }
        for cap in &caps_ready {
            if let Some(pkg) = registry.resolve(&cap.family) {
                let pkg_deg: Vec<u32> = pkg.parallel_degrees().iter().map(|&d| d as u32).collect();
                assert_eq!(
                    cap.supported_degrees, pkg_deg,
                    "family {} degrees mismatch",
                    cap.family
                );
            }

            let spec = cozy_model_catalog::ALL_SPECS
                .iter()
                .copied()
                .find(|s| {
                    normalize_parallel_family(s.family) == normalize_parallel_family(&cap.family)
                })
                .expect("advertised family in ALL_SPECS");
            assert_eq!(
                cap.supported_degrees,
                spec_deg(spec),
                "{} advertised degrees must equal catalog exactly",
                cap.family
            );
        }

        let deg_of = |fam: &str| {
            caps_ready
                .iter()
                .find(|c| c.family == fam)
                .unwrap()
                .supported_degrees
                .clone()
        };
        assert_eq!(
            deg_of("ltx25"),
            spec_deg(&cozy_model_catalog::models::ltx_2_5::SPEC)
        );
        assert_eq!(deg_of("ltx25"), vec![1, 2]);
        assert_eq!(
            deg_of("kandinsky-6"),
            spec_deg(&cozy_model_catalog::models::kandinsky_6::SPEC)
        );
        assert_eq!(deg_of("kandinsky-6"), vec![1, 2]);
        assert_eq!(
            deg_of("minimax-h3"),
            spec_deg(&cozy_model_catalog::models::minimax_h3::SPEC)
        );
        assert_eq!(deg_of("minimax-h3"), vec![1, 2, 4, 7, 8]);
        assert_eq!(
            deg_of("minimax-h3-image"),
            spec_deg(&cozy_model_catalog::models::minimax_h3_image::SPEC)
        );
        assert_eq!(deg_of("minimax-h3-image"), vec![1]);

        // Models without Ulysses runtime wiring (`hunyuan-image-3`) stay single-GPU in ALL_SPECS and unadvertised.
        assert_eq!(
            cozy_model_catalog::models::hunyuan_image_3::SPEC.parallel_degrees,
            &[1]
        );
        assert!(caps_ready.iter().all(|c| c.family != "hunyuan-image-3"));
        assert_eq!(
            compiled_parallel_capabilities(),
            parallel_capabilities_for_probe(cfg!(feature = "cuda"), nccl_multi_gpu_ready())
        );
    }
}
