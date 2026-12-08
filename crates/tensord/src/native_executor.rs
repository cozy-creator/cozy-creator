//! Native Rust executor discovery and dispatch policy (`xs-235`).
//!
//! Locates installed native `cozy-runtime` (Strassen diffusion/video DiT) and `cozy-llm`
//! (libllama) binaries and decides whether a package executes via a zero-Python / zero-`uv`
//! native Rust worker or falls back transparently to the legacy Python `cozy-runtime` venv.

use std::{
    env, fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

/// Environment variable overriding executor backend selection (`auto` | `strassen` | `python`).
pub(crate) const ENV_BACKEND: &str = "COZY_EXECUTOR_BACKEND";
/// Environment variable marking a zero-Python Strassen worker image (forbids Python fallback).
pub(crate) const ENV_STRASSEN_ONLY: &str = "COZY_STRASSEN_ONLY";
/// Environment variable overriding the native `cozy-runtime` binary path.
pub(crate) const ENV_RUNTIME_BIN: &str = "COZY_NATIVE_RUNTIME_BIN";
/// Environment variable overriding the native `cozy-llm` binary path.
pub(crate) const ENV_LLM_BIN: &str = "COZY_NATIVE_LLM_BIN";

/// All environment variables read by native executor discovery (registered as known in `config`).
pub(crate) const KNOWN_ENV_NAMES: &[&str] = &[
    ENV_BACKEND,
    ENV_STRASSEN_ONLY,
    ENV_RUNTIME_BIN,
    ENV_LLM_BIN,
];

/// Binary filename for `cozy-runtime` on the current target OS.
#[cfg(windows)]
pub(crate) const RUNTIME_BIN_NAME: &str = "cozy-runtime.exe";
/// Binary filename for `cozy-runtime` on the current target OS.
#[cfg(not(windows))]
pub(crate) const RUNTIME_BIN_NAME: &str = "cozy-runtime";

/// Binary filename for `cozy-llm` on the current target OS.
#[cfg(windows)]
pub(crate) const LLM_BIN_NAME: &str = "cozy-llm.exe";
/// Binary filename for `cozy-llm` on the current target OS.
#[cfg(not(windows))]
pub(crate) const LLM_BIN_NAME: &str = "cozy-llm";

/// Configured executor backend dispatch mode (`COZY_EXECUTOR_BACKEND`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ExecutorBackend {
    /// Use native Rust executors when supported and installed; fall back to Python otherwise.
    #[default]
    Auto,
    /// Require native Rust execution for supported packages; refuse Python fallback.
    Strassen,
    /// Force legacy Python `cozy-runtime` venv execution.
    Python,
}

impl ExecutorBackend {
    /// Parse `COZY_EXECUTOR_BACKEND` (empty defaults to `Auto`).
    pub(crate) fn parse(raw: &str) -> Result<Self, NativeRefusal> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "strassen" => Ok(Self::Strassen),
            "python" => Ok(Self::Python),
            other => Err(NativeRefusal {
                code: "native_executor_config_invalid",
                detail: format!(
                    "{ENV_BACKEND}={other:?} is invalid; expected `auto`, `strassen`, or `python`"
                ),
            }),
        }
    }
}

/// Which native Rust executor family can serve a package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NativeFamily {
    /// Diffusion / video DiT model family served by `cozy-runtime` (Strassen).
    Strassen,
    /// Text / chat LLM family served by `cozy-llm` (libllama).
    Llm,
}

/// Concrete native Rust executor binary selected for a generation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "binary", rename_all = "snake_case")]
pub(crate) enum NativeExecutor {
    /// Native Strassen worker (`cozy-runtime`).
    Strassen(PathBuf),
    /// Native libllama worker (`cozy-llm`).
    Llm(PathBuf),
}

impl NativeExecutor {
    /// Path to the native executor binary.
    pub(crate) fn binary(&self) -> &Path {
        match self {
            Self::Strassen(path) | Self::Llm(path) => path.as_path(),
        }
    }

    /// Stable machine-readable identifier for this executor kind.
    pub(crate) fn kind_str(&self) -> &'static str {
        match self {
            Self::Strassen(_) => "cozy-runtime",
            Self::Llm(_) => "cozy-llm",
        }
    }
}

/// Result of executor backend dispatch for a package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ExecutorChoice {
    Native(NativeExecutor),
    Python,
}

/// Structured refusal when native execution is explicitly required but cannot be satisfied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NativeRefusal {
    pub code: &'static str,
    pub detail: String,
}

impl std::fmt::Display for NativeRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.detail)
    }
}

impl std::error::Error for NativeRefusal {}

/// Snapshot of native executor policy and discovered binaries.
#[derive(Clone, Debug)]
pub(crate) struct NativeDiscovery {
    pub backend: Result<ExecutorBackend, NativeRefusal>,
    pub strassen_only: bool,
    pub runtime_bin: Option<PathBuf>,
    pub llm_bin: Option<PathBuf>,
}

impl NativeDiscovery {
    /// Discover installed native binaries and backend policy from the current process environment.
    pub(crate) fn from_env() -> Self {
        let backend = match env::var(ENV_BACKEND) {
            Ok(raw) => ExecutorBackend::parse(&raw),
            Err(_) => Ok(ExecutorBackend::Auto),
        };
        let strassen_only = env::var(ENV_STRASSEN_ONLY)
            .ok()
            .is_some_and(|raw| parse_bool_flag(&raw));
        let exe_dir = env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf));
        let home_dir = home_directory();
        let runtime_override = env::var_os(ENV_RUNTIME_BIN)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let llm_override = env::var_os(ENV_LLM_BIN)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);

        let runtime_bin = locate_binary(
            runtime_override.as_deref(),
            exe_dir.as_deref(),
            home_dir.as_deref(),
            RUNTIME_BIN_NAME,
            ENV_RUNTIME_BIN,
        );
        let llm_bin = locate_binary(
            llm_override.as_deref(),
            exe_dir.as_deref(),
            home_dir.as_deref(),
            LLM_BIN_NAME,
            ENV_LLM_BIN,
        );

        Self {
            backend,
            strassen_only,
            runtime_bin,
            llm_bin,
        }
    }

    /// Select native Rust or legacy Python dispatch for `package` (e.g. `"cozy-creator/flux-2"`).
    pub(crate) fn select(&self, package: &str) -> Result<ExecutorChoice, NativeRefusal> {
        let backend = self.backend.clone()?;
        if self.strassen_only && backend == ExecutorBackend::Python {
            return Err(NativeRefusal {
                code: "native_executor_conflict",
                detail: format!(
                    "{ENV_STRASSEN_ONLY}=1 forbids Python executors, conflicting with {ENV_BACKEND}=python"
                ),
            });
        }
        if backend == ExecutorBackend::Python {
            return Ok(ExecutorChoice::Python);
        }

        let family = classify_package(package);

        if self.strassen_only {
            return match family {
                Some(NativeFamily::Llm) => match &self.llm_bin {
                    Some(path) => Ok(ExecutorChoice::Native(NativeExecutor::Llm(path.clone()))),
                    None => Err(missing_binary_refusal(
                        LLM_BIN_NAME,
                        ENV_LLM_BIN,
                        package,
                        "COZY_STRASSEN_ONLY=1",
                    )),
                },
                Some(NativeFamily::Strassen) | None => match &self.runtime_bin {
                    Some(path) => Ok(ExecutorChoice::Native(NativeExecutor::Strassen(
                        path.clone(),
                    ))),
                    None => Err(missing_binary_refusal(
                        RUNTIME_BIN_NAME,
                        ENV_RUNTIME_BIN,
                        package,
                        "COZY_STRASSEN_ONLY=1",
                    )),
                },
            };
        }

        match (backend, family) {
            (ExecutorBackend::Auto, Some(NativeFamily::Strassen)) => match &self.runtime_bin {
                Some(path) => Ok(ExecutorChoice::Native(NativeExecutor::Strassen(
                    path.clone(),
                ))),
                None => Ok(ExecutorChoice::Python),
            },
            (ExecutorBackend::Auto, Some(NativeFamily::Llm)) => match &self.llm_bin {
                Some(path) => Ok(ExecutorChoice::Native(NativeExecutor::Llm(path.clone()))),
                None => Ok(ExecutorChoice::Python),
            },
            (ExecutorBackend::Auto, None) => Ok(ExecutorChoice::Python),
            (ExecutorBackend::Strassen, Some(NativeFamily::Strassen)) => match &self.runtime_bin {
                Some(path) => Ok(ExecutorChoice::Native(NativeExecutor::Strassen(
                    path.clone(),
                ))),
                None => Err(missing_binary_refusal(
                    RUNTIME_BIN_NAME,
                    ENV_RUNTIME_BIN,
                    package,
                    "COZY_EXECUTOR_BACKEND=strassen",
                )),
            },
            (ExecutorBackend::Strassen, Some(NativeFamily::Llm)) => match &self.llm_bin {
                Some(path) => Ok(ExecutorChoice::Native(NativeExecutor::Llm(path.clone()))),
                None => Err(missing_binary_refusal(
                    LLM_BIN_NAME,
                    ENV_LLM_BIN,
                    package,
                    "COZY_EXECUTOR_BACKEND=strassen",
                )),
            },
            (ExecutorBackend::Strassen, None) => Err(NativeRefusal {
                code: "native_executor_unsupported",
                detail: format!(
                    "{ENV_BACKEND}=strassen was requested, but package `{package}` is not a natively supported Strassen/LLM family \
                     (supported: flux-2, sdxl, qwen-image-2, minimax-h3, ltx-2.5, qwen3, llm); \
                     use {ENV_BACKEND}=auto for Python fallback or {ENV_STRASSEN_ONLY}=1 on a Strassen-only worker image"
                ),
            }),
            (ExecutorBackend::Python, _) => unreachable!("handled above"),
        }
    }
}

/// Classify a package name (`org/name` or bare `name`) into a natively supported Rust executor family.
///
/// Uses strict separator-bounded matching so unrelated names containing a substring (for example
/// `"org/pullman"` or `"org/sdxlator"`) never trigger native dispatch.
pub(crate) fn classify_package(package: &str) -> Option<NativeFamily> {
    let bare = package
        .rsplit('/')
        .next()
        .unwrap_or(package)
        .split(['@', ':'])
        .next()
        .unwrap_or_default();
    let normalized = normalize_slug(bare);
    if normalized.is_empty() {
        return None;
    }

    // Native Strassen diffusion / video DiT families (`crates/models/*` + `cozy-runtime`).
    const STRASSEN_PREFIXES: &[&str] = &[
        "flux-2",
        "flux2",
        "sdxl",
        "stable-diffusion-xl",
        "qwen-image-2",
        "qwen-image2",
        "minimax-h3",
        "minimaxh3",
        "ltx-2-5",
        "ltx2-5",
        "ltx25",
    ];
    if STRASSEN_PREFIXES
        .iter()
        .any(|prefix| matches_prefix_boundary(&normalized, prefix))
    {
        return Some(NativeFamily::Strassen);
    }

    // Native libllama LLM families (`cozy-llm`).
    const LLM_PREFIXES: &[&str] = &["qwen3", "qwen-3", "cozy-llm"];
    if LLM_PREFIXES
        .iter()
        .any(|prefix| matches_prefix_boundary(&normalized, prefix))
        || normalized.split('-').any(|token| token == "llm")
    {
        return Some(NativeFamily::Llm);
    }

    None
}

fn normalize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.trim().chars().map(|c| c.to_ascii_lowercase()) {
        let ch = if matches!(ch, '_' | '.') { '-' } else { ch };
        if ch == '-' && out.ends_with('-') {
            continue;
        }
        out.push(ch);
    }
    out.trim_matches('-').to_owned()
}

fn matches_prefix_boundary(slug: &str, prefix: &str) -> bool {
    slug == prefix
        || slug
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with('-'))
}

fn parse_bool_flag(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn missing_binary_refusal(
    bin_name: &str,
    override_env: &str,
    package: &str,
    reason: &str,
) -> NativeRefusal {
    NativeRefusal {
        code: "native_executor_missing",
        detail: format!(
            "{reason} requires native `{bin_name}` for `{package}`, but no executable was found \
             (checked {override_env}, sibling of current executable, and ~/.cozy/bin/{bin_name})"
        ),
    }
}

/// Locate a native executor binary in priority order:
/// 1. Explicit override env var (`COZY_NATIVE_RUNTIME_BIN` / `COZY_NATIVE_LLM_BIN`),
/// 2. Sibling of the current executable,
/// 3. `~/.cozy/bin/<bin_name>`.
pub(crate) fn locate_binary(
    override_path: Option<&Path>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
    bin_name: &str,
    override_env: &str,
) -> Option<PathBuf> {
    if let Some(explicit) = override_path {
        if is_executable_file(explicit) {
            return Some(explicit.to_path_buf());
        }
        tracing::warn!(
            "{override_env} points to {}, which is not an executable file",
            explicit.display()
        );
        return None;
    }

    if let Some(dir) = exe_dir {
        let sibling = dir.join(bin_name);
        if is_executable_file(&sibling) {
            return Some(sibling);
        }
    }

    if let Some(home) = home_dir {
        let installed = home.join(".cozy").join("bin").join(bin_name);
        if is_executable_file(&installed) {
            return Some(installed);
        }
    }

    None
}

fn home_directory() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        env::var_os("USERPROFILE")
            .or_else(|| env::var_os("HOME"))
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn make_fake_exec(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    #[test]
    fn classify_package_matches_flagship_strassen_and_llm_with_boundaries() {
        for pkg in [
            "cozy-creator/flux-2",
            "cozy/flux-2-dev",
            "cozy/flux2",
            "cozy/sdxl",
            "cozy/sdxl-turbo",
            "cozy-creator/qwen-image-2",
            "cozy-creator/qwen_image_2",
            "cozy-creator/minimax-h3",
            "cozy-creator/ltx-2.5",
            "cozy-creator/ltx-2-5",
            "ltx-2.5@1.0.0",
        ] {
            assert_eq!(
                classify_package(pkg),
                Some(NativeFamily::Strassen),
                "expected Strassen for {pkg}"
            );
        }

        for pkg in [
            "cozy-creator/qwen3",
            "cozy-creator/qwen3-8b",
            "cozy/qwen-3-32b",
            "cozy-creator/llm",
            "cozy/cozy-llm",
            "org/chat-llm",
            "org/llm-router",
        ] {
            assert_eq!(
                classify_package(pkg),
                Some(NativeFamily::Llm),
                "expected Llm for {pkg}"
            );
        }

        // Negative tests: innocent words / unported packages must never match.
        for pkg in [
            "acme/pullman",
            "acme/allman-style",
            "acme/sdxlator",
            "acme/flux-1",
            "acme/qwen-image-1",
            "acme/qwen2",
            "acme/ltx-1.0",
            "acme/custom-audio",
            "",
        ] {
            assert_eq!(
                classify_package(pkg),
                None,
                "expected None for unported/innocent package {pkg}"
            );
        }
    }

    #[test]
    fn locate_binary_priority_override_sibling_then_home_bin() {
        let dir = tempfile::tempdir().unwrap();
        let override_bin = dir.path().join("override").join(RUNTIME_BIN_NAME);
        let exe_dir = dir.path().join("exe");
        let sibling_bin = exe_dir.join(RUNTIME_BIN_NAME);
        let home_dir = dir.path().join("home");
        let home_bin = home_dir.join(".cozy").join("bin").join(RUNTIME_BIN_NAME);

        // Nothing installed -> None.
        assert_eq!(
            locate_binary(None, Some(&exe_dir), Some(&home_dir), RUNTIME_BIN_NAME, ENV_RUNTIME_BIN),
            None
        );

        // Only ~/.cozy/bin present -> picks ~/.cozy/bin.
        make_fake_exec(&home_bin);
        assert_eq!(
            locate_binary(None, Some(&exe_dir), Some(&home_dir), RUNTIME_BIN_NAME, ENV_RUNTIME_BIN),
            Some(home_bin.clone())
        );

        // Sibling of current exe takes precedence over ~/.cozy/bin.
        make_fake_exec(&sibling_bin);
        assert_eq!(
            locate_binary(None, Some(&exe_dir), Some(&home_dir), RUNTIME_BIN_NAME, ENV_RUNTIME_BIN),
            Some(sibling_bin.clone())
        );

        // Explicit override takes precedence over sibling & ~/.cozy/bin.
        make_fake_exec(&override_bin);
        assert_eq!(
            locate_binary(
                Some(&override_bin),
                Some(&exe_dir),
                Some(&home_dir),
                RUNTIME_BIN_NAME,
                ENV_RUNTIME_BIN
            ),
            Some(override_bin)
        );

        // Missing explicit override does NOT silently fall through to sibling.
        let missing = dir.path().join("does-not-exist");
        assert_eq!(
            locate_binary(
                Some(&missing),
                Some(&exe_dir),
                Some(&home_dir),
                RUNTIME_BIN_NAME,
                ENV_RUNTIME_BIN
            ),
            None
        );
    }

    #[test]
    fn discovery_modes_auto_strassen_python_and_strassen_only() {
        let rt = PathBuf::from("/opt/cozy/bin/cozy-runtime");
        let llm = PathBuf::from("/opt/cozy/bin/cozy-llm");

        // 1. auto with both binaries installed
        let auto_both = NativeDiscovery {
            backend: Ok(ExecutorBackend::Auto),
            strassen_only: false,
            runtime_bin: Some(rt.clone()),
            llm_bin: Some(llm.clone()),
        };
        assert_eq!(
            auto_both.select("cozy-creator/flux-2").unwrap(),
            ExecutorChoice::Native(NativeExecutor::Strassen(rt.clone()))
        );
        assert_eq!(
            auto_both.select("cozy-creator/ltx-2.5").unwrap(),
            ExecutorChoice::Native(NativeExecutor::Strassen(rt.clone()))
        );
        assert_eq!(
            auto_both.select("cozy-creator/qwen3").unwrap(),
            ExecutorChoice::Native(NativeExecutor::Llm(llm.clone()))
        );
        assert_eq!(
            auto_both.select("acme/unported-workflow").unwrap(),
            ExecutorChoice::Python
        );

        // 2. auto with no binaries installed -> transparent Python fallback
        let auto_none = NativeDiscovery {
            backend: Ok(ExecutorBackend::Auto),
            strassen_only: false,
            runtime_bin: None,
            llm_bin: None,
        };
        assert_eq!(
            auto_none.select("cozy-creator/flux-2").unwrap(),
            ExecutorChoice::Python
        );
        assert_eq!(
            auto_none.select("cozy-creator/qwen3").unwrap(),
            ExecutorChoice::Python
        );

        // 3. python mode ignores installed native binaries
        let py_only = NativeDiscovery {
            backend: Ok(ExecutorBackend::Python),
            strassen_only: false,
            runtime_bin: Some(rt.clone()),
            llm_bin: Some(llm.clone()),
        };
        assert_eq!(
            py_only.select("cozy-creator/flux-2").unwrap(),
            ExecutorChoice::Python
        );
        assert_eq!(
            py_only.select("cozy-creator/qwen3").unwrap(),
            ExecutorChoice::Python
        );

        // 4. strassen mode: native when installed, explicit refusal when missing or unsupported
        let strassen_missing = NativeDiscovery {
            backend: Ok(ExecutorBackend::Strassen),
            strassen_only: false,
            runtime_bin: None,
            llm_bin: None,
        };
        assert_eq!(
            strassen_missing.select("cozy-creator/sdxl").unwrap_err().code,
            "native_executor_missing"
        );
        assert_eq!(
            strassen_missing.select("cozy-creator/qwen3").unwrap_err().code,
            "native_executor_missing"
        );
        assert_eq!(
            strassen_missing
                .select("acme/unported-workflow")
                .unwrap_err()
                .code,
            "native_executor_unsupported"
        );

        // 5. COZY_STRASSEN_ONLY=1: routes all non-LLM packages to cozy-runtime, refuses Python
        let strassen_only = NativeDiscovery {
            backend: Ok(ExecutorBackend::Auto),
            strassen_only: true,
            runtime_bin: Some(rt.clone()),
            llm_bin: Some(llm.clone()),
        };
        assert_eq!(
            strassen_only.select("acme/custom-dit").unwrap(),
            ExecutorChoice::Native(NativeExecutor::Strassen(rt.clone()))
        );
        assert_eq!(
            strassen_only.select("cozy-creator/llm").unwrap(),
            ExecutorChoice::Native(NativeExecutor::Llm(llm.clone()))
        );

        // 6. COZY_STRASSEN_ONLY=1 without cozy-runtime refuses loudly (never falls back to uv)
        let strassen_only_missing = NativeDiscovery {
            backend: Ok(ExecutorBackend::Auto),
            strassen_only: true,
            runtime_bin: None,
            llm_bin: None,
        };
        assert_eq!(
            strassen_only_missing.select("cozy/flux-2").unwrap_err().code,
            "native_executor_missing"
        );

        // 7. COZY_STRASSEN_ONLY=1 + COZY_EXECUTOR_BACKEND=python is an explicit conflict
        let conflict = NativeDiscovery {
            backend: Ok(ExecutorBackend::Python),
            strassen_only: true,
            runtime_bin: Some(rt),
            llm_bin: Some(llm),
        };
        assert_eq!(
            conflict.select("cozy/flux-2").unwrap_err().code,
            "native_executor_conflict"
        );

        // 8. Invalid backend string refuses cleanly
        assert_eq!(
            ExecutorBackend::parse("invalid-mode").unwrap_err().code,
            "native_executor_config_invalid"
        );
    }

    fn align_chunk(offset: u64) -> u64 {
        let align = tensorfs::format::layout::ALIGN;
        (offset + align - 1) & !(align - 1)
    }

    /// Minimal structurally valid 1-double + 1-single `Flux2Transformer2DModel` `.cozytensors`
    /// header (29 tensors, CPU-only, zero GPU weights needed on disk).
    fn synthetic_flux2_cozytensors() -> Vec<u8> {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, ObjectRef, Tensor};

        let d: u64 = 256;
        let h: u64 = 128;
        let ff: u64 = d * 3;
        let in_ch: u64 = 128;
        let joint: u64 = 256;
        let t_dim: u64 = 256;

        let specs: Vec<(&str, Vec<u64>)> = vec![
            ("context_embedder.weight", vec![d, joint]),
            ("double_stream_modulation_img.linear.weight", vec![6 * d, d]),
            ("double_stream_modulation_txt.linear.weight", vec![6 * d, d]),
            ("single_stream_modulation.linear.weight", vec![3 * d, d]),
            ("time_guidance_embed.timestep_embedder.linear_1.weight", vec![d, t_dim]),
            ("time_guidance_embed.timestep_embedder.linear_2.weight", vec![d, d]),
            ("x_embedder.weight", vec![d, in_ch]),
            ("norm_out.linear.weight", vec![2 * d, d]),
            ("proj_out.weight", vec![in_ch, d]),
            // Double block 0
            ("transformer_blocks.0.attn.add_k_proj.weight", vec![d, d]),
            ("transformer_blocks.0.attn.add_q_proj.weight", vec![d, d]),
            ("transformer_blocks.0.attn.add_v_proj.weight", vec![d, d]),
            ("transformer_blocks.0.attn.norm_added_k.weight", vec![h]),
            ("transformer_blocks.0.attn.norm_added_q.weight", vec![h]),
            ("transformer_blocks.0.attn.norm_k.weight", vec![h]),
            ("transformer_blocks.0.attn.norm_q.weight", vec![h]),
            ("transformer_blocks.0.attn.to_add_out.weight", vec![d, d]),
            ("transformer_blocks.0.attn.to_k.weight", vec![d, d]),
            ("transformer_blocks.0.attn.to_out.0.weight", vec![d, d]),
            ("transformer_blocks.0.attn.to_q.weight", vec![d, d]),
            ("transformer_blocks.0.attn.to_v.weight", vec![d, d]),
            ("transformer_blocks.0.ff.linear_in.weight", vec![2 * ff, d]),
            ("transformer_blocks.0.ff.linear_out.weight", vec![d, ff]),
            ("transformer_blocks.0.ff_context.linear_in.weight", vec![2 * ff, d]),
            ("transformer_blocks.0.ff_context.linear_out.weight", vec![d, ff]),
            // Single block 0
            ("single_transformer_blocks.0.attn.norm_k.weight", vec![h]),
            ("single_transformer_blocks.0.attn.norm_q.weight", vec![h]),
            ("single_transformer_blocks.0.attn.to_out.weight", vec![d, d + ff]),
            ("single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight", vec![3 * d + 2 * ff, d]),
        ];

        let mut cursor = 0u64;
        let mut tensors = Vec::with_capacity(specs.len());
        for (key, shape) in specs {
            cursor = align_chunk(cursor);
            let dtype = Dtype::BF16;
            let len = dtype.byte_len(&shape).unwrap();
            tensors.push(Tensor {
                key: key.to_owned(),
                dtype,
                shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: cursor,
                    length: len,
                }),
            });
            cursor += len;
        }
        cursor = align_chunk(cursor);
        let chunk = ObjectRef {
            sha256: "0".repeat(64),
            length: cursor,
        };
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
        header.to_cbor().unwrap()
    }

    /// Locate an already-built `cozy-runtime` binary in the current Cargo target profile, or build
    /// it once (CPU-only, `-j 1`, `--locked`) so the real-binary IPC test always runs against the
    /// real `cozy-runtime` executable.
    fn resolve_or_build_cozy_runtime() -> PathBuf {
        if let Some(explicit) = env::var_os(ENV_RUNTIME_BIN)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .filter(|p| is_executable_file(p))
        {
            return explicit;
        }

        let current = env::current_exe().expect("current_exe");
        // Test binaries live in `<target>/<profile>/deps/tensord-<hash>`; workspace binaries live
        // one directory up at `<target>/<profile>/cozy-runtime`.
        if let Some(profile_dir) = current.parent().and_then(Path::parent) {
            let candidate = profile_dir.join(RUNTIME_BIN_NAME);
            if is_executable_file(&candidate) {
                return candidate;
            }
        }

        let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        let target_dir = current
            .parent()
            .and_then(Path::parent)
            .and_then(Path::parent)
            .expect("cargo target dir");
        let is_release = current
            .parent()
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .is_some_and(|name| name == "release");

        let mut cmd = std::process::Command::new(
            env::var_os("CARGO").unwrap_or_else(|| "cargo".into()),
        );
        cmd.current_dir(workspace_root)
            .env("CUDA_VISIBLE_DEVICES", "")
            .args([
                "build",
                "--locked",
                "-j",
                "1",
                "-p",
                "cozy-runtime",
                "--bin",
                "cozy-runtime",
                "--target-dir",
            ])
            .arg(target_dir);
        if is_release {
            cmd.arg("--release");
        }
        let status = cmd.status().expect("invoke cargo build for cozy-runtime");
        assert!(status.success(), "cargo build -p cozy-runtime failed: {status}");

        let profile = if is_release { "release" } else { "debug" };
        let built = target_dir.join(profile).join(RUNTIME_BIN_NAME);
        assert!(
            is_executable_file(&built),
            "built cozy-runtime missing at {}",
            built.display()
        );
        built
    }

    #[test]
    fn real_cozy_runtime_zero_uv_ipc_lifecycle_and_native_catalog() {
        use crate::{
            catalog::Catalog,
            child_launcher::ChildLauncher,
            device_executor::{
                Baseline, Binding, Command, DeviceExecutor, ExecutorConfig, Invoke, Load,
                PrepareRequest, Start,
            },
            launch_identity::Seal,
            published::publish_native_generation,
        };
        use executor_api::{Json, Release};
        use serde_json::json;

        let runtime_bin = resolve_or_build_cozy_runtime();
        let dir = tempfile::tempdir().unwrap();

        // 1. Zero-uv native generation publish + Catalog::resolve (no `env/bin/python` created!).
        let generations_root = dir.path().join("generations");
        fs::create_dir_all(&generations_root).unwrap();
        let identity = "0123456789abcdef0123456789abcdef";
        let interface = json!({
            "application": "flux_2.app:app",
            "entrypoints": [{
                "name": "generate",
                "models": []
            }]
        });
        let native = NativeExecutor::Strassen(runtime_bin.clone());
        publish_native_generation(
            &generations_root,
            identity,
            "cozy-creator/flux-2",
            "0.1.0",
            &interface,
            "sha256:native-test",
            &native,
        )
        .expect("publish native generation with zero uv");

        assert!(
            !generations_root.join(identity).join("env").exists(),
            "native generation must not create a Python venv directory"
        );
        let catalog = Catalog::new(&generations_root).unwrap();
        let held = catalog
            .resolve(identity)
            .expect("Catalog::resolve must accept native generation without python");
        assert!(held.record.is_native());
        assert_eq!(held.record.native_executor.as_ref(), Some(&native));
        assert!(held.record.python.as_os_str().is_empty());

        // 2. Spawn the REAL `cozy-runtime` binary over `platform::ipc` via `DeviceExecutor::spawn_owned`
        //    and drive the exact TensorD executor-api lifecycle:
        //    Hello (with SEALED_ENV_NAMES) -> Start -> Load -> PrepareRequest -> Invoke -> Release -> Shutdown.
        let seal_root = dir.path().join("seal");
        let exec_root = dir.path().join("exec");
        let socket = crate::device_executor::socket_path(&exec_root, "executor").unwrap();
        let spool = dir.path().join("spool");
        fs::create_dir_all(&spool).unwrap();

        let header_path = dir.path().join("flux2.cozytensors");
        fs::write(&header_path, synthetic_flux2_cozytensors()).unwrap();

        let seal = Seal::prepare(&seal_root, "testinc01", identity, "").unwrap();
        let config = ExecutorConfig {
            within: false,
            python: PathBuf::new(),
            native: Some(native),
            root: exec_root,
            socket,
            environment: BTreeMap::new(),
            seal,
            generation_hold: Some(held.retention()),
            cgroup_namespace: None,
        };
        let launcher = ChildLauncher::new().unwrap();
        let mut saw_birth = false;
        let mut executor = DeviceExecutor::spawn_owned(config, &launcher, |birth, _| {
            assert!(birth.pid > 0);
            saw_birth = true;
            Ok(())
        })
        .expect("spawn real cozy-runtime and complete Hello + SEALED_ENV_NAMES verification");
        assert!(saw_birth);
        assert!(
            executor.hello.runtime_version.starts_with("cozy-runtime/"),
            "unexpected runtime_version: {}",
            executor.hello.runtime_version
        );
        assert_eq!(executor.hello.releases, 1);
        assert_eq!(executor.hello.previews, 1);

        // Prestarting codec on a native executor must cleanly no-op (zero Python spawned).
        executor.codec().prestart();

        // Start
        let start = executor
            .command(
                &Command::Start(Start {
                    devices: String::new(),
                    application: held.record.application.clone(),
                    package_interface: PathBuf::new(),
                    sequence_parallel_degree: 1,
                    import_only: false,
                    call_interfaces: vec![],
                    constructions: vec![],
                    memo: None,
                    gpu_memory_limit: Some(6 * 1024 * 1024 * 1024),
                    shared: false,
                    display_limit: vec![],
                    display_pace: None,
                    dev: false,
                }),
                &mut Baseline,
            )
            .expect("Start command");
        assert!(start.ok, "Start failed: {} {}", start.code, start.detail);
        assert!(start.quiescent);

        // Load
        let load = executor
            .command(
                &Command::Load(Box::new(Load {
                    construction: "c-native-1".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: String::new(),
                    sequence_parallel_degree: 1,
                    models: vec![Binding {
                        model_class: "Flux2Transformer2DModel".into(),
                        snapshot: header_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                })),
                &mut Baseline,
            )
            .expect("Load command");
        assert!(load.ok, "Load failed: {} {}", load.code, load.detail);
        assert!(load.quiescent);
        assert!(load.facts.is_some());

        // PrepareRequest
        let prep = executor
            .command(
                &Command::PrepareRequest(PrepareRequest {
                    request_id: "req-native-1".into(),
                    construction: "c-native-1".into(),
                    entrypoint: "generate".into(),
                    payload: Json(json!({ "width": 512, "height": 512, "steps": 4 })),
                    attention_kernel: String::new(),
                    bits: 8,
                    input_metadata: BTreeMap::new(),
                }),
                &mut Baseline,
            )
            .expect("PrepareRequest command");
        assert!(prep.ok, "PrepareRequest failed: {} {}", prep.code, prep.detail);
        assert_eq!(prep.request_id, "req-native-1");

        // Invoke (CPU-only build returns structured `cuda_kernels_unavailable` Outcome + Metrics)
        let invoke = executor
            .command(
                &Command::Invoke(Box::new(Invoke {
                    tensorfs: None,
                    max_output_bytes: 16 << 20,
                    request_id: "req-native-1".into(),
                    construction: "c-native-1".into(),
                    entrypoint: "generate".into(),
                    spool,
                    deadline_s: None,
                    attention_kernel: String::new(),
                    attention_capture: String::new(),
                    bits: 8,
                    inputs: BTreeMap::new(),
                    trees: BTreeMap::new(),
                    sources: BTreeMap::new(),
                    unbound: BTreeMap::new(),
                    weights: BTreeMap::new(),
                    destination: String::new(),
                    actor: String::new(),
                    operation: String::new(),
                    family: String::new(),
                    display_limit: vec![],
                    scratch: None,
                    store: None,
                })),
                &mut Baseline,
            )
            .expect("Invoke command");
        assert!(invoke.ok, "Invoke frame error: {} {}", invoke.code, invoke.detail);
        assert_eq!(invoke.request_id, "req-native-1");
        assert!(invoke.quiescent);
        let outcome = invoke.outcome.expect("Invoke must return typed Outcome");
        assert_eq!(outcome.terminal, "refused");
        assert_eq!(outcome.code, "cuda_kernels_unavailable");
        assert!(invoke.metrics.is_some());

        // Persistent warm reuse: a second Load of the same construction reports `reused == true`
        // without respawning the process, and a subsequent Invoke succeeds cleanly on the same worker.
        let warm_load = executor
            .command(
                &Command::Load(Box::new(Load {
                    construction: "c-native-1".into(),
                    tensorfs: None,
                    actor: String::new(),
                    devices: String::new(),
                    sequence_parallel_degree: 1,
                    models: vec![Binding {
                        model_class: "Flux2Transformer2DModel".into(),
                        snapshot: header_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    }],
                    attention_pin: String::new(),
                })),
                &mut Baseline,
            )
            .expect("warm Load command");
        assert!(warm_load.ok);
        assert!(warm_load.reused, "second Load on warm native worker must reuse construction");

        // Release (out-of-band) + clean Shutdown via terminate()
        assert!(executor.line().send(&Command::Release(Release {
            constructions: vec!["c-native-1".into()],
        })));
        let _ended = executor.terminate().expect("clean native executor shutdown");

        // Catalog::resolve must reject a native generation whose binary is absent.
        let missing_identity = "fedcba9876543210fedcba9876543210";
        let missing_native = NativeExecutor::Strassen(dir.path().join("absent-cozy-runtime"));
        publish_native_generation(
            &generations_root,
            missing_identity,
            "cozy-creator/flux-2",
            "0.1.0",
            &interface,
            "sha256:native-missing",
            &missing_native,
        )
        .expect("publish native generation pointing to absent binary");
        assert!(
            catalog.resolve(missing_identity).is_err(),
            "Catalog::resolve must fail when native executor binary does not exist"
        );
    }
}
