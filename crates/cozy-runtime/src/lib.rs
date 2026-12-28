//! Persistent zero-Python Rust `executor-api` GPU worker (`crates/cozy-runtime`,
//! package & binary `cozy-runtime`).
//!
//! Architecture boundary (Owner decision 2026-12-07):
//! - `crates/strassen` is the pure-Rust `libtorch`-replacement library (tensors, ops, per-SM
//!   sidecar CUDA kernels, `cuGraph`, NCCL Ulysses, `varena`).
//! - `crates/models/*` (`flux-2`, `flux-3-klein`, `minimax-h3`, `ltx-2-5`, `qwen-image-2`,
//!   `krea-2`, `moss-image`, `relayvsr`, `sdxl`, `birefnet`) depend only on
//!   `strassen`.
//! - `crates/cozy-runtime` is the thin persistent `executor-api` worker process that wires
//!   `executor-api`, `strassen`, and all Tier-1 + Tier-2 model crates together for Engine serving.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod cli;
pub mod child_dispatch;
mod describe;
pub mod gpu_residency;
pub mod host_binding;
pub mod lora_slots;
pub(crate) mod model_need;
pub mod plugin_host;
pub mod quantize;
pub mod server;
pub mod stage_memo;
pub mod ulysses_runtime;
pub mod warm_cache;
pub mod worker_state;

pub use child_dispatch::{
    DEFAULT_IPC_MAX_IN_FLIGHT_CHILDREN, GpuReleaseResponse, IpcChildDispatcher,
    IpcGpuReleasePermit, SERVING_ENVELOPE_MARKER, parse_gpu_reacquire_answer,
    parse_gpu_release_answer,
};
pub use cli::{
    MULTI_CALL_SUBCOMMAND, WASM_GPU_WORKER_SUBCOMMAND, run_from_args,
    run_wasm_gpu_worker_from_args,
};
pub use plugin_host::{PluginHost, PluginHostError, PluginRegistry};

/// Idempotently register all built-in native LLM [`strassen_model::LlmArchSpec`]s (`qwen-lm`, `gemma-lm`)
/// and checkpoint prompt asset loaders (`minimax-h3`) into `strassen-model`'s process-wide
/// [`strassen_model::LlmArchRegistry`] (`cr-470`).
pub fn ensure_builtin_llm_architectures_registered() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        qwen_lm::register_global_architectures();
        gemma_lm::register_global_architectures();
        minimax_h3::register_global_llm_prompt_loaders();
    });
}

/// Publish the runtime's verified `#[entrypoint]` `OperationDescriptor::schema_hash` values into
/// [`api::builtins`] so built-in package manifests and `Engine::calls` validate typed child calls
/// (`Request::spawn`) against the single generated schema hash (`GEMINI-NEXT-11` §4 #6).
pub fn builtin_schema_hashes() -> Vec<(String, String, String)> {
    describe::schema_hashes(&plugin_host::PluginRegistry::default_builtin())
}

/// Parse optional `"profile"` (`exact | quality | fast | aggressive`) and
/// `"attention_backend"` (or alias `"attention_kernel"`) from a JSON request payload, falling back
/// to `default_profile` when `"profile"` is omitted, null, or blank.
///
/// Fails loudly on retired backend names (`flash-attn3-fp8`, `sageattention-fp16pv`,
/// `flashinfer-bf16-fp8`) and unknown profile/backend strings.
pub fn parse_inference_profile_and_attention_with_default(
    obj: &serde_json::Map<String, serde_json::Value>,
    default_profile: strassen::adapter::InferenceProfile,
) -> std::result::Result<
    (
        strassen::adapter::InferenceProfile,
        Option<strassen::adapter::AttentionBackend>,
    ),
    String,
> {
    let profile = pinned_profile(obj)?.unwrap_or(default_profile);

    let attention_backend = match obj
        .get("attention_backend")
        .or_else(|| obj.get("attention_kernel"))
        .filter(|v| !v.is_null())
    {
        None => None,
        Some(serde_json::Value::String(s)) if s.trim().is_empty() => None,
        Some(serde_json::Value::String(s)) => {
            Some(strassen::adapter::AttentionBackend::parse(s).map_err(|e| e.to_string())?)
        }
        Some(_) => {
            return Err("`attention_backend` must be a string".to_owned());
        }
    };

    Ok((profile, attention_backend))
}

/// The profile a request pins, if it does.
pub fn pinned_profile(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> std::result::Result<Option<strassen::adapter::InferenceProfile>, String> {
    match obj.get("profile").filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(serde_json::Value::String(s)) if s.trim().is_empty() => Ok(None),
        Some(serde_json::Value::String(s)) => {
            strassen::adapter::InferenceProfile::parse(s).map(Some).map_err(|e| e.to_string())
        }
        Some(_) => Err("`profile` must be a string (exact | quality | fast | aggressive)".to_owned()),
    }
}

/// Parse optional `"profile"` (`exact | quality [default] | fast | aggressive`) and
/// `"attention_backend"` (or alias `"attention_kernel"`) from a JSON request payload.
///
/// Defaults strictly to lossless [`strassen::adapter::InferenceProfile::Quality`] with no
/// explicit backend override (used by image models).
pub fn parse_inference_profile_and_attention(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> std::result::Result<
    (
        strassen::adapter::InferenceProfile,
        Option<strassen::adapter::AttentionBackend>,
    ),
    String,
> {
    parse_inference_profile_and_attention_with_default(
        obj,
        strassen::adapter::InferenceProfile::Quality,
    )
}

/// Resolve an image-model [`strassen::adapter::AttentionPolicy`] (with block-0 16-bit guard)
/// from `(profile, explicit_backend, arch, quant_lane)`, validating arch compatibility loudly.
///
/// Owner decision (2026-12-17): on consumer `ArchClass::MmaSync` (`sm_80/86/89/120/121`) with a
/// quantized weight lane (`Int8ConvRot` / `Fp8Rowwise` / `Fp8Tensorwise` / `Nvfp4` / `SvdqNvfp4` /
/// `W4A8ConvRot`), default `InferenceProfile::Quality` routes dense attention (`head_dim ∈ {64, 128, 256}`,
/// `seq_len >= 2048`, block `0` exact 16-bit) to `AttentionBackend::Int8Mma`. `--lane bf16` /
/// `Fp16`, `InferenceProfile::Exact`, and datacenter `ArchClass::Wgmma` / `ArchClass::Tcgen05`
/// remain exact 16-bit cuDNN.
pub fn resolve_image_attention_policy_for_lane(
    profile: strassen::adapter::InferenceProfile,
    explicit_backend: Option<strassen::adapter::AttentionBackend>,
    arch: strassen::SmArch,
    quant_lane: strassen::QuantLane,
) -> strassen::Result<strassen::adapter::AttentionPolicy> {
    let policy = strassen::adapter::AttentionPolicy::from_table_for_lane(
        strassen::adapter::ModelWorkload::ImageDit,
        profile,
        arch,
        quant_lane,
    );
    match explicit_backend {
        Some(backend) => policy.with_validated_backend(backend, arch),
        None => Ok(policy),
    }
}

/// Resolve an image-model [`strassen::adapter::AttentionPolicy`] (with block-0 16-bit guard)
/// for an unquantized BF16 lane (`QuantLane::Bf16`, lossless under `InferenceProfile::Quality`).
pub fn resolve_image_attention_policy(
    profile: strassen::adapter::InferenceProfile,
    explicit_backend: Option<strassen::adapter::AttentionBackend>,
    arch: strassen::SmArch,
) -> strassen::Result<strassen::adapter::AttentionPolicy> {
    resolve_image_attention_policy_for_lane(
        profile,
        explicit_backend,
        arch,
        strassen::QuantLane::Bf16,
    )
}
