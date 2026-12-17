//! Persistent zero-Python Rust `executor-api` GPU worker (`crates/cozy-runtime`,
//! package & binary `cozy-runtime`).
//!
//! Architecture boundary (Owner decision 2026-12-07):
//! - `crates/strassen` is the pure-Rust `libtorch`-replacement library (tensors, ops, per-SM
//!   sidecar CUDA kernels, `cuGraph`, NCCL Ulysses, `strassen::weights`, `strassen::alloc`).
//! - `crates/models/*` (`flux-2`, `flux-3-klein`, `minimax-h3`, `ltx-2-5`, `qwen-image-2`,
//!   `krea-2`, `moss-image`, `relayvsr`, `sdxl`, `upscale-dat2`, `birefnet`) depend only on
//!   `strassen`.
//! - `crates/cozy-runtime` is the thin persistent `executor-api` worker process that wires
//!   `executor-api`, `strassen`, and all Tier-1 + Tier-2 model crates together for Engine serving.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod anima_app;
pub mod birefnet_app;
mod cli;
pub mod dispatch;
pub mod edit_frame;
pub mod face_identity_app;
pub mod fibo2_app;
pub mod flux2_app;
pub mod flux3_klein_app;
pub mod hidream_o1_app;
pub mod hunyuan_image_3_app;
pub mod hy_nomas_app;
pub mod ideogram_4_6_app;
pub mod kandinsky_6_app;
pub mod krea2_app;
pub mod llm_client;
pub mod lora_slots;
pub mod ltx25_app;
pub mod media_io;
pub mod minimax_h3_app;
pub mod minimax_h3_image_app;
pub(crate) mod model_need;
pub mod moss_image_app;
pub mod node_daemon;
pub mod orbit_app;
pub mod p_h3_image_app;
pub mod pre_encode;
pub mod quantize;
pub mod qwen_image_2_app;
pub mod relayvsr_app;
pub mod sdxl_app;
pub mod server;
pub mod te_placement;
pub mod ulysses_runtime;
pub mod upscale_dat2_app;
pub mod vram_authority;
pub mod warm_cache;
pub mod wasm_host;

pub use cli::{
    MULTI_CALL_SUBCOMMAND, WASM_GPU_WORKER_SUBCOMMAND, run_from_args,
    run_wasm_gpu_worker_from_args,
};
pub use dispatch::ModelFamily;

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
    let profile = match obj.get("profile").filter(|v| !v.is_null()) {
        None => default_profile,
        Some(serde_json::Value::String(s)) if s.trim().is_empty() => default_profile,
        Some(serde_json::Value::String(s)) => {
            strassen::adapter::InferenceProfile::parse(s).map_err(|e| e.to_string())?
        }
        Some(_) => {
            return Err(
                "`profile` must be a string (exact | quality | fast | aggressive)".to_owned(),
            );
        }
    };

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
/// from `(profile, explicit_backend, arch)`, validating arch compatibility loudly.
pub fn resolve_image_attention_policy(
    profile: strassen::adapter::InferenceProfile,
    explicit_backend: Option<strassen::adapter::AttentionBackend>,
    arch: strassen::SmArch,
) -> strassen::Result<strassen::adapter::AttentionPolicy> {
    let policy = strassen::adapter::AttentionPolicy::from_table(
        strassen::adapter::ModelWorkload::ImageDit,
        profile,
        arch,
    );
    match explicit_backend {
        Some(backend) => policy.with_validated_backend(backend, arch),
        None => Ok(policy),
    }
}

/// The CUDA quantized and sparse attention kernels accept 128-wide heads. A fast
/// profile can keep exact dense attention for other shapes, but a specific
/// backend pin must never appear to succeed by silently running a different one.
#[cfg(feature = "cuda")]
pub(crate) fn resolve_image_attention_for_head_dim(
    profile: strassen::adapter::InferenceProfile,
    explicit_backend: Option<strassen::adapter::AttentionBackend>,
    arch: strassen::SmArch,
    head_dim: usize,
) -> strassen::Result<strassen::adapter::AttentionPolicy> {
    let mut policy = resolve_image_attention_policy(profile, explicit_backend, arch)?;
    if head_dim != 128 && policy.backend.is_lossy() {
        if policy.explicit_backend {
            return Err(strassen::Error::Config(format!(
                "attention backend {} requires head_dim=128, got {head_dim}. Use auto for exact attention",
                policy.backend.as_str()
            )));
        }
        policy = strassen::adapter::AttentionPolicy::auto().with_profile(profile);
    }
    tracing::info!(
        profile = profile.as_str(),
        policy_backend = policy.backend.as_str(),
        head_dim,
        "resolved image attention policy"
    );
    Ok(policy)
}
