//! Request precision policies for image DiTs that run exact dense 16-bit attention over BF16
//! weights on `strassen::author` (FLUX.3 Klein, Qwen-Image 2.1).

use strassen::QuantLane;
use strassen::adapter::{AttentionBackend, AttentionPolicy, ModelWorkload, QuantPreference};

use crate::ctx::RunCtx;
use crate::error::{ModelError, Result};

/// Refuse request attention, profile and quantization settings that `model` cannot honor because
/// it runs exact dense 16-bit attention over BF16 weights. Auto quantization is left to the
/// checkpoint's lane handling.
pub fn require_exact_dense_policies(ctx: &RunCtx<'_>, model: &str) -> Result<()> {
    let refuse = |setting: &str, detail: String| {
        Err(ModelError::Strassen(strassen::Error::Unsupported(format!(
            "{model}: {setting} {detail}; this model runs exact dense 16-bit attention over BF16 weights only"
        ))))
    };
    if let Some(backend) = ctx
        .attention_backend()
        .filter(|&b| b != AttentionBackend::Auto)
    {
        return refuse(
            "attention_backend",
            format!("{backend:?} cannot be selected"),
        );
    }
    let (profile, arch) = (ctx.profile(), ctx.engine().arch());
    let attn = AttentionPolicy::from_table_for_lane(
        ModelWorkload::ImageDit,
        profile,
        arch,
        QuantLane::Bf16,
    );
    if attn.backend.is_lossy() || attn.dense_step_backend.is_lossy() {
        return refuse(
            "profile",
            format!(
                "{profile:?} selects {:?} attention on {arch:?}",
                attn.backend
            ),
        );
    }
    let quant = ctx.quant_policy();
    if !matches!(
        quant.preference,
        QuantPreference::Auto | QuantPreference::ForceBf16
    ) {
        return refuse(
            "quant_policy",
            format!("{:?} is not available", quant.preference),
        );
    }
    if let Some((key, lane)) = quant
        .layer_overrides
        .iter()
        .find(|(_, lane)| **lane != QuantLane::Bf16)
    {
        return refuse(
            "quant_policy",
            format!("override {key:?} -> {lane:?} is not available"),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use strassen::SmArch;
    use strassen::adapter::{InferenceProfile, QuantPolicy};
    use strassen::engine::Engine;

    use super::*;
    use crate::LocalRunHarness;

    fn check(harness: &mut LocalRunHarness, quant: Option<QuantPolicy>) -> Result<()> {
        let (profile, backend) = (harness.profile, harness.attention_backend);
        let mut ctx = harness.ctx()?;
        if let Some(q) = quant {
            ctx = ctx.with_policies(profile, backend, q);
        }
        require_exact_dense_policies(&ctx, "test-model")
    }

    fn is_unsupported(r: &Result<()>, needle: &str) -> bool {
        matches!(r, Err(ModelError::Strassen(strassen::Error::Unsupported(msg))) if msg.contains(needle))
    }

    #[test]
    fn exact_dense_policies_pass_and_lossy_or_pinned_settings_are_refused() {
        let mut h = LocalRunHarness::new().with_engine(Engine::cpu(SmArch::Sm89));
        for profile in [InferenceProfile::Exact, InferenceProfile::Quality] {
            h.profile = profile;
            check(&mut h, None).unwrap();
            check(&mut h, Some(QuantPolicy::force_bf16())).unwrap();
        }

        // Fast and Aggressive select 8-bit attention on consumer mma.sync GPUs.
        for profile in [InferenceProfile::Fast, InferenceProfile::Aggressive] {
            h.profile = profile;
            assert!(
                is_unsupported(&check(&mut h, None), "profile"),
                "{profile:?} must be refused on Sm89"
            );
        }

        // An explicit backend pin cannot be honored, lossy or not.
        h.profile = InferenceProfile::Quality;
        for backend in [AttentionBackend::Int8Mma, AttentionBackend::Cudnn] {
            h.attention_backend = Some(backend);
            assert!(
                is_unsupported(&check(&mut h, None), "attention_backend"),
                "{backend:?}"
            );
        }
        h.attention_backend = Some(AttentionBackend::Auto);
        check(&mut h, None).unwrap();

        // A forced quantized lane cannot be honored.
        h.attention_backend = None;
        assert!(is_unsupported(
            &check(&mut h, Some(QuantPolicy::force_int8())),
            "quant_policy"
        ));
        assert!(is_unsupported(
            &check(&mut h, Some(QuantPolicy::force_fp8())),
            "quant_policy"
        ));

        // Datacenter Fast keeps lossless cuDNN attention, which is what runs.
        let mut dc = LocalRunHarness::new().with_engine(Engine::cpu(SmArch::Sm90));
        dc.profile = InferenceProfile::Fast;
        check(&mut dc, None).unwrap();
    }
}
