//! Shared VAE fallback policy. The plugin knows its strip shape and error type.
use crate::{ModelError, Result, RunCtx};
use std::sync::Arc;
use strassen::Engine;
use tensorfs::store::Checkpoint;

/// Prefer a live pooled handle, then a warm session, then the bound checkpoint.
/// An unbound request without image inputs may use the model's latent-only path.
pub fn resolve_image_vae<T: Send + Sync + 'static>(
    weights: &crate::WeightSlots,
    session: &mut Option<Arc<T>>,
    resource: &str,
    required: bool,
    missing: &str,
    load: impl FnOnce(Arc<Checkpoint>) -> Result<T>,
) -> Result<Option<Arc<T>>> {
    if let Some(shared) = weights.resource::<T>(resource) {
        *session = Some(shared);
    } else if !required && !weights.has_slot("vae") && !weights.has_slot("model") {
        return Ok(None);
    } else if session.is_none() {
        let checkpoint = ["vae", "model", "transformer"]
            .into_iter()
            .find_map(|slot| weights.checkpoint(slot))
            .ok_or_else(|| ModelError::Weights(missing.to_owned()))?;
        *session = Some(Arc::new(load(Arc::clone(checkpoint))?));
    }
    Ok(session.clone())
}

/// Release ephemeral allocations before switching to the VAE. Reclaim the
/// transformer's VMM pages only under the configured budget or free-space limit.
pub fn trim_for_vae(engine: &Engine, min_budget: u64, min_free: u64) {
    engine.release_ephemeral_buffers();
    let budget = engine.vram_budget_bytes();
    if (budget > 0 && budget < min_budget)
        || engine
            .mem_info()
            .is_some_and(|(used, total)| total.saturating_sub(used) < min_free)
    {
        let _ = engine.release_cudnn_scratch();
        let _ = engine.reclaim_own_vmm_weights();
    }
}

/// Preflight free bytes. After a typed OOM, retry exactly once with strips,
/// including when preflight already selected strips. Preserve all other errors.
pub fn run_vae_with_oom_retry<T>(
    ctx: &mut RunCtx<'_>,
    engine: &Engine,
    needed_bytes: u64,
    mut op: impl FnMut(&mut RunCtx<'_>, bool) -> Result<T>,
) -> Result<T> {
    if ctx.is_cancelled() {
        return Err(ModelError::Cancelled);
    }
    let tight = || {
        engine
            .mem_info()
            .is_some_and(|(used, total)| total.saturating_sub(used) < needed_bytes)
    };
    if tight() {
        ctx.relieve_vram_for_decode(engine, needed_bytes, false);
    }
    match op(ctx, tight()) {
        Err(ModelError::Strassen(err)) if err.is_oom() => {
            if ctx.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            ctx.relieve_vram_for_decode(engine, needed_bytes, true);
            let _ = engine.release_cudnn_scratch();
            op(ctx, true)
        }
        result => result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LocalRunHarness;
    use std::sync::Arc;

    #[test]
    fn pooled_vae_replaces_warm_state_without_reload_and_respects_unbound_fallback() {
        let mut weights = crate::WeightSlots::new();
        let mut warm = Some(Arc::new(1u8));
        let resolve = |weights: &crate::WeightSlots, session: &mut Option<Arc<u8>>, required| {
            resolve_image_vae(weights, session, "pool", required, "missing", |_| {
                panic!("reload")
            })
        };
        assert_eq!(resolve(&weights, &mut warm, false).unwrap(), None);
        assert_eq!(*resolve(&weights, &mut warm, true).unwrap().unwrap(), 1);
        let pooled = Arc::new(2u8);
        weights.insert_resource("pool", Arc::clone(&pooled));
        assert!(Arc::ptr_eq(
            &resolve(&weights, &mut warm, false).unwrap().unwrap(),
            &pooled
        ));
        assert!(Arc::ptr_eq(warm.as_ref().unwrap(), &pooled));
        assert!(resolve(&crate::WeightSlots::new(), &mut None, true).is_err());
    }

    #[test]
    fn typed_oom_retries_once_other_errors_return_immediately() {
        let mut harness = LocalRunHarness::new();
        let mut ctx = harness.ctx().unwrap();
        let engine = Arc::clone(ctx.engine());
        let mut strips = Vec::new();
        let result: Result<()> = run_vae_with_oom_retry(&mut ctx, &engine, 0, |_, use_strips| {
            strips.push(use_strips);
            Err(strassen::Error::OutOfMemory("test".into()).into())
        });
        assert!(matches!(
            result,
            Err(ModelError::Strassen(strassen::Error::OutOfMemory(_)))
        ));
        assert_eq!(strips, [false, true]);
        let mut attempts = 0;
        let result: Result<()> = run_vae_with_oom_retry(&mut ctx, &engine, 0, |_, _| {
            attempts += 1;
            Err(ModelError::Cancelled)
        });
        assert!(matches!(result, Err(ModelError::Cancelled)));
        assert_eq!(attempts, 1);
    }
}
