//! Shared VAE fallback policy. The plugin knows its strip shape and error type.
use crate::{ModelError, Result, RunCtx};
use strassen::Engine;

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
