//! Regression controls for `AUDIT.md` / `HANDOFF.md` (`2026-12-22`):
//! - All 9 reproduced semantic bugs from `semantics.rs` (P0-1..P2-9);
//! - External-consumer single-derive `ModelInputs` + `#[entrypoint]` + `req.spawn` without `serde`;
//! - Wire-schema compatibility hash invariance across Rust struct renames & sensitivity to wire edits;
//! - Executable descriptor (`"module"`, `"export"`, `"schema_hash"`);
//! - Slot-local plan invalidation in `AuthorSession::rebind_weights`;
//! - `ChildEvents::next` suspending parent `ChildWaitPermit` while parked;
//! - `int8.convrot` DoRA blending parity for `strength != 1.0`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::future::IntoFuture;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};

use strassen::author::child::{
    ChildCompleter, ChildDispatcher, ChildEvent, ChildWaitPermit, PendingChild, PermitReleaseGuard,
};
use strassen::author::facade::{
    RequestTransferTotals, SessionRequestHost, with_request,
};
use strassen::author::pipeline::OperationId;
use strassen::author::registry::OperationRegistry;
use strassen::author::weights::CheckpointWeightStore;
use strassen::author::{AdapterOverlay, AuthorSession, RequestSpec};
use strassen::exec::adapter_cache::bake_int8_convrot_weight_bytes;
use strassen::exec::executor::ExecError;
use strassen::exec::graph::WeightEncoding;
use strassen::exec::planner::HardwareBudget;
use strassen::llm::prelude::*;
use strassen::prelude::*;
use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
use strassen::{Engine, SmArch};

struct NoopWake;
impl Wake for NoopWake {
    fn wake(self: Arc<Self>) {}
}

fn ready<F: IntoFuture>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);
    let mut pinned = pin!(fut.into_future());
    match pinned.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("expected synchronous completion"),
    }
}

fn cpu_session() -> AuthorSession {
    let budget = HardwareBudget {
        usable_vram_bytes: 256 << 20,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 0.1,
    };
    let spec = RequestSpec::new(1, OperationId::new("audit", "control"), budget);
    let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec);
    // Give cache tests fixed credit even on hosts whose global memory budget is zero.
    session
        .backend_mut()
        .set_host_ram_tier_budget(varena::PinnedHostBudget::with_limit(1 << 20));
    session
}

fn make_f32_tensor<'r>(req: &mut Request<'r>, shape: Vec<usize>, vals: &[f32]) -> Tensor<'r> {
    let ht = HostTensor::from_f32(vals, shape).unwrap();
    ready(req.import(ht)).unwrap()
}

// ============================================================================
// P0-1: In-place write_slice must clear stale content lineage on State
// ============================================================================

#[test]
fn p0_1_in_place_write_slice_clears_stale_lineage() {
    let mut session = cpu_session();
    let mut host = SessionRequestHost::new(&mut session);
    with_request(&mut host, |req| {
        let initial = make_f32_tensor(req, vec![1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let cached = ready(
            req.reusable().compute(&initial, |ops, x| ops.scale(x, 2.0)),
        )
        .unwrap();
        let cached_vals = ready(req.readback(&cached)).unwrap().to_f32().unwrap();
        assert_eq!(cached_vals, vec![2.0, 4.0, 6.0, 8.0]);

        let update = make_f32_tensor(req, vec![1, 2], &[10.0, 20.0]);
        let mut st = ready(req.state(initial)).unwrap();
        ready(req.advance(&mut st, &update, |ops, cur, upd| {
            ops.write_slice(cur, &[(1, Index::Const(0))], upd)
        }))
        .unwrap();
        assert_eq!(st.version(), 1);

        let mutated = st.finish();
        let mutated_vals = ready(req.readback(&mutated)).unwrap().to_f32().unwrap();
        assert_eq!(mutated_vals, vec![10.0, 20.0, 3.0, 4.0]);

        // Mutated state tensor MUST NOT carry pre-mutation lineage into `req.reusable()`.
        let err = ready(
            req.reusable().compute(&mutated, |ops, x| ops.scale(x, 2.0)),
        )
        .expect_err("in-place mutated state tensor must reject req.reusable() with MissingLineage");
        assert!(
            matches!(err, AuthorError::MissingLineage { .. }),
            "expected MissingLineage, got {err:?}"
        );

        // Unmarked compute MUST execute on the mutated values (NOT stale cache).
        let fresh = ready(req.compute(&mutated, |ops, x| ops.scale(x, 2.0))).unwrap();
        let fresh_vals = ready(req.readback(&fresh)).unwrap().to_f32().unwrap();
        assert_eq!(fresh_vals, vec![20.0, 40.0, 6.0, 8.0]);
    });
}

// ============================================================================
// P0-2: tile_map lineage must incorporate the tile computation & window
// ============================================================================

#[test]
fn p0_2_tile_map_lineage_includes_computation() {
    let mut session = cpu_session();
    let mut host = SessionRequestHost::new(&mut session);
    with_request(&mut host, |req| {
        let x = make_f32_tensor(req, vec![1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let region = Region {
            origin: vec![0, 0],
            extent: vec![2, 2],
        };
        let tile = Tile::new(region.clone(), region, Window::Ramp);
        let plan = TilePlan::approximate("t", vec![tile]);
        let t2 = ready(req.tile_map(&x, &plan, |ops, v| ops.scale(v, 2.0))).unwrap();
        let y2 = ready(req.reusable().compute(&t2, |ops, v| ops.scale(v, 1.0))).unwrap();
        let v2 = ready(req.readback(&y2)).unwrap().to_f32().unwrap();
        assert_eq!(v2, vec![2.0, 4.0, 6.0, 8.0]);
        let t3 = ready(req.tile_map(&x, &plan, |ops, v| ops.scale(v, 3.0))).unwrap();
        let y3 = ready(req.reusable().compute(&t3, |ops, v| ops.scale(v, 1.0))).unwrap();
        let v3 = ready(req.readback(&y3)).unwrap().to_f32().unwrap();
        assert_eq!(
            v3,
            vec![3.0, 6.0, 9.0, 12.0],
            "tile_map with distinct closure MUST NOT collide in .reusable() cache"
        );
    });
}

// ============================================================================
// P0-3: advance must reject container shape changes (Option/Vec) preserving version 0
// ============================================================================

#[test]
fn p0_3_advance_rejects_option_variant_swap_and_preserves_version() {
    let mut session = cpu_session();
    let mut host = SessionRequestHost::new(&mut session);
    with_request(&mut host, |req| {
        let a = make_f32_tensor(req, vec![1, 2], &[1.0, 2.0]);
        let mut st = ready(req.state((Some(a), Option::<Tensor<'_>>::None))).unwrap();
        assert_eq!(st.version(), 0);
        let err = ready(req.advance(&mut st, &(), |_ops, (lhs, _rhs), _| {
            Ok((None, lhs))
        }))
        .expect_err("Option swap (Some, None) -> (None, Some) must fail");
        assert!(
            matches!(err, AuthorError::InvalidShape { .. }),
            "expected InvalidShape, got {err:?}"
        );
        assert_eq!(st.version(), 0, "failed advance must preserve version 0");
    });
}

// ============================================================================
// P0-4: sample must reject nested Guided<T> inside tuples / containers
// ============================================================================

#[test]
fn p0_4_sample_rejects_nested_guided_conditioning() {
    let mut session = cpu_session();
    let mut host = SessionRequestHost::new(&mut session);
    with_request(&mut host, |req| {
        let x = make_f32_tensor(req, vec![1, 2], &[1.0, 2.0]);
        let c = make_f32_tensor(req, vec![1, 2], &[0.5, 0.5]);
        let u = make_f32_tensor(req, vec![1, 2], &[0.0, 0.0]);
        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::Sigmas {
                sigmas: vec![1.0, 0.0],
                space: SigmaSpace::Flow,
            },
            PredictionKind::Velocity,
        )
        .unwrap();
        let nested = (Guided::new(c, u, Guidance::Cfg { scale: 2.0 }), 1.0_f32);
        let err = ready(req.sample(x, &sampler, &nested, |_ops, cur, _st, (_g, _s)| Ok(cur)))
            .expect_err("nested Guided<T> inside tuple must be rejected");
        assert!(
            matches!(err, AuthorError::InvalidOp { .. }),
            "expected InvalidOp, got {err:?}"
        );
    });
}

#[derive(Bindings)]
struct OptionalGuidedCond<'r> {
    guided: Option<Guided<Tensor<'r>>>,
    plain: Tensor<'r>,
}

#[test]
fn p0_4_sample_rejects_none_and_empty_container_guided_conditioning() {
    let mut session = cpu_session();
    let mut host = SessionRequestHost::new(&mut session);
    with_request(&mut host, |req| {
        let x = make_f32_tensor(req, vec![1, 2], &[1.0, 1.0]);
        let c = make_f32_tensor(req, vec![1, 2], &[2.0, 2.0]);
        let u = make_f32_tensor(req, vec![1, 2], &[0.0, 0.0]);
        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::sigmas(vec![1.0, 0.5], SigmaSpace::Flow).unwrap(),
            PredictionKind::Velocity,
        )
        .unwrap();

        // None::<Guided<_>>, empty Vec<Guided<_>>, tuple with None::<Guided<_>>,
        // Guided<Option<Guided<_>>> with None branches, and #[derive(Bindings)] struct
        // holding None::<Guided<_>> must ALL be refused cleanly with InvalidOp.
        let err_none = ready(req.sample(
            x.clone(),
            &sampler,
            &Option::<Guided<Tensor<'_>>>::None,
            |_ops, cur, _st, _cond| Ok(cur),
        ))
        .expect_err("None::<Guided<_>> must be refused");
        assert!(
            matches!(err_none, AuthorError::InvalidOp { .. }),
            "expected InvalidOp for None::<Guided<_>>, got {err_none:?}"
        );

        let err_vec = ready(req.sample(
            x.clone(),
            &sampler,
            &Vec::<Guided<Tensor<'_>>>::new(),
            |_ops, cur, _st, _cond| Ok(cur),
        ))
        .expect_err("empty Vec<Guided<_>> must be refused");
        assert!(
            matches!(err_vec, AuthorError::InvalidOp { .. }),
            "expected InvalidOp for empty Vec<Guided<_>>, got {err_vec:?}"
        );

        let err_tuple = ready(req.sample(
            x.clone(),
            &sampler,
            &(Option::<Guided<Tensor<'_>>>::None, 1.0_f32),
            |_ops, cur, _st, _cond| Ok(cur),
        ))
        .expect_err("(None::<Guided<_>>, f32) must be refused");
        assert!(
            matches!(err_tuple, AuthorError::InvalidOp { .. }),
            "expected InvalidOp for tuple with None::<Guided<_>>, got {err_tuple:?}"
        );

        let nested_guided_none = Guided::new(
            Option::<Guided<Tensor<'_>>>::None,
            Option::<Guided<Tensor<'_>>>::None,
            Guidance::Cfg { scale: 2.0 },
        );
        let err_nested_guided = ready(req.sample(
            x.clone(),
            &sampler,
            &nested_guided_none,
            |_ops, cur, _st, _br| Ok(Preds::joint(cur, cur)),
        ))
        .expect_err("Guided<Option<Guided<_>>> with None branches must be refused");
        assert!(
            matches!(err_nested_guided, AuthorError::InvalidOp { .. }),
            "expected InvalidOp for Guided<Option<Guided<_>>>, got {err_nested_guided:?}"
        );

        let wrapped_none = OptionalGuidedCond {
            guided: None,
            plain: c.clone(),
        };
        let err_struct = ready(req.sample(
            x.clone(),
            &sampler,
            &wrapped_none,
            |_ops, cur, _st, _w| Ok(cur),
        ))
        .expect_err("#[derive(Bindings)] struct with Option<Guided<_>>=None must be refused");
        assert!(
            matches!(err_struct, AuthorError::InvalidOp { .. }),
            "expected InvalidOp for derived struct with None::<Guided<_>>, got {err_struct:?}"
        );

        // Positive controls: top-level Guided<T> and plain Option<Tensor>::None continue working.
        let guided = Guided::new(c, u, Guidance::Cfg { scale: 2.0 });
        let guided_out = ready(req.sample(x.clone(), &sampler, &guided, |_ops, _cur, _st, br| {
            Ok(Preds::joint(br.cond, br.uncond))
        }))
        .unwrap();
        assert_eq!(
            ready(req.readback(&guided_out)).unwrap().to_f32().unwrap(),
            vec![-1.0, -1.0]
        );

        let plain_none_out = ready(req.sample(
            x,
            &sampler,
            &Option::<Tensor<'_>>::None,
            |ops, cur, _st, _none| ops.scale(cur, 0.0),
        ))
        .unwrap();
        assert_eq!(
            ready(req.readback(&plain_none_out))
                .unwrap()
                .to_f32()
                .unwrap(),
            vec![1.0, 1.0]
        );
    });
}

// ============================================================================
// P1-5: Flow Epsilon prediction must reject singular alpha == 0 (sigma == 1.0)
// ============================================================================

#[test]
fn p1_5_flow_epsilon_rejects_singular_sigma_one() {
    let err = Sampler::new(
        SamplerKind::Euler,
        Grid::Sigmas {
            sigmas: vec![1.0, 0.5, 0.0],
            space: SigmaSpace::Flow,
        },
        PredictionKind::Epsilon,
    )
    .expect_err("Flow Epsilon at sigma == 1.0 (alpha == 0) must refuse");
    assert!(
        matches!(err, AuthorError::InvalidOp { .. }),
        "expected InvalidOp, got {err:?}"
    );
}

#[test]
fn p1_5_sample_prediction_rejects_zero_noise_stages_and_preserves_terminal_zero() {
    // Zero-noise evaluated stages MUST be refused for Heun, PiFlow, and Ddim with Sample prediction.
    let zero_flow = Grid::sigmas(vec![0.0, 0.0], SigmaSpace::Flow).unwrap();
    let trailing_zero_flow = Grid::sigmas(vec![0.5, 0.0, 0.0], SigmaSpace::Flow).unwrap();
    let zero_ve = Grid::sigmas(vec![0.0, 0.0], SigmaSpace::VarianceExploding).unwrap();
    let trailing_one_inc = Grid::Times {
        t: vec![0.5, 1.0, 1.0],
        increasing: true,
    };
    let zero_vp = Grid::Vp {
        alphas_cumprod: vec![1.0, 0.5],
        timesteps: vec![1, 0],
    };

    for (label, kind, grid) in [
        ("Heun flow [0,0]", SamplerKind::Heun, zero_flow.clone()),
        (
            "Heun flow [0.5,0,0]",
            SamplerKind::Heun,
            trailing_zero_flow.clone(),
        ),
        ("Heun VE [0,0]", SamplerKind::Heun, zero_ve),
        (
            "PiFlow flow [0.5,0,0]",
            SamplerKind::PiFlow { substeps: 2 },
            trailing_zero_flow,
        ),
        (
            "Ddim flow [0,0]",
            SamplerKind::Ddim { eta: 0.0 },
            zero_flow,
        ),
        (
            "Ddim increasing [0.5,1,1]",
            SamplerKind::Ddim { eta: 0.0 },
            trailing_one_inc,
        ),
        ("Ddim VP alpha=1", SamplerKind::Ddim { eta: 0.0 }, zero_vp),
    ] {
        let res = Sampler::new(kind, grid, PredictionKind::Sample);
        assert!(
            matches!(res, Err(AuthorError::InvalidOp { .. })),
            "{label}: expected Err(InvalidOp), got {res:?}"
        );
    }

    // Valid schedules ending at terminal sigma_next == 0.0 (zero noise never evaluated) MUST succeed.
    let mut session = cpu_session();
    let mut host = SessionRequestHost::new(&mut session);
    with_request(&mut host, |req| {
        let x0_true = [3.0_f32, -2.0];
        let x0_cond = make_f32_tensor(req, vec![1, 2], &x0_true);

        // 1. Euler + Sample on [0.5, 0.0]: x(0.5) = 0.5*x0 + 0.5*eps = [2.0, 1.0] -> recovers x0.
        let euler = Sampler::new(
            SamplerKind::Euler,
            Grid::sigmas(vec![0.5, 0.0], SigmaSpace::Flow).unwrap(),
            PredictionKind::Sample,
        )
        .unwrap();
        let x_half = make_f32_tensor(req, vec![1, 2], &[2.0, 1.0]);
        let euler_out = ready(req.sample(x_half.clone(), &euler, &x0_cond, |_, _, _, p| Ok(p)))
            .unwrap();
        assert_eq!(
            ready(req.readback(&euler_out)).unwrap().to_f32().unwrap(),
            x0_true
        );

        // 2. Ddim(eta=0) + Sample on [0.5, 0.0]: valid non-zero sigma=0.5 -> terminal 0.0.
        let ddim = Sampler::new(
            SamplerKind::Ddim { eta: 0.0 },
            Grid::sigmas(vec![0.5, 0.0], SigmaSpace::Flow).unwrap(),
            PredictionKind::Sample,
        )
        .unwrap();
        let ddim_out = ready(req.sample(x_half, &ddim, &x0_cond, |_, _, _, p| Ok(p))).unwrap();
        assert_eq!(
            ready(req.readback(&ddim_out)).unwrap().to_f32().unwrap(),
            x0_true
        );

        // 3. Heun + Sample on [1.0, 0.5, 0.0]: non-terminal step evaluates 1.0 & 0.5, terminal
        //    step uses Euler at 0.5 -> 0.0 without evaluating zero-noise HeunNext.
        let heun = Sampler::new(
            SamplerKind::Heun,
            Grid::sigmas(vec![1.0, 0.5, 0.0], SigmaSpace::Flow).unwrap(),
            PredictionKind::Sample,
        )
        .unwrap();
        let x_one = make_f32_tensor(req, vec![1, 2], &[1.0, 4.0]);
        let heun_out = ready(req.sample(x_one, &heun, &x0_cond, |_, _, _, p| Ok(p))).unwrap();
        assert_eq!(
            ready(req.readback(&heun_out)).unwrap().to_f32().unwrap(),
            x0_true
        );
    });
}

// ============================================================================
// P1-6: User Sampler::with_table cannot shadow reserved `__` internal names
// ============================================================================

#[test]
fn p1_6_sampler_table_rejects_reserved_double_underscore_prefix() {
    let sampler = Sampler::new(
        SamplerKind::Euler,
        Grid::Sigmas {
            sigmas: vec![1.0, 0.5, 0.0],
            space: SigmaSpace::Flow,
        },
        PredictionKind::Velocity,
    )
    .unwrap();
    let err = sampler
        .with_table("__guidance_scale", vec![99.0, 99.0])
        .expect_err("reserved __ table prefix must be rejected");
    assert!(matches!(err, AuthorError::InvalidOp { .. }));
}

// ============================================================================
// P1-7: Unmarked compute must bypass prior .reusable() cache
// ============================================================================

#[test]
fn p1_7_unmarked_compute_bypasses_prior_reusable_cache_and_stays_eager_on_reverse_join() {
    let mut session = cpu_session();
    let mut host = SessionRequestHost::new(&mut session);
    with_request(&mut host, |req| {
        let x = make_f32_tensor(req, vec![1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let a = ready(req.reusable().compute(&x, |ops, v| ops.scale(v, 2.0))).unwrap();
        assert_eq!(
            ready(req.readback(&a)).unwrap().to_f32().unwrap(),
            vec![2.0, 4.0, 6.0, 8.0]
        );
        // Submit TWO independent computes BEFORE awaiting either and join in REVERSE order:
        // both must execute eagerly at submission time (not deferred to poll), and unmarked
        // compute must bypass the populated reusable cache entry!
        let p_first = req.compute(&x, |ops, v| ops.scale(v, 2.0));
        let p_second = req.compute(&x, |ops, v| ops.scale(v, 3.0));
        let second = ready(p_second).unwrap();
        let first = ready(p_first).unwrap();
        assert_eq!(
            ready(req.readback(&second)).unwrap().to_f32().unwrap(),
            vec![3.0, 6.0, 9.0, 12.0]
        );
        assert_eq!(
            ready(req.readback(&first)).unwrap().to_f32().unwrap(),
            vec![2.0, 4.0, 6.0, 8.0]
        );
        // Pre-submit opted-in call MUST hit cache (does NOT add another graph run).
        let c = ready(req.reusable().compute(&x, |ops, v| ops.scale(v, 2.0))).unwrap();
        assert_eq!(
            ready(req.readback(&c)).unwrap().to_f32().unwrap(),
            vec![2.0, 4.0, 6.0, 8.0]
        );
    });
    assert_eq!(
        host.run_io_history().len(),
        3,
        "expected exactly 3 graph runs (reusable miss + two eager unmarked stages; 4th reusable hit)"
    );
}

// ============================================================================
// Item 4 (`cr-447` / Codex #5423): Atomic in-place state restore — inject failed
// 2nd slot + failed undo; must attempt EVERY undo, forbid copy fallback, and
// retire/cancel the attempt preserving both original and restore errors.
// ============================================================================

#[test]
fn in_place_state_failed_second_slot_with_undo_error_retires_attempt_without_copy_fallback() {
    // Subcase A: 2nd slot write returns Err AND slot 1 undo fails -> must surface BOTH errors,
    // keep version unchanged, attempt every undo, and cancel/retire the attempt.
    {
        let mut session = cpu_session();
        let mut host = SessionRequestHost::new(&mut session);
        let fail_write = host.fail_in_place_write_injector();
        let (fail_undo, undo_attempts) = host.fail_restore_undo_injector();
        with_request(&mut host, |req| {
            let s0 = make_f32_tensor(req, vec![4], &[1.0, 2.0, 3.0, 4.0]);
            let s1 = make_f32_tensor(req, vec![4], &[10.0, 20.0, 30.0, 40.0]);
            let s2 = make_f32_tensor(req, vec![4], &[100.0, 200.0, 300.0, 400.0]);
            let mut st = ready(req.state((s0, s1, s2))).unwrap();
            let v0 = st.version();
            let u0 = make_f32_tensor(req, vec![1], &[9.0]);
            let u1 = make_f32_tensor(req, vec![1], &[90.0]);
            let u2 = make_f32_tensor(req, vec![1], &[900.0]);

            // Slot 0 and slot 1 succeed in-place; slot 2 (call index 2) fails with Err;
            // first undo (attempt 0, slot 1) fails -> slot 0 undo (attempt 1) MUST STILL RUN!
            *fail_write.lock().unwrap() = Some((2, true));
            *fail_undo.lock().unwrap() = Some(0);

            let err = ready(req.advance(&mut st, &(u0, u1, u2), |ops, (a, b, c), (ua, ub, uc)| {
                let na = ops.write_slice(a, &[(0, Index::Const(1))], ua)?;
                let nb = ops.write_slice(b, &[(0, Index::Const(1))], ub)?;
                let nc = ops.write_slice(c, &[(0, Index::Const(1))], uc)?;
                Ok((na, nb, nc))
            }))
            .expect_err("failed 2nd/3rd slot with failed undo must return Err");

            let msg = err.to_string();
            assert!(
                msg.contains("injected in-place write failure"),
                "must preserve original write error, got: {msg}"
            );
            assert!(
                msg.contains("Could not restore state")
                    && msg.contains("injected undo restore failure"),
                "must preserve restore failure error, got: {msg}"
            );
            assert_eq!(st.version(), v0, "version must not advance on failed rollback");
            assert_eq!(
                undo_attempts.load(std::sync::atomic::Ordering::Acquire),
                2,
                "must attempt EVERY undo in reverse order even after the first undo fails"
            );

            // Attempt must now be retired/cancelled: any subsequent operation fails with Cancelled!
            let follow_up = ready(req.compute(&st.snapshot().0, |ops, x| ops.scale(x, 1.0)));
            assert!(
                matches!(follow_up, Err(AuthorError::Cancelled)),
                "attempt must be retired/cancelled after failed restore, got: {follow_up:?}"
            );
        });
    }

    // Subcase B: 2nd slot is declined (`Ok(None)`) AND slot 1 undo fails -> MUST NOT fall back
    // to COW copy from the partially restored source; must return Err and retire the attempt!
    {
        let mut session = cpu_session();
        let mut host = SessionRequestHost::new(&mut session);
        let fail_write = host.fail_in_place_write_injector();
        let (fail_undo, undo_attempts) = host.fail_restore_undo_injector();
        with_request(&mut host, |req| {
            let s0 = make_f32_tensor(req, vec![4], &[1.0, 2.0, 3.0, 4.0]);
            let s1 = make_f32_tensor(req, vec![4], &[10.0, 20.0, 30.0, 40.0]);
            let mut st = ready(req.state((s0, s1))).unwrap();
            let v0 = st.version();
            let u0 = make_f32_tensor(req, vec![1], &[9.0]);
            let u1 = make_f32_tensor(req, vec![1], &[90.0]);

            // Slot 0 writes in-place; slot 1 (call index 1) declines (`Ok(None)`);
            // slot 0 undo (attempt 0) fails -> MUST return Err (zero COW fallback!).
            *fail_write.lock().unwrap() = Some((1, false));
            *fail_undo.lock().unwrap() = Some(0);

            let err = ready(req.advance(&mut st, &(u0, u1), |ops, (a, b), (ua, ub)| {
                let na = ops.write_slice(a, &[(0, Index::Const(1))], ua)?;
                let nb = ops.write_slice(b, &[(0, Index::Const(1))], ub)?;
                Ok((na, nb))
            }))
            .expect_err("declined 2nd slot with failed undo must refuse COW copy fallback");

            let msg = err.to_string();
            assert!(
                msg.contains("in-place write declined")
                    && msg.contains("Could not restore state"),
                "must report decline + restore failure, got: {msg}"
            );
            assert_eq!(st.version(), v0, "version must not advance via COW fallback");
            assert_eq!(
                undo_attempts.load(std::sync::atomic::Ordering::Acquire),
                1
            );
            let follow_up = ready(req.compute(&st.snapshot().0, |ops, x| ops.scale(x, 1.0)));
            assert!(
                matches!(follow_up, Err(AuthorError::Cancelled)),
                "attempt must be retired/cancelled after failed restore on decline, got: {follow_up:?}"
            );
        });
        assert_eq!(
            host.run_io_history().len(),
            0,
            "zero COW fallback graph runs may execute after a failed undo restore"
        );
    }
}

// ============================================================================
// P1-8: Zero-input compute using ops.seq(&layout) supplies auto i64 length inputs
// ============================================================================

#[test]
fn p1_8_zero_input_compute_with_ops_seq_layout_succeeds() {
    let mut session = cpu_session();
    let mut host = SessionRequestHost::new(&mut session);
    with_request(&mut host, |req| {
        let layout = SeqLayout::new()
            .seg("text", 4, SegKind::Causal)
            .seg("img", 8, SegKind::Dense);
        let out = ready(req.compute(&(), |ops, ()| {
            let seq = ops.seq(&layout);
            Ok(seq.total_len_value())
        }))
        .unwrap();
        let ht = ready(req.readback(&out)).unwrap();
        assert_eq!(ht.bytes(), &12_i64.to_le_bytes());
    });
}

// ============================================================================
// P2-9: Request::sample reports completed intervals 1..=total post-commit
// ============================================================================

#[test]
fn p2_9_sample_reports_completed_intervals_one_to_total() {
    let mut session = cpu_session();
    let mut seen = Vec::new();
    let mut host = SessionRequestHost::new(&mut session).with_progress_cb(|step, total, msg| {
        if msg == "sampling" {
            seen.push((step, total));
        }
    });
    with_request(&mut host, |req| {
        let x = make_f32_tensor(req, vec![1, 2], &[1.0, 1.0]);
        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::Sigmas {
                sigmas: vec![1.0, 0.5, 0.25, 0.0],
                space: SigmaSpace::Flow,
            },
            PredictionKind::Velocity,
        )
        .unwrap();
        let _out = ready(req.sample(x, &sampler, &(), |ops, cur, _st, ()| {
            ops.scale(cur, 0.0)
        }))
        .unwrap();
    });
    drop(host);
    assert_eq!(seen, vec![(1, 3), (2, 3), (3, 3)]);
}

// ============================================================================
// Package / Macro / Wire Contract (`AUDIT.md` #1 & #2):
//   - Single derive `#[derive(ModelInputs)]` WITHOUT `serde::Serialize`
//   - Wire-schema hash invariant across Rust struct rename, changes on new field
//   - Executable descriptor includes `module`, `export`, `schema_hash`
// ============================================================================

mod pkg_original {
    use strassen::prelude::*;

    #[derive(ModelInputs)]
    pub struct Generate {
        pub prompt: String,
        #[cozy(default = 4)]
        pub count: u32,
    }

    #[entrypoint(package = "audit/pkg")]
    async fn generate(_req: &mut Request<'_>, input: Generate) -> Result<u32> {
        Ok(input.count)
    }

    #[entrypoint(package = "audit/pkg")]
    async fn workflow(req: &mut Request<'_>, input: Generate) -> Result<u32> {
        req.spawn(GENERATE, input).await
    }

    #[entrypoint(package = "audit/pkg")]
    async fn render_img(req: &mut Request<'_>, _input: Generate) -> Result<Image> {
        let img = HostImage::from_rgb8(4, 4, vec![128u8; 4 * 4 * 3])?;
        req.image_from_host(img, &ImageEncode::png()).await
    }
}

mod pkg_renamed_struct {
    use strassen::prelude::*;

    #[derive(ModelInputs)]
    pub struct RenderArgs {
        pub prompt: String,
        #[cozy(default = 4)]
        pub count: u32,
    }

    #[entrypoint(package = "audit/pkg")]
    async fn generate(_req: &mut Request<'_>, input: RenderArgs) -> Result<u32> {
        Ok(input.count)
    }
}

mod pkg_extra_required_field {
    use strassen::prelude::*;

    #[derive(ModelInputs)]
    pub struct Generate {
        pub prompt: String,
        #[cozy(default = 4)]
        pub count: u32,
        pub steps: u32,
    }

    #[entrypoint(package = "audit/pkg")]
    async fn generate(_req: &mut Request<'_>, input: Generate) -> Result<u32> {
        Ok(input.count + input.steps)
    }
}

struct RecordingSchemaDispatcher {
    seen_hashes: Mutex<Vec<(String, String, u64, String)>>,
}

impl ChildDispatcher for RecordingSchemaDispatcher {
    fn submit(
        &self,
        _call_index: u64,
        _op_module: &str,
        _op_export: &str,
        _payload_json: String,
        _cancel: CancelToken,
    ) -> AuthorResult<PendingChild> {
        unreachable!("spawn_via_dispatcher must call submit_checked")
    }

    fn submit_checked(
        &self,
        call_index: u64,
        op_module: &str,
        op_export: &str,
        schema_hash: u64,
        payload_json: String,
        cancel: CancelToken,
    ) -> AuthorResult<PendingChild> {
        self.seen_hashes.lock().unwrap().push((
            op_module.to_owned(),
            op_export.to_owned(),
            schema_hash,
            payload_json,
        ));
        Ok(PendingChild::ready(call_index, cancel, Ok("7".to_owned())))
    }
}

#[test]
fn wire_schema_hash_and_single_derive_spawn_and_descriptor() {
    // 1. Renaming the Rust struct preserving wire schema MUST keep the EXACT same schema_hash!
    assert_ne!(pkg_original::GENERATE.schema_hash(), 0);
    assert_eq!(
        pkg_original::GENERATE.schema_hash(),
        pkg_renamed_struct::GENERATE.schema_hash(),
        "renaming Rust struct Generate -> RenderArgs with identical wire schema must preserve schema_hash"
    );

    // 2. Adding a required wire field MUST change schema_hash!
    assert_ne!(
        pkg_original::GENERATE.schema_hash(),
        pkg_extra_required_field::GENERATE.schema_hash(),
        "adding required field `steps` must change wire schema_hash"
    );

    // 3. Executable descriptor includes `module`, `export`, and 16-hex `schema_hash`.
    let desc = (pkg_original::GENERATE_REGISTRATION.descriptor)();
    let fn_json = desc.to_package_function_json();
    assert_eq!(fn_json["module"], "audit/pkg");
    assert_eq!(fn_json["export"], "generate");
    assert_eq!(
        fn_json["schema_hash"],
        format!("{:016x}", pkg_original::GENERATE.schema_hash())
    );

    // 4. `req.spawn` works with single-derive `ModelInputs` (no `serde::Serialize`!) and transmits
    //    both the JSON payload and exact `schema_hash` to `ChildDispatcher::submit_checked`.
    let disp = Arc::new(RecordingSchemaDispatcher {
        seen_hashes: Mutex::new(Vec::new()),
    });
    let mut session = cpu_session();
    let mut reg = OperationRegistry::new();
    reg.register(&pkg_original::WORKFLOW_REGISTRATION).unwrap();
    let mut host = SessionRequestHost::new(&mut session)
        .with_child_dispatcher(Arc::clone(&disp) as Arc<dyn ChildDispatcher>);
    let tok = host.dispatch_token();
    let out = with_request(&mut host, |req| {
        ready(reg.dispatch_typed(
            &tok,
            pkg_original::WORKFLOW,
            req,
            pkg_original::Generate {
                prompt: "hello".into(),
                count: 7,
            },
        ))
    })
    .unwrap();
    assert_eq!(out, 7);
    let recorded = disp.seen_hashes.lock().unwrap();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].0, "audit/pkg");
    assert_eq!(recorded[0].1, "generate");
    assert_eq!(recorded[0].2, pkg_original::GENERATE.schema_hash());
    let payload: serde_json::Value = serde_json::from_str(&recorded[0].3).unwrap();
    assert_eq!(payload["prompt"], "hello");
    assert_eq!(payload["count"], 7);
    drop(host);

    // 5. Image output selector is generated on `Operation` & descriptor and unwraps Engine result
    //    documents (`{"image": {...}, "model": ...}`) automatically during `req.spawn`.
    assert_eq!(pkg_original::RENDER_IMG.output_selector(), Some("image"));
    let img_desc = (pkg_original::RENDER_IMG_REGISTRATION.descriptor)();
    assert_eq!(img_desc.to_package_function_json()["output_selector"], "image");

    struct WrappedImageDispatcher;
    impl ChildDispatcher for WrappedImageDispatcher {
        fn submit(
            &self,
            call_index: u64,
            _m: &str,
            _e: &str,
            _p: String,
            cancel: CancelToken,
        ) -> AuthorResult<PendingChild> {
            let hex = "ab".repeat(32);
            let wrapped = serde_json::json!({
                "image": {
                    "artifact_id": "art-abababababababab",
                    "media_type": "image/webp",
                    "width": 1024,
                    "height": 1024,
                    "content_digest": hex,
                    "byte_len": 4096,
                    "byte_grant": format!("sha256:{hex}"),
                },
                "model": "flux3-klein",
                "width": 1024,
                "height": 1024,
            })
            .to_string();
            Ok(PendingChild::ready(call_index, cancel, Ok(wrapped)))
        }
    }
    let mut img_host = SessionRequestHost::new(&mut session)
        .with_child_dispatcher(Arc::new(WrappedImageDispatcher));
    let decoded_img = with_request(&mut img_host, |req| {
        ready(req.spawn(
            pkg_original::RENDER_IMG,
            pkg_original::Generate {
                prompt: "fox".into(),
                count: 1,
            },
        ))
    })
    .expect("wrapped Engine result envelope must decode via output_selector");
    assert_eq!((decoded_img.width(), decoded_img.height()), (1024, 1024));
    assert_eq!(decoded_img.media_type(), "image/webp");
}

// ============================================================================
// Item 1 (`Codex #5423`): Exact wire schema identity for all I/O types —
// result-only change (u64 vs String vs u32), bound/element change on Bounded,
// WireSchema record field change, and Rust-only struct rename invariance!
// ============================================================================

mod wire_id_u64 {
    use strassen::prelude::*;

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "render")]
    pub struct Generate {
        pub seed: Seed,
    }

    #[entrypoint(package = "demo")]
    async fn render(_req: &mut Request<'_>, input: Generate) -> Result<u64> {
        Ok(input.seed)
    }
}

mod wire_id_string {
    use strassen::prelude::*;

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "render")]
    pub struct Generate {
        pub seed: Seed,
    }

    #[entrypoint(package = "demo")]
    async fn render(_req: &mut Request<'_>, input: Generate) -> Result<String> {
        Ok(input.seed.to_string())
    }
}

mod wire_id_u32_renamed_input {
    use strassen::prelude::*;

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "render")]
    pub struct RenamedGenerate {
        pub seed: Seed,
    }

    #[entrypoint(package = "demo")]
    async fn render(_req: &mut Request<'_>, input: RenamedGenerate) -> Result<u64> {
        Ok(input.seed)
    }
}

mod wire_id_bounded_img_4 {
    use strassen::prelude::*;

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "batch")]
    pub struct BatchReq {
        pub seed: Seed,
    }

    #[entrypoint(package = "demo")]
    async fn batch(_req: &mut Request<'_>, _input: BatchReq) -> Result<Bounded<Image, 4>> {
        Bounded::new(Vec::new())
    }
}

mod wire_id_bounded_img_8 {
    use strassen::prelude::*;

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "batch")]
    pub struct BatchReq {
        pub seed: Seed,
    }

    #[entrypoint(package = "demo")]
    async fn batch(_req: &mut Request<'_>, _input: BatchReq) -> Result<Bounded<Image, 8>> {
        Bounded::new(Vec::new())
    }
}

mod wire_id_bounded_audio_4 {
    use strassen::prelude::*;

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "batch")]
    pub struct BatchReq {
        pub seed: Seed,
    }

    #[entrypoint(package = "demo")]
    async fn batch(_req: &mut Request<'_>, _input: BatchReq) -> Result<Bounded<Audio, 4>> {
        Bounded::new(Vec::new())
    }
}

mod wire_id_record_a {
    use serde::{Deserialize, Serialize};
    use strassen::prelude::*;

    #[derive(Debug, Serialize, Deserialize, WireSchema)]
    pub struct OutputAlpha {
        pub score: f32,
        pub items: Bounded<u32, 4>,
    }

    #[entrypoint(package = "demo")]
    async fn inspect(_req: &mut Request<'_>, x: u32) -> Result<OutputAlpha> {
        Ok(OutputAlpha {
            score: x as f32,
            items: Bounded::new(vec![x])?,
        })
    }
}

mod wire_id_record_renamed {
    use serde::{Deserialize, Serialize};
    use strassen::prelude::*;

    #[derive(Debug, Serialize, Deserialize, WireSchema)]
    pub struct OutputBeta {
        pub score: f32,
        pub items: Bounded<u32, 4>,
    }

    #[entrypoint(package = "demo")]
    async fn inspect(_req: &mut Request<'_>, x: u32) -> Result<OutputBeta> {
        Ok(OutputBeta {
            score: x as f32,
            items: Bounded::new(vec![x])?,
        })
    }
}

mod wire_id_record_mutated_bound {
    use serde::{Deserialize, Serialize};
    use strassen::prelude::*;

    #[derive(Debug, Serialize, Deserialize, WireSchema)]
    pub struct OutputAlpha {
        pub score: f32,
        pub items: Bounded<u32, 8>,
    }

    #[entrypoint(package = "demo")]
    async fn inspect(_req: &mut Request<'_>, x: u32) -> Result<OutputAlpha> {
        Ok(OutputAlpha {
            score: x as f32,
            items: Bounded::new(vec![x])?,
        })
    }
}

#[test]
fn exact_wire_schema_identity_distinguishes_results_bounds_and_records_while_preserving_renames() {
    // 1. Result-only type change (`Result<u64>` vs `Result<String>`, exact Codex repro!):
    let u64_desc = wire_id_u64::render_descriptor();
    let str_desc = wire_id_string::render_descriptor();
    assert_ne!(
        wire_id_u64::RENDER.schema_hash(),
        wire_id_string::RENDER.schema_hash(),
        "changing Result<u64> to Result<String> MUST mutate schema_hash"
    );
    assert_ne!(
        u64_desc.to_package_function_json(),
        str_desc.to_package_function_json(),
        "descriptors for Result<u64> and Result<String> MUST NOT be identical"
    );
    assert_eq!(
        u64_desc.to_package_function_json()["result"]["schema"],
        serde_json::json!({ "type": "uint", "bits": 64 })
    );
    assert_eq!(
        str_desc.to_package_function_json()["result"]["schema"],
        serde_json::json!({ "type": "string" })
    );

    // 2. Rust-only input struct rename (`Generate` -> `RenamedGenerate`) preserves BOTH hash & JSON!
    assert_eq!(
        wire_id_u64::RENDER.schema_hash(),
        wire_id_u32_renamed_input::RENDER.schema_hash(),
        "Rust-only input struct rename must preserve schema_hash"
    );

    // 3. Bounded list bound change (`Bounded<Image, 4>` vs `Bounded<Image, 8>`) & element-type
    //    change (`Bounded<Image, 4>` vs `Bounded<Audio, 4>`) all produce distinct hashes & schemas!
    let img4 = wire_id_bounded_img_4::batch_descriptor();
    let img8 = wire_id_bounded_img_8::batch_descriptor();
    let aud4 = wire_id_bounded_audio_4::batch_descriptor();
    assert_ne!(img4.schema_hash, img8.schema_hash, "changing max_items 4 -> 8 MUST mutate schema_hash");
    assert_ne!(img4.schema_hash, aud4.schema_hash, "changing Bounded<Image, 4> -> Bounded<Audio, 4> MUST mutate schema_hash");
    assert_ne!(img8.schema_hash, aud4.schema_hash);
    assert_eq!(img4.output_selector, Some("images"));
    assert_eq!(aud4.output_selector, Some("audios"));
    assert_eq!(
        img4.to_package_function_json()["result"]["schema"],
        serde_json::json!({ "list": { "asset": "image" }, "max_items": 4 })
    );
    assert_eq!(
        img8.to_package_function_json()["result"]["schema"],
        serde_json::json!({ "list": { "asset": "image" }, "max_items": 8 })
    );

    // 4. WireSchema output record: Rust-only struct rename preserves schema_hash; nested bound
    //    change inside a record field mutates schema_hash!
    assert_eq!(
        wire_id_record_a::INSPECT.schema_hash(),
        wire_id_record_renamed::INSPECT.schema_hash(),
        "Rust-only rename of WireSchema output record must preserve schema_hash"
    );
    assert_ne!(
        wire_id_record_a::INSPECT.schema_hash(),
        wire_id_record_mutated_bound::INSPECT.schema_hash(),
        "mutating a nested Bounded limit inside a WireSchema record must change schema_hash"
    );
}

// ============================================================================
// Slot-local plan invalidation (`AUDIT.md` #5): mounting "vae" keeps "dit" plan
// ============================================================================

#[test]
fn slot_local_plan_invalidation_keeps_unchanged_slot_compiled() {
    let store = Arc::new(CheckpointWeightStore::new());
    store
        .insert_f32("dit", "proj.weight", [2, 2], &[1.0, 0.0, 0.0, 1.0])
        .unwrap();

    let mut session = cpu_session();
    session.rebind_weights(Arc::clone(&store));

    let run_dit = |session: &mut AuthorSession| {
        let mut host = SessionRequestHost::new(session).with_default_slot("dit");
        with_request(&mut host, |req| {
            let x = make_f32_tensor(req, vec![1, 2], &[3.0, 4.0]);
            let y = ready(req.compute(&x, |ops, v| ops.linear("proj", v, 2))).unwrap();
            ready(req.readback(&y)).unwrap().to_f32().unwrap()
        })
    };

    assert_eq!(run_dit(&mut session), vec![3.0, 4.0]);
    let misses_after_1 = session.plan_cache_misses();
    let hits_after_1 = session.plan_cache_hits();

    // Mounting an unrelated "vae" slot MUST NOT invalidate the compiled "dit" plan!
    store
        .insert_f32("vae", "conv.weight", [2, 2], &[2.0, 0.0, 0.0, 2.0])
        .unwrap();
    assert_eq!(run_dit(&mut session), vec![3.0, 4.0]);
    assert_eq!(
        session.plan_cache_misses(),
        misses_after_1,
        "mounting unrelated 'vae' slot must NOT evict compiled 'dit' plan"
    );
    assert_eq!(session.plan_cache_hits(), hits_after_1 + 1);

    // Mutating "dit" itself MUST invalidate the compiled "dit" plan!
    store
        .insert_f32("dit", "proj.weight", [2, 2], &[2.0, 0.0, 0.0, 2.0])
        .unwrap();
    assert_eq!(run_dit(&mut session), vec![6.0, 8.0]);
    assert_eq!(
        session.plan_cache_misses(),
        misses_after_1 + 1,
        "mutating 'dit' slot must invalidate compiled 'dit' plan"
    );
}

#[test]
fn slot_scoped_lora_and_turbo_invalidation_keeps_vae_and_text_encoder_resident() {
    let store = Arc::new(CheckpointWeightStore::new());
    store
        .insert_f32("dit", "dit_proj.weight", [2, 2], &[1.0, 0.0, 0.0, 1.0])
        .unwrap();
    store
        .insert_f32("vae", "vae_conv.weight", [2, 2], &[2.0, 0.0, 0.0, 2.0])
        .unwrap();
    store
        .insert_f32(
            "text_encoder",
            "te_proj.weight",
            [2, 2],
            &[3.0, 0.0, 0.0, 3.0],
        )
        .unwrap();

    let mut session = cpu_session();
    session.backend_mut().set_retain_pinned_within_budget(true);
    session.rebind_weights(Arc::clone(&store));

    let run_slot = |session: &mut AuthorSession, slot: &str, layer: &str| -> (Vec<f32>, u64) {
        let out = {
            let mut host = SessionRequestHost::new(session).with_default_slot(slot);
            with_request(&mut host, |req| {
                let x = make_f32_tensor(req, vec![1, 2], &[3.0, 4.0]);
                let y = ready(req.compute(&x, |ops, v| ops.linear(layer, v, 2))).unwrap();
                ready(req.readback(&y)).unwrap().to_f32().unwrap()
            })
        };
        let uploaded = session.backend().stats().pinned_bytes_uploaded_last_run;
        (out, uploaded)
    };

    // Cold execute all three slots: all 3 plans cached and all 3 weights resident simultaneously.
    assert_eq!(run_slot(&mut session, "dit", "dit_proj"), (vec![3.0, 4.0], 16));
    assert_eq!(run_slot(&mut session, "vae", "vae_conv"), (vec![6.0, 8.0], 16));
    assert_eq!(
        run_slot(&mut session, "text_encoder", "te_proj"),
        (vec![9.0, 12.0], 16)
    );
    assert_eq!(session.cached_plan_count(), 3);
    assert_eq!(session.backend().resident_pinned_weight_count(), 3);
    assert_eq!(session.backend().resident_pinned_bytes(), 48);

    let make_lora = |name: &str, target: &str, up0: f32| -> Arc<LoraSet> {
        let delta = LoraLayerDelta::new(
            target,
            2,
            2,
            1,
            1.0,
            vec![1.0, 0.0],
            vec![up0, 0.0],
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            name,
            LoraFormat::StandardLora,
            1.0,
            vec![delta],
        )))
    };

    // 1. Wildcard LoRA targeting "dit_proj": invalidates ONLY "dit" weights & plan!
    let misses_before = session.plan_cache_misses();
    let hits_before = session.plan_cache_hits();
    session
        .set_adapters(make_lora("dit_lora_a", "dit_proj", 1.0))
        .unwrap();
    let inv = session.last_weight_invalidation().clone();
    assert_eq!(
        inv.invalidated_slots,
        Some(BTreeSet::from(["dit".to_owned()]))
    );
    assert_eq!(inv.invalidated_plans, 1);
    assert_eq!(inv.evicted_pinned_weights, 1);
    assert_eq!(inv.evicted_pinned_bytes, 16);
    assert_eq!(inv.retained_pinned_weights, 2);
    assert_eq!(inv.retained_pinned_bytes, 32);
    assert_eq!(session.cached_plan_count(), 2);
    assert_eq!(session.backend().resident_pinned_weight_count(), 2);

    // Untouched "vae" and "text_encoder" stay hot: 0 bytes re-uploaded, 0 plan misses!
    assert_eq!(run_slot(&mut session, "vae", "vae_conv"), (vec![6.0, 8.0], 0));
    assert_eq!(
        run_slot(&mut session, "text_encoder", "te_proj"),
        (vec![9.0, 12.0], 0)
    );
    assert_eq!(session.plan_cache_misses(), misses_before);
    assert_eq!(session.plan_cache_hits(), hits_before + 2);

    // Re-running "dit" reloads ONLY "dit" (16 B) and produces LoRA-adapted output.
    assert_eq!(run_slot(&mut session, "dit", "dit_proj"), (vec![6.0, 4.0], 16));
    assert_eq!(session.backend().resident_pinned_weight_count(), 3);

    // 2. Turbo + PDD swap (`set_adapter_stack_with_dim0_slices`): invalidates ONLY {"dit", "pdd"}!
    let misses_before_turbo = session.plan_cache_misses();
    let pdd_heads = HostTensor::from_f32(&[5.0, 0.0, 0.0, 5.0, 6.0, 0.0, 0.0, 6.0], [2, 2, 2])
        .unwrap();
    session
        .set_adapter_stack_with_dim0_slices(
            vec![(
                "turbo".to_owned(),
                AdapterOverlay::from_lora_set(make_lora("dit_turbo", "dit_proj", 2.0)),
            )],
            Some(("pdd", "pdd_head", Some(&pdd_heads))),
        )
        .unwrap();
    let inv_turbo = session.last_weight_invalidation().clone();
    assert_eq!(
        inv_turbo.invalidated_slots,
        Some(BTreeSet::from(["dit".to_owned(), "pdd".to_owned()]))
    );
    assert_eq!(inv_turbo.evicted_pinned_weights, 1);
    assert_eq!(inv_turbo.evicted_pinned_bytes, 16);
    assert_eq!(inv_turbo.retained_pinned_weights, 2);
    assert_eq!(inv_turbo.retained_pinned_bytes, 32);
    assert_eq!(run_slot(&mut session, "vae", "vae_conv"), (vec![6.0, 8.0], 0));
    assert_eq!(
        run_slot(&mut session, "text_encoder", "te_proj"),
        (vec![9.0, 12.0], 0)
    );
    assert_eq!(session.plan_cache_misses(), misses_before_turbo);
    assert_eq!(run_slot(&mut session, "dit", "dit_proj"), (vec![9.0, 4.0], 16));

    // 3. Slot-explicit overlay `.with_slot("dit")` isolates identical weight keys across slots.
    store
        .insert_f32("dit", "shared_proj.weight", [2, 2], &[1.0, 0.0, 0.0, 1.0])
        .unwrap();
    store
        .insert_f32("vae", "shared_proj.weight", [2, 2], &[2.0, 0.0, 0.0, 2.0])
        .unwrap();
    assert_eq!(
        run_slot(&mut session, "dit", "shared_proj"),
        (vec![3.0, 4.0], 16)
    );
    assert_eq!(
        run_slot(&mut session, "vae", "shared_proj"),
        (vec![6.0, 8.0], 16)
    );
    assert_eq!(
        run_slot(&mut session, "vae", "vae_conv"),
        (vec![6.0, 8.0], 16)
    );
    session
        .push_adapter(
            "dit_only",
            AdapterOverlay::from_lora_set(make_lora("shared_delta", "shared_proj", 1.0))
                .with_slot("dit"),
        )
        .unwrap();
    let inv_scoped = session.last_weight_invalidation().clone();
    assert_eq!(
        inv_scoped.invalidated_slots,
        Some(BTreeSet::from(["dit".to_owned()]))
    );
    assert_eq!(
        run_slot(&mut session, "vae", "shared_proj"),
        (vec![6.0, 8.0], 0),
        "slot-explicit LoRA on 'dit' must leave identical key name in 'vae' warm and unadapted"
    );
    assert_eq!(run_slot(&mut session, "vae", "vae_conv"), (vec![6.0, 8.0], 0));
    assert_eq!(
        run_slot(&mut session, "text_encoder", "te_proj"),
        (vec![9.0, 12.0], 0)
    );
    assert_eq!(
        run_slot(&mut session, "dit", "shared_proj"),
        (vec![6.0, 4.0], 16)
    );

    // 4. Deactivating turbo + LoRAs back to base still preserves untouched "vae" & "text_encoder".
    session
        .set_adapter_stack_with_dim0_slices(Vec::new(), Some(("pdd", "pdd_head", None)))
        .unwrap();
    let inv_clear = session.last_weight_invalidation().clone();
    assert_eq!(
        inv_clear.invalidated_slots,
        Some(BTreeSet::from(["dit".to_owned(), "pdd".to_owned()]))
    );
    assert_eq!(run_slot(&mut session, "vae", "vae_conv"), (vec![6.0, 8.0], 0));
    assert_eq!(
        run_slot(&mut session, "vae", "shared_proj"),
        (vec![6.0, 8.0], 0)
    );
    assert_eq!(
        run_slot(&mut session, "text_encoder", "te_proj"),
        (vec![9.0, 12.0], 0)
    );
    assert_eq!(run_slot(&mut session, "dit", "dit_proj"), (vec![3.0, 4.0], 16));

    // 5. No-op rebind on an unchanged store evicts 0 weights and 0 plans.
    let pinned_before_noop = session.backend().resident_pinned_weight_count();
    session.rebind_weights(Arc::clone(&store));
    let inv_noop = session.last_weight_invalidation().clone();
    assert_eq!(inv_noop.invalidated_slots, Some(BTreeSet::new()));
    assert_eq!(inv_noop.evicted_pinned_weights, 0);
    assert_eq!(inv_noop.invalidated_plans, 0);
    assert_eq!(inv_noop.retained_pinned_weights, pinned_before_noop);
}

// ============================================================================
// ChildEvents::next suspends parent ChildWaitPermit while parked
// ============================================================================

struct CountingPermit {
    released: Arc<AtomicUsize>,
    reacquired: Arc<AtomicUsize>,
    held: Arc<AtomicBool>,
}

impl ChildWaitPermit for CountingPermit {
    fn suspend_for_child_wait(&self) -> AuthorResult<PermitReleaseGuard> {
        self.held.store(false, Ordering::SeqCst);
        self.released.fetch_add(1, Ordering::SeqCst);
        let held = Arc::clone(&self.held);
        let reacquired = Arc::clone(&self.reacquired);
        Ok(PermitReleaseGuard::new(move || {
            held.store(true, Ordering::SeqCst);
            reacquired.fetch_add(1, Ordering::SeqCst);
        }))
    }
}

struct ManualEventDispatcher {
    completer: Mutex<Option<ChildCompleter>>,
}

impl ChildDispatcher for ManualEventDispatcher {
    fn submit(
        &self,
        call_index: u64,
        _op_module: &str,
        _op_export: &str,
        _payload_json: String,
        cancel: CancelToken,
    ) -> AuthorResult<PendingChild> {
        let (pending, comp) = PendingChild::channel(call_index, cancel, || {});
        *self.completer.lock().unwrap() = Some(comp);
        Ok(pending)
    }
}

#[test]
fn child_events_next_releases_and_reacquires_wait_permit() {
    let released = Arc::new(AtomicUsize::new(0));
    let reacquired = Arc::new(AtomicUsize::new(0));
    let held = Arc::new(AtomicBool::new(true));
    let permit = Arc::new(CountingPermit {
        released: Arc::clone(&released),
        reacquired: Arc::clone(&reacquired),
        held: Arc::clone(&held),
    });
    let disp = Arc::new(ManualEventDispatcher {
        completer: Mutex::new(None),
    });
    let mut session = cpu_session();
    let mut host = SessionRequestHost::new(&mut session)
        .with_child_dispatcher(Arc::clone(&disp) as Arc<dyn ChildDispatcher>)
        .with_wait_permit(permit as Arc<dyn ChildWaitPermit>);

    const OP: Operation<u32, u32> = Operation::new("audit", "ev");
    with_request(&mut host, |req| {
        let child = req.spawn(OP, 1);
        let mut events = child.events();
        let waker = Waker::from(Arc::new(NoopWake));
        let mut cx = Context::from_waker(&waker);
        {
            let mut next_fut = pin!(events.next());
            assert!(matches!(next_fut.as_mut().poll(&mut cx), Poll::Pending));
            assert!(
                !held.load(Ordering::SeqCst),
                "ChildEvents::next must release parent wait permit while parked"
            );
            assert_eq!(released.load(Ordering::SeqCst), 1);

            let comp = disp.completer.lock().unwrap().take().unwrap();
            comp.push_event(ChildEvent::Progress {
                step: 1,
                total: 2,
                message: "running".into(),
            });
            assert!(matches!(
                next_fut.as_mut().poll(&mut cx),
                Poll::Ready(Ok(Some(_)))
            ));
            // Permit stays lazily suspended across event return so host-only parent code can
            // inspect the event and cancel a live 1-GPU child without blocking in reacquisition.
            assert!(
                !held.load(Ordering::SeqCst),
                "ChildEvents::next must keep permit lazily suspended across first-event return"
            );
            comp.complete(Ok("1".to_owned()));
        }
        drop(events);
        // Awaiting child completion (or next device access) lazily reacquires the parent permit.
        assert_eq!(ready(child).unwrap(), 1);
        assert!(
            held.load(Ordering::SeqCst),
            "awaiting child completion must lazily reacquire parent wait permit"
        );
        assert_eq!(reacquired.load(Ordering::SeqCst), 1);
    });
}

// ============================================================================
// CPU int8.convrot DoRA blending parity for arbitrary strength != 1.0
// ============================================================================

#[test]
fn int8_convrot_dora_strength_blending_matches_formula() {
    let n = 4usize;
    let k = 256usize;
    let rank = 2usize;
    let layout = WeightEncoding::Int8.quant_layout(&[n, k]).unwrap();
    let w_off = layout.offset("weight").unwrap() as usize;
    let s_off = layout.offset("scale").unwrap() as usize;
    let mut base_packed = vec![0u8; layout.bytes as usize];
    for r in 0..n {
        for c in 0..k {
            let v = (((r * 19 + c * 7) % 101) as i32 - 50) as i8;
            base_packed[w_off + r * k + c] = v as u8;
        }
        let scale = 0.02_f32 + 0.005 * (r as f32);
        base_packed[s_off + r * 4..s_off + (r + 1) * 4].copy_from_slice(&scale.to_le_bytes());
    }
    let down: Vec<f32> = (0..rank * k).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
    let up: Vec<f32> = (0..n * rank).map(|i| ((i % 11) as f32 - 5.0) * 0.02).collect();
    let mag: Vec<f32> = (0..n).map(|r| 1.5 + 0.1 * (r as f32)).collect();

    let delta = LoraLayerDelta::new(
        "proj",
        k,
        n,
        rank,
        4.0,
        down,
        up,
        Some(mag),
        LoraFormat::Dora,
    )
    .unwrap();
    // Strength 0.0 must be an exact identity!
    let zero_set = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
        "dora0",
        LoraFormat::Dora,
        0.0,
        vec![delta.clone()],
    ));
    let baked0 =
        bake_int8_convrot_weight_bytes(&zero_set, "proj", &base_packed, n, k).unwrap();
    assert_eq!(baked0, base_packed, "DoRA with strength == 0.0 must leave base weight identical");

    // Strength 0.5 must differ smoothly from both base (0.0) and full (1.0).
    let half_set = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
        "dora05",
        LoraFormat::Dora,
        0.5,
        vec![delta.clone()],
    ));
    let full_set = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
        "dora10",
        LoraFormat::Dora,
        1.0,
        vec![delta],
    ));
    let baked05 =
        bake_int8_convrot_weight_bytes(&half_set, "proj", &base_packed, n, k).unwrap();
    let baked10 =
        bake_int8_convrot_weight_bytes(&full_set, "proj", &base_packed, n, k).unwrap();
    assert_ne!(baked05, base_packed);
    assert_ne!(baked05, baked10);
}

#[test]
fn reusable_snapshot_checks_unique_payload_and_host_credit_before_copy() {
    // The consumer never requests readback. Every byte below is an optional cache transfer.
    for (entries, limit, credit, expected) in [
        (0, 8, 8, 0),
        (1, 7, 8, 0),
        (1, 8, 7, 0),
        (1, 8, 8, 8),
        (1, 9, 9, 8),
    ] {
        let mut session = cpu_session();
        session.set_reusable_cache_limits(entries, limit);
        let budget = varena::PinnedHostBudget::with_limit(credit);
        session
            .backend_mut()
            .set_host_ram_tier_budget(Arc::clone(&budget));
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            let x = make_f32_tensor(req, vec![1], &[2.0]);
            let ys = ready(req.reusable().compute_many(&x, |ops, v| {
                let y = ops.scale(v, 2.0)?;
                Ok(vec![y, ops.scale(v, 3.0)?, y])
            }))
            .unwrap();
            assert_eq!(ys.len(), 3);
        });
        drop(host);
        assert_eq!(
            session.stats().device_to_host_output_bytes_last_run, expected as u64,
            "entries={entries}, limit={limit}, credit={credit}"
        );
        assert_eq!(session.reusable_cache_bytes(), expected);
        assert_eq!(budget.used_bytes(), expected);
        assert_eq!(session.tensor_store().live_tensor_count(), 0);
        session.clear_reusable_cache();
        assert_eq!(budget.used_bytes(), 0);
    }
}

#[test]
fn reusable_cache_yields_host_ram_budget_to_required_host_ram_tier_spills() {
    let mut session = cpu_session();
    session.set_reusable_cache_limits(4, 32);
    let budget = varena::PinnedHostBudget::with_limit(32);
    session
        .backend_mut()
        .set_host_ram_tier_budget(Arc::clone(&budget));

    // Completely fill `host_ram_budget` (32/32 B) with 4 optional 8-byte `.reusable()` snapshots.
    for pair in [[1.0_f32, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]] {
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            let x = make_f32_tensor(req, vec![2], &pair);
            let _ = ready(req.reusable().compute(&x, |ops, v| ops.scale(v, 2.0))).unwrap();
        });
    }
    assert_eq!(session.reusable_cache_entries(), 4);
    assert_eq!(session.reusable_cache_bytes(), 32);
    assert_eq!(budget.used_bytes(), 32);
    assert_eq!(session.tensor_store().host_ram_tier_bytes(), 0);

    // 1. Required persistent eviction (`evict_to_host_ram_cpu`) MUST reclaim oldest unborrowed
    //    `reusable_cache` entries instead of failing with OutOfMemory.
    session.backend_mut().config_mut().oom_limit_bytes = Some(24);
    let desc12 = TensorDesc::contiguous([3], DType::F32);
    let b1: Vec<u8> = [1.0_f32, 2.0, 3.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let b2: Vec<u8> = [4.0_f32, 5.0, 6.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let b3: Vec<u8> = [7.0_f32, 8.0, 9.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let t1 = session.import_tensor(desc12.clone(), &b1).unwrap();
    let t2 = session.import_tensor(desc12.clone(), &b2).unwrap();
    assert_eq!(session.reusable_cache_entries(), 4);
    assert_eq!(budget.used_bytes(), 32);

    // Importing `t3` pushes resident bytes (24 + 12 > 24), spilling `t1` (12 B) to HostRamTier.
    // Reclaim evicts ONLY the 2 oldest reusable entries (16 B >= 12 B), keeping the 2 newest!
    let t3 = session
        .import_tensor(desc12, &b3)
        .expect("required HostRamTier eviction must reclaim reusable_cache instead of OOM");
    assert_eq!(session.tensor_store().host_ram_tier_bytes(), 12);
    assert_eq!(session.reusable_cache_entries(), 2);
    assert_eq!(session.reusable_cache_bytes(), 16);
    assert_eq!(budget.used_bytes(), 28);
    assert_eq!(session.readback_tensor(&t1).unwrap(), b1);

    session.release_tensor(&t1).unwrap();
    session.release_tensor(&t2).unwrap();
    session.release_tensor(&t3).unwrap();
    assert_eq!(session.tensor_store().host_ram_tier_bytes(), 0);
    assert_eq!(budget.used_bytes(), 16);

    // 2. Direct `insert_host_ram_tier` (> oom_limit_bytes) reclaims remaining `reusable_cache`.
    let desc32 = TensorDesc::contiguous([8], DType::F32);
    let big_bytes: Vec<u8> = (0..8)
        .flat_map(|i| (i as f32 + 10.0).to_le_bytes())
        .collect();
    let t_big = session
        .import_tensor(desc32.clone(), &big_bytes)
        .expect("direct HostRamTier insert must reclaim remaining reusable_cache");
    assert_eq!(session.tensor_store().host_ram_tier_bytes(), 32);
    assert_eq!(session.reusable_cache_entries(), 0);
    assert_eq!(session.reusable_cache_bytes(), 0);
    assert_eq!(budget.used_bytes(), 32);
    assert_eq!(session.readback_tensor(&t_big).unwrap(), big_bytes);

    // 3. Once `reusable_cache` is empty and required `HostRamTier` fills `budget`, OOM is honest.
    let err = session
        .import_tensor(desc32, &big_bytes)
        .expect_err("second 32B HostRamTier spill must fail with OutOfMemory when budget is full");
    assert!(matches!(err, AuthorError::Exec(ExecError::OutOfMemory { .. })));

    session.release_tensor(&t_big).unwrap();
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn reusable_cache_turns_over_lru_at_tight_host_budget() {
    let mut session = cpu_session();
    session.set_reusable_cache_limits(1, 8);
    let budget = varena::PinnedHostBudget::with_limit(8);
    session
        .backend_mut()
        .set_host_ram_tier_budget(Arc::clone(&budget));

    let run_one = |session: &mut AuthorSession, input: f32| -> (Vec<f32>, RequestTransferTotals) {
        let mut host = SessionRequestHost::new(session);
        let vals = with_request(&mut host, |req| {
            let x = make_f32_tensor(req, vec![1], &[input]);
            let ys = ready(req.reusable().compute_many(&x, |ops, v| {
                let y = ops.scale(v, 2.0)?;
                Ok(vec![y, ops.scale(v, 3.0)?, y])
            }))
            .unwrap();
            assert_eq!(ys.len(), 3);
            vec![
                ready(req.readback(&ys[0])).unwrap().to_f32().unwrap()[0],
                ready(req.readback(&ys[1])).unwrap().to_f32().unwrap()[0],
                ready(req.readback(&ys[2])).unwrap().to_f32().unwrap()[0],
            ]
        });
        let totals = host.transfer_totals();
        drop(host);
        (vals, totals)
    };

    // Call 1 fills `(entries = 1, limit = 8, credit = 8)` completely.
    let (v1, t1) = run_one(&mut session, 2.0);
    assert_eq!(v1, vec![4.0, 6.0, 4.0]);
    assert_eq!(t1.memo_admitted_bytes, 8);
    assert_eq!(session.reusable_cache_entries(), 1);
    assert_eq!(session.reusable_cache_bytes(), 8);
    assert_eq!(budget.used_bytes(), 8);
    assert_eq!(session.reusable_cache_hits(), 0);
    assert_eq!(session.reusable_cache_misses(), 1);

    // Call 2 (distinct 8-byte output) MUST evict Call 1 and replace it rather than wedging!
    let (v2, t2) = run_one(&mut session, 5.0);
    assert_eq!(v2, vec![10.0, 15.0, 10.0]);
    assert_eq!(t2.memo_admitted_bytes, 8);
    assert_eq!(t2.memo_skipped_bytes, 0);
    assert_eq!(session.reusable_cache_entries(), 1);
    assert_eq!(session.reusable_cache_bytes(), 8);
    assert_eq!(budget.used_bytes(), 8);
    assert_eq!(session.reusable_cache_hits(), 0);
    assert_eq!(session.reusable_cache_misses(), 2);

    // Repeating Call 2 hits the cache!
    let (v2_hit, _) = run_one(&mut session, 5.0);
    assert_eq!(v2_hit, vec![10.0, 15.0, 10.0]);
    assert_eq!(session.reusable_cache_hits(), 1);
    assert_eq!(session.reusable_cache_misses(), 2);

    // Lowering budget ceiling below entry size skips cleanly without needlessly wiping Call 2.
    budget.set_limit_bytes(4);
    let (v3, t3) = run_one(&mut session, 7.0);
    assert_eq!(v3, vec![14.0, 21.0, 14.0]);
    assert_eq!(t3.memo_admitted_bytes, 0);
    assert_eq!(t3.memo_skipped_bytes, 8);
    assert_eq!(session.reusable_cache_entries(), 1);
    assert_eq!(budget.used_bytes(), 8);

    // Raising ceiling back to 8 restores LRU turnover cleanly.
    budget.set_limit_bytes(8);
    let (v1_again, t1_again) = run_one(&mut session, 2.0);
    assert_eq!(v1_again, vec![4.0, 6.0, 4.0]);
    assert_eq!(t1_again.memo_admitted_bytes, 8);
    assert_eq!(session.reusable_cache_hits(), 1);
    assert_eq!(session.reusable_cache_misses(), 4);
    assert_eq!(budget.used_bytes(), 8);

    session.clear_reusable_cache();
    assert_eq!(budget.used_bytes(), 0);
}

fn tiny_encode_lm_forward<'g>(
    o: &Ops<'g>,
    t: &Toks<'g>,
    _p: &Pos<'g>,
    _kv: &mut Kv<'g>,
) -> Result<LmOut<'g>> {
    let emb = t.embed(o, "token_embd", 1.0)?;
    let emb_shape = o.shape(emb)?;
    let x = o.reshape(emb, [1, emb_shape[0], emb_shape[1]])?;
    let _ = o.tap_layer("result_norm", None, x);
    Ok(LmOut {
        logits: None,
        hidden: None,
    })
}

const TINY_ENCODE_LM: Lm = Lm {
    forward: tiny_encode_lm_forward,
    media: None,
    draft: None,
    chat_dialect: None,
};

#[test]
fn reusable_authority_scope_isolates_compute_many_and_encode_text() {
    let store = Arc::new(CheckpointWeightStore::new());
    store
        .insert_f32(
            "text_encoder",
            "token_embd.weight",
            [4, 2],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        .unwrap();
    let mut session = cpu_session();
    session.rebind_weights(store);

    let run_compute = |session: &mut AuthorSession, scope: Option<&str>| -> Vec<f32> {
        let mut host =
            SessionRequestHost::new(session).with_authority_scope(scope.map(str::to_owned));
        with_request(&mut host, |req| {
            let x = make_f32_tensor(req, vec![1], &[2.0]);
            let ys = ready(req.reusable().compute_many(&x, |ops, v| {
                let y = ops.scale(v, 2.0)?;
                Ok(vec![y, ops.scale(v, 3.0)?, y])
            }))
            .unwrap();
            ready(req.readback(&ys[0])).unwrap().to_f32().unwrap()
        })
    };

    // 1. `compute_many`: same scope hits; different project or unscoped MUST miss.
    assert_eq!(run_compute(&mut session, Some("project:alpha:lane1")), vec![4.0]);
    assert_eq!((session.reusable_cache_hits(), session.reusable_cache_misses()), (0, 1));
    assert_eq!(run_compute(&mut session, Some("project:alpha:lane1")), vec![4.0]);
    assert_eq!((session.reusable_cache_hits(), session.reusable_cache_misses()), (1, 1));
    assert_eq!(run_compute(&mut session, Some("project:beta:lane1")), vec![4.0]);
    assert_eq!((session.reusable_cache_hits(), session.reusable_cache_misses()), (1, 2));
    assert_eq!(run_compute(&mut session, None), vec![4.0]);
    assert_eq!((session.reusable_cache_hits(), session.reusable_cache_misses()), (1, 3));
    assert_eq!(run_compute(&mut session, Some("project:beta:lane1")), vec![4.0]);
    assert_eq!((session.reusable_cache_hits(), session.reusable_cache_misses()), (2, 3));

    // 2. Native `encode_text`: same scope hits; different project or unscoped MUST miss.
    let run_encode = |session: &mut AuthorSession, scope: Option<&str>| -> Vec<f32> {
        let tok = Tokenizer::from_whitespace_vocab(&["<unk>", "alpine", "lake", "snow"]);
        let mut host = SessionRequestHost::new(session)
            .with_authority_scope(scope.map(str::to_owned))
            .with_tokenizer("text_encoder", tok);
        with_request(&mut host, |req| {
            let spec = TextEncode::raw(&TINY_ENCODE_LM, "alpine lake")
                .with_taps(Taps::single(Tap::FinalNorm));
            let enc = ready(req.reusable().encode_text("text_encoder", &spec)).unwrap();
            ready(req.readback(&enc.hidden)).unwrap().to_f32().unwrap()
        })
    };

    assert_eq!(
        run_encode(&mut session, Some("project:alpha:lane1")),
        vec![3.0, 4.0, 5.0, 6.0]
    );
    assert_eq!((session.reusable_cache_hits(), session.reusable_cache_misses()), (2, 4));
    assert_eq!(
        run_encode(&mut session, Some("project:alpha:lane1")),
        vec![3.0, 4.0, 5.0, 6.0]
    );
    assert_eq!((session.reusable_cache_hits(), session.reusable_cache_misses()), (3, 4));
    assert_eq!(
        run_encode(&mut session, Some("project:beta:lane1")),
        vec![3.0, 4.0, 5.0, 6.0]
    );
    assert_eq!((session.reusable_cache_hits(), session.reusable_cache_misses()), (3, 5));
    assert_eq!(run_encode(&mut session, None), vec![3.0, 4.0, 5.0, 6.0]);
    assert_eq!((session.reusable_cache_hits(), session.reusable_cache_misses()), (3, 6));
    assert_eq!(
        run_encode(&mut session, Some("project:beta:lane1")),
        vec![3.0, 4.0, 5.0, 6.0]
    );
    assert_eq!((session.reusable_cache_hits(), session.reusable_cache_misses()), (4, 6));
    assert_eq!(session.reusable_cache_entries(), 6);
}

#[test]
fn forget_llm_prefix_scope_revokes_cached_and_queued_reusable_entries_per_project() {
    struct SuspendedPermit {
        suspended: Arc<AtomicBool>,
    }
    impl ChildWaitPermit for SuspendedPermit {
        fn suspend_for_child_wait(&self) -> Result<PermitReleaseGuard> {
            Ok(PermitReleaseGuard::new(|| {}))
        }
        fn suspended(&self) -> bool {
            self.suspended.load(Ordering::SeqCst)
        }
    }

    let mut session = cpu_session();
    let budget = varena::PinnedHostBudget::with_limit(64);
    session
        .backend_mut()
        .set_host_ram_tier_budget(Arc::clone(&budget));

    let populate = |session: &mut AuthorSession, scope: &str, val: f32| {
        let mut host = SessionRequestHost::new(session).with_authority_scope(Some(scope.into()));
        with_request(&mut host, |req| {
            let x = make_f32_tensor(req, vec![2], &[val, val + 1.0]);
            let _ = ready(req.reusable().compute(&x, |ops, v| ops.scale(v, 2.0))).unwrap();
        });
    };

    // Populate committed entries across `alpha` (two scope formats) and siblings `alpha2` & `beta`.
    populate(&mut session, "project:alpha:req1", 1.0);
    populate(&mut session, "alpha", 2.0);
    populate(&mut session, "project:alpha2:req1", 3.0);
    populate(&mut session, "project:beta:req1", 4.0);
    assert_eq!(session.reusable_cache_entries(), 4);
    assert_eq!(session.reusable_cache_bytes(), 32);
    assert_eq!(budget.used_bytes(), 32);

    // Stage a QUEUED commit for `project:alpha:queued` while `wait_permit` is suspended, then
    // revoke `"alpha"` through `SessionRequestHost::forget_llm_prefix_scope` BEFORE resuming.
    let suspended_a = Arc::new(AtomicBool::new(true));
    {
        let mut host = SessionRequestHost::new(&mut session)
            .with_authority_scope(Some("project:alpha:queued".into()))
            .with_wait_permit(Arc::new(SuspendedPermit {
                suspended: Arc::clone(&suspended_a),
            }));
        with_request(&mut host, |req| {
            let x = make_f32_tensor(req, vec![2], &[5.0, 6.0]);
            let _ = ready(req.reusable().compute(&x, |ops, v| ops.scale(v, 2.0))).unwrap();
        });
        assert_eq!(
            host.reusable_commit_queue_len(),
            1,
            "suspended wait_permit must keep pending commit queued"
        );

        let _ = host.forget_llm_prefix_scope("alpha");
        assert_eq!(
            host.reusable_commit_queue_len(),
            0,
            "forget_llm_prefix_scope must purge matching queued commits before flush/drop"
        );
        // Unsuspend and drop host so `Drop::drop` runs `flush_reusable_commits` + handle release.
        suspended_a.store(false, Ordering::SeqCst);
    }

    // Both committed `alpha` entries were evicted, `PinnedHostBudget` credit was released, the
    // queued `alpha` entry was NOT re-inserted on drop, and siblings `alpha2` & `beta` remain!
    assert_eq!(session.reusable_cache_entries(), 2);
    assert_eq!(session.reusable_cache_bytes(), 16);
    assert_eq!(budget.used_bytes(), 16);

    // Stage a QUEUED commit for sibling `project:beta:queued`, call `forget_llm_prefix_scope("alpha")`,
    // and confirm the sibling queued commit stays intact and flushes on resume/drop!
    let suspended_b = Arc::new(AtomicBool::new(true));
    {
        let mut host = SessionRequestHost::new(&mut session)
            .with_authority_scope(Some("project:beta:queued".into()))
            .with_wait_permit(Arc::new(SuspendedPermit {
                suspended: Arc::clone(&suspended_b),
            }));
        with_request(&mut host, |req| {
            let x = make_f32_tensor(req, vec![2], &[7.0, 8.0]);
            let _ = ready(req.reusable().compute(&x, |ops, v| ops.scale(v, 2.0))).unwrap();
        });
        let _ = host.forget_llm_prefix_scope("alpha");
        assert_eq!(
            host.reusable_commit_queue_len(),
            1,
            "forget_llm_prefix_scope(alpha) must preserve sibling project queued commits"
        );
        suspended_b.store(false, Ordering::SeqCst);
    }
    assert_eq!(session.reusable_cache_entries(), 3);
    assert_eq!(session.reusable_cache_bytes(), 24);
    assert_eq!(budget.used_bytes(), 24);

    // Verify siblings `alpha2` and `beta` still HIT while revoked `alpha` scopes MISS.
    let hits_before = session.reusable_cache_hits();
    let misses_before = session.reusable_cache_misses();
    populate(&mut session, "project:alpha2:req1", 3.0);
    populate(&mut session, "project:beta:req1", 4.0);
    populate(&mut session, "project:beta:queued", 7.0);
    assert_eq!(session.reusable_cache_hits(), hits_before + 3);
    assert_eq!(session.reusable_cache_misses(), misses_before);

    populate(&mut session, "project:alpha:req1", 1.0);
    populate(&mut session, "project:alpha:queued", 5.0);
    assert_eq!(session.reusable_cache_hits(), hits_before + 3);
    assert_eq!(session.reusable_cache_misses(), misses_before + 2);
}

#[test]
fn reusable_cache_hit_preserves_output_aliases_and_records_memo_transfer_totals() {
    let mut session = cpu_session();
    let budget = varena::PinnedHostBudget::with_limit(64);
    session
        .backend_mut()
        .set_host_ram_tier_budget(Arc::clone(&budget));
    session.set_reusable_cache_limits(4, 64);

    // 1. Cold miss on aliased `[y, z, y]` (2 unique 4B outputs, 1 duplicate handle).
    let mut host1 = SessionRequestHost::new(&mut session);
    let miss_vals = with_request(&mut host1, |req| {
        let x = make_f32_tensor(req, vec![1], &[2.0]);
        let ys = ready(req.reusable().compute_many(&x, |ops, v| {
            let y = ops.scale(v, 2.0)?;
            Ok(vec![y, ops.scale(v, 3.0)?, y])
        }))
        .unwrap();
        assert_eq!(ys.len(), 3);
        vec![
            ready(req.readback(&ys[0])).unwrap().to_f32().unwrap()[0],
            ready(req.readback(&ys[1])).unwrap().to_f32().unwrap()[0],
            ready(req.readback(&ys[2])).unwrap().to_f32().unwrap()[0],
        ]
    });
    assert_eq!(miss_vals, vec![4.0, 6.0, 4.0]);
    let miss_backings = host1.last_graph_output_backings().to_vec();
    assert_eq!(miss_backings.len(), 3);
    assert_eq!(miss_backings[0].0, miss_backings[2].0);
    assert_ne!(miss_backings[0].0, miss_backings[1].0);
    let t1 = host1.transfer_totals();
    assert_eq!(t1.memo_attempted_bytes, 8);
    assert_eq!(t1.memo_admitted_bytes, 8);
    assert_eq!(t1.memo_skipped_bytes, 0);
    assert_eq!(t1.memo_duplicate_handles, 1);
    assert_eq!(t1.memo_d2h_bytes, 0);
    assert_eq!(t1.memo_h2d_bytes, 0);
    drop(host1);
    assert_eq!(session.tensor_store().live_tensor_count(), 0);

    // 2. Warm HIT on `[y, z, y]` MUST preserve exact backing aliasing AND alias refcounting.
    let mut host2 = SessionRequestHost::new(&mut session);
    let hit_vals = with_request(&mut host2, |req| {
        let x = make_f32_tensor(req, vec![1], &[2.0]);
        let ys = ready(req.reusable().compute_many(&x, |ops, v| {
            let y = ops.scale(v, 2.0)?;
            Ok(vec![y, ops.scale(v, 3.0)?, y])
        }))
        .unwrap();
        assert_eq!(ys.len(), 3);
        let mut iter = ys.into_iter();
        let y0 = iter.next().unwrap();
        let z1 = iter.next().unwrap();
        let y2 = iter.next().unwrap();
        let v0 = ready(req.readback(&y0)).unwrap().to_f32().unwrap()[0];
        // Dropping the first alias MUST keep the second alias live (retained refcount == 2).
        drop(y0);
        let v1 = ready(req.readback(&z1)).unwrap().to_f32().unwrap()[0];
        let v2 = ready(req.readback(&y2)).unwrap().to_f32().unwrap()[0];
        vec![v0, v1, v2]
    });
    assert_eq!(hit_vals, vec![4.0, 6.0, 4.0]);
    let hit_backings = host2.last_graph_output_backings().to_vec();
    assert_eq!(hit_backings.len(), 3);
    assert_eq!(
        hit_backings[0].0, hit_backings[2].0,
        "cache hit on [y, z, y] must preserve shared backing ID"
    );
    assert_ne!(hit_backings[0].0, hit_backings[1].0);
    let t2 = host2.transfer_totals();
    assert_eq!(t2.memo_attempted_bytes, 0);
    assert_eq!(t2.memo_admitted_bytes, 0);
    assert_eq!(t2.memo_skipped_bytes, 0);
    assert_eq!(t2.memo_duplicate_handles, 0);
    drop(host2);
    assert_eq!(session.reusable_cache_hits(), 1);
    assert_eq!(session.reusable_cache_misses(), 1);
    assert_eq!(session.tensor_store().live_tensor_count(), 0);

    // 3. Skipped snapshot updates `memo_skipped_bytes` and `memo_duplicate_handles` accurately.
    session.set_reusable_cache_limits(1, 4);
    let mut host3 = SessionRequestHost::new(&mut session);
    with_request(&mut host3, |req| {
        let x = make_f32_tensor(req, vec![1], &[9.0]);
        let ys = ready(req.reusable().compute_many(&x, |ops, v| {
            let y = ops.scale(v, 2.0)?;
            Ok(vec![y, ops.scale(v, 3.0)?, y])
        }))
        .unwrap();
        assert_eq!(ys.len(), 3);
    });
    let t3 = host3.transfer_totals();
    assert_eq!(t3.memo_attempted_bytes, 8);
    assert_eq!(t3.memo_admitted_bytes, 0);
    assert_eq!(t3.memo_skipped_bytes, 8);
    assert_eq!(t3.memo_duplicate_handles, 1);
    drop(host3);

    // 4. `RequestTransferTotals` totals & `#[serde(default)]` backwards compatibility.
    let sample = RequestTransferTotals {
        memo_attempted_bytes: 16,
        memo_admitted_bytes: 16,
        memo_skipped_bytes: 4,
        memo_duplicate_handles: 2,
        memo_d2h_bytes: 12,
        memo_h2d_bytes: 20,
        import_bytes: 100,
        readback_bytes: 200,
        scalar_upload_bytes: 8,
        noise_upload_bytes: 16,
        graph_h2d_bytes: 32,
        graph_d2h_bytes: 64,
        host_sync_count: 3,
    };
    assert_eq!(sample.total_h2d_bytes(), 100 + 20 + 8 + 16 + 32);
    assert_eq!(sample.total_d2h_bytes(), 200 + 12 + 64);
    let from_legacy: RequestTransferTotals = serde_json::from_value(serde_json::json!({
        "import_bytes": 10,
        "readback_bytes": 20
    }))
    .unwrap();
    assert_eq!(from_legacy.memo_attempted_bytes, 0);
    assert_eq!(from_legacy.memo_admitted_bytes, 0);
    assert_eq!(from_legacy.memo_skipped_bytes, 0);
    assert_eq!(from_legacy.memo_duplicate_handles, 0);
    assert_eq!(from_legacy.memo_d2h_bytes, 0);
    assert_eq!(from_legacy.memo_h2d_bytes, 0);
    assert_eq!(from_legacy.import_bytes, 10);
    assert_eq!(from_legacy.readback_bytes, 20);
}

#[test]
fn reusable_snapshot_cancel_mid_readback_releases_budget_without_inserting() {
    // Test BOTH mid-loop cancellation (after handle 0 of 2 -> stops before reading handle 1)
    // and post-last-readback cancellation (after handle 1 of 2 -> skips cache insertion).
    for cancel_after in [0usize, 1usize] {
        let mut session = cpu_session();
        let budget = varena::PinnedHostBudget::with_limit(8);
        session
            .backend_mut()
            .set_host_ram_tier_budget(Arc::clone(&budget));
        session.set_reusable_cache_limits(4, 64);

        let mut host = SessionRequestHost::new(&mut session)
            .with_cancel_reusable_snapshot_after_readback(cancel_after);
        with_request(&mut host, |req| {
            let x = make_f32_tensor(req, vec![1], &[2.0]);
            let ys = ready(req.reusable().compute_many(&x, |ops, v| {
                Ok(vec![ops.scale(v, 2.0)?, ops.scale(v, 3.0)?])
            }))
            .unwrap();
            assert_eq!(ys.len(), 2);
        });
        let totals = host.transfer_totals();
        assert_eq!(totals.memo_attempted_bytes, 8);
        assert_eq!(totals.memo_admitted_bytes, 8);
        assert_eq!(totals.memo_skipped_bytes, 0);
        drop(host);

        assert_eq!(
            session.stats().device_to_host_output_bytes_last_run,
            ((cancel_after + 1) * 4) as u64,
            "cancel_after={cancel_after}"
        );
        assert_eq!(
            session.reusable_cache_entries(),
            0,
            "cancelled snapshot must not insert into reusable_cache (cancel_after={cancel_after})"
        );
        assert_eq!(session.reusable_cache_bytes(), 0);
        assert_eq!(
            budget.used_bytes(),
            0,
            "cancelled snapshot must release PinnedHostReservation (cancel_after={cancel_after})"
        );
        assert_eq!(session.tensor_store().live_tensor_count(), 0);
    }
}

fn right_pad_attn_lm_forward<'g>(
    o: &Ops<'g>,
    t: &Toks<'g>,
    p: &Pos<'g>,
    kv: &mut Kv<'g>,
) -> Result<LmOut<'g>> {
    // [S, 4] embeddings -> RoPE with `pos.ids()` -> causal KvAttention -> Tap::BlockOut(0).
    let emb = t.embed(o, "token_embd", 1.0)?;
    let seq = o.shape(emb)?[0];
    let qkv = o.reshape(emb, [1, seq, 1, 4])?;
    let q = o.rope_pos(qkv, p.ids(), 4, false, 10_000.0)?;
    let k = o.rope_pos(qkv, p.ids(), 4, false, 10_000.0)?;
    let v = qkv;
    let attended = kv.attend(
        o,
        0,
        Cache::Full,
        q,
        Some((k, v)),
        &Attn {
            causal: Causal::BottomRight,
            ..Attn::new(1, 1, 4)
        },
    )?;
    let out = o.reshape(attended, [1, seq, 4])?;
    let _ = o.tap_layer("l_out", Some(0), out);
    Ok(LmOut {
        logits: None,
        hidden: None,
    })
}

const RIGHT_PAD_ATTN_LM: Lm = Lm {
    forward: right_pad_attn_lm_forward,
    media: None,
    draft: None,
    chat_dialect: None,
};

#[test]
fn right_padded_encode_text_uses_endoftext_pos1_masked_keys_and_nonzero_rows() {
    // Vocab: 0="<unk>", 1="cat", 2="sat", 3="<|endoftext|>", 4="<|im_end|>".
    // Use moderate non-saturated embeddings so softmax weights `(w0, w1)` lie strictly inside
    // `(0.15, 0.85)` and distinguish `<|endoftext|>` @ pos=1 from pos=0, sequential pos=2,
    // and `<|im_end|>` @ pos=1 by > 0.05!
    // Note also `v_pad[0] + v_pad[2] = 2.5`, while every convex combination of real V rows
    // (`[1,0,0,0.5]` and `[0,2,1,0]`) satisfies `out[0] + out[2] == 1.0`, so ANY attention leak
    // onto padded keys/values immediately violates the analytical output!
    let emb_rows: [f32; 20] = [
        0.0, 0.0, 0.0, 0.0,       // 0: <unk>
        1.0, 0.0, 0.0, 0.5,       // 1: cat
        0.0, 2.0, 1.0, 0.0,       // 2: sat
        1.5, 0.5, 1.0, 0.0,       // 3: <|endoftext|> (pad token!)
        -1.5, -1.0, 0.5, 0.5,     // 4: <|im_end|> (must NOT be chosen over <|endoftext|>)
    ];
    let store = Arc::new(CheckpointWeightStore::new());
    store
        .insert_f32("text_encoder", "token_embd.weight", [5, 4], &emb_rows)
        .unwrap();
    let mut session = cpu_session();
    session.rebind_weights(store);

    let tok = Tokenizer::from_whitespace_vocab(&[
        "<unk>",
        "cat",
        "sat",
        "<|endoftext|>",
        "<|im_end|>",
    ]);

    let make_spec = |pad_to: Option<u32>, pad_pos_id: Option<i32>| {
        let mut spec = TextEncode::raw(&RIGHT_PAD_ATTN_LM, "cat sat")
            .with_taps(Taps::single(Tap::BlockOut(0)));
        if let Some(p) = pad_to {
            spec = spec.with_pad_to(p);
        }
        if let Some(pid) = pad_pos_id {
            spec = spec.with_pad_position_id(pid);
        }
        spec
    };

    // `pad_position_id` MUST distinguish conditioning digests so cached encodes never collide.
    assert_ne!(
        make_spec(Some(5), Some(1)).conditioning_digest("text_encoder", "strassen-llm"),
        make_spec(Some(5), None).conditioning_digest("text_encoder", "strassen-llm"),
        "pad_position_id must be hashed into TextEncode::conditioning_digest"
    );

    let run = |session: &mut AuthorSession,
               pad_to: Option<u32>,
               pad_pos_id: Option<i32>|
     -> (Vec<f32>, Vec<u8>, Vec<TokenKind>) {
        let mut host =
            SessionRequestHost::new(session).with_tokenizer("text_encoder", tok.clone());
        with_request(&mut host, |req| {
            let spec = make_spec(pad_to, pad_pos_id);
            let enc = ready(req.encode_text("text_encoder", &spec)).unwrap();
            let hidden = ready(req.readback(&enc.hidden)).unwrap().to_f32().unwrap();
            let mask = ready(req.readback(enc.mask.as_ref().unwrap()))
                .unwrap()
                .bytes()
                .to_vec();
            (hidden, mask, enc.meta.kinds)
        })
    };

    let (unpadded, unpad_mask, _) = run(&mut session, None, None);
    let (padded_pos1, pad_mask, pad_kinds) = run(&mut session, Some(5), Some(1));
    let (padded_seq, seq_mask, seq_kinds) = run(&mut session, Some(5), None);

    assert_eq!(unpadded.len(), 2 * 4);
    assert_eq!(padded_pos1.len(), 5 * 4);
    assert_eq!(padded_seq.len(), 5 * 4);
    assert_eq!(unpad_mask, vec![1, 1]);
    assert_eq!(pad_mask, vec![1, 1, 0, 0, 0]);
    assert_eq!(seq_mask, vec![1, 1, 0, 0, 0]);
    assert_eq!(
        &pad_kinds[2..5],
        &[TokenKind::Pad, TokenKind::Pad, TokenKind::Pad]
    );
    assert_eq!(seq_kinds, pad_kinds);

    // 1. Real token rows [0..2] MUST match unpadded output bit-for-bit in both modes!
    assert_eq!(&padded_pos1[..8], &unpadded[..8]);
    assert_eq!(&padded_seq[..8], &unpadded[..8]);
    // Padding at one place is one row, over and over.
    assert!(padded_pos1[8..].chunks(4).all(|row| row == &padded_pos1[8..12]));

    // 2. Analytical RoPE + softmax helper over ONLY valid keys `0..2`.
    let rope4 = |v: [f32; 4], pos: f32| -> [f32; 4] {
        let (a0, a1) = (pos, pos * 0.01_f32);
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());
        [
            v[0] * c0 - v[2] * s0,
            v[1] * c1 - v[3] * s1,
            v[0] * s0 + v[2] * c0,
            v[1] * s1 + v[3] * c1,
        ]
    };
    let dot4 = |a: [f32; 4], b: [f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let v0 = [1.0_f32, 0.0, 0.0, 0.5];
    let v1 = [0.0_f32, 2.0, 1.0, 0.0];
    let v_endoftext = [1.5_f32, 0.5, 1.0, 0.0];
    let v_im_end = [-1.5_f32, -1.0, 0.5, 0.5];
    let k0 = rope4(v0, 0.0);
    let k1 = rope4(v1, 1.0);
    let attend_valid = |q_vec: [f32; 4], pos: f32| -> ([f32; 4], f32, f32) {
        let q_rot = rope4(q_vec, pos);
        let scale = 0.5_f32; // 1 / sqrt(4)
        let l0 = dot4(q_rot, k0) * scale;
        let l1 = dot4(q_rot, k1) * scale;
        let m = l0.max(l1);
        let (e0, e1) = ((l0 - m).exp(), (l1 - m).exp());
        let (w0, w1) = (e0 / (e0 + e1), e1 / (e0 + e1));
        let mut out = [0.0_f32; 4];
        for d in 0..4 {
            out[d] = w0 * v0[d] + w1 * v1[d];
        }
        (out, w0, w1)
    };
    let max_abs_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    };

    // 3. Verify non-saturated softmax weights & genuine discrimination against all 3 controls!
    let (exp_endoftext_pos1, w0, w1) = attend_valid(v_endoftext, 1.0);
    assert!(
        (0.15..0.85).contains(&w0) && (0.15..0.85).contains(&w1),
        "softmax must be non-saturated so test discriminates RoPE/token choice: w0={w0}, w1={w1}"
    );
    let (exp_endoftext_pos0, _, _) = attend_valid(v_endoftext, 0.0);
    let (exp_endoftext_pos2, _, _) = attend_valid(v_endoftext, 2.0);
    let (exp_im_end_pos1, _, _) = attend_valid(v_im_end, 1.0);
    assert!(
        max_abs_diff(&exp_endoftext_pos1, &exp_endoftext_pos0) > 0.05,
        "test must distinguish pos=1 from pos=0"
    );
    assert!(
        max_abs_diff(&exp_endoftext_pos1, &exp_endoftext_pos2) > 0.05,
        "test must distinguish pos=1 from sequential pos=valid_len"
    );
    assert!(
        max_abs_diff(&exp_endoftext_pos1, &exp_im_end_pos1) > 0.05,
        "test must distinguish <|endoftext|> from <|im_end|>"
    );

    // 4. Qwen3-VL / FLUX.3 Klein mode (`pad_position_id = Some(1)`):
    //    All pad rows [2..5] are non-zero, identical to each other, and match `<|endoftext|> @ pos=1`.
    let pad_row_2 = &padded_pos1[8..12];
    let pad_row_3 = &padded_pos1[12..16];
    let pad_row_4 = &padded_pos1[16..20];
    let l2_norm: f32 = pad_row_2.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(
        l2_norm > 0.1,
        "right-padded rows must keep contextualized non-zero hidden states, got {pad_row_2:?}"
    );
    assert_eq!(pad_row_2, pad_row_3, "pad rows must share pos_ids=1 and <|endoftext|>");
    assert_eq!(pad_row_2, pad_row_4, "pad rows must share pos_ids=1 and <|endoftext|>");
    assert!(
        max_abs_diff(pad_row_2, &exp_endoftext_pos1) < 1e-4,
        "pad_row_2={pad_row_2:?} != analytical (<|endoftext|> @ pos=1) {exp_endoftext_pos1:?}"
    );
    assert!(
        ((pad_row_2[0] + pad_row_2[2]) - 1.0).abs() < 1e-4,
        "pad row leaked pad value (expected convex combo of real V with out[0]+out[2]==1): {pad_row_2:?}"
    );

    // 5. Standard HF Qwen3 / FLUX.2 Klein mode (`pad_position_id = None`):
    //    Pad rows [2..5] use `<|endoftext|>` at sequential `pos_ids = 2, 3, 4` over valid keys `0..2`.
    for (idx, pos) in [(2usize, 2.0_f32), (3, 3.0), (4, 4.0)] {
        let row = &padded_seq[idx * 4..(idx + 1) * 4];
        let (expected, _, _) = attend_valid(v_endoftext, pos);
        assert!(
            max_abs_diff(row, &expected) < 1e-4,
            "sequential pad row {idx} (pos={pos}) {row:?} != analytical {expected:?}"
        );
    }
    assert_ne!(
        &padded_seq[8..12],
        &padded_seq[12..16],
        "sequential pad_position_id=None must rotate pad rows 2 and 3 differently"
    );
}
