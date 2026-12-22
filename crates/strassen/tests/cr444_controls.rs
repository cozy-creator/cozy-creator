//! Executable `cr-444` conformance & runtime-safety controls transferred directly from
//! `tracker:evidence/cr-444-e502b594/` into permanent Strassen integration tests.
//!
//! Covers all 10 `cr-444` controls on the real unified API & runtime:
//! 1. `control_tensor_store_foreign_handle_and_stale_commit` (`tensor-repro.rs`)
//! 2. `control_checkpoint_store_shared_lora_cache_isolation` (`checkpoint-cache.rs` + `overlay-repro.rs`)
//! 3. `control_state_rejected_borrowed_and_constant_space_30_advances` (`advance.rs`)
//! 4. `control_plan_cache_bounded_under_bandwidth_drift` (`cache.rs`)
//! 5. `control_sampler_guided_steps_and_one_slope_refusal` (`sampler.rs`)
//! 6. `control_metric_rejects_nan_and_inf` (`metric.rs`)
//! 7. `control_dma_ring_fences_prior_upload_after_second_launch_failure` (`dma-repro.sh`)
//! 8. `control_audio_istft_partial_tail_covered` (`audio-repro.sh` + `strassen-components::audio_dsp`)
//! 9. `control_entrypoint_registration_and_no_direct_bypass` (`pkg.rs`, `caller.rs`, + `prelude.rs` doctest #11)
//! 10. `control_session_scratch_settled_on_error_and_cancel_keeping_pinned_weights` (`cr-444` Standards #2)

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::future::{Future, IntoFuture};
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{
    ArtifactStore, AuthorError, AuthorSession, CheckpointWeightStore, HostTensor, OperationId,
    OperationOutputKind, OperationRegistry, RequestSpec, checked_max_abs_diff_f32,
    checked_max_abs_diff_tensors,
};
use strassen::exec::dma_stage::{DmaRingBackend, DmaRingCore};
use strassen::exec::{DeviceTensorStore, ExecError, PinnedDmaConfig, TensorDesc, WeightByteSource};
use strassen::prelude::{
    DType, Grid, Operation, Prediction, PredictionKind, Sampler, SamplerKind, SigmaSpace, StepInfo,
};
use strassen::{BakedWeightCache, Engine, HardwareBudget, SmArch};

struct ThreadWake(Thread);

impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: IntoFuture>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut.into_future());
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::park();
    }
}

fn make_spec(request_id: u64, bandwidth: f64, steps: usize) -> RequestSpec {
    let budget = HardwareBudget {
        usable_vram_bytes: 64 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: bandwidth,
        steps,
        block_compute_ms_hint: 1.0,
    };
    RequestSpec::new(
        request_id,
        OperationId::new("test", "cr444_control"),
        budget,
    )
}

fn cpu_session(store: Arc<CheckpointWeightStore>) -> AuthorSession {
    let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 25.0, 2));
    session.rebind_weights(store);
    session
}

// External-style package module importing ONLY `strassen::prelude::*` (`pkg.rs` control).
mod probe_pkg {
    use strassen::prelude::*;

    #[entrypoint(package = "author-probe")]
    async fn echo(_req: &mut Request<'_>, n: u32) -> Result<u32> {
        Ok(n + 1)
    }

    #[entrypoint(package = "author-probe")]
    async fn roundtrip_image(req: &mut Request<'_>, x: Image) -> Result<Image> {
        let tensor = req.import_image(&x, &PixelSpec::nchw_f32_neg1_1()).await?;
        req.image(&tensor, &ImageEncode::png()).await
    }
}

// ============================================================================
// Control 1: `tensor-repro.rs` — foreign handle rejection & stale commit guard
// ============================================================================

#[test]
fn control_tensor_store_foreign_handle_and_stale_commit() {
    let desc = TensorDesc::contiguous([1], DType::F32);
    let mut a = DeviceTensorStore::new();
    let mut b = DeviceTensorStore::new();
    assert_ne!(
        a.store_id(),
        b.store_id(),
        "distinct DeviceTensorStore instances must carry unique store_ids"
    );

    let ah = a
        .insert_cpu_resident(desc.clone(), 11.0_f32.to_le_bytes().to_vec())
        .unwrap();
    let bh = b
        .insert_cpu_resident(desc.clone(), 22.0_f32.to_le_bytes().to_vec())
        .unwrap();
    assert_ne!(
        ah, bh,
        "handles from distinct stores must not compare equal"
    );
    assert_eq!(a.readback_cpu(&ah).unwrap().0, 11.0_f32.to_le_bytes());
    assert_eq!(b.readback_cpu(&bh).unwrap().0, 22.0_f32.to_le_bytes());

    // Foreign handle from store A MUST be rejected by store B without mutating either store.
    assert!(
        matches!(
            b.readback_cpu(&ah),
            Err(ExecError::InvalidTensorBinding { .. })
        ),
        "handle from store A must be rejected by store B"
    );
    assert!(b.retain_tensor(&ah).is_err());
    assert!(b.release_tensor(&ah).is_err());
    assert!(b.create_state(ah.clone()).is_err());
    assert_eq!(a.readback_cpu(&ah).unwrap().0, 11.0_f32.to_le_bytes());
    assert_eq!(b.readback_cpu(&bh).unwrap().0, 22.0_f32.to_le_bytes());
    assert_eq!((a.refcount(&ah).unwrap(), b.refcount(&bh).unwrap()), (1, 1));

    // Stale commit from version 0 after version 1 committed MUST fail and preserve v1 + bytes.
    let mut s = DeviceTensorStore::new();
    let mut put = |n: f32| {
        s.insert_cpu_resident(desc.clone(), n.to_le_bytes().to_vec())
            .unwrap()
    };
    let initial = put(0.0);
    let first = put(1.0);
    let stale = put(2.0);
    let slot = s.create_state(initial).unwrap();
    let start = s.state_slot(slot).unwrap().version;
    assert_eq!(start, 0);

    let committed = s.commit_state(slot, start, first.clone()).unwrap();
    assert_eq!(committed.version, 1);

    let late = s.commit_state(slot, start, stale.clone());
    assert!(
        matches!(late, Err(ExecError::InvalidTensorBinding { .. })),
        "stale commit from version 0 must be rejected after version 1 committed"
    );

    let preserved = s.state_slot(slot).unwrap();
    assert_eq!(preserved.version, 1);
    assert_eq!(preserved.current, first);
    assert_eq!(
        s.readback_cpu(&preserved.current).unwrap().0,
        1.0_f32.to_le_bytes()
    );
    assert_eq!(s.refcount(&preserved.current).unwrap(), 1);
    assert_eq!(s.refcount(&stale).unwrap(), 1);
}

// ============================================================================
// Control 2: `checkpoint-cache.rs` + `overlay-repro.rs` — shared LoRA cache
// isolation & reopened empty-adapter overlay reset
// ============================================================================

#[test]
fn control_checkpoint_store_shared_lora_cache_isolation() {
    let make_plus_one_loras = || {
        let fmt = LoraFormat::StandardLora;
        let delta =
            LoraLayerDelta::new("proj", 1, 1, 1, 1.0, vec![1.0], vec![1.0], None, fmt).unwrap();
        let adapter = LoraAdapter::from_layers("plus_one", fmt, 1.0, vec![delta]);
        Arc::new(LoraSet::empty().with_adapter(adapter))
    };

    let make_store = |base: f32, cache: &Arc<BakedWeightCache>| {
        let src = CheckpointWeightStore::new();
        src.insert_f32("model", "proj.weight", [1, 1], &[base])
            .unwrap();
        src.attach_baked_cache(Arc::clone(cache), None);
        src.set_adapters(make_plus_one_loras()).unwrap();
        src
    };

    let read_weight = |src: &CheckpointWeightStore| -> f32 {
        let data = src.load_weight_bytes("model", "proj.weight").unwrap();
        f32::from_le_bytes(data.as_slice().try_into().unwrap())
    };

    // Isolated B control: 20.0 + 1.0 = 21.0.
    let isolated_b = make_store(20.0, &Arc::new(BakedWeightCache::new(1024)));
    assert_eq!(read_weight(&isolated_b), 21.0);

    // Two CheckpointWeightStores sharing ONE BakedWeightCache MUST NOT cross-hit!
    let shared = Arc::new(BakedWeightCache::new(1024));
    let store_a = Arc::new(make_store(10.0, &shared));
    let store_b = Arc::new(make_store(20.0, &shared));
    assert_ne!(store_a.source_id(), store_b.source_id());

    assert_eq!(read_weight(&store_a), 11.0);
    assert_eq!(
        read_weight(&store_b),
        21.0,
        "same LoRA on a different checkpoint must use that checkpoint (21.0), not store A (11.0)"
    );

    // Repeating store A hits the shared cache without rebaking.
    let hits_before = shared.stats().hits;
    let bakes_before = shared.stats().bakes;
    assert_eq!(read_weight(&store_a), 11.0);
    assert_eq!(shared.stats().hits, hits_before + 1);
    assert_eq!(shared.stats().bakes, bakes_before);

    // Execute store A with active overlay on session A -> returns 11.0.
    let mut session_a = cpu_session(Arc::clone(&store_a));
    let out_adapted = {
        let mut host = SessionRequestHost::new(&mut session_a);
        with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[1.0], [1, 1])?).await?;
                let y = req.compute(&x, |ops, v| ops.linear("proj", v, 1)).await?;
                req.readback(&y).await
            })
        })
        .unwrap()
        .to_f32()
        .unwrap()
    };
    assert_eq!(out_adapted, vec![11.0]);
    drop(session_a);

    // Reopening a reused store with empty adapters (epoch 0 -> 0 / cleared overlay) MUST clear
    // the prior overlay and return base 10.0 without disturbing store B (21.0).
    store_a.clear_adapters();
    store_a.set_adapters(LoraSet::empty_arc()).unwrap();
    assert_eq!(read_weight(&store_a), 10.0);
    assert_eq!(read_weight(&store_b), 21.0);

    let mut session_b = cpu_session(Arc::clone(&store_a));
    let out_base = {
        let mut host = SessionRequestHost::new(&mut session_b);
        with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[1.0], [1, 1])?).await?;
                let y = req.compute(&x, |ops, v| ops.linear("proj", v, 1)).await?;
                req.readback(&y).await
            })
        })
        .unwrap()
        .to_f32()
        .unwrap()
    };
    assert_eq!(
        out_base,
        vec![10.0],
        "reopened session with empty adapters must return unadapted base weight 10.0"
    );
}

// ============================================================================
// Control 3: `advance.rs` — O(1) constant live tensors across 30 advances,
// snapshot preservation, and atomic coupled `(a, b)` rollback
// (Borrowed `req.state(&x)` & nested `req.state((a, &b))` are rejected at
// compile time via `StateBindings`; see `strassen::prelude` doctests #13 & #14.)
// ============================================================================

#[test]
fn control_state_rejected_borrowed_and_constant_space_30_advances() {
    // 1. Unaliased 1, 2, and 30 scalar advances retain O(1) constant live tensors (NOT 31!).
    let measure_unaliased = |n: usize| -> (usize, u64) {
        let mut s = cpu_session(Arc::new(CheckpointWeightStore::new()));
        let observed = {
            let mut h = SessionRequestHost::new(&mut s);
            with_request(&mut h, |r| {
                let x = block_on(r.import(HostTensor::from_f32(&[1.0], [1]).unwrap())).unwrap();
                let mut slot = block_on(r.state(x)).unwrap();
                for _ in 0..n {
                    block_on(r.advance(&mut slot, &(), |ops, t, ()| ops.scale(t, 1.0))).unwrap();
                }
                assert_eq!(slot.version(), n as u64);
            });
            let store = h.session().tensor_store();
            (store.live_tensor_count(), store.resident_tensor_bytes())
        };
        assert_eq!(
            s.tensor_store().live_tensor_count(),
            0,
            "dropping host must release all request tensors"
        );
        observed
    };

    let results = [1usize, 2, 30].map(measure_unaliased);
    assert!(
        results[2].0 <= results[1].0 && results[2].0 <= 2,
        "30 unaliased advances must stay O(1) constant space, got {results:?}"
    );
    assert_eq!(results, [(1, 4), (1, 4), (1, 4)]);

    // 2. Keeping 1 explicit `state.snapshot()` keeps that snapshot alive & readable while all
    //    29 other overwritten versions expire immediately!
    {
        let mut s = cpu_session(Arc::new(CheckpointWeightStore::new()));
        let (snap_val, final_val, live_with_snap) = {
            let mut h = SessionRequestHost::new(&mut s);
            let (snap_val, final_val) = with_request(&mut h, |r| {
                block_on(async {
                    let x0 = r.import(HostTensor::from_f32(&[1.0], [1])?).await?;
                    let delta = r.import(HostTensor::from_f32(&[1.0], [1])?).await?;
                    let mut slot = r.state(x0).await?;
                    let snap0 = slot.snapshot();
                    for _ in 0..30 {
                        r.advance(&mut slot, &delta, |ops, t, d| ops.add(t, d))
                            .await?;
                    }
                    assert_eq!(slot.version(), 30);
                    let final_t = slot.finish();
                    let sv = r.readback(&snap0).await?.to_f32()?[0];
                    let fv = r.readback(&final_t).await?.to_f32()?[0];
                    Ok::<_, AuthorError>((sv, fv))
                })
            })
            .unwrap();
            // Right after `with_request`, `drop_queue` holds the 3 live tensors at step 30
            // (`final_t`, `snap0`, `delta`) while all 29 overwritten intermediates already freed!
            let live = h.session().tensor_store().live_tensor_count();
            h.reclaim_dropped();
            assert_eq!(h.session().tensor_store().live_tensor_count(), 0);
            (snap_val, final_val, live)
        };
        assert_eq!(snap_val, 1.0, "kept v0 snapshot must remain readable");
        assert_eq!(
            final_val, 31.0,
            "30 additions of +1.0 from 1.0 must equal 31.0"
        );
        assert_eq!(
            live_with_snap, 3,
            "expected only [final_t, snap0, delta] live (all 29 overwritten versions expired), got {live_with_snap}"
        );
        assert_eq!(s.tensor_store().live_tensor_count(), 0);
    }

    // 3. Coupled `(a, b)` update where slot 2 fails leaves BOTH slots at original versions &
    //    bytes, and a subsequent retry succeeds cleanly!
    {
        let mut s = cpu_session(Arc::new(CheckpointWeightStore::new()));
        let mut h = SessionRequestHost::new(&mut s);
        h.fail_next_commit_on_slot(1);

        let (a_before, b_before, a_after, b_after) = with_request(&mut h, |r| {
            block_on(async {
                let a0 = r.import(HostTensor::from_f32(&[10.0], [1])?).await?;
                let b0 = r.import(HostTensor::from_f32(&[20.0], [1])?).await?;
                let mut state = r.state((a0, b0)).await?;

                let failed = r
                    .advance(&mut state, &(), |ops, (a, b), ()| {
                        Ok((ops.scale(a, 2.0)?, ops.scale(b, 3.0)?))
                    })
                    .await;
                assert!(failed.is_err(), "injected failure on slot 2 must error");
                assert_eq!(
                    state.version(),
                    0,
                    "failed coupled commit must keep BOTH slots at version 0"
                );
                let (sa, sb) = state.snapshot();
                let a_before = r.readback(&sa).await?.to_f32()?[0];
                let b_before = r.readback(&sb).await?.to_f32()?[0];

                // Retry succeeds cleanly from original version 0 and original bytes!
                r.advance(&mut state, &(), |ops, (a, b), ()| {
                    Ok((ops.scale(a, 2.0)?, ops.scale(b, 3.0)?))
                })
                .await?;
                assert_eq!(state.version(), 1);
                let (af, bf) = state.finish();
                let a_after = r.readback(&af).await?.to_f32()?[0];
                let b_after = r.readback(&bf).await?.to_f32()?[0];
                Ok::<_, AuthorError>((a_before, b_before, a_after, b_after))
            })
        })
        .unwrap();

        assert_eq!((a_before, b_before), (10.0, 20.0));
        assert_eq!((a_after, b_after), (20.0, 60.0));
    }
}

// ============================================================================
// Control 4: `cache.rs` — plan cache bounded under tiny PCIe bandwidth drift
// ============================================================================

#[test]
fn control_plan_cache_bounded_under_bandwidth_drift() {
    let run = |drift: f64| -> usize {
        let mut s = AuthorSession::new(Engine::cpu(SmArch::Sm120), make_spec(1, 25.0, 2));
        s.rebind_weights(Arc::new(CheckpointWeightStore::new()));
        for i in 1..=64u64 {
            s.set_request_spec(make_spec(i, 25.0 + (i as f64) * drift, 2));
            let mut h = SessionRequestHost::new(&mut s);
            with_request(&mut h, |r| {
                let x = block_on(r.import(HostTensor::from_f32(&[1.0], [1]).unwrap())).unwrap();
                let mut slot = block_on(r.state(x)).unwrap();
                block_on(r.advance(&mut slot, &(), |ops, t, ()| ops.scale(t, 1.0))).unwrap();
            });
        }
        s.cached_plan_count()
    };

    let fixed = run(0.0);
    let drift = run(0.000_001);
    assert_eq!(fixed, 1);
    assert_eq!(
        drift, fixed,
        "0.000001 GB/s pcie_h2d_gbps drift must reuse 1 cached plan, not retain 64"
    );
}

// ============================================================================
// Control 5: `sampler.rs` — logical steps count, one-slope refusal, Heun
// `integrate_op`, and 0 recompiles across 28 shifted steps
// ============================================================================

#[test]
fn control_sampler_guided_steps_and_one_slope_refusal() {
    // 1. 3-step sampler yields 3 logical StepInfos with indices [0, 1, 2] (never 6!).
    let euler3 = Sampler::new(
        SamplerKind::Euler,
        Grid::flow_match_shifted(3, 1.0).unwrap(),
        PredictionKind::Velocity,
    )
    .unwrap();
    let steps: Vec<StepInfo> = euler3.steps().collect();
    assert_eq!(steps.len(), 3);
    assert_eq!(
        steps.iter().map(StepInfo::index).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );

    // 2. `step_op` accepts Euler and REFUSES Heun, Dpm2m, UniPc, and PiFlow BEFORE recording!
    let grid3 = Grid::flow_match_shifted(3, 1.0).unwrap();
    let store = Arc::new(CheckpointWeightStore::new());

    let run_one_slope = |kind: SamplerKind| {
        let s = Sampler::new(kind, grid3.clone(), PredictionKind::Velocity).unwrap();
        let step_info = s.steps().nth(1).unwrap();
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[1.0], [1])?).await?;
                let v = req.import(HostTensor::from_f32(&[0.5], [1])?).await?;
                let mut state = req.state(x).await?;
                req.advance(&mut state, &(step_info, v), |ops, cur_x, (st, pv)| {
                    s.step_op(ops, &st, cur_x, Prediction::Velocity(pv), &[])
                        .map(|(nx, _)| nx)
                })
                .await
            })
        })
    };

    assert!(
        run_one_slope(SamplerKind::Euler).is_ok(),
        "Euler must succeed in one-slope step_op"
    );
    for refused in [
        SamplerKind::Heun,
        SamplerKind::Dpm2m,
        SamplerKind::UniPc {
            order: 2,
            bh2: false,
        },
        SamplerKind::PiFlow { substeps: 2 },
    ] {
        let err = run_one_slope(refused)
            .expect_err("multi-stage / multistep sampler must be refused by one-slope step_op");
        assert!(
            matches!(err, AuthorError::InvalidOp { .. }),
            "expected AuthorError::InvalidOp for {refused:?}, got {err:?}"
        );
    }

    // 3. `integrate_op` succeeds for Heun: evaluates predictor + corrector inside one recording
    //    for nonterminal steps AND preserves Heun's terminal Euler exception at sigma_next == 0!
    let heun = Sampler::new(
        SamplerKind::Heun,
        Grid::sigmas(vec![1.0, 0.5, 0.0], SigmaSpace::Flow).unwrap(),
        PredictionKind::Velocity,
    )
    .unwrap();
    let nonterminal_step = heun.steps().next().unwrap();
    let terminal_step = heun.steps().nth(1).unwrap();

    let mut nonterminal_stages = Vec::new();
    let mut terminal_stages = Vec::new();
    {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[1.0], [1])?).await?;
                let c = req.import(HostTensor::from_f32(&[0.5], [1])?).await?;
                let mut state = req.state(x).await?;
                req.advance(
                    &mut state,
                    &(nonterminal_step, c.clone()),
                    |ops, lat, (st, cv)| {
                        heun.integrate_op(ops, &st, lat, &[], |stage_st, cur_x| {
                            nonterminal_stages.push(stage_st.stage());
                            Ok(Prediction::Velocity(ops.add(cur_x, cv)?))
                        })
                        .map(|(nx, _)| nx)
                    },
                )
                .await?;
                req.advance(&mut state, &(terminal_step, c), |ops, lat, (st, cv)| {
                    heun.integrate_op(ops, &st, lat, &[], |stage_st, cur_x| {
                        terminal_stages.push(stage_st.stage());
                        Ok(Prediction::Velocity(ops.add(cur_x, cv)?))
                    })
                    .map(|(nx, _)| nx)
                })
                .await?;
                Ok::<_, AuthorError>(())
            })
        })
        .expect("Heun nonterminal and terminal integrate_op must execute cleanly");
    }
    assert_eq!(
        nonterminal_stages,
        vec![0, 1],
        "nonterminal Heun step must evaluate both predictor (stage 0) and corrector (stage 1)"
    );
    assert_eq!(
        terminal_stages,
        vec![0],
        "terminal Heun step (sigma_next == 0) must preserve terminal Euler single-stage exception"
    );

    // 4. Shifted 28-step schedule with data-bound `Step<'g>` produces 1 cached plan
    //    and 0 recompiles across all 28 steps in BOTH `advance` and `sample`!
    let euler28 = Sampler::new(
        SamplerKind::Euler,
        Grid::flow_match_shifted(28, 3.0).unwrap(),
        PredictionKind::Velocity,
    )
    .unwrap();
    {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            block_on(async {
                let x0 = req.import(HostTensor::from_f32(&[2.0], [1])?).await?;
                let c = req.import(HostTensor::from_f32(&[0.5], [1])?).await?;
                let mut state = req.state(x0).await?;
                for step_info in euler28.steps() {
                    req.advance(&mut state, &(step_info, c.clone()), |ops, lat, (st, cv)| {
                        let vel = ops.add(lat, cv)?;
                        euler28
                            .step_op(ops, &st, lat, Prediction::Velocity(vel), &[])
                            .map(|(nx, _)| nx)
                    })
                    .await?;
                }
                Ok::<_, AuthorError>(())
            })
        })
        .unwrap();
        assert_eq!(host.session().plan_cache_misses(), 1);
        assert_eq!(host.session().plan_cache_hits(), 27);
    }

    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session);
    with_request(&mut host, |req| {
        block_on(async {
            let x0 = req.import(HostTensor::from_f32(&[2.0], [1])?).await?;
            let c = req.import(HostTensor::from_f32(&[0.5], [1])?).await?;
            let _ = req
                .sample(x0, &euler28, &c, |ops, x, _st, cond| ops.add(x, cond))
                .await?;
            Ok::<_, AuthorError>(())
        })
    })
    .unwrap();
    assert_eq!(host.session().plan_cache_misses(), 1);
    assert_eq!(host.session().plan_cache_hits(), 27);
}

// ============================================================================
// Control 6: `metric.rs` — checked numerical comparator rejects NaN / +/-Inf /
// shape mismatches while passing valid finite operands
// ============================================================================

#[test]
fn control_metric_rejects_nan_and_inf() {
    // Valid finite control matches `[0.5]` vs `[1.0]` -> `0.5`.
    let good = checked_max_abs_diff_f32(&[0.5], &[1.0]).unwrap();
    assert_eq!(good, 0.5);

    // Non-finite operands MUST be rejected loudly (never masked by `f32::max` returning 0.0!).
    assert!(checked_max_abs_diff_f32(&[f32::NAN], &[1.0]).is_err());
    assert!(checked_max_abs_diff_f32(&[1.0], &[f32::NAN]).is_err());
    assert!(checked_max_abs_diff_f32(&[f32::INFINITY], &[1.0]).is_err());
    assert!(checked_max_abs_diff_f32(&[1.0], &[f32::INFINITY]).is_err());
    assert!(checked_max_abs_diff_f32(&[f32::NEG_INFINITY], &[1.0]).is_err());
    assert!(checked_max_abs_diff_f32(&[1.0], &[f32::NEG_INFINITY]).is_err());
    assert!(checked_max_abs_diff_f32(&[f32::MAX], &[-f32::MAX]).is_err());
    assert!(checked_max_abs_diff_f32(&[0.5, 1.0], &[0.5]).is_err());

    // Tensor-level comparator also enforces exact logical shape, dtype, layout, and finiteness.
    let t_a = HostTensor::from_f32(&[0.5, 1.0], [1, 2]).unwrap();
    let t_b = HostTensor::from_f32(&[1.0, 1.0], [1, 2]).unwrap();
    assert_eq!(checked_max_abs_diff_tensors(&t_a, &t_b).unwrap(), 0.5);

    let t_nan = HostTensor::from_f32(&[f32::NAN, 1.0], [1, 2]).unwrap();
    let t_inf = HostTensor::from_f32(&[f32::INFINITY, 1.0], [1, 2]).unwrap();
    let t_ninf = HostTensor::from_f32(&[f32::NEG_INFINITY, 1.0], [1, 2]).unwrap();
    let t_wrong_shape = HostTensor::from_f32(&[1.0, 1.0], [2, 1]).unwrap();
    let t_wrong_dtype = HostTensor::from_f32_as(&[1.0, 1.0], [1, 2], DType::Bf16).unwrap();

    assert!(checked_max_abs_diff_tensors(&t_nan, &t_b).is_err());
    assert!(checked_max_abs_diff_tensors(&t_inf, &t_b).is_err());
    assert!(checked_max_abs_diff_tensors(&t_ninf, &t_b).is_err());
    assert!(checked_max_abs_diff_tensors(&t_a, &t_wrong_shape).is_err());
    assert!(checked_max_abs_diff_tensors(&t_a, &t_wrong_dtype).is_err());
}

// ============================================================================
// Control 7: `dma-repro.sh` — `DmaRingCore` fences prior upload after second
// launch failure (both slot orders + wrap)
// ============================================================================

#[test]
fn control_dma_ring_fences_prior_upload_after_second_launch_failure() {
    #[derive(Debug, PartialEq, Eq)]
    enum OpLog {
        Launch(usize, usize, usize),
        Reclaim(usize),
        Fence(usize),
        Fallback(usize),
    }

    struct MockSlot {
        id: usize,
        data: Vec<u8>,
        _res: varena::PinnedHostReservation,
    }
    impl AsMut<[u8]> for MockSlot {
        fn as_mut(&mut self) -> &mut [u8] {
            &mut self.data
        }
    }

    struct MockXfer {
        slot: Option<MockSlot>,
        dst: Arc<RefCell<Vec<u8>>>,
        off: usize,
        len: usize,
        log: Arc<RefCell<Vec<OpLog>>>,
        done: bool,
    }
    impl MockXfer {
        fn finish(&mut self) {
            if !self.done
                && let Some(s) = &self.slot
            {
                self.dst.borrow_mut()[self.off..self.off + self.len]
                    .copy_from_slice(&s.data[..self.len]);
                self.log.borrow_mut().push(OpLog::Reclaim(s.id));
                self.done = true;
            }
        }
    }
    impl Drop for MockXfer {
        fn drop(&mut self) {
            self.finish();
            self.slot = None;
        }
    }

    struct MockOps {
        next: RefCell<usize>,
        log: Arc<RefCell<Vec<OpLog>>>,
        fail_on: Option<(usize, usize)>,
    }

    impl DmaRingBackend for MockOps {
        type Dst = Arc<RefCell<Vec<u8>>>;
        type Stream = u8;
        type Slot = MockSlot;
        type Transfer = MockXfer;

        fn alloc_slot(
            &self,
            bytes: usize,
            budget: &Arc<varena::PinnedHostBudget>,
        ) -> Result<Option<MockSlot>, ExecError> {
            let Some(res) = budget.try_reserve(bytes) else {
                return Ok(None);
            };
            let mut n = self.next.borrow_mut();
            let id = *n;
            *n += 1;
            Ok(Some(MockSlot {
                id,
                data: vec![0u8; bytes],
                _res: res,
            }))
        }

        fn launch(
            &self,
            dst: &Self::Dst,
            off: usize,
            slot: MockSlot,
            len: usize,
            _: u8,
        ) -> Result<MockXfer, ExecError> {
            if self.fail_on == Some((slot.id, off)) {
                return Err(ExecError::Backend {
                    context: "mock".into(),
                    detail: "injected launch failure".into(),
                });
            }
            self.log.borrow_mut().push(OpLog::Launch(slot.id, off, len));
            Ok(MockXfer {
                slot: Some(slot),
                dst: Arc::clone(dst),
                off,
                len,
                log: Arc::clone(&self.log),
                done: false,
            })
        }

        fn wait_on(&self, x: &MockXfer, _: u8) -> Result<(), ExecError> {
            if let Some(s) = &x.slot {
                self.log.borrow_mut().push(OpLog::Fence(s.id));
            }
            Ok(())
        }

        fn wait_reclaim(&self, mut x: MockXfer) -> Result<MockSlot, ExecError> {
            x.finish();
            Ok(x.slot.take().unwrap())
        }

        fn try_registered(
            &mut self,
            _: &Self::Dst,
            _: usize,
            _: &[u8],
            _: u8,
            _: &Arc<varena::PinnedHostBudget>,
        ) -> Result<bool, ExecError> {
            Ok(false)
        }

        fn pageable_fallback(
            &self,
            dst: &Self::Dst,
            off: usize,
            data: &[u8],
            _: u8,
        ) -> Result<(), ExecError> {
            dst.borrow_mut()[off..off + data.len()].copy_from_slice(data);
            self.log.borrow_mut().push(OpLog::Fallback(data.len()));
            Ok(())
        }
    }

    let cfg = PinnedDmaConfig {
        slot_bytes: 4096,
        max_total_bytes: 8192,
        enable_zero_copy_register: false,
    };

    // 1. Exact `dma-repro.sh` control & failure: slot 0 succeeds, slot 1 fails -> fence_compute
    //    MUST still fence slot 0 before compute!
    for fail in [false, true] {
        let log = Arc::new(RefCell::new(Vec::new()));
        let mut ring = DmaRingCore::new(
            MockOps {
                next: RefCell::new(0),
                log: Arc::clone(&log),
                fail_on: fail.then_some((1, 8)),
            },
            varena::PinnedHostBudget::with_limit(64 * 1024),
            cfg,
        );
        let dst = Arc::new(RefCell::new(vec![0u8; 16]));
        ring.upload_bytes(&dst, 0, &[1, 2, 3, 4], 1, None).unwrap();
        if fail {
            assert!(ring.upload_bytes(&dst, 8, &[5, 6, 7, 8], 1, None).is_err());
        }
        ring.fence_compute(2).unwrap();
        assert!(
            log.borrow()
                .iter()
                .any(|op| matches!(op, OpLog::Fence(0) | OpLog::Reclaim(0))),
            "slot 0 transfer MUST be fenced before compute (fail={fail}): {:?}",
            log.borrow()
        );
        ring.drain().unwrap();
        assert_eq!(&dst.borrow()[0..4], &[1, 2, 3, 4]);
    }

    // 2. Reversed order + wrap: slot 0 launches, slot 1 launches, wrapped slot 0 fails ->
    //    `fence_compute` MUST still fence slot 1!
    {
        let log = Arc::new(RefCell::new(Vec::new()));
        let mut ring = DmaRingCore::new(
            MockOps {
                next: RefCell::new(0),
                log: Arc::clone(&log),
                fail_on: Some((0, 8)),
            },
            varena::PinnedHostBudget::with_limit(64 * 1024),
            cfg,
        );
        let dst = Arc::new(RefCell::new(vec![0u8; 16]));
        ring.upload_bytes(&dst, 0, &[1, 2, 3, 4], 1, None).unwrap();
        ring.upload_bytes(&dst, 4, &[5, 6, 7, 8], 1, None).unwrap();
        assert!(
            ring.upload_bytes(&dst, 8, &[9, 10, 11, 12], 1, None)
                .is_err()
        );
        ring.fence_compute(2).unwrap();
        assert!(
            log.borrow().contains(&OpLog::Fence(1)),
            "slot 1 must remain fenced after wrapped slot 0 launch fails: {:?}",
            log.borrow()
        );
        ring.drain().unwrap();
        assert_eq!(&dst.borrow()[0..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
    }
}

// ============================================================================
// Control 8: `audio-repro.sh` — partial-tail iSTFT impulse coverage
// ============================================================================

#[test]
fn control_audio_istft_partial_tail_covered() {
    // Full complex `stft_complex` + `istft` unit-impulse reconstruction at `n - 1` for
    // `n = 1600` (hop-aligned), `n = 1601` (+1 sample), and `n = 1759` (hop - 1) PLUS NOLA
    // hole refusal is directly unit-tested in:
    //   `crates/strassen-components/src/audio_dsp.rs::tests::istft_reconstructs_final_partial_hop_impulses_and_rejects_nola_violation`
    // (strassen-components depends on strassen, so here we also verify the shared `strassen-media`
    // periodic Hann window & centered reflect-padded STFT frame coverage for 1600, 1601, 1759).
    use strassen_media::audio::{StftPadMode, hann_window_periodic, stft_magnitude};

    assert_eq!(hann_window_periodic(1024).len(), 1024);
    for n in [1600usize, 1601, 1759] {
        let mut signal = vec![0.0_f32; n];
        signal[n - 1] = 1.0;
        let (mag, n_freqs, n_frames) =
            stft_magnitude(&signal, 1024, 1024, 160, true, StftPadMode::Reflect, 1.0).unwrap();
        assert_eq!(n_freqs, 513);
        assert!(
            n_frames >= 11,
            "n={n} must produce >= 11 frames covering the final partial hop, got {n_frames}"
        );
        assert!(mag.iter().all(|v| v.is_finite()));
        assert!(
            mag.iter().copied().fold(0.0_f32, f32::max) > 0.0,
            "impulse at n-1 for n={n} must produce non-zero STFT energy"
        );
    }
}

// ============================================================================
// Control 9: `pkg.rs` + `caller.rs` — single registration path serves BOTH
// `describe()` (real JSON schema, zero `type_name`) AND sealed `dispatch()`
// (Direct cross-package bypass `pkg::echo_invoke(req, 41)` is proven to fail
// compilation by `strassen::prelude` doctest #11, while `req.spawn(pkg::ECHO, 41)`
// compiles cleanly in the positive companion doctest.)
// ============================================================================

#[test]
fn control_entrypoint_registration_and_no_direct_bypass() {
    let mut reg = OperationRegistry::new();
    reg.register(&probe_pkg::ECHO_REGISTRATION).unwrap();
    reg.register(&probe_pkg::ROUNDTRIP_IMAGE_REGISTRATION)
        .unwrap();
    assert!(
        reg.register(&probe_pkg::ECHO_REGISTRATION).is_err(),
        "duplicate registration must be rejected"
    );

    // Real schema-derived `describe()` with ZERO `std::any::type_name` Rust path placeholders.
    let echo_desc = reg.describe("author-probe", "echo").unwrap();
    assert_eq!(echo_desc.package, "author-probe");
    assert_eq!(echo_desc.name, "echo");
    assert_eq!(echo_desc.output_kind, OperationOutputKind::Json);
    assert_eq!(
        echo_desc.input_schema,
        serde_json::json!({ "type": "uint", "bits": 32 })
    );
    assert_ne!(echo_desc.schema_hash, 0);
    assert_eq!(echo_desc.schema_hash, probe_pkg::ECHO.schema_hash());

    let img_desc = reg.describe("author-probe", "roundtrip_image").unwrap();
    assert_eq!(img_desc.output_kind, OperationOutputKind::Image);
    assert_eq!(
        img_desc.input_schema,
        serde_json::json!({ "asset": "image" })
    );

    let doc = reg.describe_document_json();
    let doc_text = serde_json::to_string(&doc).unwrap();
    assert_eq!(doc["format"], "cozy.describe/1");
    assert!(
        !doc_text.contains("strassen::") && !doc_text.contains("alloc::"),
        "describe JSON must contain real wire schemas, never Rust type_name strings: {doc_text}"
    );

    // Same registration drives sealed `dispatch()` and `dispatch_typed()` through ONE path.
    let mut session = cpu_session(Arc::new(CheckpointWeightStore::new()));
    let artifacts = Arc::new(std::sync::Mutex::new(ArtifactStore::new()));
    let img_in = artifacts
        .lock()
        .unwrap()
        .register_image_rgb8(2, 2, vec![64u8; 12])
        .unwrap();
    let mut host = SessionRequestHost::new(&mut session).with_artifact_store(artifacts);

    let (raw_echo, typed_echo, rt_img) = with_request(&mut host, |req| {
        block_on(async {
            let raw = reg
                .dispatch(
                    "author-probe",
                    "echo",
                    Some(probe_pkg::ECHO.schema_hash()),
                    req,
                    serde_json::json!(41),
                )
                .await?;
            let typed = reg.dispatch_typed(probe_pkg::ECHO, req, 41u32).await?;
            let out_img = reg
                .dispatch_typed(probe_pkg::ROUNDTRIP_IMAGE, req, img_in.clone())
                .await?;
            Ok::<_, AuthorError>((raw, typed, out_img))
        })
    })
    .unwrap();

    assert_eq!(raw_echo, serde_json::json!(42));
    assert_eq!(typed_echo, 42);
    assert_eq!(rt_img.size(), [2, 2]);

    // Forged Operation carrying a mismatched schema_hash MUST fail loudly.
    let forged: Operation<u32, u32> =
        Operation::__from_entrypoint("author-probe", "echo", 0xbadc_0ffe_u64);
    assert!(matches!(
        reg.validate_operation(forged),
        Err(AuthorError::SchemaMismatch { .. })
    ));
}

// ============================================================================
// Control 10: `cr-444` Standards #2 — request scratch settled on success,
// ordinary error, AND cancellation while keeping reusable pinned weights warm
// ============================================================================

#[test]
fn control_session_scratch_settled_on_error_and_cancel_keeping_pinned_weights() {
    let store = Arc::new(CheckpointWeightStore::new());
    let mut eye = vec![0.0_f32; 16];
    for i in 0..4 {
        eye[i * 4 + i] = 1.0;
    }
    store
        .insert_f32("model", "proj.weight", [4, 4], &eye)
        .unwrap();
    let mut session = cpu_session(store);

    // 1. Success -> drain_ephemeral_keep_pinned settles arena & tensors, keeps pinned weight warm.
    {
        let mut host = SessionRequestHost::new(&mut session);
        let out = with_request(&mut host, |req| {
            block_on(async {
                let x = req
                    .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                    .await?;
                let y = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                req.readback(&y).await
            })
        })
        .unwrap();
        assert_eq!(out.to_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    }
    session.drain_ephemeral_keep_pinned();
    assert_eq!(session.backend().allocated_arena_bytes(), 0);
    assert_eq!(session.tensor_store().live_tensor_count(), 0);
    assert_eq!(session.backend().resident_pinned_weight_count(), 1);

    // 2. Ordinary error -> scratch settled, pinned weight stays warm.
    {
        let mut host = SessionRequestHost::new(&mut session);
        let err = with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
                let _ = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                Err::<(), AuthorError>(AuthorError::InvalidOp {
                    op: "synthetic_error".into(),
                    detail: "intentional".into(),
                })
            })
        });
        assert!(err.is_err());
    }
    session.drain_ephemeral_keep_pinned();
    assert_eq!(session.backend().allocated_arena_bytes(), 0);
    assert_eq!(session.tensor_store().live_tensor_count(), 0);
    assert_eq!(session.backend().resident_pinned_weight_count(), 1);

    // 3. Cancellation -> returns Cancelled, scratch settled, follow-up request succeeds cleanly!
    let cancel_spec = make_spec(2, 25.0, 1);
    cancel_spec.cancel();
    session.set_request_spec(cancel_spec);
    {
        let mut host = SessionRequestHost::new(&mut session);
        let cancelled = with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
                let _ = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                Ok::<(), AuthorError>(())
            })
        });
        assert!(matches!(cancelled, Err(AuthorError::Cancelled)));
    }
    session.drain_ephemeral_keep_pinned();
    assert_eq!(session.backend().allocated_arena_bytes(), 0);
    assert_eq!(session.tensor_store().live_tensor_count(), 0);
    assert_eq!(session.backend().resident_pinned_weight_count(), 1);

    // Follow-up healthy request on the same session succeeds cleanly.
    session.set_request_spec(make_spec(3, 25.0, 1));
    {
        let mut host = SessionRequestHost::new(&mut session);
        let recovered = with_request(&mut host, |req| {
            block_on(async {
                let x = req
                    .import(HostTensor::from_f32(&[5.0, 6.0, 7.0, 8.0], [1, 4])?)
                    .await?;
                let y = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                req.readback(&y).await
            })
        })
        .unwrap();
        assert_eq!(recovered.to_f32().unwrap(), vec![5.0, 6.0, 7.0, 8.0]);
    }
}
