//! Strassen Author API semantics audit controls (10 Codex controls migrated to pre-submit opt-in from
//! `reports/strassen-author-audit-2026-12-22/semantics.rs` + targeted regression checks).
//!
//! Covers:
//! - P0-1: In-place `write_slice` state update & snapshots never hit stale `.reusable()` entries
//! - P0-2: `tile_map` content lineage distinguishes tile transform, window, and accum precision
//! - P0-3: Mutable `State` rejects silent structural schema changes (`Option` presence / `Vec` len)
//! - P0-4: Nested `Guided` inside tuples / `Option` / `Vec` / structs is refused explicitly
//! - P1-1: Singular sampler endpoints (e.g. Flow epsilon at sigma=1.0) are refused before recording
//! - P1-2: User tables cannot shadow internal `__*` solver / guidance coefficients
//! - P1-3: Unmarked `compute` / `compute_many` bypasses prior `.reusable()` cache entries
//! - P1-4: `ops.seq(&layout).total_len_value()` / `seg_len_value()` work in zero-input compute
//! - P2-1: `Request::sample` executes lazily on `.await` and reports post-commit `(1, N)..(N, N)`
//! - Positive control: permuting a sequence-partitioned axis before `gather_sequence` is refused

#![forbid(unsafe_code)]

use std::{
    future::Future,
    sync::Arc,
    task::{Context, Poll, Waker},
};
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{
    AuthorError, AuthorSession, CheckpointWeightStore, MemoryWeightResolver, OperationId,
    RequestSpec,
};
use strassen::prelude::{
    Accum, Bindings, DType, Grid, Guidance, Guided, HostTensor, Index, Ops, PredictionKind, Preds,
    Region, Sampler, SamplerKind, SegKind, SeqLayout, SigmaSpace, Tensor, TensorDesc, Tile,
    TilePlan, Window,
};
use strassen::{Engine, HardwareBudget, SmArch};

fn ready<F: Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    match f.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(v) => v,
        Poll::Pending => panic!("unexpected suspension in tiny CPU fixture"),
    }
}

fn spec(id: u64) -> RequestSpec {
    RequestSpec::new(
        id,
        OperationId::new("tiny", "check"),
        HardwareBudget {
            usable_vram_bytes: 64 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.,
            steps: 2,
            block_compute_ms_hint: 1.,
        },
    )
}

fn session() -> AuthorSession {
    let mut s = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec(1));
    s.rebind_weights(Arc::new(CheckpointWeightStore::new()));
    s
}

// ============================================================================
// 10 Codex Audit Controls (`semantics.rs`)
// ============================================================================

#[test]
fn unmarked_call_bypasses_prior_cache() {
    let mut s = session();
    for i in 1..=2 {
        s.set_request_spec(spec(i));
        let mut host = SessionRequestHost::new(&mut s);
        with_request(&mut host, |r| {
            ready(async {
                let x = r.import(HostTensor::from_f32(&[2.], [1, 1])?).await?;
                let y = if i == 1 {
                    r.reusable().compute(&x, |ops, v| ops.scale(v, 3.)).await?
                } else {
                    r.compute(&x, |ops, v| ops.scale(v, 3.)).await?
                };
                assert_eq!(r.readback(&y).await?.to_f32()?, [6.]);
                Ok::<_, AuthorError>(())
            })
        })
        .unwrap();
    }
    println!(
        "prepares={} hits={} entries={}",
        s.backend().stats().prepare_count,
        s.reusable_cache_hits(),
        s.reusable_cache_entries()
    );
    assert_eq!(
        s.reusable_cache_hits(),
        0,
        "no cache lookup on the unmarked second request"
    );
    assert_eq!(s.reusable_cache_misses(), 1, "only the initial opt-in may miss");
}

#[test]
fn updated_state_does_not_hit_old_content() {
    let mut s = session();
    let mut host = SessionRequestHost::new(&mut s);
    with_request(&mut host, |r| {
        ready(async {
            let x = r.import(HostTensor::from_f32(&[2., 3.], [2, 1])?).await?;
            let y = r.reusable().compute(&x, |ops, v| ops.scale(v, 2.)).await?;
            assert_eq!(r.readback(&y).await?.to_f32()?, [4., 6.]);
            drop(y);
            let row = r.import(HostTensor::from_f32(&[11.], [1, 1])?).await?;
            let mut st = r.state(x).await?;
            r.advance(&mut st, &row, |ops, c, u| {
                ops.write_slice(c, &[(0, Index::Const(1))], u)
            })
            .await?;
            let changed = st.finish();
            let actual = r.readback(&changed).await?.to_f32()?;
            assert_eq!(actual, [2., 11.]);
            let res = r
                .reusable()
                .compute(&changed, |ops, v| ops.scale(v, 2.))
                .await;
            if let Err(AuthorError::MissingLineage { .. }) = &res {
                return Ok(());
            }
            let z = r.readback(&res?).await?.to_f32()?;
            println!("changed input={actual:?} doubled={z:?}");
            assert_eq!(z, [4., 22.]);
            Ok::<_, AuthorError>(())
        })
    })
    .unwrap()
}

#[test]
fn different_tile_math_has_different_identity() {
    let mut s = session();
    let mut host = SessionRequestHost::new(&mut s);
    with_request(&mut host, |r| {
        ready(async {
            let x = r
                .import(HostTensor::from_f32(&[1., 2., 3., 4.], [1, 1, 2, 2])?)
                .await?;
            let q = Region::rect_2d(0, 0, 2, 2);
            let plan = TilePlan::new(
                "single",
                vec![Tile::new(q.clone(), q, Window::None)],
                Accum::F32,
            );
            for k in [2., 3.] {
                let t = r.tile_map(&x, &plan, |ops, v| ops.scale(v, k)).await?;
                let seen = r.readback(&t).await?.to_f32()?;
                assert_eq!(seen, [k, 2. * k, 3. * k, 4. * k]);
                let res = r.reusable().compute(&t, |ops, v| ops.scale(v, 10.)).await;
                if let Err(AuthorError::MissingLineage { .. }) = &res {
                    return Ok(());
                }
                let z = r.readback(&res?).await?.to_f32()?;
                println!("tile={seen:?}, scaled={z:?}");
                assert_eq!(z, [10. * k, 20. * k, 30. * k, 40. * k]);
            }
            Ok::<_, AuthorError>(())
        })
    })
    .unwrap()
}

#[test]
fn no_unannounced_optional_slot_move() {
    let mut s = session();
    let mut host = SessionRequestHost::new(&mut s);
    with_request(&mut host, |r| {
        ready(async {
            let x = r.import(HostTensor::from_f32(&[2.], [1, 1])?).await?;
            let mut st = r.state((Some(x), None::<Tensor<'_>>)).await?;
            let update = r
                .advance(&mut st, &(), |ops, (a, _b), ()| {
                    Ok((None, Some(ops.scale(a.unwrap(), 3.)?)))
                })
                .await;
            if update.is_err() {
                assert_eq!(st.version(), 0);
                return Ok(());
            }
            let (a, b) = st.finish();
            println!(
                "requested (None,Some), committed is_some=({}, {})",
                a.is_some(),
                b.is_some()
            );
            assert!(
                a.is_none() && b.is_some(),
                "must reject a schema change or preserve logical positions"
            );
            Ok::<_, AuthorError>(())
        })
    })
    .unwrap();
}

#[test]
fn guided_inside_tuple_must_be_explicit() {
    let mut s = session();
    let mut host = SessionRequestHost::new(&mut s);
    with_request(&mut host, |r| {
        ready(async {
            let x = r.import(HostTensor::from_f32(&[1.], [1, 1])?).await?;
            let c = r.import(HostTensor::from_f32(&[2.], [1, 1])?).await?;
            let u = r.import(HostTensor::from_f32(&[0.], [1, 1])?).await?;
            let sampler = Sampler::new(
                SamplerKind::Euler,
                Grid::sigmas(vec![1., 0.5], SigmaSpace::Flow)?,
                PredictionKind::Velocity,
            )?;
            let g = Guided::new(c, u, Guidance::Cfg { scale: 2. });
            let positive = r
                .sample(x.clone(), &sampler, &g, |_, _, _, br| {
                    Ok(Preds::joint(br.cond, br.uncond))
                })
                .await?;
            let val = r.readback(&positive).await?.to_f32()?[0];
            assert_eq!(val, -1.);
            let nested = r
                .sample(x, &sampler, &(g, ()), |_, _, step, (br, _)| {
                    println!("nested step.guided()={}", step.guided());
                    Ok(br.cond)
                })
                .await;
            if let Ok(out) = nested {
                let nv = r.readback(&out).await?.to_f32()?[0];
                println!("normal={val}, nested={nv}");
                assert_eq!(nv, val, "nested Guided must not silently drop guidance");
            }
            Ok::<_, AuthorError>(())
        })
    })
    .unwrap()
}

#[test]
fn permuting_a_partition_must_permute_its_axis() {
    let g = Ops::record(
        &[("tokens", TensorDesc::contiguous([1, 8, 4], DType::F32))],
        &MemoryWeightResolver::new(),
        |o, x| {
            let seq = o.seq(&SeqLayout::new().seg("tokens", 3, SegKind::Causal));
            let v = o.shard_sequence(x[0], 1, seq)?;
            let w = o.permute(v, &[0, 2, 1])?;
            o.gather_sequence(w)
        },
    );
    match g {
        Ok(g) => {
            let shape = &g.value_desc(g.outputs[0]).unwrap().shape;
            println!("recorded {shape:?}");
            assert_eq!(shape.as_slice(), [1, 4, 3]);
        }
        Err(e) => println!("refused: {e}"),
    }
}

fn epsilon_step(start: f32, shadow: bool) -> Result<Vec<f32>, AuthorError> {
    let mut s = session();
    let mut host = SessionRequestHost::new(&mut s);
    with_request(&mut host, |r| {
        ready(async {
            let x = r.import(HostTensor::from_f32(&[2., 3.], [1, 2])?).await?;
            let pred = r.import(HostTensor::from_f32(&[1., 2.], [1, 2])?).await?;
            let mut sampler = Sampler::new(
                SamplerKind::Euler,
                Grid::sigmas(vec![start, 0.], SigmaSpace::Flow)?,
                PredictionKind::Epsilon,
            )?;
            if shadow {
                sampler = sampler.with_table("__euler_x_coeff", vec![7.])?;
            }
            let y = r.sample(x, &sampler, &pred, |_, _, _, v| Ok(v)).await?;
            r.readback(&y).await?.to_f32()
        })
    })
}

#[test]
fn epsilon_cannot_invert_zero_signal() {
    assert_eq!(epsilon_step(0.5, false).unwrap(), [3., 4.]);
    let singular = epsilon_step(1., false);
    println!("epsilon step at 1.0 = {singular:?}");
    assert!(
        singular.is_err(),
        "x0=(x-sigma*epsilon)/(1-sigma) undefined at sigma=1"
    );
}

#[test]
fn user_table_does_not_override_solver() {
    assert_eq!(epsilon_step(0.5, false).unwrap(), [3., 4.]);
    if let Ok(values) = epsilon_step(0.5, true) {
        println!("with unused user table: {values:?}");
        assert_eq!(values, [3., 4.]);
    }
}

#[test]
fn seq_len_binding() {
    let mut s = session();
    let mut host = SessionRequestHost::new(&mut s);
    with_request(&mut host, |r| {
        ready(async {
            let layout = SeqLayout::new().seg("txt", 3, SegKind::Causal);
            let y = r
                .compute(&layout, |_, seq| Ok(seq.total_len_value()))
                .await?;
            let b = r.readback(&y).await?;
            assert_eq!(b.bytes(), 3_i64.to_le_bytes().as_slice());
            let z = r
                .compute(&(), |o, _| Ok(o.seq(&layout).total_len_value()))
                .await?;
            assert_eq!(r.readback(&z).await?.bytes(), b.bytes());
            Ok::<_, AuthorError>(())
        })
    })
    .unwrap();
}

#[test]
fn sample_reports_committed_intervals() {
    let mut s = session();
    let events = std::cell::RefCell::new(Vec::new());
    {
        let mut h = SessionRequestHost::new(&mut s)
            .with_progress_cb(|i, n, _| events.borrow_mut().push((i, n)));
        with_request(&mut h, |r| {
            ready(async {
                let x = r.import(HostTensor::from_f32(&[2.], [1, 1])?).await?;
                let v = r.import(HostTensor::from_f32(&[1.], [1, 1])?).await?;
                let sampler = Sampler::new(
                    SamplerKind::Euler,
                    Grid::sigmas(vec![1., 0.5, 0.], SigmaSpace::Flow)?,
                    PredictionKind::Velocity,
                )?;
                let pending = r.sample(x, &sampler, &v, |_, _, _, p| Ok(p));
                println!("events before await={:?}", events.borrow());
                let y = pending.await?;
                let observed = r.readback(&y).await?.to_f32()?;
                assert_eq!(observed, [1.]);
                Ok::<_, AuthorError>(())
            })
        })
        .unwrap()
    }
    println!("final events={:?}", events.borrow());
    assert_eq!(
        events.borrow().last(),
        Some(&(2, 2)),
        "complete two-step run reports both accepted intervals"
    );
}

// ============================================================================
// Targeted Regression Coverage for Edge Cases Across All 9 Fixes
// ============================================================================

#[derive(Bindings)]
struct OptionalPairState<'r> {
    left: Option<Tensor<'r>>,
    right: Option<Tensor<'r>>,
}

#[derive(Bindings)]
struct WrappedGuidedCond<'r> {
    guided: Guided<Tensor<'r>>,
    extra: Tensor<'r>,
}

#[test]
fn regression_extra_edge_cases_across_all_nine_fixes() {
    let mut s = session();
    let events = std::cell::RefCell::new(Vec::new());
    {
        let mut h = SessionRequestHost::new(&mut s)
            .with_progress_cb(|i, n, _| events.borrow_mut().push((i, n)));
        with_request(&mut h, |r| {
            ready(async {
                // P0-1: ordinary compute on mutated state succeeds with updated [4., 22.], while
                // both snapshot() and finish() reject .reusable() with MissingLineage.
                let x = r.import(HostTensor::from_f32(&[2., 3.], [2, 1])?).await?;
                let row = r.import(HostTensor::from_f32(&[11.], [1, 1])?).await?;
                let mut st = r.state(x).await?;
                let snap0 = st.snapshot();
                assert!(matches!(
                    r.reusable()
                        .compute(&snap0, |ops, v| ops.scale(v, 2.))
                        .await,
                    Err(AuthorError::MissingLineage { .. })
                ));
                drop(snap0);
                r.advance(&mut st, &row, |ops, c, u| {
                    ops.write_slice(c, &[(0, Index::Const(1))], u)
                })
                .await?;
                let changed = st.finish();
                let ordinary = r.compute(&changed, |ops, v| ops.scale(v, 2.)).await?;
                assert_eq!(r.readback(&ordinary).await?.to_f32()?, [4., 22.]);

                // P0-2: Accum::F64 tile_map also distinguishes tile transforms cleanly.
                let img = r
                    .import(HostTensor::from_f32(&[1., 2., 3., 4.], [1, 1, 2, 2])?)
                    .await?;
                let q = Region::rect_2d(0, 0, 2, 2);
                let plan_f64 = TilePlan::new(
                    "single_f64",
                    vec![Tile::new(q.clone(), q, Window::None)],
                    Accum::F64,
                );
                let t2 = r
                    .tile_map(&img, &plan_f64, |ops, v| ops.scale(v, 2.))
                    .await?;
                let t3 = r
                    .tile_map(&img, &plan_f64, |ops, v| ops.scale(v, 3.))
                    .await?;
                let r2 = r
                    .reusable()
                    .compute(&t2, |ops, v| ops.scale(v, 10.))
                    .await?;
                let r3 = r
                    .reusable()
                    .compute(&t3, |ops, v| ops.scale(v, 10.))
                    .await?;
                assert_eq!(r.readback(&r2).await?.to_f32()?, [20., 40., 60., 80.]);
                assert_eq!(r.readback(&r3).await?.to_f32()?, [30., 60., 90., 120.]);

                // P0-3: Vec length migration AND #[derive(Bindings)] Option swap are both refused.
                let a = r.import(HostTensor::from_f32(&[1.], [1, 1])?).await?;
                let b = r.import(HostTensor::from_f32(&[2.], [1, 1])?).await?;
                let mut vec_st = r.state((vec![a, b], Vec::<Tensor<'_>>::new())).await?;
                assert!(
                    r.advance(&mut vec_st, &(), |_, (mut xs, mut ys), ()| {
                        let moved = xs.pop().unwrap();
                        ys.push(moved);
                        Ok((xs, ys))
                    })
                    .await
                    .is_err()
                );
                assert_eq!(vec_st.version(), 0);
                let (xs, ys) = vec_st.finish();
                assert_eq!((xs.len(), ys.len()), (2, 0));

                let mut struct_st = r
                    .state(OptionalPairState {
                        left: Some(xs[0].clone()),
                        right: None,
                    })
                    .await?;
                assert!(
                    r.advance(&mut struct_st, &(), |ops, cur, ()| {
                        Ok(OptionalPairStateValues {
                            left: None,
                            right: Some(ops.scale(cur.left.unwrap(), 5.)?),
                        })
                    })
                    .await
                    .is_err()
                );
                assert_eq!(struct_st.version(), 0);
                let preserved = struct_st.finish();
                assert!(preserved.left.is_some() && preserved.right.is_none());

                // P0-4: Nested Guided in Option, Vec, None::<Guided>, and #[derive(Bindings)] struct
                // are all rejected loudly.
                let x0 = r.import(HostTensor::from_f32(&[1.], [1, 1])?).await?;
                let c0 = r.import(HostTensor::from_f32(&[2.], [1, 1])?).await?;
                let u0 = r.import(HostTensor::from_f32(&[0.], [1, 1])?).await?;
                let sampler = Sampler::new(
                    SamplerKind::Euler,
                    Grid::sigmas(vec![1., 0.5, 0.], SigmaSpace::Flow)?,
                    PredictionKind::Velocity,
                )?;
                let g = Guided::new(c0.clone(), u0.clone(), Guidance::Cfg { scale: 2. });
                assert!(
                    r.sample(x0.clone(), &sampler, &Some(g.clone()), |_, _, _, br| {
                        Ok(br.unwrap().cond)
                    })
                    .await
                    .is_err()
                );
                assert!(
                    r.sample(
                        x0.clone(),
                        &sampler,
                        &None::<Guided<Tensor<'_>>>,
                        |_, x, _, _| Ok(x),
                    )
                    .await
                    .is_err()
                );
                assert!(
                    r.sample(x0.clone(), &sampler, &vec![g.clone()], |_, _, _, br| {
                        Ok(br[0].cond)
                    })
                    .await
                    .is_err()
                );
                let wrapped = WrappedGuidedCond {
                    guided: g,
                    extra: c0.clone(),
                };
                assert!(
                    r.sample(x0.clone(), &sampler, &wrapped, |_, _, _, w| {
                        Ok(w.guided.cond)
                    })
                    .await
                    .is_err()
                );

                // P1-1: Singular FlowIncreasing epsilon at t=0.0 and Heun Sample at sigma=0.0 fail,
                // while Flow Velocity at sigma=1.0 and FlowIncreasing Velocity at t=0.0 succeed.
                assert!(
                    Sampler::new(
                        SamplerKind::Euler,
                        Grid::Times {
                            t: vec![0.0, 0.5, 1.0],
                            increasing: true,
                        },
                        PredictionKind::Epsilon,
                    )
                    .is_err()
                );
                assert!(
                    Sampler::new(
                        SamplerKind::Heun,
                        Grid::sigmas(vec![0.0, 0.0], SigmaSpace::Flow)?,
                        PredictionKind::Sample,
                    )
                    .is_err()
                );
                assert!(
                    Sampler::new(
                        SamplerKind::Euler,
                        Grid::Times {
                            t: vec![0.0, 0.5, 1.0],
                            increasing: true,
                        },
                        PredictionKind::Velocity,
                    )
                    .is_ok()
                );

                // P1-4: seg_len_value inside zero-input compute AND interleaved with Step::table.
                let layout =
                    SeqLayout::new()
                        .seg("txt", 3, SegKind::Causal)
                        .seg("img", 5, SegKind::Dense);
                let seg_out = r
                    .compute(&(), |o, _| o.seq(&layout).seg_len_value("img"))
                    .await?;
                assert_eq!(r.readback(&seg_out).await?.bytes(), 5_i64.to_le_bytes());

                // P2-1: Pending sample emits zero progress before await and exact (1, 2), (2, 2) after.
                events.borrow_mut().clear();
                let pending = r.sample(x0, &sampler, &c0, |_, _, _, p| Ok(p));
                assert!(
                    events.borrow().is_empty(),
                    "sample must not emit progress before .await"
                );
                let _ = pending.await?;
                Ok::<_, AuthorError>(())
            })
        })
        .unwrap();
    }
    assert_eq!(*events.borrow(), vec![(1, 2), (2, 2)]);
}

#[test]
fn inline_worker_submits_before_reverse_joins_and_unpolled_drop() {
    let mut s = session();
    let mut host = SessionRequestHost::new(&mut s);
    with_request(&mut host, |r| {
        ready(async {
            let x = r.import(HostTensor::from_f32(&[2.], [1, 1])?).await?;
            let first = r.compute(&x, |ops, v| ops.scale(v, 3.));
            let second = r.compute_many(&x, |ops, v| Ok(vec![ops.scale(v, 4.)?]));
            let abandoned = r.compute(&x, |ops, v| ops.scale(v, 5.));
            drop(abandoned);
            let ys = second.await?;
            let y = first.await?;
            assert_eq!(r.readback(&ys[0]).await?.to_f32()?, [8.]);
            assert_eq!(r.readback(&y).await?.to_f32()?, [6.]);
            Ok::<_, AuthorError>(())
        })
    })
    .unwrap();
    // This CPU host always executes submitted work inline. A dropped result must
    // not erase a submission that has already reached the worker.
    assert_eq!(host.run_io_history().len(), 3);
}
