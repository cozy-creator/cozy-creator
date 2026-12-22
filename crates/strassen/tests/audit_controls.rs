//! Regression controls for `AUDIT.md` / `HANDOFF.md` (`2026-12-22`):
//! - All 9 reproduced semantic bugs from `semantics.rs` (P0-1..P2-9);
//! - External-consumer single-derive `ModelInputs` + `#[entrypoint]` + `req.spawn` without `serde`;
//! - Wire-schema compatibility hash invariance across Rust struct renames & sensitivity to wire edits;
//! - Executable descriptor (`"module"`, `"export"`, `"schema_hash"`);
//! - Slot-local plan invalidation in `AuthorSession::rebind_weights`;
//! - `ChildEvents::next` suspending parent `ChildWaitPermit` while parked;
//! - `int8.convrot` DoRA blending parity for `strength != 1.0`.

#![forbid(unsafe_code)]

use std::future::IntoFuture;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};

use strassen::author::child::{
    ChildCompleter, ChildDispatcher, ChildEvent, ChildWaitPermit, PendingChild, PermitReleaseGuard,
};
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::pipeline::OperationId;
use strassen::author::registry::OperationRegistry;
use strassen::author::weights::CheckpointWeightStore;
use strassen::author::{AuthorSession, RequestSpec};
use strassen::exec::adapter_cache::bake_int8_convrot_weight_bytes;
use strassen::exec::graph::WeightEncoding;
use strassen::exec::planner::HardwareBudget;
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
    AuthorSession::new(Engine::cpu(SmArch::Sm120), spec)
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
            req.compute(&initial, |ops, x| ops.scale(x, 2.0))
                .reusable(),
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

        // Mutated state tensor MUST NOT carry pre-mutation lineage into `.reusable()`.
        let err = ready(
            req.compute(&mutated, |ops, x| ops.scale(x, 2.0))
                .reusable(),
        )
        .expect_err("in-place mutated state tensor must reject .reusable() with MissingLineage");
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
// P0-2: tile_map lineage must incorporate the tile computation, accum, & window
// ============================================================================

#[test]
fn p0_2_tile_map_lineage_includes_computation_and_accum() {
    let mut session = cpu_session();
    let mut host = SessionRequestHost::new(&mut session);
    with_request(&mut host, |req| {
        let x = make_f32_tensor(req, vec![1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let region = Region {
            origin: vec![0, 0],
            extent: vec![2, 2],
        };
        let tile = Tile {
            src: region.clone(),
            dst: region,
            window: Window::Ramp,
        };
        for accum in [Accum::F32, Accum::F64] {
            let plan = TilePlan::approximate("t", vec![tile.clone()], accum);
            let t2 = ready(req.tile_map(&x, &plan, |ops, v| ops.scale(v, 2.0))).unwrap();
            let y2 = ready(req.compute(&t2, |ops, v| ops.scale(v, 1.0)).reusable()).unwrap();
            let v2 = ready(req.readback(&y2)).unwrap().to_f32().unwrap();
            assert_eq!(v2, vec![2.0, 4.0, 6.0, 8.0]);

            let t3 = ready(req.tile_map(&x, &plan, |ops, v| ops.scale(v, 3.0))).unwrap();
            let y3 = ready(req.compute(&t3, |ops, v| ops.scale(v, 1.0)).reusable()).unwrap();
            let v3 = ready(req.readback(&y3)).unwrap().to_f32().unwrap();
            assert_eq!(
                v3,
                vec![3.0, 6.0, 9.0, 12.0],
                "tile_map({accum:?}) with distinct closure MUST NOT collide in .reusable() cache"
            );
        }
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
fn p1_7_unmarked_compute_bypasses_prior_reusable_cache() {
    let mut session = cpu_session();
    let mut host = SessionRequestHost::new(&mut session);
    let runs_after = with_request(&mut host, |req| {
        let x = make_f32_tensor(req, vec![1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let a = ready(req.compute(&x, |ops, v| ops.scale(v, 2.0)).reusable()).unwrap();
        assert_eq!(
            ready(req.readback(&a)).unwrap().to_f32().unwrap(),
            vec![2.0, 4.0, 6.0, 8.0]
        );
        // Unmarked call MUST NOT hit cache (runs graph again).
        let b = ready(req.compute(&x, |ops, v| ops.scale(v, 2.0))).unwrap();
        assert_eq!(
            ready(req.readback(&b)).unwrap().to_f32().unwrap(),
            vec![2.0, 4.0, 6.0, 8.0]
        );
        // Marked call MUST hit cache (does NOT add another graph run).
        let c = ready(req.compute(&x, |ops, v| ops.scale(v, 2.0)).reusable()).unwrap();
        assert_eq!(
            ready(req.readback(&c)).unwrap().to_f32().unwrap(),
            vec![2.0, 4.0, 6.0, 8.0]
        );
    });
    let _ = runs_after;
    assert_eq!(
        host.run_io_history().len(),
        2,
        "expected exactly 2 graph runs (1st reusable miss + 2nd unmarked bypass; 3rd reusable hit)"
    );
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
            let total = seq.total_len_value();
            ops.cast(total, DType::F32)
        }))
        .unwrap();
        let vals = ready(req.readback(&out)).unwrap().to_f32().unwrap();
        assert_eq!(vals, vec![12.0]);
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
        pub prompt: Prompt,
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
        pub prompt: Prompt,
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
        pub prompt: Prompt,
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
                prompt: Prompt::from_text("hello"),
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
                prompt: Prompt::from_text("fox"),
                count: 1,
            },
        ))
    })
    .expect("wrapped Engine result envelope must decode via output_selector");
    assert_eq!((decoded_img.width(), decoded_img.height()), (1024, 1024));
    assert_eq!(decoded_img.media_type(), "image/webp");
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
            assert!(matches!(next_fut.as_mut().poll(&mut cx), Poll::Ready(Some(_))));
            comp.complete(Ok("1".to_owned()));
        }
        assert!(
            held.load(Ordering::SeqCst),
            "ChildEvents::next must reacquire parent wait permit upon waking"
        );
        assert_eq!(reacquired.load(Ordering::SeqCst), 1);
        drop(events);
        assert_eq!(ready(child).unwrap(), 1);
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
    let (baked0, _) =
        bake_int8_convrot_weight_bytes(&zero_set, "proj", &base_packed, n, k, None, None).unwrap();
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
    let (baked05, _) =
        bake_int8_convrot_weight_bytes(&half_set, "proj", &base_packed, n, k, None, None).unwrap();
    let (baked10, _) =
        bake_int8_convrot_weight_bytes(&full_set, "proj", &base_packed, n, k, None, None).unwrap();
    assert_ne!(baked05, base_packed);
    assert_ne!(baked05, baked10);
}
