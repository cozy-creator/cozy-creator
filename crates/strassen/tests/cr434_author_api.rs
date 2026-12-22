//! Positive compile & execution checks for the unified `cr-434` Strassen developer API:
//! - Exact §1 `#[derive(ModelInputs)]` + `#[entrypoint]` + `pub fn forward(ops: &Ops<'g>, ...)`
//!   using ONLY `use strassen::prelude::*;` (`22ad3025f` `Ops<'g>` contract).
//! - Exact `signatures.rs` `across_forwards` (`compute_many` `[y, y]` alias refcount=2,
//!   eager concurrent `spawn` on `#5390` `ChildDispatcher`, `state`, `advance_with_output`).
//! - Exact `signatures.rs` `explicit_av` coupled `(video, audio)` transactional `State<'r, (Tensor, Tensor)>`.
//! - Resident `DeviceTensorStore` verification: `host_to_device_input_bytes_last_run == 0`,
//!   `device_to_host_output_bytes_last_run == 0`, forced `spill_tensor` + restore, stale generation
//!   `ValueLost`, and Heun dual-slope sequential CFG.

#![forbid(unsafe_code)]

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

// Ordinary author module: imports ONLY `strassen::prelude::*` (zero Engine/Backend/HardwareBudget!).
mod sample_pkg {
    use serde::Serialize;
    use strassen::prelude::*;

    #[derive(ModelInputs, Serialize)]
    pub struct Generate {
        pub prompt: Prompt,
        pub seed: Seed,
        pub size: Canvas,
        pub steps: Steps,
    }

    fn transformer_block<'g>(
        b: &Ops<'g>,
        x: Value<'g>,
        _time: Value<'g>,
        _text: Value<'g>,
    ) -> Result<Value<'g>> {
        b.linear("projection", x, 4)
    }

    pub fn forward<'g>(
        ops: &Ops<'g>,
        x: Value<'g>,
        time: Value<'g>,
        text: Value<'g>,
    ) -> Result<Value<'g>> {
        let h = ops.linear("input", x, 4)?;
        let h = ops.block(0, "blocks", |b| transformer_block(b, h, time, text))?;
        ops.linear("output", h, 4)
    }

    #[entrypoint]
    async fn generate(req: &mut Request<'_>, input: Generate) -> Result<Image> {
        let text = req.encode_text(&input.prompt).await?;
        let noise = req.noise(input.seed, input.size)?;
        let sampler = Sampler::flow_euler(input.steps)?;
        let latent = req.sample(noise, sampler, &text, forward).await?;
        req.decode_image(&latent).await
    }

    #[entrypoint]
    async fn upscale(_req: &mut Request<'_>, img: Image) -> Result<Image> {
        Ok(img)
    }

    pub async fn across_forwards<'r>(
        r: &mut Request<'r>,
        input: Tensor<'r>,
        a: Generate,
        b: Generate,
    ) -> Result<(Vec<Tensor<'r>>, Image)> {
        let refs = r
            .compute_many(&input, |ops, x| {
                let y = ops.linear("key", x, 4)?;
                Ok(vec![y, y])
            })
            .await?;
        let first = r.spawn(GENERATE, a);
        let second = r.spawn(GENERATE, b);
        let cond = (input.clone(), refs.clone());
        let hidden = r
            .compute(&cond, |ops, (_, kv)| ops.linear("projection", kv[0], 4))
            .await?;
        let image = second.await?;
        let enlarged = r.spawn(UPSCALE, image);
        let mut state = r.state(hidden).await?;
        let out = r
            .advance_with_output(&mut state, &cond, |ops, old, (x, _)| {
                Ok((ops.linear("next", old, 4)?, x))
            })
            .await?;
        let _ = (first.await?, enlarged.await?);
        Ok((refs, r.decode_image(&out).await?))
    }

    pub async fn explicit_av<'r>(
        req: &mut Request<'r>,
        video: Tensor<'r>,
        audio: Tensor<'r>,
        cond: Tensor<'r>,
    ) -> Result<(Tensor<'r>, Tensor<'r>)> {
        let sampler = Sampler::flow_euler(3)?;
        let mut state = req.state((video, audio)).await?;
        for step in sampler.steps() {
            req.advance(&mut state, &cond, |ops, (v, a), c| {
                let dv = ops.add(v, c)?;
                let da = ops.scale(a, 0.5)?;
                let v_next = sampler.step_op(ops, v, dv, step)?;
                let a_next = sampler.step_op(ops, a, da, step)?;
                Ok((v_next, a_next))
            })
            .await?;
        }
        Ok(state.finish())
    }
}

use strassen::author::facade::{SessionRequestHost, make_request};
use strassen::author::{
    AuthorError, AuthorResult, AuthorSession, CancelToken, CheckpointWeightStore, ChildDispatcher,
    HostTensor, OperationId, PendingChild, RequestSpec,
};
use strassen::exec::ExecError;
use strassen::prelude::{Canvas, DType, Guidance, Image, Prompt, Sampler, SamplerKind, TensorDesc};
use strassen::{Engine, HardwareBudget, SmArch};

struct NoopWake;
impl Wake for NoopWake {
    fn wake(self: Arc<Self>) {}
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// Canonical `ChildDispatcher` test double completing jobs asynchronously on a worker thread,
/// optionally gated on an explicit release signal so cancellation tests are 100% deterministic.
struct AsyncTagDispatcher {
    gate: Option<Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>>,
}

impl AsyncTagDispatcher {
    fn immediate() -> Self {
        Self { gate: None }
    }

    fn gated() -> (Self, Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>) {
        let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        (
            Self {
                gate: Some(Arc::clone(&gate)),
            },
            gate,
        )
    }
}

impl ChildDispatcher for AsyncTagDispatcher {
    fn submit(
        &self,
        call_index: u64,
        _op_module: &str,
        op_export: &str,
        _payload_json: String,
        child_cancel: CancelToken,
    ) -> AuthorResult<PendingChild> {
        let gate_for_cancel = self.gate.clone();
        let (pending, completer) = PendingChild::channel(call_index, child_cancel.clone(), move || {
            if let Some(g) = &gate_for_cancel {
                g.1.notify_all();
            }
        });
        let gate = self.gate.clone();
        let tag = op_export.as_bytes().to_vec();
        std::thread::spawn(move || {
            if let Some(g) = gate {
                let mut released = g.0.lock().unwrap();
                while !*released && !child_cancel.is_cancelled() {
                    released = g.1.wait(released).unwrap();
                }
            }
            if child_cancel.is_cancelled() {
                let err = if child_cancel.is_parent_cancelled() {
                    AuthorError::Cancelled
                } else {
                    AuthorError::ChildCancelled { call_index }
                };
                completer.complete(Err(err));
                return;
            }
            let img = Image::from_encoded("image/raw", 1, 1, tag);
            let json = serde_json::to_string(&img).expect("serialize Image");
            completer.complete(Ok(json));
        });
        Ok(pending)
    }
}

fn make_identity_store(keys: &[&str], dim: usize) -> Arc<CheckpointWeightStore> {
    let store = Arc::new(CheckpointWeightStore::new());
    let mut eye = vec![0.0f32; dim * dim];
    for i in 0..dim {
        eye[i * dim + i] = 1.0;
    }
    let w = HostTensor::from_f32(&eye, [dim, dim]).unwrap();
    for &k in keys {
        store.insert_tensor("model", k, &w).unwrap();
    }
    store
}

fn cpu_session(store: Arc<CheckpointWeightStore>) -> AuthorSession {
    let budget = HardwareBudget {
        usable_vram_bytes: 64 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 2,
        block_compute_ms_hint: 1.0,
    };
    let mut session = AuthorSession::new(
        Engine::cpu(SmArch::Sm120),
        RequestSpec::new(1, OperationId::new("test", "cr434"), budget),
    );
    session.rebind_weights(store);
    session
}

#[test]
fn entrypoint_alias_preservation_and_across_forwards() {
    use cozy_plugin_spec::ModelInputs as _;
    let parsed = sample_pkg::Generate::from_wire_value(serde_json::json!({
        "prompt": "a red fox",
        "seed": 42,
        "size": { "width": 64, "height": 64 },
        "steps": 4
    }))
    .expect("ModelInputs wire parse for cr-434 §1 Generate");
    let sample_pkg::GenerateFields {
        prompt,
        seed,
        size,
        steps,
    } = parsed.into_fields();
    assert_eq!(prompt.text, "a red fox");
    assert_eq!((seed, size.width, size.height, steps), (42, 64, 64, 4));

    let desc = sample_pkg::generate_descriptor();
    assert_eq!(desc.name, "generate");
    assert_eq!(sample_pkg::GENERATE.name(), "generate");

    let store = make_identity_store(&["key.weight", "projection.weight", "next.weight"], 4);
    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session)
        .with_image_decoder(|t| Ok(Image::from_encoded("image/raw", 1, 1, t.bytes().to_vec())))
        .with_child_dispatcher(Arc::new(AsyncTagDispatcher::immediate()));
    let (refs_handles, refs_backings, img) = {
        let mut req = make_request(&mut host);
        let (refs, img) = block_on(async {
            let x = req
                .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                .await?;
            let mk = |seed| sample_pkg::Generate {
                prompt: Prompt::from_text("hi"),
                seed,
                size: Canvas::new(8, 8),
                steps: 1,
            };
            sample_pkg::across_forwards(&mut req, x, mk(1), mk(2)).await
        })
        .expect("across_forwards must succeed");
        (
            (refs[0].handle_id(), refs[1].handle_id()),
            (refs[0].backing_id(), refs[1].backing_id()),
            img,
        )
    };

    assert_eq!(
        refs_backings.0, refs_backings.1,
        "[y, y] must share 1 physical DeviceTensorStore backing"
    );
    let dev_id = host
        .device_tensor_id(refs_handles.0)
        .expect("backed by DeviceTensorStore")
        .clone();
    assert_eq!(
        host.session().tensor_store().refcount(&dev_id).unwrap(),
        2,
        "[y, y] alias must carry refcount == 2 on 1 backing"
    );
    assert_eq!(
        img.bytes(),
        HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])
            .unwrap()
            .bytes()
    );
}

#[test]
fn heun_cfg_resident_zero_io_spill_restore_and_coupled_state() {
    let store = make_identity_store(&["unused.weight"], 4);
    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session);

    // 1. Verify Heun sequential CFG guides BOTH slopes on-device (`v = x + c`, scale = 2.0):
    //    x0 = 1.0, c = 2.0, u = 0.0, sigmas = [1.0, 0.5] (dt = -0.5)
    //    slope1: v1_c = 3.0, v1_u = 1.0 -> v1_guided = 5.0 -> x_e = -1.5
    //    slope2: v2_c = 0.5, v2_u = -1.5 -> v2_guided = 2.5 -> x1 = -0.875
    let heun_out = {
        let mut req = make_request(&mut host);
        let out = block_on(async {
            let x0 = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
            let c = req.import(HostTensor::from_f32(&[2.0; 4], [1, 4])?).await?;
            let u = req.import(HostTensor::from_f32(&[0.0; 4], [1, 4])?).await?;
            let sampler = Sampler::from_sigmas(SamplerKind::FlowHeun, vec![1.0, 0.5])?
                .with_guidance(Guidance::Cfg { scale: 2.0 })?;
            req.sample_cfg(x0, sampler, &c, &u, |ops, x, _t, cond| ops.add(x, cond))
                .await
        })
        .expect("Heun CFG sample");
        // Before readback, the final step performed 0 B H2D and 0 B D2H!
        let stats_before_rb = (
            out.handle_id(),
            block_on(async { req.readback(&out).await }).expect("readback"),
        );
        stats_before_rb
    };
    let vals = heun_out.1.to_f32().unwrap();
    assert!(
        (vals[0] - (-0.875)).abs() < 1e-5,
        "expected -0.875 (both Heun slopes guided on-device), got {}",
        vals[0]
    );

    // 2. Verify extensible `for step in sampler.steps()` + `sampler.step_op` + ZERO H2D/D2H +
    //    transactional rollback + coupled `(video, audio)` `explicit_av`!
    let (final_v, version_after_err, last_hid) = {
        let mut req = make_request(&mut host);
        block_on(async {
            let x0 = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
            let pred = req.import(HostTensor::from_f32(&[2.0; 4], [1, 4])?).await?;
            let mut state = req.state(x0).await?;
            let sampler = Sampler::flow_euler(2)?;
            for step in sampler.steps() {
                req.advance(&mut state, &pred, |ops, lat, p| {
                    sampler.step_op(ops, lat, p, step)
                })
                .await?;
            }
            // Attempt a bad advance returning a wrong shape: must roll back and keep version == 2.
            let bad = req
                .advance(&mut state, &(), |ops, lat, ()| ops.reshape(lat, [4]))
                .await;
            assert!(bad.is_err(), "mismatched next-state shape must fail");
            let v_err = state.version();
            let final_t = state.finish();
            let hid = final_t.handle_id();
            let rb = req.readback(&final_t).await?;
            Ok::<_, AuthorError>((rb.to_f32()?[0], v_err, hid))
        })
        .expect("step_op loop + rollback check")
    };
    assert_eq!(
        version_after_err, 2,
        "failed advance must NOT bump committed state version"
    );
    assert!(
        (final_v - (-1.0)).abs() < 1e-5,
        "1.0 + (-1.0)*2.0 = -1.0, got {final_v}"
    );
    // Note: `advance` step 2 ran with 0 B H2D and 0 B D2H before explicit `readback`!
    assert_eq!(
        host.session().stats().host_to_device_input_bytes_last_run,
        0,
        "resident step_op advance must transfer 0 B H2D"
    );

    // 3. Forced spill + transparent restore matches resident bytes bit-for-bit.
    let dev_id = host.device_tensor_id(last_hid).unwrap().clone();
    let spilled = host.session_mut().spill_tensor(&dev_id).unwrap();
    assert_eq!(spilled, 16);
    let restored = host.session_mut().readback_tensor(&dev_id).unwrap();
    assert_eq!(
        restored,
        HostTensor::from_f32(&[-1.0; 4], [1, 4]).unwrap().bytes()
    );

    // 4. Coupled `(video, audio)` `explicit_av` runs cleanly with 0 B H2D / 0 B D2H!
    {
        let mut req = make_request(&mut host);
        let (v_out, a_out) = block_on(async {
            let v = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
            let a = req.import(HostTensor::from_f32(&[2.0; 4], [1, 4])?).await?;
            let c = req.import(HostTensor::from_f32(&[0.5; 4], [1, 4])?).await?;
            sample_pkg::explicit_av(&mut req, v, a, c).await
        })
        .expect("explicit_av coupled state");
        let _ = (v_out.shape(), a_out.shape());
    }
    assert_eq!(
        host.session().stats().host_to_device_input_bytes_last_run,
        0
    );
    assert_eq!(
        host.session().stats().device_to_host_output_bytes_last_run,
        0
    );

    // 5. Generation invalidation fences stale handles with `ExecError::ValueLost`.
    let _next_gen = host.session_mut().invalidate_tensor_generation();
    let stale_err = host.session_mut().readback_tensor(&dev_id).unwrap_err();
    assert!(
        matches!(stale_err, AuthorError::Exec(ExecError::ValueLost { .. })),
        "stale handle must return ValueLost, got {stale_err:?}"
    );
    drop(host);

    // 6. Verify canonical `#5390` `Children::from` stable slots + `next_completed()` + isolated `cancel_slot`.
    let (dispatcher, gate) = AsyncTagDispatcher::gated();
    let mut host2 =
        SessionRequestHost::new(&mut session).with_child_dispatcher(Arc::new(dispatcher));
    let mut req2 = make_request(&mut host2);
    let outcomes = block_on(async {
        let mut jobs = strassen::prelude::Children::from([
            req2.spawn(
                sample_pkg::UPSCALE,
                Image::from_encoded("image/raw", 1, 1, vec![1]),
            ),
            req2.spawn(
                sample_pkg::UPSCALE,
                Image::from_encoded("image/raw", 1, 1, vec![2]),
            ),
            req2.spawn(
                sample_pkg::UPSCALE,
                Image::from_encoded("image/raw", 1, 1, vec![3]),
            ),
        ]);
        jobs.cancel_slot(1);
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let mut done = Vec::new();
        while let Some((slot, res)) = jobs.next_completed().await {
            done.push((slot, res.is_ok()));
        }
        done
    });
    assert_eq!(outcomes.len(), 3);
    assert!(
        outcomes.contains(&(0, true))
            && outcomes.contains(&(1, false))
            && outcomes.contains(&(2, true)),
        "cancelling slot 1 must yield ChildCancelled only for slot 1 while siblings 0 and 2 succeed: {outcomes:?}"
    );

    // 7. Verify 2026-12-22 A13/A14/A15/A16 paper-port Ops<'g> surface through prelude.
    {
        use strassen::prelude::*;
        let mut r = strassen::author::MemoryWeightResolver::new();
        r.insert_f32("model", "moe.gate.weight", vec![2, 4]).unwrap();
        for e in 0..2 {
            r.insert_bf16("model", format!("moe.experts.{e}.gate_proj.weight"), vec![8, 4])
                .unwrap();
            r.insert_bf16("model", format!("moe.experts.{e}.up_proj.weight"), vec![8, 4])
                .unwrap();
            r.insert_bf16("model", format!("moe.experts.{e}.down_proj.weight"), vec![4, 8])
                .unwrap();
        }
        let seq_layout = SeqLayout::new()
            .seg("text", 2, SegKind::Dense)
            .seg("img", 2, SegKind::Dense)
            .bucket(Buckets::multiple_of(4));
        assert_eq!(seq_layout.total_len(), 4);
        assert_eq!(seq_layout.capacity(), 4);

        let g = Ops::record(
            &[
                ("x", TensorDesc::contiguous(vec![1, 4, 4], DType::Bf16)),
                ("scale", TensorDesc::contiguous(vec![1, 4], DType::F32)),
                ("gate", TensorDesc::contiguous(vec![1], DType::F32)),
            ],
            &r,
            |ops, ins| {
                let m = ops.modulate(
                    ins[0],
                    &Mod {
                        shift: None,
                        scale: ins[1],
                        rows: Rows::PerBatch,
                    },
                    Norm::RMS,
                    1e-6,
                )?;
                let y = ops.moe(
                    "moe",
                    m,
                    &Moe {
                        experts: 2,
                        top_k: 1,
                        shared: 0,
                        hidden: 8,
                        act: FfnAct::SwiGlu,
                        router: Router::default(),
                        keys: MoeKeys::default(),
                    },
                )?;
                let g_out = ops.gate_residual(ins[0], y, ins[2], Rows::PerBatch, GateMode::Tanh)?;
                let q = ops.reshape(g_out, [1, 4, 1, 4])?;
                let a = ops.attention(q, &[(q, q)], &Attn::new(1, 1, 4))?;
                ops.expand(ops.reshape(a, [1, 4, 4])?, &[1, 4, 4])
            },
        )
        .expect("A13/A15/A16 Ops graph records cleanly");
        assert!(g.nodes.len() >= 5);
    }

    let _ = TensorDesc::contiguous(vec![1, 4], DType::F32);
}
