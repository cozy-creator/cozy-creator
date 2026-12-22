//! Positive compile & execution checks for the unified `cr-434` / `cr-444` Strassen developer API:
//! - Exact `#[derive(ModelInputs)]` + sealed `#[entrypoint(package, needs, enhance, ranks)]` +
//!   `pub fn forward(ops: &Ops<'g>, ...)` using ONLY `use strassen::prelude::*;`.
//! - Host-sealed `OperationRegistry` registration, `describe`, `evaluate_needs`, `dispatch`, and
//!   `schema_hash` verification (zero public `<name>_invoke` bypass).
//! - Exact `across_forwards` (`compute_many` `[y, y]` alias refcount=2, eager `Pending<'r, T>`,
//!   eager concurrent `spawn` on `#5390` `ChildDispatcher`, `state`, `advance_with_output`).
//! - Exact `explicit_av` coupled `(video, audio)` transactional `State<'r, (Tensor, Tensor)>`.
//! - Resident `DeviceTensorStore` verification: `host_to_device_input_bytes_last_run == 0`,
//!   `device_to_host_output_bytes_last_run == 0`, resident readback, stale generation
//!   `ValueLost`, and Heun dual-slope sequential CFG.
//! - Paper-port API revision coverage: `NoiseSpec`/`NoiseStream` (all 4 `Rng` + `draw_order`),
//!   role-scoped `TextEncode`/`Encoded` with ordered references & swap invalidation, immutable
//!   `Image`/`Video`/`Audio`/`Text`/`TensorArtifact` handles + `TensorSpace`, `TilePlan` +
//!   `req.tile_map` (`Accum::F64`), `preview_available()` refusal, `Pending::reusable()` lineage,
//!   `config`/`tokenizer`/`tokenize`/`has_role`/`adapter_set`/`slot_with`/`weight_desc`,
//!   single `CancelToken` ancestry on `RequestSpec::child()`, and `Child::events()` / `ChildCancelled`.

#![forbid(unsafe_code)]

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

// Ordinary author module: imports ONLY `strassen::prelude::*` (zero Engine/Backend/HardwareBudget
// or DispatchToken!).
mod sample_pkg {
    use serde::{Deserialize, Serialize};
    use strassen::prelude::*;

    pub const VIDEO_LATENT_SPACE: TensorSpace =
        TensorSpace::new("sample-pkg/video-latent@1", DType::F32, 2);

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct DitSlotConfig {
        pub hidden_dim: usize,
        pub shift: f32,
    }

    #[derive(ModelInputs, Serialize)]
    pub struct Generate {
        pub prompt: Prompt,
        pub seed: Seed,
        pub size: Canvas,
        pub steps: Steps,
        #[cozy(default)]
        pub loras: Loras,
    }

    fn generate_needs(i: &Generate) -> Result<Needs> {
        Ok(Needs::new()
            .role("dit")
            .role("text_encoder")
            .optional("control")
            .adapter(
                "dit",
                AdapterUse::Package {
                    slot: "edit_lora",
                    strength: 1.0,
                }
                .when(!i.prompt.references.is_empty()),
            )
            .adapter("dit", AdapterUse::Caller(i.loras.clone())))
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

    #[entrypoint(package = "sample-pkg")]
    async fn enhance_prompt(_req: &mut Request<'_>, raw: String) -> Result<String> {
        Ok(format!("enhanced: {raw}"))
    }

    #[entrypoint(
        package = "sample-pkg",
        needs = generate_needs,
        enhance = ENHANCE_PROMPT,
        ranks = [1, 2]
    )]
    async fn generate(req: &mut Request<'_>, input: Generate) -> Result<Image> {
        let cfg: DitSlotConfig = req.config("dit")?;
        let text = req
            .encode_text(
                "text_encoder",
                &TextEncode::chat(input.prompt.effective()).with_images(&input.prompt.references),
            )
            .await?;
        let noise_spec = NoiseSpec::torch_cpu(input.seed, vec![1, cfg.hidden_dim], DType::F32);
        let noise = req.noise(&noise_spec)?;
        let sampler = Sampler::flow_euler(input.steps)?;
        let latent = req.sample(noise, sampler, &text.hidden, forward).await?;
        let pixels = req
            .compute(&latent, |ops, z| ops.reshape(z, [1, 3, 1, 1]))
            .await?;
        req.image(&pixels, &ImageEncode::png()).await
    }

    #[entrypoint(package = "sample-pkg")]
    async fn echo_num(_req: &mut Request<'_>, n: u32) -> Result<u32> {
        Ok(n + 1)
    }

    #[entrypoint(package = "sample-pkg")]
    async fn upscale(_req: &mut Request<'_>, img: Image) -> Result<Image> {
        Ok(img)
    }

    pub async fn across_forwards<'r>(
        r: &mut Request<'r>,
        input: Tensor<'r>,
        a: Generate,
        b: Generate,
    ) -> Result<(Vec<Tensor<'r>>, TensorArtifact)> {
        let refs = r
            .compute_many(&input, |ops, x| {
                let y = ops.linear("key", x, 4)?;
                Ok(vec![y, y])
            })
            .reusable()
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
        let exported = r.export(&out, &VIDEO_LATENT_SPACE).await?;
        Ok((refs, exported))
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

use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{
    Artifact, ArtifactStore, AuthorError, AuthorResult, AuthorSession, CancelToken,
    CheckpointWeightStore, ChildDispatcher, ChildEvent, EncodedHostOutput, HostTensor, OperationId,
    OperationOutputKind, OperationRegistry, PendingChild, RequestSpec, TextEncoderRole, TextMeta,
};
use strassen::exec::ExecError;
use strassen::prelude::{
    Accum, AudioSpec, Canvas, Children, DType, Guidance, HostImage, Image, ImageEncode, Loras,
    NoiseKey, NoiseSpec, NoiseStream, Operation, PixelSpec, Prompt, RationalFps, Region, Rng,
    Sampler, SamplerKind, TensorDesc, TensorSpace, TextEncode, Tile, TilePlan, TokenizeOpts,
    VideoSpec, Window,
};
use strassen::tokenizer::Tokenizer;
use strassen::{Engine, HardwareBudget, SmArch};

struct ThreadWake(Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::park();
    }
}

struct StubTextRole;

impl TextEncoderRole for StubTextRole {
    fn backend_id(&self) -> &str {
        "stub-text-role"
    }

    fn encode(
        &self,
        role: &str,
        spec: &TextEncode<'_>,
        artifacts: &ArtifactStore,
    ) -> AuthorResult<EncodedHostOutput> {
        let mut sig = 1.0_f32;
        for (idx, img) in spec.images.iter().enumerate() {
            let host = artifacts.resolve_image(img)?;
            sig += ((idx + 1) as f32) * (f32::from(host.bytes()[0]) + 1.0);
        }
        Ok(EncodedHostOutput {
            hidden: HostTensor::from_f32(&[sig, 2.0, 3.0, 4.0], [1, 4])?,
            layers: vec![HostTensor::from_f32(&[0.5, 0.5, 0.5, 0.5], [1, 4])?],
            mask: Some(HostTensor::from_raw(
                TensorDesc::contiguous(vec![1, 2], DType::U8),
                vec![1, 1],
            )?),
            pooled: Some(HostTensor::from_f32(&[0.25, 0.75], [1, 2])?),
            meta: TextMeta {
                token_count: 2,
                effective_prompt: spec.text.to_owned(),
                image_spans: Vec::new(),
                kinds: Vec::new(),
                image_pad_mask: None,
                reference_digests: spec.reference_digests(),
                conditioning_digest: spec.conditioning_digest(role, self.backend_id()),
                backend_id: self.backend_id().to_owned(),
            },
        })
    }
}

/// Canonical `ChildDispatcher` test double completing jobs asynchronously on a worker thread,
/// optionally gated on an explicit release signal so cancellation tests are 100% deterministic.
struct AsyncTagDispatcher {
    gate: Option<Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>>,
    artifacts: Arc<std::sync::Mutex<ArtifactStore>>,
}

impl AsyncTagDispatcher {
    fn immediate(artifacts: Arc<std::sync::Mutex<ArtifactStore>>) -> Self {
        Self {
            gate: None,
            artifacts,
        }
    }

    fn gated(
        artifacts: Arc<std::sync::Mutex<ArtifactStore>>,
    ) -> (Self, Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>) {
        let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        (
            Self {
                gate: Some(Arc::clone(&gate)),
                artifacts,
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
        let (pending, completer) =
            PendingChild::channel(call_index, child_cancel.clone(), move || {
                if let Some(g) = &gate_for_cancel {
                    g.1.notify_all();
                }
            });
        let gate = self.gate.clone();
        let artifacts = Arc::clone(&self.artifacts);
        let export_name = op_export.to_owned();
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
            completer.push_event(ChildEvent::Progress {
                step: 1,
                total: 2,
                message: format!("starting {export_name}"),
            });
            let img = artifacts
                .lock()
                .unwrap()
                .register_image_rgb8(1, 1, vec![7, 8, 9])
                .expect("stage child output handle");
            let json = serde_json::to_string(&img).expect("serialize Image handle");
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
fn sealed_entrypoint_registry_describe_needs_and_dispatch() {
    use cozy_plugin_spec::ModelInputs as _;
    let parsed = sample_pkg::Generate::from_wire_value(serde_json::json!({
        "prompt": "a red fox",
        "seed": 42,
        "size": { "width": 64, "height": 64 },
        "steps": 4
    }))
    .expect("ModelInputs wire parse for Generate");
    let sample_pkg::GenerateFields {
        prompt,
        seed,
        size,
        steps,
        loras,
    } = parsed.into_fields();
    assert_eq!(prompt.effective(), "a red fox");
    assert_eq!((seed, size.width, size.height, steps), (42, 64, 64, 4));
    assert!(loras.is_empty());

    // Real schema-derived descriptor (zero type_name placeholders!).
    let desc = sample_pkg::generate_descriptor();
    assert_eq!(desc.package, "sample-pkg");
    assert_eq!(desc.name, "generate");
    assert_eq!(desc.output_kind, OperationOutputKind::Image);
    assert_eq!(desc.ranks, &[1, 2]);
    assert_eq!(desc.enhance, Some(sample_pkg::ENHANCE_PROMPT.id()));
    assert!(desc.has_needs);
    assert_ne!(desc.schema_hash, 0);
    assert_eq!(desc.schema_hash, sample_pkg::GENERATE.schema_hash());
    assert!(
        desc.media_roles.iter().any(|r| r.field == "prompt"),
        "Prompt field must be classified by trait into media_roles"
    );

    // Unified OperationRegistry: one registration feeds BOTH describe() AND sealed dispatch().
    let mut reg = OperationRegistry::new();
    reg.register(&sample_pkg::GENERATE_REGISTRATION).unwrap();
    reg.register(&sample_pkg::ECHO_NUM_REGISTRATION).unwrap();
    reg.register(&sample_pkg::ENHANCE_PROMPT_REGISTRATION)
        .unwrap();
    assert!(reg.register(&sample_pkg::ECHO_NUM_REGISTRATION).is_err());

    let doc = reg.describe_document_json();
    assert_eq!(doc["format"], "cozy.describe/1");
    assert_eq!(doc["packages"].as_array().unwrap().len(), 1);
    assert_eq!(
        doc["packages"][0]["interface"]["functions"]
            .as_array()
            .unwrap()
            .len(),
        3
    );

    // Evaluate declared `needs` before Ready: no references -> no edit_lora!
    let needs_no_ref = reg
        .evaluate_needs(
            "sample-pkg",
            "generate",
            serde_json::json!({
                "prompt": "plain text",
                "seed": 1,
                "size": { "width": 64, "height": 64 },
                "steps": 4
            }),
        )
        .unwrap()
        .expect("generate has needs");
    assert_eq!(needs_no_ref.roles().len(), 3);
    assert_eq!(needs_no_ref.adapters_for_role("dit").len(), 1);

    // Sealed dispatch via DispatchToken inside OperationRegistry!
    let store = make_identity_store(&["key.weight"], 4);
    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session);
    let echoed = with_request(&mut host, |req| {
        block_on(reg.dispatch_typed(sample_pkg::ECHO_NUM, req, 41u32))
    })
    .expect("sealed dispatch must execute echo_num");
    assert_eq!(echoed, 42);

    // Forged Operation with wrong schema_hash is rejected loudly!
    let wrong_hash_op: Operation<u32, u32> =
        Operation::__from_entrypoint("sample-pkg", "echo_num", 0xdead_beef);
    let err = reg.validate_operation(wrong_hash_op).unwrap_err();
    assert!(matches!(err, AuthorError::SchemaMismatch { .. }));
}

#[test]
fn entrypoint_alias_preservation_and_across_forwards() {
    let store = make_identity_store(&["key.weight", "projection.weight", "next.weight"], 4);
    let mut session = cpu_session(store);
    let artifacts = Arc::new(std::sync::Mutex::new(ArtifactStore::new()));
    let mut host = SessionRequestHost::new(&mut session)
        .with_artifact_store(Arc::clone(&artifacts))
        .with_child_dispatcher(Arc::new(AsyncTagDispatcher::immediate(Arc::clone(
            &artifacts,
        ))));

    let exported = with_request(&mut host, |req| {
        block_on(async {
            let x = req
                .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                .await?;
            let mk = |seed| sample_pkg::Generate {
                prompt: Prompt::from_text("hi"),
                seed,
                size: Canvas::new(8, 8),
                steps: 1,
                loras: Loras::empty(),
            };
            let (_refs, exported) = sample_pkg::across_forwards(req, x, mk(1), mk(2)).await?;
            // Re-import the exported TensorArtifact checking exact TensorSpace match!
            let reimported = req
                .import_artifact(&exported, &sample_pkg::VIDEO_LATENT_SPACE)
                .await?;
            let rb = req.readback(&reimported).await?;
            assert_eq!(rb.to_f32()?, vec![1.0, 2.0, 3.0, 4.0]);

            // Wrong TensorSpace tag must be refused loudly!
            const WRONG_SPACE: TensorSpace = TensorSpace::new("other/space@1", DType::F32, 2);
            assert!(req.import_artifact(&exported, &WRONG_SPACE).await.is_err());

            Ok::<_, AuthorError>(exported)
        })
    })
    .expect("across_forwards must succeed");

    // Verify exported artifact handle serializes compactly (no raw bytes in JSON!).
    assert!(Artifact::artifact_id(&exported).starts_with("tensor-"));
    let json = serde_json::to_string(&exported).unwrap();
    assert!(json.contains("sample-pkg/video-latent@1"));
    assert!(json.len() < 512);

    // Check `[y, y]` alias backing refcount == 2 directly via host telemetry!
    with_request(&mut host, |req| {
        block_on(async {
            let x = req
                .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?)
                .await?;
            let _refs = req
                .compute_many(&x, |ops, v| {
                    let y = ops.linear("key", v, 4)?;
                    Ok(vec![y, y])
                })
                .await?;
            Ok::<_, AuthorError>(())
        })
    })
    .unwrap();
    let backings = host.last_graph_output_backings();
    assert_eq!(backings.len(), 2);
    assert_eq!(
        backings[0].0, backings[1].0,
        "[y, y] must share 1 physical DeviceTensorStore backing"
    );
    assert_eq!(
        host.session()
            .tensor_store()
            .refcount(&backings[0].1)
            .unwrap(),
        2,
        "[y, y] alias must carry refcount == 2 on 1 backing"
    );
}

#[test]
fn heun_cfg_resident_zero_io_spill_restore_and_coupled_state() {
    let store = make_identity_store(&["unused.weight"], 4);
    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session);

    // 1. Verify Heun sequential CFG guides BOTH slopes on-device (`v = x + c`, scale = 2.0).
    let heun_rb = with_request(&mut host, |req| {
        block_on(async {
            let x0 = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
            let c = req.import(HostTensor::from_f32(&[2.0; 4], [1, 4])?).await?;
            let u = req.import(HostTensor::from_f32(&[0.0; 4], [1, 4])?).await?;
            let sampler = Sampler::from_sigmas(SamplerKind::FlowHeun, vec![1.0, 0.5])?
                .with_guidance(Guidance::Cfg { scale: 2.0 })?;
            let out = req
                .sample_cfg(x0, sampler, &c, &u, |ops, x, _t, cond| ops.add(x, cond))
                .await?;
            req.readback(&out).await
        })
    })
    .expect("Heun CFG sample");
    let vals = heun_rb.to_f32().unwrap();
    assert!(
        (vals[0] - (-0.875)).abs() < 1e-5,
        "expected -0.875 (both Heun slopes guided on-device), got {}",
        vals[0]
    );

    // 2. Verify extensible `for step in sampler.steps()` + `sampler.step_op` + ZERO H2D/D2H +
    //    transactional rollback + `.reusable()` lineage refusal on mutable State output!
    let (final_v, version_after_err) = with_request(&mut host, |req| {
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
            let bad = req
                .advance(&mut state, &(), |ops, lat, ()| ops.reshape(lat, [4]))
                .await;
            assert!(bad.is_err(), "mismatched next-state shape must fail");
            let v_err = state.version();
            let final_t = state.finish();
            // Mutable State output lacks pure cross-request lineage -> `.reusable()` fails cleanly!
            let reuse_err = req
                .compute(&final_t, |ops, v| ops.scale(v, 1.0))
                .reusable()
                .await
                .unwrap_err();
            assert!(matches!(reuse_err, AuthorError::MissingLineage { .. }));

            let rb = req.readback(&final_t).await?;
            Ok::<_, AuthorError>((rb.to_f32()?[0], v_err))
        })
    })
    .expect("step_op loop + rollback check");
    assert_eq!(version_after_err, 2);
    assert!((final_v - (-1.0)).abs() < 1e-5);
    assert_eq!(
        host.session().stats().host_to_device_input_bytes_last_run,
        0
    );

    // 3. Resident readback matches expected bytes bit-for-bit without host spill.
    let dev_id = host.last_graph_output_backings()[0].1.clone();
    let restored = host.session_mut().readback_tensor(&dev_id).unwrap();
    assert_eq!(
        restored,
        HostTensor::from_f32(&[-1.0; 4], [1, 4]).unwrap().bytes()
    );

    // 4. Coupled `(video, audio)` `explicit_av` runs cleanly with 0 B H2D / 0 B D2H!
    with_request(&mut host, |req| {
        block_on(async {
            let v = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
            let a = req.import(HostTensor::from_f32(&[2.0; 4], [1, 4])?).await?;
            let c = req.import(HostTensor::from_f32(&[0.5; 4], [1, 4])?).await?;
            let (v_out, a_out) = sample_pkg::explicit_av(req, v, a, c).await?;
            let _ = (v_out.shape(), a_out.shape());
            Ok::<_, AuthorError>(())
        })
    })
    .expect("explicit_av coupled state");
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
    assert!(matches!(
        stale_err,
        AuthorError::Exec(ExecError::ValueLost { .. })
    ));
    drop(host);

    // 6. Verify `Children::from(Vec)` + `Child::events()` + isolated `cancel_slot` yielding `ChildCancelled`.
    let artifacts = Arc::new(std::sync::Mutex::new(ArtifactStore::new()));
    let (dispatcher, gate) = AsyncTagDispatcher::gated(Arc::clone(&artifacts));
    let mut host2 = SessionRequestHost::new(&mut session)
        .with_artifact_store(Arc::clone(&artifacts))
        .with_child_dispatcher(Arc::new(dispatcher));
    let handles: Vec<Image> = {
        let mut s = artifacts.lock().unwrap();
        [1u8, 2, 3]
            .into_iter()
            .map(|v| s.register_image_rgb8(1, 1, vec![v, v, v]).unwrap())
            .collect()
    };
    let outcomes = with_request(&mut host2, |req2| {
        block_on(async {
            let c0 = req2.spawn(sample_pkg::UPSCALE, handles[0].clone());
            let mut c0_events = c0.events();
            let c1 = req2.spawn(sample_pkg::UPSCALE, handles[1].clone());
            let c2 = req2.spawn(sample_pkg::UPSCALE, handles[2].clone());
            let mut jobs = Children::from(vec![c0, c1, c2]);
            jobs.cancel_slot(1);
            *gate.0.lock().unwrap() = true;
            gate.1.notify_all();
            let mut done = Vec::new();
            while let Some((slot, res)) = jobs.next_completed().await {
                done.push((slot, res));
            }
            let first_evt = c0_events.next().await;
            assert!(matches!(first_evt, Some(ChildEvent::Progress { .. })));
            done
        })
    });
    assert_eq!(outcomes.len(), 3);
    assert!(outcomes.iter().any(|(slot, r)| *slot == 0 && r.is_ok()));
    assert!(outcomes.iter().any(|(slot, r)| *slot == 2 && r.is_ok()));
    assert!(
        outcomes.iter().any(|(slot, r)| {
            *slot == 1 && matches!(r, Err(AuthorError::ChildCancelled { .. }))
        })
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
}

#[test]
fn noise_streams_tile_map_media_handles_config_roles_and_request_spec_cancel() {
    let store = make_identity_store(&["proj.weight"], 4);
    let mut eye = vec![0.0_f32; 16];
    for i in 0..4 {
        eye[i * 4 + i] = 1.0;
    }
    store
        .insert_f32("dit", "proj.weight", [4, 4], &eye)
        .unwrap();
    let mut session = cpu_session(store);
    let tok = Tokenizer::from_whitespace_vocab(&["a", "red", "fox"]);
    let cfg = sample_pkg::DitSlotConfig {
        hidden_dim: 4,
        shift: 3.0,
    };
    let mut host = SessionRequestHost::new(&mut session)
        .with_text_role("text_encoder", StubTextRole)
        .with_slot_config("dit", &cfg)
        .unwrap()
        .with_tokenizer("clip", tok)
        .with_role_adapters("dit", ["ic_lora", "edit_lora"]);

    let (img_a, img_b) = {
        let mut s = host.artifact_store().lock().unwrap();
        let a = s.register_image_rgb8(2, 2, vec![10u8; 12]).unwrap();
        let b = s.register_image_rgb8(2, 2, vec![200u8; 12]).unwrap();
        (a, b)
    };

    with_request(&mut host, |req| {
        block_on(async {
            // A8/A9: config, tokenizer, tokenize, has_role, adapter_set, weight_desc, slot_with!
            assert!(req.has_role("dit"));
            assert!(!req.has_role("control"));
            assert_eq!(req.config::<sample_pkg::DitSlotConfig>("dit")?, cfg);
            let ids = req.tokenize("clip", "a red fox", &TokenizeOpts::default())?;
            assert_eq!(ids.dtype(), DType::I64);
            assert_eq!(ids.shape(), &[1, 3]);
            let subset = req.adapter_set("dit", &["ic_lora"])?;
            assert_eq!(subset.names(), &["ic_lora"]);
            assert!(req.adapter_set("dit", &["missing_lora"]).is_err());

            // A4: all 4 declared Rng variants + NoiseStream + draw_order permutation!
            for rng in [
                Rng::TorchCpu,
                Rng::Philox4x32,
                Rng::SplitMix64BoxMuller,
                Rng::Xorshift128Plus,
            ] {
                let mut stream = NoiseStream::new(rng, 123, 0);
                let s1 = stream.next(&[1, 4], DType::F32);
                let s2 = stream.next(&[1, 4], DType::F32);
                assert_eq!(s1.key.offset, 0);
                assert_eq!(s2.key.offset, 4);
                let t1 = req.noise(&s1)?;
                let t2 = req.noise(&s2)?;
                let rb = req.readback_many(&[&t1, &t2]).await?;
                assert_ne!(rb[0].to_f32()?, rb[1].to_f32()?);
            }
            let perm_spec = NoiseSpec::new(
                Rng::Philox4x32,
                NoiseKey::new(7, 1, 0),
                vec![2, 3],
                DType::F32,
            )
            .with_draw_order(vec![1, 0]);
            let perm_t = req.noise(&perm_spec)?;
            assert_eq!(perm_t.shape(), &[2, 3]);

            // A10: role-scoped TextEncode + ordered reference swap invalidation!
            let ab = [img_a.clone(), img_b.clone()];
            let ba = [img_b.clone(), img_a.clone()];
            let e_ab = req
                .encode_text("text_encoder", &TextEncode::chat("hi").with_images(&ab))
                .reusable()
                .await?;
            let e_ba = req
                .encode_text("text_encoder", &TextEncode::chat("hi").with_images(&ba))
                .await?;
            assert!(e_ab.mask.is_some() && e_ab.pooled.is_some());
            assert_ne!(e_ab.meta.reference_digests, e_ba.meta.reference_digests);
            assert_ne!(e_ab.meta.conditioning_digest, e_ba.meta.conditioning_digest);
            assert!(
                req.encode_text("missing_role", &TextEncode::raw("x"))
                    .await
                    .is_err()
            );

            // A11: open_image, import_image, image_from_host, video_writer, open_video, audio, text!
            let opened = req.open_image(&img_a).await?;
            assert_eq!(opened.size(), [2, 2]);
            let px_t = req
                .import_image(&img_a, &PixelSpec::nchw_f32_zero_one())
                .await?;
            assert_eq!(px_t.shape(), &[1, 3, 2, 2]);
            let staged_img = req
                .image_from_host(
                    HostImage::from_rgb8(2, 2, vec![50u8; 12])?,
                    &ImageEncode::png(),
                )
                .await?;
            assert_eq!(staged_img.size(), [2, 2]);

            let wave = req
                .import(HostTensor::from_f32(&[0.1; 16], [1, 16])?)
                .await?;
            let audio_art = req.audio(&wave, &AudioSpec::wav(16_000, 1)).await?;
            let mut vw = req.video_writer(&VideoSpec::mp4(2, 2, RationalFps::new(24, 1)))?;
            vw.audio(audio_art)?;
            req.video_append(&mut vw, &px_t)?;
            let video_art = vw.finish().await?;
            let vr = req.open_video(&video_art).await?;
            assert_eq!(vr.len(), 1);
            assert!(vr.audio().is_some());

            let txt_art = req.text("hello world".into())?;
            assert_eq!(txt_art.char_len(), 11);

            // Preview unavailable refuses explicitly (never silent Ok).
            assert!(!req.preview_available());
            assert!(matches!(
                req.preview(&staged_img),
                Err(AuthorError::Unsupported { .. })
            ));

            // A12: deterministic TilePlan + req.tile_map with Accum::F64!
            let full = req
                .import(HostTensor::from_f32(&[2.0; 16], [1, 1, 4, 4])?)
                .await?;
            let plan = TilePlan::new(
                "2x2_overlap",
                vec![
                    Tile::new(
                        Region::rect_2d(0, 0, 3, 4),
                        Region::rect_2d(0, 0, 3, 4),
                        Window::Ramp,
                    ),
                    Tile::new(
                        Region::rect_2d(1, 0, 3, 4),
                        Region::rect_2d(1, 0, 3, 4),
                        Window::Ramp,
                    ),
                ],
                Accum::F64,
            );
            let tiled = req
                .tile_map(&full, &plan, |ops, tile| ops.scale(tile, 3.0))
                .await?;
            let tiled_vals = req.readback(&tiled).await?.to_f32()?;
            assert!(tiled_vals.iter().all(|&v| (v - 6.0).abs() < 1e-5));

            // Verify ops.weight_desc and ops.slot_with inside compute!
            let z = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
            let y = req
                .compute(&z, |ops, v| {
                    assert_eq!(
                        ops.weight_desc("proj.weight").map(|d| d.shape),
                        Some(vec![4, 4])
                    );
                    let scoped = ops.slot_with("dit", &subset)?;
                    assert_eq!(
                        scoped.active_adapter_subset(),
                        Some(&["ic_lora".to_owned()][..])
                    );
                    ops.linear("proj", v, 4)
                })
                .await?;
            assert_eq!(req.readback(&y).await?.to_f32()?, vec![1.0; 4]);

            Ok::<_, AuthorError>(())
        })
    })
    .expect("full paper-port surface test");

    // R-A S14: Single CancelToken ancestry on RequestSpec::child()!
    let budget = HardwareBudget {
        usable_vram_bytes: 32 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let parent = RequestSpec::new(1, OperationId::new("p", "run"), budget);
    let child = parent.child(2, OperationId::new("c", "run"));
    child.cancel();
    assert!(child.is_cancelled());
    assert!(
        !parent.is_cancelled(),
        "child cancel must NOT cancel parent"
    );
    let child2 = parent.child(3, OperationId::new("c", "run2"));
    parent.cancel();
    assert!(parent.is_cancelled());
    assert!(
        child2.is_cancelled(),
        "parent cancel MUST propagate to child"
    );
}
