//! Positive compile & execution checks for the unified `cr-434` / `cr-444` Strassen developer API:
//! - Exact `#[derive(ModelInputs)]` + sealed `#[entrypoint(package, needs, enhance, ranks)]` +
//!   `pub fn forward(ops: &Ops<'g>, ...)` using ONLY `use strassen::prelude::*;`.
//! - Host-sealed `OperationRegistry` registration, `describe`, `evaluate_needs`, `dispatch`, and
//!   `schema_hash` verification (zero public `<name>_invoke` bypass).
//! - Exact `across_forwards` (`compute_many` `[y, y]` alias refcount=2, eager `Pending<'r, T>`,
//!   eager concurrent `spawn` on `#5390` `ChildDispatcher`, `state`, `advance_with_output`).
//! - Exact `explicit_av` coupled `(video, audio)` transactional `State<'r, (Tensor, Tensor)>`.
//! - Paper-port API revision coverage (A1–A20):
//!   - 1 `StepInfo` per logical update + `step_op` refusal on `Heun`/`Dpm2m`/`UniPc`/`PiFlow`
//!   - 0 compiles after Ready across 28 shifted steps (Euler, Heun, Dpm2m, UniPc)
//!   - 100% on-device `Cfg`, `CfgZeroStar`, and `Apg` (momentum + norm threshold) with 0 readbacks
//!   - Atomic coupled state rollback (`fail_next_commit_on_slot`) + snapshot preservation
//!   - Constant O(1) live tensors across 1, 2, 30 advances + `#[derive(Bindings)]` + `slice_at` / `write_slice`
//!   - `NoiseSpec`/`NoiseStream` (all 4 `Rng` + `draw_order`), role-scoped `TextEncode`/`Encoded`,
//!     immutable media artifact handles, `TilePlan` + `req.tile_map`, `preview_available()`,
//!     `Pending::reusable()` lineage, `config`/`tokenizer`/`tokenize`/`has_role`/`adapter_set`/`slot_with`/`weight_desc`,
//!     single `CancelToken` ancestry on `RequestSpec::child()`, and `Child::events()` / `ChildCancelled`.

#![forbid(unsafe_code)]

use std::future::{Future, IntoFuture};
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

// Ordinary author module: imports ONLY `strassen::prelude::*` (zero Engine/Backend/HardwareBudget
// or DispatchToken!).
mod sample_pkg {
    use serde::{Deserialize, Serialize};
    use strassen::llm::prelude::*;
    use strassen::prelude::*;

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct DitSlotConfig {
        pub hidden_dim: usize,
        pub shift: f32,
    }

    #[derive(ModelInputs, Serialize)]
    pub struct Generate {
        pub prompt: String,
        #[cozy(default)]
        pub reference: Option<Image>,
        pub seed: Seed,
        pub width: u32,
        pub height: u32,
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
                .when(i.reference.is_some()),
            )
            .adapter("dit", AdapterUse::Caller(i.loras.clone())))
    }

    #[derive(Bindings)]
    pub struct CondRecord<'r> {
        pub text: Tensor<'r>,
        pub scale: f32,
        pub offset: i64,
    }

    #[derive(Bindings)]
    pub struct AvState<'r> {
        pub video: Tensor<'r>,
        pub audio: Tensor<'r>,
    }

    #[derive(Bindings)]
    pub struct ScalarPair {
        pub scale: f32,
        pub offset: i64,
    }

    fn transformer_block<'g>(
        b: &Ops<'g>,
        x: Value<'g>,
        _st: &Step<'g>,
        _text: Value<'g>,
    ) -> Result<Value<'g>> {
        b.linear("projection", x, 4)
    }

    pub fn forward<'g>(
        ops: &Ops<'g>,
        x: Value<'g>,
        st: &Step<'g>,
        text: Value<'g>,
    ) -> Result<Value<'g>> {
        let h = ops.linear("input", x, 4)?;
        let h = ops.block(0, "blocks", |b| transformer_block(b, h, st, text))?;
        ops.linear("output", h, 4)
    }

    #[entrypoint(package = "sample-pkg")]
    async fn enhance_prompt(_req: &mut Request<'_>, raw: String) -> Result<String> {
        Ok(format!("enhanced: {raw}"))
    }

    fn stub_lm_forward<'g>(
        _ops: &Ops<'g>,
        _toks: &Toks<'g>,
        _pos: &Pos<'g>,
        _kv: &mut Kv<'g>,
    ) -> Result<LmOut<'g>> {
        Ok(LmOut {
            logits: None,
            hidden: None,
        })
    }

    pub const STUB_LM: Lm = Lm {
        forward: stub_lm_forward,
        media: None,
        draft: None,
        chat_dialect: None,
    };

    #[entrypoint(
        package = "sample-pkg",
        needs = generate_needs,
        enhance = ENHANCE_PROMPT,
        ranks = [1, 2]
    )]
    async fn generate(req: &mut Request<'_>, input: Generate) -> Result<Image> {
        let cfg: DitSlotConfig = req.config("dit")?;
        let media: Vec<Media> = input.reference.into_iter().map(Media::Image).collect();
        let text = req
            .encode_text(
                "text_encoder",
                &TextEncode::chat(&STUB_LM, &input.prompt).with_media(&media),
            )
            .await?;
        let noise_spec = NoiseSpec::torch_cpu(input.seed, vec![1, cfg.hidden_dim], DType::F32);
        let noise = req.noise(&noise_spec)?;
        let grid = Grid::flow_match_shifted(input.steps as usize, f64::from(cfg.shift))?;
        let sampler = Sampler::new(SamplerKind::Euler, grid, PredictionKind::Velocity)?;
        let latent = req.sample(noise, &sampler, &text.hidden, forward).await?;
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
    ) -> Result<(Vec<Tensor<'r>>, Image)> {
        let refs = r
            .reusable()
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
        let px = r
            .compute(&out, |ops, z| {
                let flat = ops.reshape(z, [1, 4])?;
                let rgb = ops.slice(flat, 1, 0, 3)?;
                ops.reshape(rgb, [1, 3, 1, 1])
            })
            .await?;
        let exported = r.image(&px, &ImageEncode::png()).await?;
        Ok((refs, exported))
    }

    pub async fn explicit_av<'r>(
        req: &mut Request<'r>,
        video: Tensor<'r>,
        audio: Tensor<'r>,
        cond: Tensor<'r>,
    ) -> Result<(Tensor<'r>, Tensor<'r>)> {
        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::flow_match_shifted(3, 1.0)?,
            PredictionKind::Velocity,
        )?;
        let mut state = req.state((video, audio)).await?;
        for step in sampler.steps() {
            req.advance(&mut state, &(step, cond.clone()), |ops, (v, a), (st, c)| {
                let dv = ops.add(v, c)?;
                let da = ops.scale(a, 0.5)?;
                let (v_next, _) = sampler.step_op(ops, &st, v, Prediction::Velocity(dv), &[])?;
                let (a_next, _) = sampler.step_op(ops, &st, a, Prediction::Velocity(da), &[])?;
                Ok((v_next, a_next))
            })
            .await?;
        }
        Ok(state.finish())
    }
}

use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::sampler::{ApgState, apply_guidance_f32, step_dpm_2m_f32, step_unipc_f32};
use strassen::author::{
    Artifact, ArtifactStore, AuthorError, AuthorResult, AuthorSession, CancelToken,
    CheckpointWeightStore, ChildDispatcher, ChildEvent, Dpm2mState, EncodedHostOutput, HostTensor,
    OperationId, OperationOutputKind, OperationRegistry, PendingChild, RequestSpec, StagedVideo,
    TextEncoderRole, TextMeta, UniPcState, UnpackedVideo, checked_max_abs_diff_f32,
};
use strassen::exec::ExecError;
use strassen::prelude::{
    Attn, Bias, Children, DType, EncodedVideoOutput, Grid, Guidance, Guided, HostImage, HostMedia,
    Image, ImageEncode, Index, Interval, Layout, Loras, Media, NoiseKey, NoiseSpec, NoiseStream,
    Operation, Prediction, PredictionKind, Preds, RationalFps, Region, Rng, Sampler, SamplerKind,
    SegKind, SeqLayout, SigmaSpace, TensorDesc, TextEncode, Tile, TilePlan, TimeEmbed,
    TokenizeOpts, Truncation, VideoSpec, Window,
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
        for (idx, item) in spec.media.iter().enumerate() {
            if let Media::Image(img) = item {
                let host = artifacts.resolve_image(img)?;
                sig += ((idx + 1) as f32) * (f32::from(host.bytes()[0]) + 1.0);
            }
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
    // Give cache tests fixed credit even on hosts whose global memory budget is zero.
    session
        .backend_mut()
        .set_host_ram_tier_budget(varena::PinnedHostBudget::with_limit(1 << 20));
    session
}

#[test]
fn sealed_entrypoint_registry_describe_needs_and_dispatch() {
    use cozy_plugin_spec::ModelInputs as _;
    let parsed = sample_pkg::Generate::from_wire_value(serde_json::json!({
        "prompt": "a red fox",
        "seed": 42,
        "width": 64,
        "height": 64,
        "steps": 4
    }))
    .expect("ModelInputs wire parse for Generate");
    let sample_pkg::GenerateFields {
        prompt,
        reference,
        seed,
        width,
        height,
        steps,
        loras,
    } = parsed.into_fields();
    assert_eq!(prompt, "a red fox");
    assert!(reference.is_none());
    assert_eq!((seed, width, height, steps), (42, 64, 64, 4));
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
        desc.media_roles.iter().any(|r| r.field == "reference"),
        "Image field must be classified by trait into media_roles"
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

    // Evaluate declared `needs` before Ready: no reference -> no edit_lora!
    let needs_no_ref = reg
        .evaluate_needs(
            "sample-pkg",
            "generate",
            serde_json::json!({
                "prompt": "plain text",
                "seed": 1,
                "width": 64,
                "height": 64,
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
    let tok = host.dispatch_token();
    let echoed = with_request(&mut host, |req| {
        block_on(reg.dispatch_typed(&tok, sample_pkg::ECHO_NUM, req, 41u32))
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
                .import(HostTensor::from_f32(&[1.0, 0.0, -1.0, 0.5], [1, 4])?)
                .await?;
            let mk = |seed| sample_pkg::Generate {
                prompt: "hi".into(),
                reference: None,
                seed,
                width: 8,
                height: 8,
                steps: 1,
                loras: Loras::empty(),
            };
            let (_refs, exported) = sample_pkg::across_forwards(req, x, mk(1), mk(2)).await?;
            let reopened = req.open_image(&exported).await?;
            assert_eq!(reopened.size(), [1, 1]);
            assert_eq!(reopened.to_rgb8()?, vec![255, 128, 0]);

            Ok::<_, AuthorError>(exported)
        })
    })
    .expect("across_forwards must succeed");

    // Verify exported artifact handle serializes compactly (no raw bytes in JSON!).
    assert!(Artifact::artifact_id(&exported).starts_with("img-"));
    let json = serde_json::to_string(&exported).unwrap();
    assert!(json.contains("content_digest"));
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

    // 1. Verify Heun joint CFG guides BOTH slopes on-device (`v = x + c`, scale = 2.0):
    //    x0 = 1.0, c = 2.0, u = 0.0, sigmas = [1.0, 0.5] (dt = -0.5)
    //    slope1: v1_c = 3.0, v1_u = 1.0 -> v1_guided = 5.0 -> x_e = -1.5
    //    slope2: v2_c = 0.5, v2_u = -1.5 -> v2_guided = 2.5 -> x1 = -0.875
    let heun_rb = with_request(&mut host, |req| {
        block_on(async {
            let x0 = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
            let c = req.import(HostTensor::from_f32(&[2.0; 4], [1, 4])?).await?;
            let u = req.import(HostTensor::from_f32(&[0.0; 4], [1, 4])?).await?;
            let sampler = Sampler::new(
                SamplerKind::Heun,
                Grid::sigmas(vec![1.0, 0.5], SigmaSpace::Flow)?,
                PredictionKind::Velocity,
            )?;
            let guided = Guided::new(c, u, Guidance::Cfg { scale: 2.0 });
            let out = req
                .sample(x0, &sampler, &guided, |ops, x, _st, br| {
                    Ok(Preds::joint(ops.add(x, br.cond)?, ops.add(x, br.uncond)?))
                })
                .await?;
            req.readback(&out).await
        })
    })
    .expect("Heun joint CFG sample");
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
            let sampler = Sampler::new(
                SamplerKind::Euler,
                Grid::flow_match_shifted(2, 1.0)?,
                PredictionKind::Velocity,
            )?;
            for step in sampler.steps() {
                req.advance(&mut state, &(step, pred.clone()), |ops, lat, (st, p)| {
                    let (next, _) = sampler.step_op(ops, &st, lat, Prediction::Velocity(p), &[])?;
                    Ok(next)
                })
                .await?;
            }
            let bad = req
                .advance(&mut state, &(), |ops, lat, ()| ops.reshape(lat, [4]))
                .await;
            assert!(bad.is_err(), "mismatched next-state shape must fail");
            let v_err = state.version();
            let final_t = state.finish();
            // Mutable State output lacks pure cross-request lineage -> `.reusable()` refuses
            // BEFORE executing any graph (zero wasted GPU compute, `AUDIT.md` P1-7).
            let reuse_err = req
                .reusable()
                .compute(&final_t, |ops, v| ops.scale(v, 1.0))
                .await
                .unwrap_err();
            assert!(matches!(reuse_err, AuthorError::MissingLineage { .. }));

            // A dropped tentative compute output is reclaimed on the next host call (`readback`),
            // leaving its device backing `ValueLost` after drop.
            let tentative = req.compute(&final_t, |ops, v| ops.scale(v, 1.0)).await?;
            drop(tentative);

            let rb = req.readback(&final_t).await?;
            Ok::<_, AuthorError>((rb.to_f32()?[0], v_err))
        })
    })
    .expect("step_op loop + rollback check");
    assert_eq!(
        version_after_err, 2,
        "failed advance must NOT bump committed state version"
    );
    assert!(
        (final_v - (-1.0)).abs() < 1e-5,
        "1.0 + (-1.0)*2.0 = -1.0, got {final_v}"
    );
    assert_eq!(
        host.session().stats().host_to_device_input_bytes_last_run,
        0
    );

    // 3. Rolled-back tentative output from `reuse_err` was released on drop, AND direct
    //    device-resident readback of a REAL computed output (never a trivial import-then-readback,
    //    `GEMINI-NEXT-7` §1) matches the exact computed value bit-for-bit!
    let aborted_id = host.last_graph_output_backings()[0].1.clone();
    assert!(matches!(
        host.session_mut().readback_tensor(&aborted_id),
        Err(AuthorError::Exec(ExecError::ValueLost { .. }))
    ));
    with_request(&mut host, |req| {
        block_on(async {
            let x = req
                .import(HostTensor::from_f32(&[1.0, -2.0, 3.0, -4.0], [1, 4])?)
                .await?;
            let _computed = req
                .compute(&x, |ops, v| {
                    let doubled = ops.scale(v, 2.0)?;
                    ops.add(doubled, v)
                })
                .await?;
            Ok::<_, AuthorError>(())
        })
    })
    .expect("computed device-resident output");
    let dev_id = host.last_graph_output_backings()[0].1.clone();
    host.session_mut().retain_tensor(&dev_id).unwrap();
    let expected = HostTensor::from_f32(&[3.0, -6.0, 9.0, -12.0], [1, 4]).unwrap();
    let restored = host.session_mut().readback_tensor(&dev_id).unwrap();
    assert_eq!(restored, expected.bytes());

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
            let first_evt = c0_events.next().await.expect("child events next");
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
        r.insert_f32("model", "moe.gate.weight", vec![2, 4])
            .unwrap();
        for e in 0..2 {
            r.insert_bf16(
                "model",
                format!("moe.experts.{e}.gate_proj.weight"),
                vec![8, 4],
            )
            .unwrap();
            r.insert_bf16(
                "model",
                format!("moe.experts.{e}.up_proj.weight"),
                vec![8, 4],
            )
            .unwrap();
            r.insert_bf16(
                "model",
                format!("moe.experts.{e}.down_proj.weight"),
                vec![4, 8],
            )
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
            assert_eq!(ids.ids().len(), 3);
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
            let ab = [Media::Image(img_a.clone()), Media::Image(img_b.clone())];
            let ba = [Media::Image(img_b.clone()), Media::Image(img_a.clone())];
            let e_ab = req
                .reusable()
                .encode_text(
                    "text_encoder",
                    &TextEncode::chat(&sample_pkg::STUB_LM, "hi").with_media(&ab),
                )
                .await?;
            let e_ba = req
                .encode_text(
                    "text_encoder",
                    &TextEncode::chat(&sample_pkg::STUB_LM, "hi").with_media(&ba),
                )
                .await?;
            assert!(e_ab.mask.is_some() && e_ab.pooled.is_some());
            assert_ne!(e_ab.meta.reference_digests, e_ba.meta.reference_digests);
            assert_ne!(e_ab.meta.conditioning_digest, e_ba.meta.conditioning_digest);
            assert!(
                req.encode_text("missing_role", &TextEncode::raw(&sample_pkg::STUB_LM, "x"))
                    .await
                    .is_err()
            );

            // A11: open_image, image_from_host, stage_host_image, stage_media, emit_encoded_video!
            let opened = req.open_image(&img_a).await?;
            assert_eq!(opened.size(), [2, 2]);
            let staged_img = req
                .image_from_host(
                    HostImage::from_rgb8(2, 2, vec![50u8; 12])?,
                    &ImageEncode::png(),
                )
                .await?;
            assert_eq!(staged_img.size(), [2, 2]);

            let raw_ref = req.stage_host_image(HostImage::from_rgb8(2, 2, vec![75u8; 12])?)?;
            assert_eq!(raw_ref.size(), [2, 2]);
            assert_eq!(req.open_image(&raw_ref).await?.to_rgb8()?, vec![75u8; 12]);

            let aud_media = req.stage_media(HostMedia::AudioPlaceholder {
                sample_rate: 16_000,
                channels: 1,
            })?;
            assert!(
                matches!(aud_media, Media::Audio(ref a) if a.sample_rate() == 16_000 && a.channels() == 1)
            );
            let vid_media = req.stage_media(HostMedia::VideoRgb8 {
                width: 2,
                height: 2,
                source_fps: RationalFps::new(24, 1),
                sample_fps: 2.0,
                frames: vec![vec![1u8; 12], vec![2u8; 12]],
                frame_times: vec![0.0, 0.5],
                has_audio: false,
            })?;
            assert!(
                matches!(vid_media, Media::Video { ref video, .. } if video.frame_count() == 2)
            );

            let video_art = req.emit_encoded_video(EncodedVideoOutput {
                bytes: vec![0u8; 32],
                media_type: "video/mp4".into(),
                width: 2,
                height: 2,
                fps: RationalFps::new(24, 1),
                frame_count: 1,
                has_audio: true,
                video_meta: std::collections::BTreeMap::new(),
                output_meta: std::collections::BTreeMap::new(),
                model_override: None,
                sidecars: Vec::new(),
            })?;
            assert_eq!((video_art.frame_count(), video_art.has_audio()), (1, true));

            // Preview unavailable refuses explicitly (never silent Ok).
            assert!(!req.preview_available());
            assert!(matches!(
                req.preview(&staged_img),
                Err(AuthorError::Unsupported { .. })
            ));

            // A12: deterministic TilePlan + req.tile_map!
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

#[test]
fn t3_zero_per_step_compiles_across_28_shifted_steps_and_multistep_parity() {
    let store = Arc::new(CheckpointWeightStore::new());
    let grid = Grid::flow_match_shifted(28, 3.0).unwrap();

    // Euler: 1 plan compile for ALL 28 distinct shifted dt values -> 27 cache hits!
    {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        let sampler =
            Sampler::new(SamplerKind::Euler, grid.clone(), PredictionKind::Velocity).unwrap();
        let out = with_request(&mut host, |req| {
            block_on(async {
                let x0 = req.import(HostTensor::from_f32(&[2.0; 4], [1, 4])?).await?;
                let c = req.import(HostTensor::from_f32(&[0.5; 4], [1, 4])?).await?;
                let y = req
                    .sample(x0, &sampler, &c, |ops, x, _st, cond| ops.add(x, cond))
                    .await?;
                req.readback(&y).await
            })
        })
        .unwrap();
        assert_eq!(host.session().plan_cache_misses(), 1);
        assert_eq!(host.session().plan_cache_hits(), 27);
        assert!(out.to_f32().unwrap().iter().all(|v| v.is_finite()));
    }

    // Heun: 1 compile for steps 0..26 + 1 compile for terminal Euler step 27 = 2 compiles total!
    {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        let sampler =
            Sampler::new(SamplerKind::Heun, grid.clone(), PredictionKind::Velocity).unwrap();
        with_request(&mut host, |req| {
            block_on(async {
                let x0 = req.import(HostTensor::from_f32(&[2.0; 4], [1, 4])?).await?;
                let c = req.import(HostTensor::from_f32(&[0.5; 4], [1, 4])?).await?;
                let _ = req
                    .sample(x0, &sampler, &c, |ops, x, _st, cond| ops.add(x, cond))
                    .await?;
                Ok::<_, AuthorError>(())
            })
        })
        .unwrap();
        assert_eq!(host.session().plan_cache_misses(), 2);
        assert_eq!(host.session().plan_cache_hits(), 26);
    }

    // DPM-2M & UniPC: 1 compile for ALL 28 steps AND exact parity vs host FP32 oracle!
    for (kind, is_dpm) in [
        (SamplerKind::Dpm2m, true),
        (
            SamplerKind::UniPc {
                order: 2,
                bh2: true,
            },
            false,
        ),
    ] {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        let sampler = Sampler::new(
            kind,
            Grid::flow_match_shifted(6, 2.5).unwrap(),
            PredictionKind::Velocity,
        )
        .unwrap();
        let got = with_request(&mut host, |req| {
            block_on(async {
                let x0 = req
                    .import(HostTensor::from_f32(&[1.0, -2.0, 0.5, 3.0], [1, 4])?)
                    .await?;
                let c = req
                    .import(HostTensor::from_f32(&[0.2, 0.4, -0.3, 0.1], [1, 4])?)
                    .await?;
                let y = req
                    .sample(x0, &sampler, &c, |ops, x, _st, cond| ops.add(x, cond))
                    .await?;
                req.readback(&y).await
            })
        })
        .unwrap()
        .to_f32()
        .unwrap();
        assert_eq!(
            host.session().plan_cache_misses(),
            1,
            "{kind:?} must compile ONCE across all 6 shifted steps"
        );
        assert_eq!(host.session().plan_cache_hits(), 5);

        let mut ref_lat = vec![1.0_f32, -2.0, 0.5, 3.0];
        let c_ref = [0.2_f32, 0.4, -0.3, 0.1];
        let mut dpm_st = Dpm2mState::default();
        let mut unipc_st = UniPcState::new(2).unwrap();
        for step in sampler.steps() {
            let pred: Vec<f32> = ref_lat.iter().zip(&c_ref).map(|(&x, &c)| x + c).collect();
            if is_dpm {
                step_dpm_2m_f32(&mut ref_lat, &pred, step, &mut dpm_st).unwrap();
            } else {
                step_unipc_f32(&mut ref_lat, &pred, step, &mut unipc_st).unwrap();
            }
        }
        for (&a, &b) in got.iter().zip(&ref_lat) {
            assert!(
                (a - b).abs() < 1e-4,
                "{kind:?} device {a} != host oracle {b}"
            );
        }
    }

    // Truncation preserves `schedule_index`.
    let base = Sampler::new(
        SamplerKind::Euler,
        Grid::flow_match_shifted(10, 1.0).unwrap(),
        PredictionKind::Velocity,
    )
    .unwrap();
    let trunc = base.truncated(Truncation::DiffusersFloor(0.4)).unwrap();
    assert_eq!(trunc.num_steps(), 4);
    let sched_indices: Vec<usize> = trunc.steps().map(|s| s.schedule_index()).collect();
    assert_eq!(sched_indices, vec![6, 7, 8, 9]);
}

#[test]
fn t3_on_device_cfg_zero_star_and_apg_zero_readback_and_transfer_accounting() {
    let store = Arc::new(CheckpointWeightStore::new());
    let grid = Grid::flow_match_shifted(5, 2.0).unwrap();

    for (name, guidance, interval) in [
        (
            "CfgZeroStar",
            Guidance::CfgZeroStar {
                scale: 3.5,
                zero_init_steps: 1,
            },
            Interval::Always,
        ),
        (
            "Apg+momentum+norm",
            Guidance::Apg {
                scale: 4.5,
                momentum: 0.5,
                norm_threshold: 2.0,
            },
            Interval::Steps(1..4),
        ),
    ] {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        let sampler =
            Sampler::new(SamplerKind::Euler, grid.clone(), PredictionKind::Velocity).unwrap();
        let got = with_request(&mut host, |req| {
            let x0 = block_on(
                req.import(HostTensor::from_f32(&[1.0, -0.5, 2.0, 0.25], [1, 4]).unwrap()),
            )
            .unwrap();
            let c =
                block_on(req.import(HostTensor::from_f32(&[0.8, 1.2, -0.4, 0.6], [1, 4]).unwrap()))
                    .unwrap();
            let u = block_on(
                req.import(HostTensor::from_f32(&[-0.3, 0.2, 0.7, -0.5], [1, 4]).unwrap()),
            )
            .unwrap();
            let guided = Guided::new(c, u, guidance).with_interval(interval.clone());
            // Run the entire sampling loop without reading back until after sampling finishes!
            let y = block_on(req.sample(x0, &sampler, &guided, |ops, x, st, br| {
                let pc = ops.add(x, br.cond)?;
                if st.guided() {
                    Ok(Preds::joint(pc, ops.add(x, br.uncond)?))
                } else {
                    Ok(Preds::cond_only(pc))
                }
            }))
            .unwrap();
            block_on(req.readback(&y)).unwrap().to_f32().unwrap()
        });
        let totals = host.transfer_totals();
        // Exactly ONE explicit readback at the end (16 bytes, 1 host sync) — ZERO per-step readbacks!
        assert_eq!(
            (totals.readback_bytes, totals.host_sync_count),
            (16, 1),
            "{name} must perform 0 readbacks during sampling (only final 16B readback)"
        );
        assert!(
            totals.import_bytes > 0 && totals.scalar_upload_bytes > 0,
            "RequestTransferTotals must account for all imports and scalar uploads"
        );
        assert!(
            host.session().plan_cache_misses() <= 3,
            "{name} must compile at most 3 distinct cases across 5 steps, got {}",
            host.session().plan_cache_misses()
        );

        // Verify numerical parity vs host FP32 oracle!
        let mut lat = vec![1.0_f32, -0.5, 2.0, 0.25];
        let cv = [0.8_f32, 1.2, -0.4, 0.6];
        let uv = [-0.3_f32, 0.2, 0.7, -0.5];
        let mut apg_st = ApgState::default();
        for step in sampler.steps() {
            let pc: Vec<f32> = lat.iter().zip(&cv).map(|(&x, &c)| x + c).collect();
            let v = if interval.contains(&step) {
                let pu: Vec<f32> = lat.iter().zip(&uv).map(|(&x, &u)| x + u).collect();
                apply_guidance_f32(guidance, &pc, Some(&pu), step.index(), Some(&mut apg_st))
                    .unwrap()
            } else {
                pc
            };
            let dt = step.dt();
            for (x, &vv) in lat.iter_mut().zip(&v) {
                *x += dt * vv;
            }
        }
        for (&a, &b) in got.iter().zip(&lat) {
            assert!((a - b).abs() < 1e-4, "{name} device {a} != host oracle {b}");
        }
    }
}

#[test]
fn t3_atomic_coupled_state_rollback_and_snapshot_preservation() {
    let store = Arc::new(CheckpointWeightStore::new());
    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session);

    // Inject failure on slot 1 of a coupled `(video, audio)` pair!
    host.fail_next_commit_on_slot(1);

    let (snap_vals, retry_v, retry_a) = with_request(&mut host, |req| {
        block_on(async {
            let v0 = req
                .import(HostTensor::from_f32(&[10.0, 20.0], [2])?)
                .await?;
            let a0 = req.import(HostTensor::from_f32(&[1.0, 2.0], [2])?).await?;
            let mut state = req.state((v0, a0)).await?;
            let snap0 = state.snapshot();

            // First attempt fails at slot 1 commit: slot 0 MUST NOT publish!
            let failed = req
                .advance(&mut state, &(), |ops, (v, a), ()| {
                    Ok((ops.scale(v, 2.0)?, ops.scale(a, 3.0)?))
                })
                .await;
            assert!(failed.is_err(), "injected slot-1 failure must error");
            assert_eq!(
                state.version(),
                0,
                "failed coupled advance must keep version 0"
            );

            // Retry must succeed cleanly from original version 0 & original bytes!
            req.advance(&mut state, &(), |ops, (v, a), ()| {
                Ok((ops.scale(v, 2.0)?, ops.scale(a, 3.0)?))
            })
            .await?;
            assert_eq!(state.version(), 1);

            let (vf, af) = state.finish();
            let sv = req.readback(&snap0.0).await?.to_f32()?;
            let rv = req.readback(&vf).await?.to_f32()?;
            let ra = req.readback(&af).await?.to_f32()?;
            Ok::<_, AuthorError>((sv, rv, ra))
        })
    })
    .unwrap();
    assert_eq!(
        snap_vals,
        vec![10.0, 20.0],
        "snapshot v0 must remain intact"
    );
    assert_eq!(
        retry_v,
        vec![20.0, 40.0],
        "retried video must advance once from v0"
    );
    assert_eq!(
        retry_a,
        vec![3.0, 6.0],
        "retried audio must advance once from v0"
    );
}

#[test]
fn t3_no_snapshot_needs_constant_space_across_30_advances() {
    let counts = |n: usize| -> (usize, u64) {
        let store = Arc::new(CheckpointWeightStore::new());
        let mut s = cpu_session(store);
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
        assert_eq!(s.tensor_store().live_tensor_count(), 0);
        observed
    };

    let results = [1, 2, 30].map(counts);
    assert_eq!(
        results,
        [(1, 4), (1, 4), (1, 4)],
        "overwritten versions must be reclaimed immediately (constant O(1) space): {results:?}"
    );
}

#[test]
fn t3_derive_bindings_arity_8_and_write_slice_in_place_undo() {
    let store = Arc::new(CheckpointWeightStore::new());
    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session);

    // 1. `#[derive(Bindings)]` named record + `StateBindings` + 8-tuple binding + `slice_at`!
    let (rec_out, tup8_out) = with_request(&mut host, |req| {
        block_on(async {
            let t = req
                .import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [4])?)
                .await?;
            let cond = sample_pkg::CondRecord {
                text: t.clone(),
                scale: 2.0,
                offset: 1,
            };
            let sliced = req
                .compute(&cond, |ops, c| {
                    let sub = ops.slice_at(c.text, 0, Index::Bound(c.offset), 2)?;
                    ops.scale_by(sub, c.scale)
                })
                .await?;
            let tup8 = (
                t.clone(),
                t.clone(),
                t.clone(),
                t.clone(),
                t.clone(),
                t.clone(),
                t.clone(),
                2.5_f32,
            );
            let sum8 = req
                .compute(&tup8, |ops, (a, b, _, _, _, _, _, s)| {
                    ops.scale_by(ops.add(a, b)?, s)
                })
                .await?;

            // Derived owned `AvState` implements `StateBindings`!
            let av = sample_pkg::AvState {
                video: t.clone(),
                audio: t,
            };
            let mut av_state = req.state(av).await?;
            req.advance(&mut av_state, &(), |ops, s, ()| {
                Ok(sample_pkg::AvStateValues {
                    video: ops.scale(s.video, 2.0)?,
                    audio: ops.scale(s.audio, 3.0)?,
                })
            })
            .await?;
            let _ = av_state.finish();

            // Lifetime-less `#[derive(Bindings)]` record binds pure data scalars cleanly.
            let pair = sample_pkg::ScalarPair {
                scale: 2.0,
                offset: 1,
            };
            let _ = req
                .compute(&(sliced.clone(), pair), |ops, (x, p)| {
                    let s = ops.slice_at(x, 0, Index::Bound(p.offset), 1)?;
                    ops.scale_by(s, p.scale)
                })
                .await?;

            Ok::<_, AuthorError>((
                req.readback(&sliced).await?.to_f32()?,
                req.readback(&sum8).await?.to_f32()?,
            ))
        })
    })
    .unwrap();
    assert_eq!(rec_out, vec![4.0, 6.0]);
    assert_eq!(tup8_out, vec![5.0, 10.0, 15.0, 20.0]);

    // 2. In-place `write_slice` ring update + injected commit failure undo restoration + snapshot COW!
    let fail_injector = host.fail_commit_injector();
    let (after_abort, after_commit, snap_preserved) = with_request(&mut host, |req| {
        let ring0 = block_on(
            req.import(HostTensor::from_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [3, 2]).unwrap()),
        )
        .unwrap();
        let patch =
            block_on(req.import(HostTensor::from_f32(&[99.0, 100.0], [1, 2]).unwrap())).unwrap();
        let mut ring = block_on(req.state(ring0)).unwrap();

        // Arm commit failure on in-place `write_slice` -> undo region must restore `[2.0, 3.0]`!
        *fail_injector.lock().unwrap() = Some(0);
        let failed = block_on(req.advance(
            &mut ring,
            &(1_i64, patch.clone()),
            |ops, r, (pos, u)| ops.write_slice(r, &[(0, Index::Bound(pos))], u),
        ));
        assert!(failed.is_err());
        assert_eq!(ring.version(), 0);
        let after_abort = block_on(req.readback(&ring.snapshot()))
            .unwrap()
            .to_f32()
            .unwrap();

        // Take a snapshot BEFORE advancing -> COW must keep snapshot intact while ring advances!
        let snap = ring.snapshot();
        block_on(req.advance(&mut ring, &(1_i64, patch), |ops, r, (pos, u)| {
            ops.write_slice(r, &[(0, Index::Bound(pos))], u)
        }))
        .unwrap();
        assert_eq!(ring.version(), 1);
        let final_ring = ring.finish();
        let after_commit = block_on(req.readback(&final_ring))
            .unwrap()
            .to_f32()
            .unwrap();
        let snap_preserved = block_on(req.readback(&snap)).unwrap().to_f32().unwrap();
        (after_abort, after_commit, snap_preserved)
    });
    assert_eq!(
        after_abort,
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        "aborted in-place write_slice must restore overwritten slice via undo region"
    );
    assert_eq!(
        after_commit,
        vec![0.0, 1.0, 99.0, 100.0, 4.0, 5.0],
        "committed write_slice must update only row 1"
    );
    assert_eq!(
        snap_preserved,
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        "snapshot taken before write_slice must remain immutable via COW"
    );
}

#[test]
fn coupled_write_slice_state_hazard_declines_in_place_identically_with_and_without_snapshot() {
    // A7: `(write_slice(last, 0, new), write_slice(ring, 0, last))` MUST write the OLD value
    // of `last` into `ring[0]` identically whether or not an external snapshot is held!
    let run = |hold_snapshot: bool| -> (Vec<f32>, Vec<f32>) {
        let store = Arc::new(CheckpointWeightStore::new());
        let mut session = cpu_session(store);
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            block_on(async {
                let last0 = req
                    .import(HostTensor::from_f32(&[10.0, 11.0], [1, 2])?)
                    .await?;
                let ring0 = req
                    .import(HostTensor::from_f32(&[0.0, 0.0, 0.0, 0.0], [2, 2])?)
                    .await?;
                let new_val = req
                    .import(HostTensor::from_f32(&[99.0, 100.0], [1, 2])?)
                    .await?;
                let mut state = req.state((last0, ring0)).await?;
                let _snap = hold_snapshot.then(|| state.snapshot());
                req.advance(&mut state, &new_val, |ops, (last, ring), nv| {
                    let next_last = ops.write_slice(last, &[(0, Index::Const(0))], nv)?;
                    let next_ring = ops.write_slice(ring, &[(0, Index::Const(0))], last)?;
                    Ok((next_last, next_ring))
                })
                .await?;
                let (final_last, final_ring) = state.finish();
                Ok::<_, AuthorError>((
                    req.readback(&final_last).await?.to_f32()?,
                    req.readback(&final_ring).await?.to_f32()?,
                ))
            })
        })
        .unwrap()
    };

    let without_snap = run(false);
    let with_snap = run(true);
    assert_eq!(without_snap.0, vec![99.0, 100.0]);
    assert_eq!(
        without_snap.1,
        vec![10.0, 11.0, 0.0, 0.0],
        "ring[0] must receive the OLD value of last ([10, 11]), NOT the newly overwritten [99, 100]"
    );
    assert_eq!(
        without_snap, with_snap,
        "coupled write_slice result must NEVER depend on whether a snapshot clone is held"
    );
}

#[test]
fn ops_slot_with_applies_only_requested_adapter_subset() {
    // A11: `ops.slot("dit")` applies `[adapter_a, adapter_b]` while
    // `ops.slot_with("dit", &set_only_a)` applies ONLY `adapter_a` (even in the SAME graph!).
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use strassen::author::AdapterOverlay;

    let store = Arc::new(CheckpointWeightStore::new());
    store
        .insert_f32("dit", "proj.weight", [1, 1], &[10.0])
        .unwrap();
    let fmt = LoraFormat::StandardLora;
    let delta_a =
        LoraLayerDelta::new("proj", 1, 1, 1, 1.0, vec![1.0], vec![2.0], None, fmt).unwrap();
    let delta_b =
        LoraLayerDelta::new("proj", 1, 1, 1, 1.0, vec![1.0], vec![5.0], None, fmt).unwrap();
    store
        .push_adapter(
            "adapter_a",
            AdapterOverlay::from_lora_set(Arc::new(LoraSet::empty().with_adapter(
                LoraAdapter::from_layers("adapter_a", fmt, 1.0, vec![delta_a]),
            )))
            .with_slot("dit"),
        )
        .unwrap();
    store
        .push_adapter(
            "adapter_b",
            AdapterOverlay::from_lora_set(Arc::new(LoraSet::empty().with_adapter(
                LoraAdapter::from_layers("adapter_b", fmt, 1.0, vec![delta_b]),
            )))
            .with_slot("dit"),
        )
        .unwrap();

    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session)
        .with_default_slot("dit")
        .with_role_adapters("dit", ["adapter_a", "adapter_b"]);

    let (both_out, only_a_out, combined_out) = with_request(&mut host, |req| {
        block_on(async {
            let x = req.import(HostTensor::from_f32(&[1.0], [1, 1])?).await?;
            let set_only_a = req.adapter_set("dit", &["adapter_a"])?;

            let y_both = req
                .compute(&x, |ops, v| ops.slot("dit")?.linear("proj", v, 1))
                .await?;
            let y_only_a = req
                .compute(&x, |ops, v| {
                    ops.slot_with("dit", &set_only_a)?.linear("proj", v, 1)
                })
                .await?;
            // Both `slot("dit")` and `slot_with("dit", &set_only_a)` inside ONE graph!
            let y_diff = req
                .compute(&x, |ops, v| {
                    let full = ops.slot("dit")?.linear("proj", v, 1)?;
                    let sub = ops.slot_with("dit", &set_only_a)?.linear("proj", v, 1)?;
                    let neg_sub = ops.scale(sub, -1.0)?;
                    ops.add(full, neg_sub)
                })
                .await?;

            Ok::<_, AuthorError>((
                req.readback(&y_both).await?.to_f32()?[0],
                req.readback(&y_only_a).await?.to_f32()?[0],
                req.readback(&y_diff).await?.to_f32()?[0],
            ))
        })
    })
    .unwrap();

    assert_eq!(both_out, 17.0, "slot(dit) must apply base(10)+a(2)+b(5)=17");
    assert_eq!(
        only_a_out, 12.0,
        "slot_with(dit, [adapter_a]) must apply base(10)+a(2)=12"
    );
    assert_eq!(
        combined_out, 5.0,
        "full - subset_a must equal adapter_b's delta (5)"
    );
}

#[test]
fn pending_reusable_caches_identical_inputs_and_invalidates_on_input_or_adapter_change() {
    // A15 / cr-434 Q5: real bounded engine-owned `.reusable()` caching across requests,
    // invalidating on changed input OR changed adapter, while refusing unkeyed mutable state.
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};

    let store = Arc::new(CheckpointWeightStore::new());
    store
        .insert_f32("model", "proj.weight", [1, 1], &[3.0])
        .unwrap();
    let mut session = cpu_session(Arc::clone(&store));

    // Request 1: cold compute with `.reusable()` executes the graph (prepare_count == 1).
    let out1 = {
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[4.0], [1, 1])?).await?;
                let y = req
                    .reusable()
                    .compute(&x, |ops, v| ops.linear("proj", v, 1))
                    .await?;
                req.readback(&y).await
            })
        })
        .unwrap()
        .to_f32()
        .unwrap()
    };
    assert_eq!(out1, vec![12.0]);
    assert_eq!(session.backend().stats().prepare_count, 1);
    assert_eq!(session.reusable_cache_entries(), 1);
    assert_eq!(session.reusable_cache_hits(), 0);
    assert_eq!(session.tensor_store().live_tensor_count(), 0);

    // Request 2: identical input + same graph + same weights -> REAL cache HIT (prepare_count stays 1!).
    let out2 = {
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[4.0], [1, 1])?).await?;
                let y = req
                    .reusable()
                    .compute(&x, |ops, v| ops.linear("proj", v, 1))
                    .await?;
                req.readback(&y).await
            })
        })
        .unwrap()
        .to_f32()
        .unwrap()
    };
    assert_eq!(out2, vec![12.0]);
    assert_eq!(
        session.backend().stats().prepare_count,
        1,
        "reusable cache hit must NOT re-execute the graph"
    );
    assert_eq!(session.reusable_cache_hits(), 1);

    // Request 3: changed input [5.0] -> cache MISS, executes graph and returns 15.0.
    let out3 = {
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[5.0], [1, 1])?).await?;
                let y = req
                    .reusable()
                    .compute(&x, |ops, v| ops.linear("proj", v, 1))
                    .await?;
                req.readback(&y).await
            })
        })
        .unwrap()
        .to_f32()
        .unwrap()
    };
    assert_eq!(out3, vec![15.0]);
    assert_eq!(session.backend().stats().prepare_count, 2);

    // Request 4: adapter change on `store` invalidates cache even for original input [4.0]!
    let fmt = LoraFormat::StandardLora;
    let delta = LoraLayerDelta::new("proj", 1, 1, 1, 1.0, vec![1.0], vec![2.0], None, fmt).unwrap();
    session
        .set_adapters(Arc::new(LoraSet::empty().with_adapter(
            LoraAdapter::from_layers("plus_two", fmt, 1.0, vec![delta]),
        )))
        .unwrap();
    let out4 = {
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[4.0], [1, 1])?).await?;
                let y = req
                    .reusable()
                    .compute(&x, |ops, v| ops.linear("proj", v, 1))
                    .await?;
                req.readback(&y).await
            })
        })
        .unwrap()
        .to_f32()
        .unwrap()
    };
    assert_eq!(
        out4,
        vec![20.0],
        "adapter change must invalidate reusable cache (4.0 * (3.0 + 2.0) = 20.0)"
    );
    assert_eq!(session.backend().stats().prepare_count, 3);
}

fn make_test_vp_alphas_cumprod(num_train_steps: usize) -> Vec<f32> {
    let b0 = 0.00085_f64.sqrt();
    let b1 = 0.012_f64.sqrt();
    let mut prod = 1.0_f64;
    let mut out = Vec::with_capacity(num_train_steps);
    for i in 0..num_train_steps {
        let frac = if num_train_steps <= 1 {
            0.0
        } else {
            (i as f64) / ((num_train_steps - 1) as f64)
        };
        let beta = (b0 + frac * (b1 - b0)).powi(2);
        prod *= 1.0 - beta;
        out.push(prod as f32);
    }
    out
}

#[test]
fn a5_advance_loop_vp_timestep_table_noise_guided_and_zero_recompiles() {
    let store = Arc::new(CheckpointWeightStore::new());
    let alphas = make_test_vp_alphas_cumprod(1000);
    let vp_grid = Grid::Vp {
        alphas_cumprod: alphas,
        timesteps: vec![999, 749, 499, 249],
    };

    // 1. Bound `StepInfo` in `compute` & `advance` exposes REAL VP `timestep()`, `table()`,
    //    `noise()`, and `guided_in(&interval)` with zero per-step recompiles!
    let run_adv = |seed: u64| -> (Vec<f32>, u64, u64) {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        let sampler = Sampler::new(
            SamplerKind::Ddim { eta: 0.5 },
            vp_grid.clone(),
            PredictionKind::Epsilon,
        )
        .unwrap()
        .with_table("custom_scale", vec![1.0, 2.0, 3.0, 4.0])
        .unwrap()
        .with_noise(NoiseStream::new(Rng::Philox4x32, seed, 0));
        let interval = Interval::Steps(1..3);
        let guidance = Guidance::Cfg { scale: 2.0 };

        let out = with_request(&mut host, |req| {
            block_on(async {
                // Verify `st.timestep()` binds 999.0 (NOT raw sigma ~14.61!) and `st.table()` works!
                let one = req.import(HostTensor::from_f32(&[1.0], [1])?).await?;
                let step0 = sampler.steps().next().unwrap();
                let ts_t = req
                    .compute(&(one.clone(), step0.clone()), |ops, (o, st)| {
                        ops.scale_by(o, st.timestep())
                    })
                    .await?;
                let ts_val = req.readback(&ts_t).await?.to_f32()?[0];
                assert!(
                    (ts_val - 999.0).abs() < 1e-4,
                    "VP Step::timestep() must bind 999.0, got {ts_val}"
                );
                let tbl_t = req
                    .compute(&(one.clone(), step0.clone()), |ops, (o, st)| {
                        ops.scale_by(o, st.table("custom_scale")?)
                    })
                    .await?;
                assert_eq!(req.readback(&tbl_t).await?.to_f32()?[0], 1.0);
                assert!(matches!(
                    req.compute(&(one, step0), |ops, (o, st)| {
                        ops.scale_by(o, st.table("missing_table")?)
                    })
                    .await,
                    Err(AuthorError::InvalidOp { .. })
                ));

                let x0 = req
                    .import(HostTensor::from_f32(&[1.0, -0.5, 0.25, 2.0], [1, 4])?)
                    .await?;
                let c = req
                    .import(HostTensor::from_f32(&[0.1, 0.2, -0.1, 0.3], [1, 4])?)
                    .await?;
                let u = req
                    .import(HostTensor::from_f32(&[-0.1, 0.0, 0.1, -0.2], [1, 4])?)
                    .await?;
                let mut state = req.state(x0).await?;
                for step in sampler.steps() {
                    let step = step.guided_in(&interval);
                    req.advance(
                        &mut state,
                        &(step, c.clone(), u.clone()),
                        |ops, x, (st, c_v, u_v)| {
                            let sc = st.table("custom_scale")?;
                            let ts = st.timestep();
                            let ts_term = ops.scale_by(c_v, ts)?;
                            let pred_c =
                                ops.add(ops.scale_by(x, sc)?, ops.scale(ts_term, 1e-4)?)?;
                            let eps = if st.guided() {
                                let pred_u = ops.add(x, u_v)?;
                                guidance
                                    .apply_op(ops, &st, Preds::joint(pred_c, pred_u), None)?
                                    .0
                            } else {
                                pred_c
                            };
                            let (next_x, _) =
                                sampler.step_op(ops, &st, x, Prediction::Epsilon(eps), &[])?;
                            Ok(next_x)
                        },
                    )
                    .await?;
                }
                let final_x = state.finish();
                req.readback(&final_x).await?.to_f32()
            })
        })
        .unwrap();
        // 2 compiles for compute checks (timestep + custom_scale) + 2 compiles for
        // unguided/guided advance branches = 4 misses, 2 cache hits across 4 steps!
        (
            out,
            host.session().plan_cache_misses(),
            host.session().plan_cache_hits(),
        )
    };

    let (run_a, misses_a, hits_a) = run_adv(777);
    let (run_b, _, _) = run_adv(777);
    let (run_c, _, _) = run_adv(888);
    assert_eq!(
        run_a, run_b,
        "identical NoiseStream seed must be bit-exact in advance"
    );
    assert_ne!(
        run_a, run_c,
        "distinct NoiseStream seeds must produce distinct stochastic trajectories"
    );
    assert!(
        misses_a <= 4 && hits_a >= 2,
        "advance loop with VP timestep + table + noise + guided must reuse plans (misses={misses_a}, hits={hits_a})"
    );

    // 2. Explicit `advance` loop with `Dpm2m` (non-Euler!) compiles ONLY ONCE across 6 steps!
    {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        let sampler = Sampler::new(
            SamplerKind::Dpm2m,
            Grid::karras(6, 0.03, 14.6146, 7.0).unwrap(),
            PredictionKind::Epsilon,
        )
        .unwrap();
        let got = with_request(&mut host, |req| {
            block_on(async {
                let x0_true = [1.5_f32, -2.0, 0.5, 3.0];
                let eps_true = [0.4_f32, -0.6, 0.8, -0.2];
                let s0 = sampler.sigmas()[0];
                let init: Vec<f32> = x0_true
                    .iter()
                    .zip(&eps_true)
                    .map(|(&a, &e)| a + s0 * e)
                    .collect();
                let x_init = req.import(HostTensor::from_f32(&init, [1, 4])?).await?;
                let eps_t = req.import(HostTensor::from_f32(&eps_true, [1, 4])?).await?;
                let hist = sampler.history(req, &x_init)?;
                let mut state = req.state((x_init, hist)).await?;
                for step in sampler.steps() {
                    req.advance(
                        &mut state,
                        &(step, eps_t.clone()),
                        |ops, (x, h), (st, e)| {
                            sampler.integrate_op(ops, &st, x, &h, |_, _| Ok(Prediction::Epsilon(e)))
                        },
                    )
                    .await?;
                }
                let (final_x, _) = state.finish();
                req.readback(&final_x).await?.to_f32()
            })
        })
        .unwrap();
        assert_eq!(
            host.session().plan_cache_misses(),
            1,
            "Dpm2m explicit advance loop must compile ONCE across all 6 Karras steps"
        );
        assert_eq!(host.session().plan_cache_hits(), 5);
        for (i, (&a, &b)) in got.iter().zip(&[1.5_f32, -2.0, 0.5, 3.0]).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "Dpm2m Karras advance [{i}]: got {a} != expected {b}"
            );
        }
    }
}

#[test]
fn a6_and_a10_sample_epsilon_v_sample_karras_vp_increasing_and_noise_refusal() {
    let store = Arc::new(CheckpointWeightStore::new());
    let x0_true = [1.5_f32, -2.0, 0.5, 3.0];
    let eps_true = [0.4_f32, -0.6, 0.8, -0.2];

    // 1. A6 + A10.1: `req.sample` with SDXL-style Karras (sigma up to 14.6146) + `PredictionKind::Epsilon`
    //    across Euler, Heun, Dpm2m, and UniPc!
    let karras = Grid::karras(5, 0.03, 14.6146, 7.0).unwrap();
    for kind in [
        SamplerKind::Euler,
        SamplerKind::Heun,
        SamplerKind::Dpm2m,
        SamplerKind::UniPc {
            order: 2,
            bh2: true,
        },
        SamplerKind::UniPc {
            order: 2,
            bh2: false,
        },
    ] {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        let sampler = Sampler::new(kind, karras.clone(), PredictionKind::Epsilon).unwrap();
        let s0 = sampler.sigmas()[0];
        let init: Vec<f32> = x0_true
            .iter()
            .zip(&eps_true)
            .map(|(&a, &e)| a + s0 * e)
            .collect();
        let got = with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&init, [1, 4])?).await?;
                let e = req.import(HostTensor::from_f32(&eps_true, [1, 4])?).await?;
                let y = req
                    .sample(x, &sampler, &e, |_ops, _cur, _st, ev| Ok(ev))
                    .await?;
                req.readback(&y).await?.to_f32()
            })
        })
        .unwrap();
        for (i, (&a, &b)) in got.iter().zip(&x0_true).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "Karras Epsilon {kind:?} [{i}]: got {a} != {b}"
            );
        }
    }

    // 2. A6 + A10.1: `req.sample` with `Grid::Vp` + `PredictionKind::Epsilon` across Euler, Heun,
    //    Dpm2m, UniPc!
    let alphas = make_test_vp_alphas_cumprod(1000);
    let vp_grid = Grid::Vp {
        alphas_cumprod: alphas.clone(),
        timesteps: vec![999, 749, 499, 249],
    };
    let a0 = f64::from(alphas[999]);
    let vp_init: Vec<f32> = x0_true
        .iter()
        .zip(&eps_true)
        .map(|(&x0, &e)| (a0.sqrt() * f64::from(x0) + (1.0 - a0).sqrt() * f64::from(e)) as f32)
        .collect();
    for kind in [
        SamplerKind::Euler,
        SamplerKind::Heun,
        SamplerKind::Dpm2m,
        SamplerKind::UniPc {
            order: 2,
            bh2: true,
        },
    ] {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        let sampler = Sampler::new(kind, vp_grid.clone(), PredictionKind::Epsilon).unwrap();
        let got = with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&vp_init, [1, 4])?).await?;
                let e = req.import(HostTensor::from_f32(&eps_true, [1, 4])?).await?;
                let y = req
                    .sample(x, &sampler, &e, |_ops, _cur, _st, ev| Ok(ev))
                    .await?;
                req.readback(&y).await?.to_f32()
            })
        })
        .unwrap();
        for (i, (&a, &b)) in got.iter().zip(&x0_true).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "VP Epsilon {kind:?} [{i}]: got {a} != {b}"
            );
        }
    }

    // 3. A6: `req.sample` with `Grid::Vp` + `PredictionKind::V` and Flow + `PredictionKind::Sample`!
    {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        let ts_list = [999usize, 749, 499, 249];
        let v_rows: Vec<f32> = ts_list
            .iter()
            .map(|&ti| {
                let a = f64::from(alphas[ti]);
                (a.sqrt() * 1.0 - (1.0 - a).sqrt() * 2.0) as f32
            })
            .collect();
        let sampler = Sampler::new(SamplerKind::Dpm2m, vp_grid.clone(), PredictionKind::V)
            .unwrap()
            .with_table("gt_v", v_rows)
            .unwrap();
        let init_v = [(a0.sqrt() * 2.0 + (1.0 - a0).sqrt() * 1.0) as f32; 4];
        let got = with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&init_v, [1, 4])?).await?;
                let ones = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
                let y = req
                    .sample(x, &sampler, &ones, |ops, _cur, st, o| {
                        ops.scale_by(o, st.table("gt_v")?)
                    })
                    .await?;
                req.readback(&y).await?.to_f32()
            })
        })
        .unwrap();
        for &a in &got {
            assert!(
                (a - 2.0).abs() < 1e-3,
                "VP V-prediction Dpm2m got {a} != 2.0"
            );
        }
    }

    {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        let sampler = Sampler::new(
            SamplerKind::PiFlow { substeps: 3 },
            Grid::sigmas(vec![0.8, 0.4, 0.0], SigmaSpace::Flow).unwrap(),
            PredictionKind::Sample,
        )
        .unwrap();
        let flow_init: Vec<f32> = x0_true
            .iter()
            .zip(&eps_true)
            .map(|(&x0, &e)| 0.2 * x0 + 0.8 * e)
            .collect();
        let got = with_request(&mut host, |req| {
            block_on(async {
                let x = req
                    .import(HostTensor::from_f32(&flow_init, [1, 4])?)
                    .await?;
                let gt = req.import(HostTensor::from_f32(&x0_true, [1, 4])?).await?;
                let y = req
                    .sample(x, &sampler, &gt, |_ops, _cur, _st, x0v| Ok(x0v))
                    .await?;
                req.readback(&y).await?.to_f32()
            })
        })
        .unwrap();
        for (i, (&a, &b)) in got.iter().zip(&x0_true).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "Flow Sample PiFlow [{i}]: got {a} != {b}"
            );
        }
    }

    // 4. A10.6: `req.sample` on `Grid::Times { t, increasing: true }` with Velocity across
    //    Euler, Heun, Dpm2m, UniPc!
    let inc_grid = Grid::Times {
        t: vec![0.0, 0.25, 0.5, 0.75, 1.0],
        increasing: true,
    };
    let vel_inc: Vec<f32> = x0_true
        .iter()
        .zip(&eps_true)
        .map(|(&x0, &e)| x0 - e)
        .collect();
    for kind in [
        SamplerKind::Euler,
        SamplerKind::Heun,
        SamplerKind::Dpm2m,
        SamplerKind::UniPc {
            order: 2,
            bh2: true,
        },
    ] {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        let sampler = Sampler::new(kind, inc_grid.clone(), PredictionKind::Velocity).unwrap();
        let got = with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&eps_true, [1, 4])?).await?;
                let v = req.import(HostTensor::from_f32(&vel_inc, [1, 4])?).await?;
                let y = req
                    .sample(x, &sampler, &v, |_ops, _cur, _st, vv| Ok(vv))
                    .await?;
                req.readback(&y).await?.to_f32()
            })
        })
        .unwrap();
        for (i, (&a, &b)) in got.iter().zip(&x0_true).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "Increasing Grid::Times {kind:?} [{i}]: got {a} != {b}"
            );
        }
    }

    // 5. A10.2: `req.sample` MUST refuse `EulerAncestral { eta > 0 }` and `Ddim { eta > 0 }`
    //    when `.with_noise(...)` was NOT set (never silently fall back to seed 0!).
    for kind in [
        SamplerKind::EulerAncestral { eta: 1.0 },
        SamplerKind::Ddim { eta: 0.5 },
    ] {
        let mut session = cpu_session(Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session);
        let sampler = Sampler::new(
            kind,
            Grid::flow_match_shifted(4, 1.0).unwrap(),
            PredictionKind::Velocity,
        )
        .unwrap();
        let err = with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
                let v = req.import(HostTensor::from_f32(&[0.5; 4], [1, 4])?).await?;
                let _y = req
                    .sample(x, &sampler, &v, |_ops, _cur, _st, vv| Ok(vv))
                    .await?;
                Ok::<(), AuthorError>(())
            })
        })
        .unwrap_err();
        assert!(
            matches!(err, AuthorError::InvalidOp { .. }),
            "req.sample({kind:?}) without with_noise must return InvalidOp, got {err:?}"
        );
    }

    // 6. A10.5: `req.sample` with `EulerAncestral { eta: 1.0 }` + `NoiseStream` distinguishes
    //    `SigmaSpace::Flow` vs `SigmaSpace::VarianceExploding` marginals!
    {
        let stream = NoiseStream::new(Rng::Philox4x32, 42, 0);
        let run_anc =
            |space: SigmaSpace, predicts: PredictionKind, init: [f32; 4], pred: [f32; 4]| {
                let mut session = cpu_session(Arc::clone(&store));
                let mut host = SessionRequestHost::new(&mut session);
                let sampler = Sampler::new(
                    SamplerKind::EulerAncestral { eta: 1.0 },
                    Grid::sigmas(vec![0.8, 0.5], space).unwrap(),
                    predicts,
                )
                .unwrap()
                .with_noise(stream.clone());
                with_request(&mut host, |req| {
                    block_on(async {
                        let x = req.import(HostTensor::from_f32(&init, [1, 4])?).await?;
                        let p = req.import(HostTensor::from_f32(&pred, [1, 4])?).await?;
                        let y = req
                            .sample(x, &sampler, &p, |_ops, _cur, _st, pv| Ok(pv))
                            .await?;
                        req.readback(&y).await?.to_f32()
                    })
                })
                .unwrap()
            };
        // Ground truth x0 = 4.0, eps = 0.0 -> Flow: x(0.8) = 0.8, v = -4.0; VE: x(0.8) = 4.0, eps = 0.0.
        // Both draw the same noise `z`, and put a share of their own of it on the picture, 2.0 and 4.0.
        let flow_out = run_anc(
            SigmaSpace::Flow,
            PredictionKind::Velocity,
            [0.8; 4],
            [-4.0; 4],
        );
        let ve_out = run_anc(
            SigmaSpace::VarianceExploding,
            PredictionKind::Epsilon,
            [4.0; 4],
            [0.0; 4],
        );
        // A flow scales the noise it keeps along with the picture, so more of it is new (Lightricks' and ComfyUI's step).
        let (new_in_ve, new_in_flow) = (0.390_312_4, 0.445_361_8);
        for i in 0..4 {
            let z = (ve_out[i] - 4.0) / new_in_ve;
            let wanted = 2.0 + new_in_flow * z;
            assert!((flow_out[i] - wanted).abs() < 1e-4, "EulerAncestral in a flow [{i}] must be {wanted} with the noise {z}, got {}", flow_out[i]);
        }
    }
}

#[test]
fn delta_d3_joint_kv_and_unpartitioned_kv_never_drop_tokens() {
    let store = Arc::new(CheckpointWeightStore::new());
    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session);

    let (joint_out, cross_out) = with_request(&mut host, |req| {
        block_on(async {
            // 1. Joint K/V: sharded image Q/K/V (valid=3, padded=4) + unpartitioned text K/V (len=5).
            //    Total valid K/V = 3 + 5 = 8. Put large distinctive values in the 5 text keys so
            //    dropping them would visibly fail the numerical assertion.
            let img_seq = SeqLayout::new().seg("img", 3, SegKind::Dense);
            let q_img = req
                .import(
                    HostTensor::from_f32(&[1.0_f32; 1 * 4 * 1 * 2], [1, 4, 1, 2])?
                        .with_layout(Layout::Bshd),
                )
                .await?;
            let k_img = req
                .import(
                    HostTensor::from_f32(&[0.0_f32; 1 * 4 * 1 * 2], [1, 4, 1, 2])?
                        .with_layout(Layout::Bshd),
                )
                .await?;
            let v_img = req
                .import(
                    HostTensor::from_f32(&[1.0_f32; 1 * 4 * 1 * 2], [1, 4, 1, 2])?
                        .with_layout(Layout::Bshd),
                )
                .await?;
            let k_txt = req
                .import(
                    HostTensor::from_f32(&[20.0_f32; 1 * 5 * 1 * 2], [1, 5, 1, 2])?
                        .with_layout(Layout::Bshd),
                )
                .await?;
            let v_txt = req
                .import(
                    HostTensor::from_f32(&[100.0_f32; 1 * 5 * 1 * 2], [1, 5, 1, 2])?
                        .with_layout(Layout::Bshd),
                )
                .await?;

            let joint = req
                .compute(
                    &(
                        &q_img,
                        &k_img,
                        &v_img,
                        &k_txt,
                        &v_txt,
                        img_seq.clone(),
                    ),
                    |ops, (q, ki, vi, kt, vt, seq)| {
                        let qs = ops.shard_sequence(q, 1, seq)?;
                        let kis = ops.shard_sequence(ki, 1, seq)?;
                        let vis = ops.shard_sequence(vi, 1, seq)?;
                        let out = ops.attention(qs, &[(kis, vis), (kt, vt)], &Attn::new(1, 1, 2))?;
                        ops.gather_sequence(out)
                    },
                )
                .await?;
            let joint_vals = req.readback(&joint).await?.to_f32()?;

            // 2. Unpartitioned K/V (len=5) LONGER than sharded Q (valid=2, padded=4):
            //    Put the dominant key at position 4 (beyond Q's length 2) so clamping K/V to Q's
            //    length would completely drop key 4!
            let q_seq = SeqLayout::new().seg("q", 2, SegKind::Dense);
            let mut k_long = vec![0.0_f32; 1 * 5 * 1 * 2];
            k_long[4 * 2] = 30.0;
            k_long[4 * 2 + 1] = 30.0;
            let mut v_long = vec![1.0_f32; 1 * 5 * 1 * 2];
            v_long[4 * 2] = 500.0;
            v_long[4 * 2 + 1] = 500.0;
            let kl_t = req
                .import(HostTensor::from_f32(&k_long, [1, 5, 1, 2])?.with_layout(Layout::Bshd))
                .await?;
            let vl_t = req
                .import(HostTensor::from_f32(&v_long, [1, 5, 1, 2])?.with_layout(Layout::Bshd))
                .await?;
            let cross = req
                .compute(&(&q_img, &kl_t, &vl_t, q_seq), |ops, (q, k, v, seq)| {
                    let qs = ops.shard_sequence(q, 1, seq)?;
                    let out = ops.attention(qs, &[(k, v)], &Attn::new(1, 1, 2))?;
                    ops.gather_sequence(out)
                })
                .await?;
            let cross_vals = req.readback(&cross).await?.to_f32()?;
            Ok::<_, AuthorError>((joint_vals, cross_vals))
        })
    })
    .unwrap();

    // All 3 valid image query tokens must attend overwhelmingly to the 5 text keys (value ~100.0).
    for tok in 0..3 {
        assert!(
            (joint_out[tok * 2] - 100.0).abs() < 1e-2,
            "joint K/V token {tok} dropped text keys: got {}",
            joint_out[tok * 2]
        );
    }
    // Both valid query tokens must attend overwhelmingly to key 4 (value ~500.0, beyond Q len=2).
    for tok in 0..2 {
        assert!(
            (cross_out[tok * 2] - 500.0).abs() < 1e-2,
            "unpartitioned K/V token {tok} was wrongly clamped to Q length: got {}",
            cross_out[tok * 2]
        );
    }
}

#[test]
fn delta_d3_seq_segments_key_len_bias_and_data_bound_seq_values() {
    let store = Arc::new(CheckpointWeightStore::new());
    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session);

    let (iso_v, causal_v, block_v, keylen_v, key_bias_v, seg_bias_v) =
        with_request(&mut host, |req| {
            block_on(async {
                let qk = req
                    .import(
                        HostTensor::from_f32(&[1.0_f32; 1 * 4 * 1 * 2], [1, 4, 1, 2])?
                            .with_layout(Layout::Bshd),
                    )
                    .await?;
                let v = req
                    .import(
                        HostTensor::from_f32(
                            &[10.0, 0.0, 20.0, 0.0, 100.0, 0.0, 200.0, 0.0],
                            [1, 4, 1, 2],
                        )?
                        .with_layout(Layout::Bshd),
                    )
                    .await?;

                // 1. Isolated segments + unknown segment name check.
                let iso_seq = SeqLayout::new()
                    .seg("seg_a", 2, SegKind::Isolated)
                    .seg("seg_b", 2, SegKind::Isolated);
                let iso = req
                    .compute(&(&qk, &v, iso_seq), |ops, (q, vv, seq)| {
                        assert!(seq.seg_len_value("missing").is_err());
                        let _tot = seq.total_len_value();
                        let _a = seq.seg_len_value("seg_a")?;
                        let mut cfg = Attn::new(1, 1, 2);
                        cfg.scale = Some(1.0);
                        cfg.segments = Some((seq, seq));
                        ops.attention(q, &[(q, vv)], &cfg)
                    })
                    .await?;

                // 2. Causal segment.
                let causal_seq = SeqLayout::new().seg("toks", 4, SegKind::Causal);
                let causal = req
                    .compute(&(&qk, &v, causal_seq), |ops, (q, vv, seq)| {
                        let mut cfg = Attn::new(1, 1, 2);
                        cfg.scale = Some(1.0);
                        cfg.segments = Some((seq, seq));
                        ops.attention(q, &[(q, vv)], &cfg)
                    })
                    .await?;

                // 3. Block segments: full within block + sees prior segments.
                let block_seq = SeqLayout::new()
                    .seg("b0", 2, SegKind::Block)
                    .seg("b1", 2, SegKind::Block);
                let block = req
                    .compute(&(&qk, &v, block_seq), |ops, (q, vv, seq)| {
                        let mut cfg = Attn::new(1, 1, 2);
                        cfg.scale = Some(1.0);
                        cfg.segments = Some((seq, seq));
                        ops.attention(q, &[(q, vv)], &cfg)
                    })
                    .await?;

                // 4. Data-bound `seq.seg_len_value("seg_a")` passed as `Attn.key_len` masks keys 2..4!
                let kl_seq = SeqLayout::new()
                    .seg("seg_a", 2, SegKind::Dense)
                    .seg("seg_b", 2, SegKind::Dense);
                let keylen = req
                    .compute(&(&qk, &v, kl_seq), |ops, (q, vv, seq)| {
                        let mut cfg = Attn::new(1, 1, 2);
                        cfg.scale = Some(1.0);
                        cfg.key_len = Some(seq.seg_len_value("seg_a")?);
                        ops.attention(q, &[(q, vv)], &cfg)
                    })
                    .await?;

                // 5. `Bias::Key` shifts score heavily onto key 3 (value 200).
                let kb = req
                    .import(HostTensor::from_f32(&[0.0, 0.0, 0.0, 50.0], [4])?)
                    .await?;
                let key_bias = req
                    .compute(&(&qk, &v, &kb), |ops, (q, vv, b)| {
                        let mut cfg = Attn::new(1, 1, 2);
                        cfg.scale = Some(1.0);
                        cfg.bias = Some(Bias::Key(b));
                        ops.attention(q, &[(q, vv)], &cfg)
                    })
                    .await?;

                // 6. `Bias::Segment` boosts seg 0 -> seg 1 and seg 1 -> seg 0.
                let dense_seq = SeqLayout::new()
                    .seg("s0", 2, SegKind::Dense)
                    .seg("s1", 2, SegKind::Dense);
                let sb = req
                    .import(HostTensor::from_f32(&[0.0, 50.0, 50.0, 0.0], [2, 2])?)
                    .await?;
                let seg_bias = req
                    .compute(&(&qk, &v, &sb, dense_seq), |ops, (q, vv, b, seq)| {
                        let mut cfg = Attn::new(1, 1, 2);
                        cfg.scale = Some(1.0);
                        cfg.segments = Some((seq, seq));
                        cfg.bias = Some(Bias::Segment(b));
                        ops.attention(q, &[(q, vv)], &cfg)
                    })
                    .await?;

                Ok::<_, AuthorError>((
                    req.readback(&iso).await?.to_f32()?,
                    req.readback(&causal).await?.to_f32()?,
                    req.readback(&block).await?.to_f32()?,
                    req.readback(&keylen).await?.to_f32()?,
                    req.readback(&key_bias).await?.to_f32()?,
                    req.readback(&seg_bias).await?.to_f32()?,
                ))
            })
        })
        .unwrap();

    assert!((iso_v[0] - 15.0).abs() < 1e-4 && (iso_v[4] - 150.0).abs() < 1e-4);
    assert!((causal_v[0] - 10.0).abs() < 1e-4 && (causal_v[2] - 15.0).abs() < 1e-4);
    assert!((causal_v[4] - (130.0 / 3.0)).abs() < 1e-4);
    assert!((block_v[0] - 15.0).abs() < 1e-4 && (block_v[4] - 82.5).abs() < 1e-4);
    assert!((keylen_v[0] - 15.0).abs() < 1e-4 && (keylen_v[6] - 15.0).abs() < 1e-4);
    assert!((key_bias_v[0] - 200.0).abs() < 1e-3);
    assert!((seg_bias_v[0] - 150.0).abs() < 1e-3 && (seg_bias_v[4] - 15.0).abs() < 1e-3);
}

#[test]
fn staged_video_spool_lazy_unpack_and_release_unlinks_folder_files() {
    #[derive(Debug)]
    struct TestStagedVideo {
        width: u32,
        height: u32,
        frame_count: usize,
        seed_byte: u8,
    }
    impl StagedVideo for TestStagedVideo {
        fn unpack(&self) -> AuthorResult<UnpackedVideo> {
            let spec = VideoSpec::mp4(self.width, self.height, RationalFps::new(24, 1));
            let frame_bytes = (self.width as usize) * (self.height as usize) * 3;
            let frames: Vec<HostTensor> = (0..self.frame_count)
                .map(|i| {
                    HostTensor::from_raw(
                        TensorDesc::contiguous(
                            vec![self.height as usize, self.width as usize, 3],
                            DType::U8,
                        ),
                        vec![self.seed_byte.wrapping_add(i as u8); frame_bytes],
                    )
                })
                .collect::<AuthorResult<_>>()?;
            let frame_times_secs: Vec<f64> = (0..self.frame_count)
                .map(|i| (i as f64) * 0.5)
                .collect();
            Ok(UnpackedVideo {
                spec,
                frames,
                frame_times_secs,
            })
        }
    }

    let store = Arc::new(CheckpointWeightStore::new());
    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session);
    let folder = tempfile::tempdir().unwrap();
    let files = || std::fs::read_dir(folder.path()).unwrap().count();
    {
        let mut art = host.artifact_store().lock().unwrap();
        art.set_folder(Some(folder.path().into()));
        art.stage_video(
            "clip-a",
            Arc::new(TestStagedVideo {
                width: 4,
                height: 2,
                frame_count: 4,
                seed_byte: 10,
            }),
        )
        .unwrap();
        art.stage_video(
            "clip-b",
            Arc::new(TestStagedVideo {
                width: 2,
                height: 2,
                frame_count: 2,
                seed_byte: 90,
            }),
        )
        .unwrap();
    }
    assert_eq!(files(), 0, "staged videos must not unpack before first access");

    let video_a = with_request(&mut host, |req| {
        let va = req.staged_video("clip-a")?;
        assert_eq!(files(), 1);
        assert_eq!(req.staged_video("clip-a")?, va);
        assert_eq!(files(), 1, "repeated staged_video lookup must not create a second spool");

        let vb = req.staged_video("clip-b")?;
        assert_eq!((vb.width(), vb.frame_count()), (2, 2));
        assert_eq!(files(), 2);

        req.release_staged_videos(&["clip-b"])?;
        assert_eq!(files(), 1, "releasing clip-a must unlink its spool file immediately");

        let va_again = req.staged_video("clip-a")?;
        assert_eq!(va_again.content_digest(), va.content_digest());
        assert_eq!(files(), 2);

        req.release_staged_videos(&[])?;
        assert_eq!(files(), 0, "releasing all staged videos must unlink every spool file");
        Ok::<_, AuthorError>(va)
    })
    .unwrap();

    assert_eq!((video_a.width(), video_a.height(), video_a.frame_count()), (4, 2, 4));
    assert_eq!(video_a.frame_times_secs(), vec![0.0, 0.5, 1.0, 1.5]);
    assert_eq!(video_a.byte_len(), 4 * 4 * 2 * 3);
    let vid_json = serde_json::to_value(&video_a).unwrap();
    let hex = vid_json["content_digest"].as_str().unwrap();
    assert_eq!(hex.len(), 64);
    assert!(hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
}

#[test]
fn delta_d3_nd_device_tile_map_zero_readback() {
    let store = Arc::new(CheckpointWeightStore::new());
    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session);

    // 1. 2D + 3D tile maps run 100% device-resident with ZERO host readback bytes!
    let data_2d: Vec<f32> = (0..16).map(|i| (i + 1) as f32).collect();
    let plan_2d = TilePlan::new(
        "2d_overlap",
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
    );
    let data_3d: Vec<f32> = (0..32).map(|i| (i + 1) as f32).collect();
    let plan_3d = TilePlan::new(
        "3d_video",
        vec![
            Tile::new(
                Region::rect_3d(0, 0, 0, 3, 2, 2),
                Region::rect_3d(0, 0, 0, 3, 2, 2),
                Window::Ramp,
            ),
            Tile::new(
                Region::rect_3d(1, 0, 0, 3, 2, 2),
                Region::rect_3d(1, 0, 0, 3, 2, 2),
                Window::Ramp,
            ),
        ],
    );

    host.clear_transfer_totals();
    with_request(&mut host, |req| {
        block_on(async {
            let x2 = req
                .import(HostTensor::from_f32(&data_2d, [1, 1, 4, 4])?.with_layout(Layout::Nchw))
                .await?;
            let _y2 = req
                .tile_map(&x2, &plan_2d, |ops, tile| ops.scale(tile, 2.0))
                .await?;
            let x3 = req
                .import(HostTensor::from_f32(&data_3d, [1, 2, 4, 2, 2])?)
                .await?;
            let _y3 = req
                .tile_map(&x3, &plan_3d, |ops, tile| ops.scale(tile, 3.0))
                .await?;
            Ok::<_, AuthorError>(())
        })
    })
    .unwrap();
    assert_eq!(
        host.transfer_totals().readback_bytes,
        0,
        "2D and 3D tile_map must stay 100% device-resident with 0 B readback"
    );

    // 2. Verify numerical exactness for 2D and 3D accumulation!
    let (got_2d, got_3d) = with_request(&mut host, |req| {
        block_on(async {
            let x2 = req
                .import(HostTensor::from_f32(&data_2d, [1, 1, 4, 4])?.with_layout(Layout::Nchw))
                .await?;
            let y2 = req
                .tile_map(&x2, &plan_2d, |ops, tile| ops.scale(tile, 2.0))
                .await?;
            let x3 = req
                .import(HostTensor::from_f32(&data_3d, [1, 2, 4, 2, 2])?)
                .await?;
            let y3 = req
                .tile_map(&x3, &plan_3d, |ops, tile| ops.scale(tile, 3.0))
                .await?;
            Ok::<_, AuthorError>((
                req.readback(&y2).await?.to_f32()?,
                req.readback(&y3).await?.to_f32()?,
            ))
        })
    })
    .unwrap();
    for (i, &v) in got_2d.iter().enumerate() {
        assert!((v - data_2d[i] * 2.0).abs() < 1e-4, "2D idx {i}: {v}");
    }
    for (i, &v) in got_3d.iter().enumerate() {
        assert!((v - data_3d[i] * 3.0).abs() < 1e-4, "3D idx {i}: {v}");
    }
}

#[test]
fn delta_d3_timestep_embedding_taps_and_poisoned_reacquire() {
    use strassen::author::child::{ChildWaitPermit, PermitReleaseGuard};
    use strassen::diffusion::{SinusoidalTimestepConfig, sinusoidal_timestep_embedding_f32};

    let store = Arc::new(CheckpointWeightStore::new());
    let mut session = cpu_session(store);

    // 1. Ops::timestep_embedding matches FLUX + SinFirst + Qwen conventions, and disabled Ops::tap /
    //    Request::tap incur 0 B host readback!
    {
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            block_on(async {
                let t = req.import(HostTensor::from_f32(&[0.25_f32], [1])?).await?;
                let flux = req
                    .compute(&t, |ops, tv| {
                        let emb = ops.timestep_embedding(tv, 16, TimeEmbed::FLUX)?;
                        ops.tap("flux_emb", emb)
                    })
                    .await?;
                req.tap("flux_after", &flux)?;
                let _sin_first = req
                    .compute(&t, |ops, tv| {
                        ops.timestep_embedding(tv, 16, TimeEmbed::SIN_FIRST)
                    })
                    .await?;
                let _qwen = req
                    .compute(&t, |ops, tv| {
                        ops.timestep_embedding(tv, 16, TimeEmbed::QWEN)
                    })
                    .await?;
                Ok::<_, AuthorError>(())
            })
        })
        .unwrap();
        assert_eq!(
            host.transfer_totals().readback_bytes,
            0,
            "disabled Ops::tap and Request::tap must perform 0 B host readback"
        );

        let (flux_vals, sin_vals, qwen_vals) = with_request(&mut host, |req| {
            block_on(async {
                let t = req.import(HostTensor::from_f32(&[0.25_f32], [1])?).await?;
                let f = req
                    .compute(&t, |ops, tv| ops.timestep_embedding(tv, 16, TimeEmbed::FLUX))
                    .await?;
                let s = req
                    .compute(&t, |ops, tv| {
                        ops.timestep_embedding(tv, 16, TimeEmbed::SIN_FIRST)
                    })
                    .await?;
                let q = req
                    .compute(&t, |ops, tv| ops.timestep_embedding(tv, 16, TimeEmbed::QWEN))
                    .await?;
                Ok::<_, AuthorError>((
                    req.readback(&f).await?.to_f32()?,
                    req.readback(&s).await?.to_f32()?,
                    req.readback(&q).await?.to_f32()?,
                ))
            })
        })
        .unwrap();
        let ref_flux =
            sinusoidal_timestep_embedding_f32(&[0.25_f32], 16, SinusoidalTimestepConfig::scaled_1000_f64())
                .unwrap();
        let ref_qwen = sinusoidal_timestep_embedding_f32(
            &[0.25_f32],
            16,
            SinusoidalTimestepConfig::scaled_1000_bf16_f64(),
        )
        .unwrap();
        assert!(checked_max_abs_diff_f32(&flux_vals, &ref_flux).unwrap() < 1e-5);
        assert!(checked_max_abs_diff_f32(&qwen_vals, &ref_qwen).unwrap() < 1e-5);
        // SinFirst swaps the two halves relative to unscaled CosFirst.
        let ref_cos =
            sinusoidal_timestep_embedding_f32(&[0.25_f32], 16, SinusoidalTimestepConfig::unscaled_f64())
                .unwrap();
        assert!(checked_max_abs_diff_f32(&sin_vals[..8], &ref_cos[8..]).unwrap() < 1e-5);
        assert!(checked_max_abs_diff_f32(&sin_vals[8..], &ref_cos[..8]).unwrap() < 1e-5);
    }

    // 2. Enabled TapSink captures BOTH in-graph Ops::tap AND between-graph Request::tap!
    {
        let captured: Arc<Mutex<Vec<(String, Vec<usize>, Vec<f32>)>>> =
            Arc::new(Mutex::new(Vec::new()));
        let cap_cb = Arc::clone(&captured);
        let mut host = SessionRequestHost::new(&mut session).with_tap_sink(Arc::new(
            move |name, desc, bytes| {
                let vals: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                cap_cb
                    .lock()
                    .unwrap()
                    .push((name.to_owned(), desc.shape.clone(), vals));
            },
        ));
        with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[1.0, 2.0], [1, 2])?).await?;
                let y = req
                    .compute(&x, |ops, xv| {
                        let s = ops.scale(xv, 3.0)?;
                        ops.tap("in_graph", s)
                    })
                    .await?;
                req.tap("after_graph", &y)
            })
        })
        .unwrap();
        let taps = captured.lock().unwrap();
        assert_eq!(taps.len(), 2);
        assert_eq!(taps[0], ("in_graph".into(), vec![1, 2], vec![3.0, 6.0]));
        assert_eq!(taps[1], ("after_graph".into(), vec![1, 2], vec![3.0, 6.0]));
    }

    // 3. Poisoned wait permit (`reacquire_error() == Some(...)`) blocks subsequent `req.compute`!
    struct PoisonedPermit;
    impl ChildWaitPermit for PoisonedPermit {
        fn suspend_for_child_wait(&self) -> AuthorResult<PermitReleaseGuard> {
            Ok(PermitReleaseGuard::new(|| {}))
        }
        fn reacquire_error(&self) -> Option<AuthorError> {
            Some(AuthorError::ChildDispatch {
                code: "gpu_reacquire_failed".into(),
                detail: "GPU grant lost after child wait".into(),
            })
        }
    }
    {
        let mut host = SessionRequestHost::new(&mut session)
            .with_wait_permit(Arc::new(PoisonedPermit));
        let err = with_request(&mut host, |req| {
            block_on(async {
                let x = req.import(HostTensor::from_f32(&[1.0, 2.0], [1, 2])?).await?;
                let _y = req.compute(&x, |ops, xv| ops.scale(xv, 2.0)).await?;
                Ok::<(), AuthorError>(())
            })
        })
        .expect_err("poisoned GPU reacquire permit must refuse subsequent compute");
        assert!(
            matches!(err, AuthorError::ChildDispatch { ref code, .. } if code == "gpu_reacquire_failed"),
            "unexpected error: {err:?}"
        );
    }

    // 4. `#[entrypoint(enhance = ...)]` is purely optional descriptive metadata — dispatching an
    //    entrypoint that declares `enhance = ...` runs ONLY the entrypoint body with zero implicit
    //    call-service enhancement (`5187cc69d`).
    mod enhance_probe_pkg {
        use strassen::prelude::*;

        #[entrypoint(package = "enhance-probe")]
        async fn stub_enhancer(_req: &mut Request<'_>, s: String) -> Result<String> {
            Ok(format!("SHOULD_NOT_RUN:{s}"))
        }

        #[entrypoint(package = "enhance-probe", enhance = STUB_ENHANCER)]
        async fn echo_prompt(_req: &mut Request<'_>, p: String) -> Result<String> {
            Ok(p)
        }
    }

    assert_eq!(
        enhance_probe_pkg::echo_prompt_descriptor().enhance,
        Some(enhance_probe_pkg::STUB_ENHANCER.id())
    );
    let mut reg = OperationRegistry::new();
    reg.register(&enhance_probe_pkg::ECHO_PROMPT_REGISTRATION)
        .unwrap();
    let mut enh_session = cpu_session(Arc::new(CheckpointWeightStore::new()));
    let mut enh_host = SessionRequestHost::new(&mut enh_session);
    // Notice NO ChildDispatcher is bound —
    // dispatch MUST execute `echo_prompt` verbatim with zero implicit enhancer call!
    let tok = enh_host.dispatch_token();
    let echoed = with_request(&mut enh_host, |req| {
        block_on(reg.dispatch_typed(
            &tok,
            enhance_probe_pkg::ECHO_PROMPT,
            req,
            "raw prompt".to_owned(),
        ))
    })
    .expect("entrypoint(enhance = ...) must be purely descriptive without implicit enhancer call");
    assert_eq!(echoed, "raw prompt");
}

#[test]
fn external_text_hit_never_queries_gpu_capacity() {
    struct MemoHit;
    impl TextEncoderRole for MemoHit {
        fn backend_id(&self) -> &str { "memo-hit" }

        fn required_vram_bytes(&self) -> u64 {
            panic!("a stage memo hit must not request full encoder capacity");
        }

        fn encode(
            &self,
            role: &str,
            spec: &TextEncode<'_>,
            artifacts: &ArtifactStore,
        ) -> AuthorResult<EncodedHostOutput> {
            StubTextRole.encode(role, spec, artifacts)
        }
    }
    let mut session = cpu_session(Arc::new(CheckpointWeightStore::new()));
    let mut host = SessionRequestHost::new(&mut session).with_text_role("te", MemoHit);
    with_request(&mut host, |req| {
        block_on(async {
            let spec = TextEncode::raw(&sample_pkg::STUB_LM, "cached");
            let _ = req.reusable().encode_text("te", &spec).await?;
            let outs = req.encode_texts("te", &[spec.clone(), spec]).await?;
            assert_eq!(outs.len(), 2);
            Ok::<_, AuthorError>(())
        })
    }).unwrap();
}
