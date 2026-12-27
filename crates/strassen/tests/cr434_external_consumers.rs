//! All 5 external consumer fixtures from `design/strassen-developer-api.md`
//! ("Smallest consumer set for a stable interface").
//!
//! Strict author-boundary rule enforced in every `mod consumer_*` below:
//! - Imports **ONLY `use strassen::prelude::*;`** (plus `serde::{Deserialize, Serialize}` for
//!   structured inputs/outputs).
//! - ZERO `Engine`, `HardwareBudget`, `LiveExecBackend`, `CudaExecBackend`, `DeviceTensorStore`,
//!   `CheckpointWeightStore`, `varena`, `tensorfs`, `ArtifactStore`, `OperationRegistry`,
//!   `SessionRequestHost`, or `DispatchToken` imports inside any consumer package module!
//! - Every consumer declares a real `#[entrypoint(...)]`, is registered into `OperationRegistry`,
//!   described via `OperationRegistry::describe*`, and invoked through `OperationRegistry::dispatch*`
//!   + `SessionRequestHost` + `with_request`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::future::{Future, IntoFuture};
use std::pin::pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

// ============================================================================
// Consumer 1 Package: Qwen Image 2.1 Edit (prelude-only!)
// ============================================================================

mod consumer_qwen_image_edit {
    use serde::{Deserialize, Serialize};
    use strassen::llm::prelude::*;
    use strassen::prelude::*;

    #[derive(ModelInputs, Serialize)]
    pub struct QwenEditInput {
        pub prompt: String,
        #[cozy(default)]
        pub references: Option<Images>,
        pub seed: Seed,
        pub width: u32,
        pub height: u32,
        pub steps: Steps,
        #[cozy(default)]
        pub loras: Loras,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, WireSchema)]
    pub struct QwenEditOutput {
        pub image: Image,
        pub latent_shape: Vec<usize>,
        pub reference_digests: Vec<[u8; 32]>,
        pub conditioning_digest: [u8; 32],
        pub image_span_count: usize,
        pub conditional_heads_applied: usize,
        pub pixel_checksum: Vec<f32>,
    }

    fn qwen_needs(i: &QwenEditInput) -> Result<Needs> {
        let has_refs = i.references.as_deref().is_some_and(|r| !r.is_empty());
        Ok(Needs::new()
            .role("dit")
            .role("text_encoder")
            .role("vae")
            .adapter(
                "dit",
                AdapterUse::Package {
                    slot: "edit_lora",
                    strength: 1.0,
                }
                .when(has_refs),
            )
            .adapter("dit", AdapterUse::Caller(i.loras.clone())))
    }

    fn test_lm_forward<'g>(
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

    const TEST_LM: Lm = Lm {
        forward: test_lm_forward,
        media: None,
        draft: None,
        chat_dialect: None,
    };

    #[entrypoint(package = "consumer-qwen", needs = qwen_needs)]
    async fn edit(req: &mut Request<'_>, input: QwenEditInput) -> Result<QwenEditOutput> {
        if input.width == 0
            || input.height == 0
            || !input.width.is_multiple_of(8)
            || !input.height.is_multiple_of(8)
        {
            return Err(AuthorError::InvalidShape {
                op: "consumer_qwen::edit".into(),
                detail: format!(
                    "canvas {}x{} must be positive multiples of 8",
                    input.width, input.height
                ),
            });
        }

        // Role-scoped multimodal text encoding preserving ordered references, mask, and image spans.
        let refs = input.references.as_deref().unwrap_or(&[]);
        let media: Vec<Media> = refs.iter().cloned().map(Media::Image).collect();
        let encoded = req
            .reusable()
            .encode_text(
                "text_encoder",
                &TextEncode::chat(&TEST_LM, &input.prompt).with_media(&media),
            )
            .await?;

        // Required attention mask validation (missing mask MUST fail with typed refusal).
        let _mask = encoded.mask.clone().ok_or_else(|| AuthorError::InvalidOp {
            op: "consumer_qwen::edit".into(),
            detail: "text_encoder output missing required attention mask".into(),
        })?;
        if !refs.is_empty() && encoded.meta.image_spans.len() != refs.len() {
            return Err(AuthorError::InvalidOp {
                op: "consumer_qwen::edit".into(),
                detail: format!(
                    "expected {} image_spans for ordered references, got {}",
                    refs.len(),
                    encoded.meta.image_spans.len()
                ),
            });
        }

        // Reusable reference K/V computed once and consumed across every step.
        let ref_kv = req
            .reusable()
            .compute_many(&encoded.hidden, |ops, h| {
                let dit = ops.slot("dit")?;
                let k = dit.linear("ref_k", h, 16)?;
                let v = dit.linear("ref_v", h, 16)?;
                Ok(vec![k, v])
            })
            .await?;

        // Exact package-owned latent shape `[1, 16, H/8, W/8]` (no magic 4-channel shortcut).
        let lat_h = (input.height / 8) as usize;
        let lat_w = (input.width / 8) as usize;
        let noise_spec = NoiseSpec::torch_cpu(input.seed, vec![1, 16, lat_h, lat_w], DType::F32);
        let noise = req.noise(&noise_spec)?;

        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::flow_match_shifted(input.steps as usize, 1.0)?,
            PredictionKind::Velocity,
        )?;
        let mut state = req.state(noise).await?;
        let mut heads_applied = 0usize;
        for step in sampler.steps() {
            req.advance(&mut state, &(step, ref_kv.clone()), |ops, z, (st, kv)| {
                let dit = ops.slot("dit")?;
                let head_key = if st.index() == 0 {
                    "head_early"
                } else {
                    "head_late"
                };
                let z_flat = dit.reshape(z, [lat_h * lat_w, 16])?;
                let proj = dit.linear(head_key, z_flat, 16)?;
                let kv_sum = dit.add(kv[0], kv[1])?;
                let kv_exp = dit.expand(kv_sum, &[lat_h * lat_w, 16])?;
                let vel_flat = dit.add(proj, kv_exp)?;
                let vel = dit.reshape(vel_flat, [1, 16, lat_h, lat_w])?;
                let (next_z, _) = sampler.step_op(ops, &st, z, Prediction::Velocity(vel), &[])?;
                Ok(next_z)
            })
            .await?;
            heads_applied += 1;
        }

        let latent = state.finish();
        let latent_shape = latent.shape().to_vec();
        let pixels = req
            .compute(&latent, |ops, z| {
                let vae = ops.slot("vae")?;
                let flat = vae.reshape(z, [lat_h * lat_w, 16])?;
                let rgb = vae.linear("decode", flat, 3)?;
                let chw = vae.permute(rgb, &[1, 0])?;
                vae.reshape(chw, [1, 3, lat_h, lat_w])
            })
            .await?;

        let pixel_checksum = req.readback(&pixels).await?.to_f32()?[..4].to_vec();
        let image = req.image(&pixels, &ImageEncode::png()).await?;

        Ok(QwenEditOutput {
            image,
            latent_shape,
            reference_digests: encoded.meta.reference_digests,
            conditioning_digest: encoded.meta.conditioning_digest,
            image_span_count: encoded.meta.image_spans.len(),
            conditional_heads_applied: heads_applied,
            pixel_checksum,
        })
    }
}

// ============================================================================
// Consumer 2 Package: Klein Base (prelude-only!)
// ============================================================================

mod consumer_klein_base {
    use serde::{Deserialize, Serialize};
    use strassen::llm::prelude::*;
    use strassen::prelude::*;

    #[derive(ModelInputs, Serialize)]
    pub struct KleinInput {
        pub prompt: String,
        pub uncond_prompt: String,
        pub seed: Seed,
        pub steps: Steps,
        pub guided: bool,
        pub guidance_scale: f32,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, WireSchema)]
    pub struct KleinOutput {
        pub image: Image,
        pub latent_shape: Vec<usize>,
        pub cond_tokens: usize,
        pub uncond_tokens: usize,
        pub guided: bool,
        pub pixel_checksum: Vec<f32>,
    }

    fn klein_predict<'g>(
        ops: &Ops<'g>,
        x: Value<'g>,
        branch_text: Value<'g>,
        branch_seq: Seq<'g>,
    ) -> Result<Value<'g>> {
        let dit = ops.slot("dit")?;
        let text_len = dit.shape(branch_text)?[1];
        let q = dit.reshape(dit.linear("q_proj", x, 4)?, [1, 4, 1, 4])?;
        let k = dit.reshape(dit.linear("k_proj", branch_text, 4)?, [1, text_len, 1, 4])?;
        let v = dit.reshape(dit.linear("v_proj", branch_text, 4)?, [1, text_len, 1, 4])?;
        let mut attn_cfg = Attn::new(1, 1, 4);
        attn_cfg.key_len = Some(branch_seq.total_len_value());
        let attn = dit.attention(q, &[(k, v)], &attn_cfg)?;
        let flat = dit.reshape(attn, [1, 4, 4])?;
        dit.add(x, flat)
    }

    fn test_lm_forward<'g>(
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

    const TEST_LM: Lm = Lm {
        forward: test_lm_forward,
        media: None,
        draft: None,
        chat_dialect: None,
    };

    #[entrypoint(package = "consumer-klein")]
    async fn generate(req: &mut Request<'_>, input: KleinInput) -> Result<KleinOutput> {
        // Packed latent `[1, tokens, C]` = `[1, 4, 4]` declared explicitly via NoiseSpec.
        let noise_spec = NoiseSpec::new(
            Rng::Philox4x32,
            NoiseKey::new(input.seed, 0, 0),
            vec![1, 4, 4],
            DType::F32,
        );
        let noise = req.noise(&noise_spec)?;

        // Branch-specific prompt lengths (`cond_tokens != uncond_tokens`) bound via SeqLayout.
        let cond_enc = req
            .encode_text(
                "text_encoder",
                &TextEncode::raw(&TEST_LM, &input.prompt),
            )
            .await?;
        let uncond_enc = req
            .encode_text(
                "text_encoder",
                &TextEncode::raw(&TEST_LM, &input.uncond_prompt),
            )
            .await?;
        let cond_tokens = cond_enc.shape_seq_len()?;
        let uncond_tokens = uncond_enc.shape_seq_len()?;
        let cond_seq = SeqLayout::new().seg("cond", cond_tokens, SegKind::Dense);
        let uncond_seq = SeqLayout::new().seg("uncond", uncond_tokens, SegKind::Dense);

        let sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::flow_match_shifted(input.steps as usize, 1.0)?,
            PredictionKind::Velocity,
        )?;
        let latent = if input.guided {
            let guided = Guided {
                cond: (cond_enc.hidden, cond_seq),
                uncond: (uncond_enc.hidden, uncond_seq),
                guidance: Guidance::Cfg {
                    scale: input.guidance_scale,
                },
                interval: Interval::Always,
            };
            req.sample(noise, &sampler, &guided, |ops, x, _st, br| {
                let pc = klein_predict(ops, x, br.cond.0, br.cond.1)?;
                let pu = klein_predict(ops, x, br.uncond.0, br.uncond.1)?;
                Ok(Preds::joint(pc, pu))
            })
            .await?
        } else {
            req.sample(
                noise,
                &sampler,
                &(cond_enc.hidden, cond_seq),
                |ops, x, _st, (text, seq)| klein_predict(ops, x, text, seq),
            )
            .await?
        };

        let latent_shape = latent.shape().to_vec();
        let pixels = req
            .compute(&latent, |ops, z| {
                let vae = ops.slot("vae")?;
                let flat = vae.reshape(z, [4, 4])?;
                let rgb = vae.linear("decode", flat, 3)?;
                let chw = vae.permute(rgb, &[1, 0])?;
                vae.reshape(chw, [1, 3, 2, 2])
            })
            .await?;

        let pixel_checksum = req.readback(&pixels).await?.to_f32()?[..4].to_vec();
        let image = req.image(&pixels, &ImageEncode::webp()).await?;

        Ok(KleinOutput {
            image,
            latent_shape,
            cond_tokens,
            uncond_tokens,
            guided: input.guided,
            pixel_checksum,
        })
    }

    trait EncodedSeqExt {
        fn shape_seq_len(&self) -> Result<usize>;
    }

    impl EncodedSeqExt for Encoded<'_> {
        fn shape_seq_len(&self) -> Result<usize> {
            let shape = self.hidden.shape();
            if shape.len() != 3 || shape[1] == 0 {
                return Err(AuthorError::InvalidShape {
                    op: "consumer_klein::generate".into(),
                    detail: format!("expected [1, S, 4] text hidden state, got {shape:?}"),
                });
            }
            Ok(shape[1])
        }
    }

    // Negative control entrypoint: attempts nonterminal Heun one-slope `step_op`, which MUST
    // fail with typed `AuthorError::InvalidOp` BEFORE recording!
    #[entrypoint(package = "consumer-klein")]
    async fn reject_heun_one_slope(req: &mut Request<'_>, seed: Seed) -> Result<u64> {
        let x0 = req.noise(&NoiseSpec::torch_cpu(seed, vec![1, 4, 4], DType::F32))?;
        let heun = Sampler::new(
            SamplerKind::Heun,
            Grid::flow_match_shifted(3, 1.0)?,
            PredictionKind::Velocity,
        )?;
        let mut state = req.state(x0).await?;
        let step0 = heun.steps().next().ok_or_else(|| AuthorError::InvalidOp {
            op: "reject_heun_one_slope".into(),
            detail: "missing step 0".into(),
        })?;
        req.advance(&mut state, &step0, |ops, z, st| {
            let (next, _) = heun.step_op(ops, &st, z, Prediction::Velocity(z), &[])?;
            Ok(next)
        })
        .await?;
        Ok(state.version())
    }
}

// ============================================================================
// Consumer 3 Package: Coupled Video & Audio (prelude-only!)
// ============================================================================

mod consumer_coupled_av {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Serialize};
    use strassen::prelude::*;

    #[derive(ModelInputs, Serialize)]
    pub struct CoupledAvInput {
        pub prompt: String,
        pub seed: Seed,
        pub steps: Steps,
        pub keep_snapshot: bool,
        pub retry_on_error: bool,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, WireSchema)]
    pub struct CoupledAvOutput {
        pub video: Video,
        pub audio_samples: usize,
        pub final_version: u64,
        pub retries_recovered: u32,
        pub snapshot_video_head: Option<f32>,
        pub final_video_head: f32,
        pub final_audio_head: f32,
    }

    #[entrypoint(package = "consumer-av", ranks = [1, 2])]
    async fn generate_av(req: &mut Request<'_>, input: CoupledAvInput) -> Result<CoupledAvOutput> {
        // Distinct video & audio latent clocks zipped into paired transactional State.
        let video_sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::flow_match_shifted(input.steps as usize, 3.0)?,
            PredictionKind::Velocity,
        )?;
        let audio_sampler = Sampler::new(
            SamplerKind::Euler,
            Grid::flow_match_shifted(input.steps as usize, 1.0)?,
            PredictionKind::Velocity,
        )?;

        let mut noise_stream = NoiseStream::new(Rng::SplitMix64BoxMuller, input.seed, 0);
        let v0 = req.noise(&noise_stream.next(&[1, 4, 4], DType::F32))?;
        let a0 = req.noise(&noise_stream.next(&[1, 4, 4], DType::F32))?;
        let mut state = req.state((v0, a0)).await?;
        let snap0 = input.keep_snapshot.then(|| state.snapshot());
        let seq_layout = SeqLayout::new().seg("video", 4, SegKind::Dense);
        let mut retries_recovered = 0u32;

        for (sv, sa) in video_sampler.steps().zip(audio_sampler.steps()) {
            let prev_ver = state.version();
            let attempt = req
                .advance(
                    &mut state,
                    &(sv.clone(), sa.clone(), seq_layout.clone()),
                    |ops, (v, a), (sv_st, sa_st, seq)| {
                        let dit = ops.slot("dit")?;
                        let v_sharded = dit.shard_sequence(v, 1, seq)?;
                        let q = dit.reshape(v_sharded, [1, 4, 2, 2])?;
                        let v_attn = dit.attention(q, &[(q, q)], &Attn::new(2, 2, 2))?;
                        let v_flat = dit.reshape(v_attn, [1, 4, 4])?;
                        let v_gathered = dit.gather_sequence(v_flat)?;
                        let dv = dit.linear("v_proj", v_gathered, 4)?;
                        let da = dit.linear("a_proj", a, 4)?;
                        let (v_next, _) =
                            video_sampler.step_op(ops, &sv_st, v, Prediction::Velocity(dv), &[])?;
                        let (a_next, _) =
                            audio_sampler.step_op(ops, &sa_st, a, Prediction::Velocity(da), &[])?;
                        Ok((v_next, a_next))
                    },
                )
                .await;

            match attempt {
                Ok(()) => {}
                Err(AuthorError::Cancelled) => return Err(AuthorError::Cancelled),
                Err(_) if input.retry_on_error => {
                    if state.version() != prev_ver {
                        return Err(AuthorError::InvalidOp {
                            op: "consumer_av::generate_av".into(),
                            detail: format!(
                                "failed coupled advance mutated state version {} -> {}",
                                prev_ver,
                                state.version()
                            ),
                        });
                    }
                    // Retry cleanly from identical rolled-back values & version!
                    req.advance(
                        &mut state,
                        &(sv, sa, seq_layout.clone()),
                        |ops, (v, a), (sv_st, sa_st, seq)| {
                            let dit = ops.slot("dit")?;
                            let v_sharded = dit.shard_sequence(v, 1, seq)?;
                            let q = dit.reshape(v_sharded, [1, 4, 2, 2])?;
                            let v_attn = dit.attention(q, &[(q, q)], &Attn::new(2, 2, 2))?;
                            let v_flat = dit.reshape(v_attn, [1, 4, 4])?;
                            let v_gathered = dit.gather_sequence(v_flat)?;
                            let dv = dit.linear("v_proj", v_gathered, 4)?;
                            let da = dit.linear("a_proj", a, 4)?;
                            let (v_next, _) = video_sampler.step_op(
                                ops,
                                &sv_st,
                                v,
                                Prediction::Velocity(dv),
                                &[],
                            )?;
                            let (a_next, _) = audio_sampler.step_op(
                                ops,
                                &sa_st,
                                a,
                                Prediction::Velocity(da),
                                &[],
                            )?;
                            Ok((v_next, a_next))
                        },
                    )
                    .await?;
                    retries_recovered += 1;
                }
                Err(err) => return Err(err),
            }
        }

        let final_version = state.version();
        let (v_fin, a_fin) = state.finish();

        // Decode through distinct named `video_vae` and `audio_vae` slots.
        let frame = req
            .compute(&v_fin, |ops, v| {
                let vvae = ops.slot("video_vae")?;
                let flat = vvae.reshape(v, [4, 4])?;
                let rgb = vvae.linear("decode", flat, 3)?;
                let chw = vvae.permute(rgb, &[1, 0])?;
                vvae.reshape(chw, [1, 3, 2, 2])
            })
            .await?;
        let wave = req
            .compute(&a_fin, |ops, a| {
                let avae = ops.slot("audio_vae")?;
                avae.linear("vocoder", a, 4)
            })
            .await?;

        let snapshot_video_head = match snap0 {
            Some((sv, _)) => Some(req.readback(&sv).await?.to_f32()?[0]),
            None => None,
        };
        let final_video_head = req.readback(&v_fin).await?.to_f32()?[0];
        let final_audio_head = req.readback(&a_fin).await?.to_f32()?[0];

        let frame_bytes = req.readback(&frame).await?.bytes().to_vec();
        let wave_host = req.readback(&wave).await?;
        let audio_samples = wave_host.to_f32()?.len();
        let mut muxed_bytes = Vec::with_capacity(frame_bytes.len() + wave_host.bytes().len());
        muxed_bytes.extend_from_slice(&frame_bytes);
        muxed_bytes.extend_from_slice(wave_host.bytes());
        let video = req.emit_encoded_video(EncodedVideoOutput {
            bytes: muxed_bytes,
            media_type: "video/mp4".into(),
            width: 2,
            height: 2,
            fps: RationalFps::new(24, 1),
            frame_count: 1,
            has_audio: true,
            video_meta: BTreeMap::new(),
            output_meta: BTreeMap::new(),
            model_override: None,
            sidecars: Vec::new(),
        })?;

        Ok(CoupledAvOutput {
            video,
            audio_samples,
            final_version,
            retries_recovered,
            snapshot_video_head,
            final_video_head,
            final_audio_head,
        })
    }
}

// ============================================================================
// Consumer 4 Package: Workflow with NO Network (prelude-only!)
// ============================================================================

mod consumer_workflow_only {
    use serde::{Deserialize, Serialize};
    use strassen::prelude::*;

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, WireSchema)]
    pub struct WorkItem {
        pub index: u32,
        pub image: Image,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, WireSchema)]
    pub struct WorkItemResult {
        pub index: u32,
        pub image: Image,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(tag = "status", rename_all = "snake_case")]
    pub enum WorkItemOutcome {
        Ok(WorkItemResult),
        Failed(String),
        Canceled,
    }

    impl WorkItemOutcome {
        pub fn is_ok(&self) -> bool {
            matches!(self, Self::Ok(_))
        }

        pub fn is_canceled(&self) -> bool {
            matches!(self, Self::Canceled)
        }
    }

    impl From<Result<WorkItemResult>> for WorkItemOutcome {
        fn from(res: Result<WorkItemResult>) -> Self {
            match res {
                Ok(v) => Self::Ok(v),
                Err(AuthorError::Cancelled | AuthorError::ChildCancelled { .. }) => Self::Canceled,
                Err(err) => Self::Failed(err.to_string()),
            }
        }
    }

    impl WireSchema for WorkItemOutcome {
        fn wire_schema_json() -> serde_json::Value {
            serde_json::json!({ "outcome": WorkItemResult::wire_schema_json() })
        }
    }

    #[derive(ModelInputs, Serialize)]
    pub struct WorkflowInput {
        pub images: Images,
        pub cancel_slot: Option<usize>,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, WireSchema)]
    pub struct WorkflowOutput {
        pub completion_order: Vec<usize>,
        pub outcomes: Bounded<WorkItemOutcome, 4>,
    }

    #[entrypoint(package = "consumer-workflow")]
    async fn process_item(_req: &mut Request<'_>, item: WorkItem) -> Result<WorkItemResult> {
        Ok(WorkItemResult {
            index: item.index,
            image: item.image,
        })
    }

    #[entrypoint(package = "consumer-workflow")]
    async fn run_workflow(req: &mut Request<'_>, input: WorkflowInput) -> Result<WorkflowOutput> {
        if input.images.len() != 4 {
            return Err(AuthorError::InvalidOp {
                op: "consumer_workflow::run_workflow".into(),
                detail: format!("expected 4 image handles, got {}", input.images.len()),
            });
        }

        // Submit 4 eager child calls carrying ONLY immutable artifact handles and bounded metadata.
        let mut children = Vec::with_capacity(4);
        for idx in 0..4usize {
            let child = req.spawn(
                PROCESS_ITEM,
                WorkItem {
                    index: idx as u32,
                    image: input.images[idx].clone(),
                },
            );
            children.push(child);
        }

        let mut jobs = Children::from(children);
        if let Some(slot) = input.cancel_slot {
            jobs.cancel_slot(slot);
        }

        let mut completion_order = Vec::with_capacity(4);
        let mut per_slot: [Option<WorkItemOutcome>; 4] = [None, None, None, None];
        while let Some((slot, res)) = jobs.next_completed().await {
            completion_order.push(slot);
            per_slot[slot] = Some(WorkItemOutcome::from(res));
        }

        // Independent child cancellation MUST NOT cancel the parent workflow request!
        req.check_cancelled()?;

        let mut outcomes = Bounded::<WorkItemOutcome, 4>::empty();
        for item in per_slot {
            outcomes.push(item.unwrap_or(WorkItemOutcome::Canceled))?;
        }

        Ok(WorkflowOutput {
            completion_order,
            outcomes,
        })
    }
}

// ============================================================================
// Consumer 5 Package: Stateful / Routed Network (prelude-only!)
// ============================================================================

mod consumer_routed_stateful {
    use serde::{Deserialize, Serialize};
    use strassen::llm::prelude::*;
    use strassen::prelude::*;

    #[derive(ModelInputs, Serialize)]
    pub struct RoutedInput {
        pub token_query: String,
        pub cache_slots: u32,
        pub write_pos: i64,
        pub expect_abort_rollback: bool,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, WireSchema)]
    pub struct RoutedOutput {
        pub gathered_rows: Vec<f32>,
        pub routed_out: Vec<f32>,
        pub cache_after_abort: Option<Vec<f32>>,
        pub cache_after_commit: Vec<f32>,
        pub cache_version: u64,
    }

    fn test_lm_forward<'g>(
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

    const TEST_LM: Lm = Lm {
        forward: test_lm_forward,
        media: None,
        draft: None,
        chat_dialect: None,
    };

    #[entrypoint(package = "consumer-routed")]
    async fn step_routed(req: &mut Request<'_>, input: RoutedInput) -> Result<RoutedOutput> {
        // Logical embedding gather through host-bound multi-chunk `tensorfs` table role
        // (package never touches chunk indices, addresses, or hardware budgets!).
        let emb = req
            .encode_text("embedder", &TextEncode::raw(&TEST_LM, &input.token_query))
            .await?;
        let gathered_rows = req.readback(&emb.hidden).await?.to_f32()?;

        // Routed MoE layer with disjoint expert choices (`top_k = 1`, 2 experts).
        let moe_cfg = Moe {
            experts: 2,
            top_k: 1,
            shared: 0,
            hidden: 4,
            act: FfnAct::SwiGlu,
            router: Router::default(),
            keys: MoeKeys::default(),
        };
        let routed = req
            .compute(&emb.hidden, |ops, x| ops.moe("blocks.0.moe", x, &moe_cfg))
            .await?;
        let routed_out = req.readback(&routed).await?.to_f32()?;

        // Slice first routed token `[1, 4]` for cache update.
        let row_update = req
            .compute(&routed, |ops, r| {
                let tok0 = ops.slice(r, 1, 0, 1)?;
                ops.reshape(tok0, [1, 4])
            })
            .await?;

        // Initialize `[cache_slots, 4]` state cache with known committed prefix values.
        let slots = input.cache_slots.max(3) as usize;
        let init_vals: Vec<f32> = (1..=(slots * 4)).map(|v| v as f32).collect();
        let cache_init = req
            .import(HostTensor::from_f32(&init_vals, [slots, 4])?)
            .await?;
        let mut cache = req.state(cache_init).await?;

        let cache_after_abort = if input.expect_abort_rollback {
            let failed = req
                .advance(
                    &mut cache,
                    &(input.write_pos, row_update.clone()),
                    |ops, c, (pos, u)| ops.write_slice(c, &[(0, Index::Bound(pos))], u),
                )
                .await;
            if failed.is_ok() {
                return Err(AuthorError::InvalidOp {
                    op: "consumer_routed::step_routed".into(),
                    detail: "expected injected tentative write_slice abort to fail".into(),
                });
            }
            if cache.version() != 0 {
                return Err(AuthorError::InvalidOp {
                    op: "consumer_routed::step_routed".into(),
                    detail: format!(
                        "aborted write_slice must preserve version 0, got {}",
                        cache.version()
                    ),
                });
            }
            Some(req.readback(&cache.snapshot()).await?.to_f32()?)
        } else {
            None
        };

        // Committed in-place `write_slice` update writing only `input.write_pos`.
        req.advance(
            &mut cache,
            &(input.write_pos, row_update),
            |ops, c, (pos, u)| ops.write_slice(c, &[(0, Index::Bound(pos))], u),
        )
        .await?;
        let cache_version = cache.version();
        let final_cache = cache.finish();
        let cache_after_commit = req.readback(&final_cache).await?.to_f32()?;

        Ok(RoutedOutput {
            gathered_rows,
            routed_out,
            cache_after_abort,
            cache_after_commit,
            cache_version,
        })
    }
}

// ============================================================================
// Host Harness & Conformance Tests (outside all `consumer_*` packages!)
// ============================================================================

use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{
    AdapterOverlay, ArtifactStore, AuthorError, AuthorResult, AuthorSession, CancelToken,
    CheckpointWeightStore, ChildCompleter, ChildDispatcher, ChildWaitPermit, EncodedHostOutput,
    HostTensor, ImageSpan, OperationId, OperationRegistry, PendingChild, PermitReleaseGuard,
    RequestSpec, TextEncoderRole, TextMeta, checked_max_abs_diff_f32,
};
use strassen::prelude::{Bounded, DType, Image, Loras, Media, TensorDesc, TextEncode};
use strassen::{Engine, HardwareBudget, SmArch};
use tensorfs::format::{
    Body as TfsBody, ClassRef as TfsClassRef, Component as TfsComponent, Dtype as TfsDtype,
    Header as TfsHeader, Location as TfsLocation, Tensor as TfsTensor,
};
use tensorfs::store::{Checkpoint as TfsCheckpoint, Store as TfsStore};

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

fn cpu_spec(id: u64, pkg: &'static str, op: &'static str) -> RequestSpec {
    let budget = HardwareBudget {
        usable_vram_bytes: 64 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 4,
        block_compute_ms_hint: 1.0,
    };
    RequestSpec::new(id, OperationId::new(pkg, op), budget)
}

fn cpu_session(
    store: Arc<CheckpointWeightStore>,
    pkg: &'static str,
    op: &'static str,
) -> AuthorSession {
    let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), cpu_spec(1, pkg, op));
    session.rebind_weights(store);
    // Give cache tests fixed credit even on hosts whose global memory budget is zero.
    session
        .backend_mut()
        .set_host_ram_tier_budget(varena::PinnedHostBudget::with_limit(1 << 20));
    session
}

fn diag_matrix(dim: usize, scale: f32) -> Vec<f32> {
    let mut m = vec![0.0_f32; dim * dim];
    for i in 0..dim {
        m[i * dim + i] = scale;
    }
    m
}

// ============================================================================
// Test 1: Qwen Image 2.1 Edit Consumer
// ============================================================================

struct QwenTestTextEncoder {
    include_mask: bool,
}

impl TextEncoderRole for QwenTestTextEncoder {
    fn backend_id(&self) -> &str {
        "qwen-test-vlm"
    }

    fn encode(
        &self,
        role: &str,
        spec: &TextEncode<'_>,
        artifacts: &ArtifactStore,
    ) -> AuthorResult<EncodedHostOutput> {
        let mut hidden = vec![0.25_f32; 16];
        let mut image_spans = Vec::with_capacity(spec.media.len());
        let mut cursor = 2usize;
        for (idx, item) in spec.media.iter().enumerate() {
            let Media::Image(img) = item else {
                continue;
            };
            let host = artifacts.resolve_image(img)?;
            let pixel_sig = f32::from(host.bytes()[0]) / 255.0;
            // Ordered reference weighting: swapping [ref_a, ref_b] changes hidden[0] & hidden[1]!
            hidden[idx % 16] += ((idx + 1) as f32) * (pixel_sig + 0.5);
            image_spans.push(ImageSpan {
                image_index: idx,
                start_token: cursor,
                token_count: 4,
            });
            cursor += 5;
        }
        let mask = self.include_mask.then(|| {
            HostTensor::from_raw(
                TensorDesc::contiguous(vec![1, cursor], DType::U8),
                vec![1u8; cursor],
            )
            .unwrap()
        });
        Ok(EncodedHostOutput {
            hidden: HostTensor::from_f32(&hidden, [1, 16])?,
            layers: Vec::new(),
            mask,
            pooled: None,
            meta: TextMeta {
                token_count: cursor,
                effective_prompt: spec.text.to_owned(),
                image_spans,
                kinds: Vec::new(),
                image_pad_mask: None,
                reference_digests: spec.reference_digests(),
                conditioning_digest: spec.conditioning_digest(role, self.backend_id()),
                backend_id: self.backend_id().to_owned(),
            },
        })
    }
}

#[test]
fn consumer_1_qwen_image_edit() {
    let mut reg = OperationRegistry::new();
    reg.register(&consumer_qwen_image_edit::EDIT_REGISTRATION)
        .unwrap();
    let desc = reg.describe("consumer-qwen", "edit").unwrap();
    assert!(desc.has_needs);
    assert!(desc.media_roles.iter().any(|r| r.field == "references"));

    // Setup multi-slot CheckpointWeightStore (`dit` + `vae`).
    let store = Arc::new(CheckpointWeightStore::new());
    store
        .insert_f32("dit", "ref_k.weight", [16, 16], &diag_matrix(16, 0.5))
        .unwrap();
    store
        .insert_f32("dit", "ref_v.weight", [16, 16], &diag_matrix(16, 0.25))
        .unwrap();
    store
        .insert_f32("dit", "head_early.weight", [16, 16], &diag_matrix(16, 0.4))
        .unwrap();
    store
        .insert_f32("dit", "head_late.weight", [16, 16], &diag_matrix(16, 0.8))
        .unwrap();
    let mut vae_w = vec![0.0_f32; 3 * 16];
    vae_w[0] = 0.5;
    vae_w[16 + 1] = 0.5;
    vae_w[32 + 2] = 0.5;
    store
        .insert_f32("vae", "decode.weight", [3, 16], &vae_w)
        .unwrap();

    let artifacts = Arc::new(Mutex::new(ArtifactStore::new()));
    let (ref_a, ref_b) = {
        let mut art = artifacts.lock().unwrap();
        let a = art.register_image_rgb8(2, 2, vec![20u8; 12]).unwrap();
        let b = art.register_image_rgb8(2, 2, vec![220u8; 12]).unwrap();
        (a, b)
    };

    // Verify `evaluate_needs` includes package `edit_lora` ONLY when references are present!
    let mk_input = |refs: Vec<Image>| consumer_qwen_image_edit::QwenEditInput {
        prompt: "make the fox wear a blue hat".into(),
        references: (!refs.is_empty()).then(|| Bounded::new(refs).unwrap()),
        seed: 77,
        width: 16,
        height: 16,
        steps: 2,
        loras: Loras::empty(),
    };
    let needs_with_refs = reg
        .evaluate_needs(
            "consumer-qwen",
            "edit",
            serde_json::to_value(mk_input(vec![ref_a.clone(), ref_b.clone()])).unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(needs_with_refs.adapters_for_role("dit").len(), 2);
    let needs_text_only = reg
        .evaluate_needs(
            "consumer-qwen",
            "edit",
            serde_json::to_value(mk_input(Vec::new())).unwrap(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(needs_text_only.adapters_for_role("dit").len(), 1);

    let mut session = cpu_session(Arc::clone(&store), "consumer-qwen", "edit");

    let run_once = |session: &mut AuthorSession,
                    include_mask: bool,
                    input: consumer_qwen_image_edit::QwenEditInput| {
        let mut host = SessionRequestHost::new(session)
            .with_artifact_store(Arc::clone(&artifacts))
            .with_text_role("text_encoder", QwenTestTextEncoder { include_mask });
        let tok = host.dispatch_token();
        with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(&tok, consumer_qwen_image_edit::EDIT, req, input))
        })
    };

    // 1. Ordered references `[ref_a, ref_b]` vs swapped `[ref_b, ref_a]`.
    let out_ab = run_once(
        &mut session,
        true,
        mk_input(vec![ref_a.clone(), ref_b.clone()]),
    )
    .expect("Qwen edit [ref_a, ref_b] must succeed");
    assert_eq!(out_ab.latent_shape, vec![1, 16, 2, 2]);
    assert_eq!(out_ab.image_span_count, 2);
    assert_eq!(out_ab.conditional_heads_applied, 2);
    assert_eq!(out_ab.image.size(), [2, 2]);
    assert_eq!(
        out_ab.reference_digests,
        vec![ref_a.content_digest(), ref_b.content_digest()]
    );

    let out_ba = run_once(
        &mut session,
        true,
        mk_input(vec![ref_b.clone(), ref_a.clone()]),
    )
    .expect("Qwen edit [ref_b, ref_a] must succeed");
    assert_eq!(
        out_ba.reference_digests,
        vec![ref_b.content_digest(), ref_a.content_digest()],
        "swapped reference order must be reflected in reference_digests"
    );
    assert_ne!(out_ab.reference_digests, out_ba.reference_digests);
    assert_ne!(out_ab.conditioning_digest, out_ba.conditioning_digest);
    assert!(
        checked_max_abs_diff_f32(&out_ab.pixel_checksum, &out_ba.pixel_checksum).unwrap() > 1e-3,
        "swapping reference order must change conditioned forward output"
    );

    // 2. Negative control: missing required attention mask produces typed refusal.
    let missing_mask_err = run_once(&mut session, false, mk_input(vec![ref_a.clone()]))
        .expect_err("missing attention mask must be refused");
    assert!(matches!(missing_mask_err, AuthorError::InvalidOp { .. }));

    // 3. Negative control: changing adapter on `dit` invalidates derived weight bindings.
    let mut down = vec![0.0_f32; 16];
    let mut up = vec![0.0_f32; 16];
    down[0] = 1.0;
    up[0] = 2.0;
    let delta = LoraLayerDelta::new(
        "head_early",
        16,
        16,
        1,
        1.0,
        down,
        up,
        None,
        LoraFormat::StandardLora,
    )
    .unwrap();
    let lora_set = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
        "qwen_style",
        LoraFormat::StandardLora,
        1.0,
        vec![delta],
    )));
    session
        .push_adapter(
            "qwen_style",
            AdapterOverlay::from_lora_set(lora_set).with_slot("dit"),
        )
        .unwrap();
    let out_adapted = run_once(
        &mut session,
        true,
        mk_input(vec![ref_a.clone(), ref_b.clone()]),
    )
    .expect("adapted Qwen edit must succeed");
    assert!(
        checked_max_abs_diff_f32(&out_ab.pixel_checksum, &out_adapted.pixel_checksum).unwrap()
            > 1e-3,
        "changing adapter must invalidate derived weight bindings and alter output"
    );

    // 4. Negative control: follow-up text-only request has empty reference_digests & zero stale conditioning.
    session.remove_adapter("qwen_style").unwrap();
    let out_text_only = run_once(&mut session, true, mk_input(Vec::new()))
        .expect("follow-up text-only request must succeed");
    assert!(out_text_only.reference_digests.is_empty());
    assert_eq!(out_text_only.image_span_count, 0);
    assert_ne!(
        out_text_only.conditioning_digest,
        out_ab.conditioning_digest
    );
    assert!(
        checked_max_abs_diff_f32(&out_text_only.pixel_checksum, &out_ab.pixel_checksum).unwrap()
            > 1e-3,
        "text-only follow-up must not leak prior reference conditioning"
    );
}

// ============================================================================
// Test 2: Klein Base Consumer
// ============================================================================

struct KleinVariableLengthTextEncoder;

impl TextEncoderRole for KleinVariableLengthTextEncoder {
    fn backend_id(&self) -> &str {
        "klein-varlen-te"
    }

    fn encode(
        &self,
        role: &str,
        spec: &TextEncode<'_>,
        _artifacts: &ArtifactStore,
    ) -> AuthorResult<EncodedHostOutput> {
        let tokens: Vec<&str> = spec.text.split_whitespace().collect();
        let seq_len = tokens.len().max(1);
        let mut data = Vec::with_capacity(seq_len * 4);
        for t in 0..seq_len {
            let word_sig = tokens.get(t).map_or(0.0_f32, |w| (w.len() as f32) * 0.25);
            data.extend_from_slice(&[
                0.1 + word_sig,
                -0.2 + 0.1 * (t as f32),
                0.3,
                -0.1 * word_sig,
            ]);
        }
        Ok(EncodedHostOutput {
            hidden: HostTensor::from_f32(&data, [1, seq_len, 4])?,
            layers: Vec::new(),
            mask: None,
            pooled: None,
            meta: TextMeta {
                token_count: seq_len,
                effective_prompt: spec.text.to_owned(),
                image_spans: Vec::new(),
                kinds: Vec::new(),
                image_pad_mask: None,
                reference_digests: Vec::new(),
                conditioning_digest: spec.conditioning_digest(role, self.backend_id()),
                backend_id: self.backend_id().to_owned(),
            },
        })
    }
}

#[test]
fn consumer_2_klein_base() {
    let mut reg = OperationRegistry::new();
    reg.register(&consumer_klein_base::GENERATE_REGISTRATION)
        .unwrap();
    reg.register(&consumer_klein_base::REJECT_HEUN_ONE_SLOPE_REGISTRATION)
        .unwrap();
    assert!(reg.describe("consumer-klein", "generate").is_some());

    let store = Arc::new(CheckpointWeightStore::new());
    for key in ["q_proj.weight", "k_proj.weight", "v_proj.weight"] {
        store
            .insert_f32("dit", key, [4, 4], &diag_matrix(4, 0.5))
            .unwrap();
    }
    let mut vae_w = vec![0.0_f32; 3 * 4];
    vae_w[0] = 0.5;
    vae_w[4 + 1] = 0.5;
    vae_w[8 + 2] = 0.5;
    store
        .insert_f32("vae", "decode.weight", [3, 4], &vae_w)
        .unwrap();

    let artifacts = Arc::new(Mutex::new(ArtifactStore::new()));
    let mut session = cpu_session(store, "consumer-klein", "generate");

    // 1. Unguided run (branch prompt length = 3 tokens).
    let out_unguided = {
        let mut host = SessionRequestHost::new(&mut session)
            .with_artifact_store(Arc::clone(&artifacts))
            .with_text_role("text_encoder", KleinVariableLengthTextEncoder);
        let tok = host.dispatch_token();
        with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(
                &tok,
                consumer_klein_base::GENERATE,
                req,
                consumer_klein_base::KleinInput {
                    prompt: "bright alpine lake".into(),
                    uncond_prompt: String::new(),
                    seed: 19,
                    steps: 3,
                    guided: false,
                    guidance_scale: 3.5,
                },
            ))
        })
        .expect("unguided Klein Base must succeed")
    };
    assert_eq!(out_unguided.latent_shape, vec![1, 4, 4]);
    assert_eq!(
        (out_unguided.cond_tokens, out_unguided.uncond_tokens),
        (3, 1)
    );
    assert!(!out_unguided.guided);
    assert_eq!(out_unguided.image.size(), [2, 2]);

    // 2. Guided run (3 intervals, branch-specific lengths 3 vs 1, scale = 3.5):
    //    MUST commit exactly 3 times (3 sampling graph executions, NOT 6!).
    let mut progress_steps = Vec::new();
    let (out_guided, total_graph_runs) = {
        let mut host = SessionRequestHost::new(&mut session)
            .with_artifact_store(Arc::clone(&artifacts))
            .with_text_role("text_encoder", KleinVariableLengthTextEncoder)
            .with_progress_cb(|step, total, msg| {
                if msg == "sampling" {
                    progress_steps.push((step, total));
                }
            });
        let tok = host.dispatch_token();
        let out = with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(
                &tok,
                consumer_klein_base::GENERATE,
                req,
                consumer_klein_base::KleinInput {
                    prompt: "bright alpine lake".into(),
                    uncond_prompt: String::new(),
                    seed: 19,
                    steps: 3,
                    guided: true,
                    guidance_scale: 3.5,
                },
            ))
        })
        .expect("guided Klein Base must succeed");
        (out, host.run_io_history().len())
    };
    assert_eq!(out_guided.latent_shape, vec![1, 4, 4]);
    assert_eq!((out_guided.cond_tokens, out_guided.uncond_tokens), (3, 1));
    assert!(out_guided.guided);
    assert_eq!(
        progress_steps,
        vec![(1, 3), (2, 3), (3, 3)],
        "3 guided intervals must commit and report completed intervals 1..=3, never 6"
    );
    // 3 sampling step executions + 1 final VAE decode execution == 4 total graph runs (NOT 7!).
    assert_eq!(
        total_graph_runs, 4,
        "expected 3 guided sample executions + 1 decode == 4, got {total_graph_runs}"
    );
    assert!(
        checked_max_abs_diff_f32(&out_unguided.pixel_checksum, &out_guided.pixel_checksum).unwrap()
            > 1e-4,
        "CFG guided output must differ from unguided output"
    );
    // Verify visible WebP image bytes are staged in ArtifactStore.
    let encoded_bytes = artifacts
        .lock()
        .unwrap()
        .resolve_image_encoded_bytes(&out_guided.image)
        .unwrap()
        .to_vec();
    assert!(!encoded_bytes.is_empty());

    // 3. Negative control: nonterminal Heun one-slope `step_op` fails BEFORE recording!
    {
        let mut host = SessionRequestHost::new(&mut session);
        let tok = host.dispatch_token();
        let err = with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(&tok, consumer_klein_base::REJECT_HEUN_ONE_SLOPE, req, 19u64))
        })
        .expect_err("nonterminal Heun one-slope step_op must fail");
        assert!(matches!(err, AuthorError::InvalidOp { .. }));
        assert!(
            host.run_io_history().is_empty(),
            "Heun one-slope refusal must happen BEFORE recording/execution"
        );
    }
}

// ============================================================================
// Test 3: Coupled Video & Audio Consumer
// ============================================================================

#[test]
fn consumer_3_coupled_av() {
    let mut reg = OperationRegistry::new();
    reg.register(&consumer_coupled_av::GENERATE_AV_REGISTRATION)
        .unwrap();
    let desc = reg.describe("consumer-av", "generate_av").unwrap();
    assert_eq!(desc.ranks, &[1usize, 2][..]);

    let store = Arc::new(CheckpointWeightStore::new());
    store
        .insert_f32("dit", "v_proj.weight", [4, 4], &diag_matrix(4, 0.25))
        .unwrap();
    store
        .insert_f32("dit", "a_proj.weight", [4, 4], &diag_matrix(4, 0.5))
        .unwrap();
    let mut vvae_w = vec![0.0_f32; 3 * 4];
    vvae_w[0] = 0.5;
    vvae_w[4 + 1] = 0.5;
    vvae_w[8 + 2] = 0.5;
    store
        .insert_f32("video_vae", "decode.weight", [3, 4], &vvae_w)
        .unwrap();
    store
        .insert_f32("audio_vae", "vocoder.weight", [4, 4], &diag_matrix(4, 0.75))
        .unwrap();

    let artifacts = Arc::new(Mutex::new(ArtifactStore::new()));
    let mut session = cpu_session(store, "consumer-av", "generate_av");

    // 1. Clean 3-step baseline run.
    let baseline = {
        let mut host =
            SessionRequestHost::new(&mut session).with_artifact_store(Arc::clone(&artifacts));
        let tok = host.dispatch_token();
        with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(
                &tok,
                consumer_coupled_av::GENERATE_AV,
                req,
                consumer_coupled_av::CoupledAvInput {
                    prompt: "waves crashing on shore".into(),
                    seed: 101,
                    steps: 3,
                    keep_snapshot: false,
                    retry_on_error: false,
                },
            ))
        })
        .expect("baseline coupled A/V run must succeed")
    };
    assert_eq!(baseline.final_version, 3);
    assert_eq!(baseline.retries_recovered, 0);
    assert!(baseline.video.has_audio());
    assert_eq!(baseline.video.frame_count(), 1);
    assert_eq!(baseline.audio_samples, 16);

    // 2. Negative control (a): inject slot-2 failure during advance -> atomic rollback preserves
    //    both original video & audio versions/bytes, and retry produces bit-exact match!
    let retried = {
        let mut host =
            SessionRequestHost::new(&mut session).with_artifact_store(Arc::clone(&artifacts));
        host.fail_next_commit_on_slot(1);
        let tok = host.dispatch_token();
        with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(
                &tok,
                consumer_coupled_av::GENERATE_AV,
                req,
                consumer_coupled_av::CoupledAvInput {
                    prompt: "waves crashing on shore".into(),
                    seed: 101,
                    steps: 3,
                    keep_snapshot: false,
                    retry_on_error: true,
                },
            ))
        })
        .expect("retried coupled A/V after slot-2 failure must recover cleanly")
    };
    assert_eq!(retried.retries_recovered, 1);
    assert_eq!(retried.final_version, 3);
    assert_eq!(retried.final_video_head, baseline.final_video_head);
    assert_eq!(retried.final_audio_head, baseline.final_audio_head);

    // 3. Negative control (b): keep 1 explicit `state.snapshot()` while running 15 advances ->
    //    snapshot remains readable while all 14 other overwritten histories expire (O(1) tensors)!
    {
        let mut host =
            SessionRequestHost::new(&mut session).with_artifact_store(Arc::clone(&artifacts));
        let tok = host.dispatch_token();
        let out15 = with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(
                &tok,
                consumer_coupled_av::GENERATE_AV,
                req,
                consumer_coupled_av::CoupledAvInput {
                    prompt: "long sequence".into(),
                    seed: 202,
                    steps: 15,
                    keep_snapshot: true,
                    retry_on_error: false,
                },
            ))
        })
        .expect("15-step coupled A/V with snapshot must succeed");
        assert_eq!(out15.final_version, 15);
        let snap_head = out15
            .snapshot_video_head
            .expect("v0 snapshot head must be preserved");
        assert_ne!(
            snap_head, out15.final_video_head,
            "v0 snapshot must hold initial value distinct from final step 15 value"
        );
        // Live tensors before final drop are bounded O(1) (NOT 2*15 = 30+!).
        let live_after = host.session().tensor_store().live_tensor_count();
        assert!(
            live_after <= 8,
            "expected O(1) live tensors after 15 coupled advances with 1 snapshot, got {live_after}"
        );
    }
    assert_eq!(session.tensor_store().live_tensor_count(), 0);

    // 4. Negative control (c): cancel mid-flight & reuse healthy next request on same session!
    let cancel_spec = cpu_spec(2, "consumer-av", "generate_av");
    cancel_spec.cancel();
    session.set_request_spec(cancel_spec);
    {
        let mut host =
            SessionRequestHost::new(&mut session).with_artifact_store(Arc::clone(&artifacts));
        let tok = host.dispatch_token();
        let err = with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(
                &tok,
                consumer_coupled_av::GENERATE_AV,
                req,
                consumer_coupled_av::CoupledAvInput {
                    prompt: "cancelled".into(),
                    seed: 303,
                    steps: 4,
                    keep_snapshot: false,
                    retry_on_error: false,
                },
            ))
        })
        .expect_err("cancelled request must fail with AuthorError::Cancelled");
        assert!(matches!(err, AuthorError::Cancelled));
    }
    session.drain_ephemeral_keep_pinned();
    session.set_request_spec(cpu_spec(3, "consumer-av", "generate_av"));
    {
        let mut host =
            SessionRequestHost::new(&mut session).with_artifact_store(Arc::clone(&artifacts));
        let tok = host.dispatch_token();
        let reused = with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(
                &tok,
                consumer_coupled_av::GENERATE_AV,
                req,
                consumer_coupled_av::CoupledAvInput {
                    prompt: "healthy reuse".into(),
                    seed: 101,
                    steps: 3,
                    keep_snapshot: false,
                    retry_on_error: false,
                },
            ))
        })
        .expect("follow-up healthy request after cancellation must succeed");
        assert_eq!(reused.final_video_head, baseline.final_video_head);
        assert_eq!(reused.final_audio_head, baseline.final_audio_head);
    }
}

// ============================================================================
// Test 4: Workflow-Only Consumer (Zero Ops forwards!)
// ============================================================================

#[test]
fn consumer_4_workflow_only() {
    let mut reg = OperationRegistry::new();
    reg.register(&consumer_workflow_only::PROCESS_ITEM_REGISTRATION)
        .unwrap();
    reg.register(&consumer_workflow_only::RUN_WORKFLOW_REGISTRATION)
        .unwrap();
    let wf_desc = reg.describe("consumer-workflow", "run_workflow").unwrap();
    assert!(wf_desc.media_roles.iter().any(|r| r.field == "images"));

    struct QueuedChild {
        payload: String,
        cancel: CancelToken,
        completer: ChildCompleter,
    }

    struct StepReversePermit(Arc<Mutex<VecDeque<(usize, QueuedChild)>>>);

    impl ChildWaitPermit for StepReversePermit {
        fn suspend_for_child_wait(&self) -> AuthorResult<PermitReleaseGuard> {
            let mut q = self.0.lock().unwrap();
            while let Some((slot, item)) = q.pop_front() {
                if item.cancel.is_cancelled() {
                    item.completer.complete(Err(AuthorError::ChildCancelled {
                        call_index: slot as u64,
                    }));
                    continue;
                }
                let parsed: consumer_workflow_only::WorkItem =
                    serde_json::from_str(&item.payload).unwrap();
                let out = consumer_workflow_only::WorkItemResult {
                    index: parsed.index,
                    image: parsed.image,
                };
                item.completer
                    .complete(Ok(serde_json::to_string(&out).unwrap()));
                break;
            }
            Ok(PermitReleaseGuard::noop())
        }
    }

    struct ReverseOrderDispatcher {
        submitted_payloads: Arc<Mutex<Vec<String>>>,
        queued: Arc<Mutex<Vec<QueuedChild>>>,
        step_order: Arc<Mutex<VecDeque<(usize, QueuedChild)>>>,
        target_count: usize,
    }

    impl ChildDispatcher for ReverseOrderDispatcher {
        fn submit(
            &self,
            call_index: u64,
            op_module: &str,
            op_export: &str,
            payload_json: String,
            child_cancel: CancelToken,
        ) -> AuthorResult<PendingChild> {
            assert_eq!(
                (op_module, op_export),
                ("consumer-workflow", "process_item")
            );
            self.submitted_payloads
                .lock()
                .unwrap()
                .push(payload_json.clone());
            let (pending, completer) =
                PendingChild::channel(call_index, child_cancel.clone(), || {});
            let mut q = self.queued.lock().unwrap();
            q.push(QueuedChild {
                payload: payload_json,
                cancel: child_cancel,
                completer,
            });
            if q.len() == self.target_count {
                let items: Vec<QueuedChild> = std::mem::take(&mut *q);
                let mut order = self.step_order.lock().unwrap();
                for (slot, item) in items.into_iter().enumerate().rev() {
                    order.push_back((slot, item));
                }
            }
            Ok(pending)
        }

        fn wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
            Some(Arc::new(StepReversePermit(Arc::clone(&self.step_order))))
        }
    }

    // Stage 4 immutable Image handles in ArtifactStore (large raw pixel buffers
    // live ONLY in ArtifactStore, NEVER in serialized child JSON payloads!).
    let artifacts = Arc::new(Mutex::new(ArtifactStore::new()));
    let images = {
        let mut art = artifacts.lock().unwrap();
        let mut imgs = Vec::new();
        for i in 0..4u8 {
            // 32x32 RGB = 3072 raw bytes per image; handle JSON must stay tiny (< 512 B)!
            imgs.push(
                art.register_image_rgb8(32, 32, vec![i.wrapping_mul(40); 32 * 32 * 3])
                    .unwrap(),
            );
        }
        Bounded::<Image, 16>::new(imgs).unwrap()
    };

    // 1. Reverse completion `[3, 2, 1, 0]` + compact handle-only JSON payloads!
    let mut session = cpu_session(
        Arc::new(CheckpointWeightStore::new()),
        "consumer-workflow",
        "run_workflow",
    );
    let payloads_1 = Arc::new(Mutex::new(Vec::new()));
    let disp_1 = Arc::new(ReverseOrderDispatcher {
        submitted_payloads: Arc::clone(&payloads_1),
        queued: Arc::new(Mutex::new(Vec::new())),
        step_order: Arc::new(Mutex::new(VecDeque::new())),
        target_count: 4,
    });
    let out_rev = {
        let mut host = SessionRequestHost::new(&mut session)
            .with_artifact_store(Arc::clone(&artifacts))
            .with_child_dispatcher(disp_1);
        let tok = host.dispatch_token();
        with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(
                &tok,
                consumer_workflow_only::RUN_WORKFLOW,
                req,
                consumer_workflow_only::WorkflowInput {
                    images: images.clone(),
                    cancel_slot: None,
                },
            ))
        })
        .expect("workflow reverse completion must succeed")
    };
    assert_eq!(out_rev.completion_order, vec![3, 2, 1, 0]);
    assert!(out_rev.outcomes.iter().all(|o| o.is_ok()));
    let captured_payloads = payloads_1.lock().unwrap();
    assert_eq!(captured_payloads.len(), 4);
    for p in captured_payloads.iter() {
        assert!(p.contains("artifact_id"));
        assert!(
            p.len() < 1024,
            "child payload must carry compact immutable handles, NOT raw pixel bytes (len={})",
            p.len()
        );
    }

    // 2. Independent cancellation of slot 1 (`ChildCancelled`), siblings & parent unaffected!
    let disp_cancel = Arc::new(ReverseOrderDispatcher {
        submitted_payloads: Arc::new(Mutex::new(Vec::new())),
        queued: Arc::new(Mutex::new(Vec::new())),
        step_order: Arc::new(Mutex::new(VecDeque::new())),
        target_count: 4,
    });
    let out_cancel = {
        let mut host = SessionRequestHost::new(&mut session)
            .with_artifact_store(Arc::clone(&artifacts))
            .with_child_dispatcher(disp_cancel);
        let tok = host.dispatch_token();
        with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(
                &tok,
                consumer_workflow_only::RUN_WORKFLOW,
                req,
                consumer_workflow_only::WorkflowInput {
                    images: images.clone(),
                    cancel_slot: Some(1),
                },
            ))
        })
        .expect("cancelling slot 1 must not cancel parent or siblings")
    };
    assert!(out_cancel.outcomes[1].is_canceled());
    assert!(out_cancel.outcomes[0].is_ok());
    assert!(out_cancel.outcomes[2].is_ok());
    assert!(out_cancel.outcomes[3].is_ok());

    // 3. `ChildWaitPermit` Mode A (real GPU grant release & reacquire — deadlocks without release!).
    struct SingleGpuGrant {
        held: Mutex<bool>,
        cv: Condvar,
        releases: AtomicUsize,
        reacquires: AtomicUsize,
    }
    impl SingleGpuGrant {
        fn acquire(&self) {
            let mut g = self.held.lock().unwrap();
            while *g {
                g = self.cv.wait(g).unwrap();
            }
            *g = true;
        }
        fn release(&self) {
            *self.held.lock().unwrap() = false;
            self.releases.fetch_add(1, Ordering::Relaxed);
            self.cv.notify_all();
        }
    }
    struct RealPermit(Arc<SingleGpuGrant>);
    impl ChildWaitPermit for RealPermit {
        fn suspend_for_child_wait(&self) -> AuthorResult<PermitReleaseGuard> {
            self.0.release();
            let g = Arc::clone(&self.0);
            Ok(PermitReleaseGuard::new(move || {
                g.acquire();
                g.reacquires.fetch_add(1, Ordering::Relaxed);
            }))
        }
    }
    struct GrantAcquiringDispatcher(Arc<SingleGpuGrant>);
    impl ChildDispatcher for GrantAcquiringDispatcher {
        fn submit(
            &self,
            call_index: u64,
            _: &str,
            _: &str,
            payload_json: String,
            child_cancel: CancelToken,
        ) -> AuthorResult<PendingChild> {
            let (p, c) = PendingChild::channel(call_index, child_cancel, || {});
            let grant = Arc::clone(&self.0);
            std::thread::spawn(move || {
                grant.acquire();
                let item: consumer_workflow_only::WorkItem =
                    serde_json::from_str(&payload_json).unwrap();
                grant.release();
                let res = consumer_workflow_only::WorkItemResult {
                    index: item.index,
                    image: item.image,
                };
                c.complete(Ok(serde_json::to_string(&res).unwrap()));
            });
            Ok(p)
        }
    }

    let gpu_grant = Arc::new(SingleGpuGrant {
        held: Mutex::new(false),
        cv: Condvar::new(),
        releases: AtomicUsize::new(0),
        reacquires: AtomicUsize::new(0),
    });
    gpu_grant.acquire();
    {
        let mut host = SessionRequestHost::new(&mut session)
            .with_artifact_store(Arc::clone(&artifacts))
            .with_child_dispatcher(Arc::new(GrantAcquiringDispatcher(Arc::clone(&gpu_grant))))
            .with_wait_permit(Arc::new(RealPermit(Arc::clone(&gpu_grant))));
        let tok = host.dispatch_token();
        let out_wait = with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(
                &tok,
                consumer_workflow_only::RUN_WORKFLOW,
                req,
                consumer_workflow_only::WorkflowInput {
                    images: images.clone(),
                    cancel_slot: None,
                },
            ))
        })
        .expect("workflow parent releasing GPU grant must not deadlock");
        assert!(out_wait.outcomes.iter().all(|o| o.is_ok()));
    }
    assert!(*gpu_grant.held.lock().unwrap());
    assert!(gpu_grant.releases.load(Ordering::Relaxed) >= 1);
    assert!(gpu_grant.reacquires.load(Ordering::Relaxed) >= 1);
    gpu_grant.release();

    // 4. `ChildWaitPermit` Mode B (typed refusal — NEVER a silent no-op!).
    struct RefusingPermit;
    impl ChildWaitPermit for RefusingPermit {
        fn suspend_for_child_wait(&self) -> AuthorResult<PermitReleaseGuard> {
            Err(AuthorError::Unsupported {
                op: "ChildWaitPermit::suspend_for_child_wait".into(),
                detail: "exclusive GPU grant cannot be released for nested wait".into(),
            })
        }
    }
    struct ParkedDispatcher {
        cancelled: Arc<AtomicBool>,
        completers: Mutex<Vec<ChildCompleter>>,
    }
    impl ChildDispatcher for ParkedDispatcher {
        fn submit(
            &self,
            call_index: u64,
            _: &str,
            _: &str,
            _: String,
            child_cancel: CancelToken,
        ) -> AuthorResult<PendingChild> {
            let cancelled_flag = Arc::clone(&self.cancelled);
            let (p, completer) = PendingChild::channel(call_index, child_cancel, move || {
                cancelled_flag.store(true, Ordering::Release);
            });
            // Keep `completer` alive on the dispatcher so initial poll returns Pending.
            self.completers.lock().unwrap().push(completer);
            Ok(p)
        }
    }

    let child_cancelled_on_refusal = Arc::new(AtomicBool::new(false));
    {
        let mut host = SessionRequestHost::new(&mut session)
            .with_artifact_store(Arc::clone(&artifacts))
            .with_child_dispatcher(Arc::new(ParkedDispatcher {
                cancelled: Arc::clone(&child_cancelled_on_refusal),
                completers: Mutex::new(Vec::new()),
            }))
            .with_wait_permit(Arc::new(RefusingPermit));
        let err = with_request(&mut host, |req| {
            let child = req.spawn(
                consumer_workflow_only::PROCESS_ITEM,
                consumer_workflow_only::WorkItem {
                    index: 0,
                    image: images[0].clone(),
                },
            );
            block_on(child)
        })
        .expect_err("refusing ChildWaitPermit must return typed AuthorError::Unsupported");
        assert!(matches!(err, AuthorError::Unsupported { .. }));
    }
    assert!(child_cancelled_on_refusal.load(Ordering::Acquire));
}

// ============================================================================
// Test 5: Stateful / Routed Network Consumer (multi-chunk `tensorfs` `read_rows`
// beyond 64 MiB boundary + disjoint MoE routing + `write_slice` rollback)
// ============================================================================

struct TensorFsEmbedderRole {
    checkpoint: Arc<TfsCheckpoint>,
}

impl TextEncoderRole for TensorFsEmbedderRole {
    fn backend_id(&self) -> &str {
        "tensorfs-read-rows-embedder"
    }

    fn encode(
        &self,
        role: &str,
        spec: &TextEncode<'_>,
        _artifacts: &ArtifactStore,
    ) -> AuthorResult<EncodedHostOutput> {
        let row_ids: Vec<u64> = spec
            .text
            .split(',')
            .map(|tok| {
                tok.trim()
                    .parse::<u64>()
                    .map_err(|e| AuthorError::InvalidOp {
                        op: "TensorFsEmbedderRole::encode".into(),
                        detail: format!("invalid token id {tok:?}: {e}"),
                    })
            })
            .collect::<AuthorResult<_>>()?;
        let raw = self
            .checkpoint
            .read_rows("language_model", "embed_tokens.weight", &row_ids)
            .map_err(|e| AuthorError::InvalidOp {
                op: "TensorFsEmbedderRole::read_rows".into(),
                detail: e.to_string(),
            })?;
        let hidden = HostTensor::from_raw(
            TensorDesc::contiguous(vec![1, row_ids.len(), 4], DType::F32),
            raw,
        )?;
        Ok(EncodedHostOutput {
            hidden,
            layers: Vec::new(),
            mask: None,
            pooled: None,
            meta: TextMeta {
                token_count: row_ids.len(),
                effective_prompt: spec.text.to_owned(),
                image_spans: Vec::new(),
                kinds: Vec::new(),
                image_pad_mask: None,
                reference_digests: Vec::new(),
                conditioning_digest: spec.conditioning_digest(role, self.backend_id()),
                backend_id: self.backend_id().to_owned(),
            },
        })
    }
}

#[test]
fn consumer_5_routed_stateful() {
    let mut reg = OperationRegistry::new();
    reg.register(&consumer_routed_stateful::STEP_ROUTED_REGISTRATION)
        .unwrap();
    assert!(reg.describe("consumer-routed", "step_routed").is_some());

    // 1. Construct a REAL 3-chunk `tensorfs` checkpoint where chunk 0 = 32 MiB, chunk 1 = 32 MiB
    //    (deduplicated CAS blob!), and chunk 2 = 4 KiB starting at EXACT byte offset 64 MiB
    //    (`64 * 1024 * 1024 = 67_108_864`, row_id = `4_194_304`)!
    let dir = tempfile::tempdir().unwrap();
    let tfs_store = TfsStore::shared(dir.path()).unwrap();

    let chunk_32m = 32 * 1024 * 1024usize;
    let mut c0 = vec![0u8; chunk_32m];
    // Row 0 in chunk 0: [1.0, 1.0, 0.5, 0.5]
    for (i, v) in [1.0_f32, 1.0, 0.5, 0.5].iter().enumerate() {
        c0[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut c2 = vec![0u8; 4096];
    let tok_expert0 = [2.0_f32, -2.0, 1.0, 1.0];
    let tok_expert1 = [-2.0_f32, 2.0, 1.0, 1.0];
    for (i, v) in tok_expert0.iter().enumerate() {
        c2[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in tok_expert1.iter().enumerate() {
        c2[16 + i * 4..16 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    let o0 = tfs_store.put_bytes(&c0).unwrap();
    drop(c0);
    let o2 = tfs_store.put_bytes(&c2).unwrap();

    let total_bytes = (chunk_32m as u64) * 2 + 4096;
    let num_rows = total_bytes / 16; // 4 F32 elements = 16 B/row
    let row_chunk2_0: u64 = (64 * 1024 * 1024) / 16; // 4_194_304 — chunk 2, offset 0 (beyond 64 MiB!)
    let row_chunk2_1: u64 = row_chunk2_0 + 1; // 4_194_305 — chunk 2, offset 16

    let comp = TfsComponent {
        name: "language_model".into(),
        class: TfsClassRef::new("test", "1", "Embedding"),
        config: Default::default(),
        tensors: vec![TfsTensor {
            key: "embed_tokens.weight".into(),
            dtype: TfsDtype::F32,
            shape: vec![num_rows, 4],
            body: TfsBody::Data(TfsLocation {
                chunk: 0,
                offset: 0,
                length: total_bytes,
            }),
        }],
        ..Default::default()
    };
    let header =
        TfsHeader::new(vec![o0.clone(), o0, o2], None, vec![comp], BTreeMap::new()).unwrap();
    let hdr_ref = tfs_store.put_bytes(&header.to_cbor().unwrap()).unwrap();
    let checkpoint = Arc::new(tfs_store.checkpoint(&hdr_ref).unwrap());

    // 2. Mount MoE weights on CheckpointWeightStore (`blocks.0.moe.*`) with disjoint experts:
    //    router gate: row 0 = [1, -1, 0, 0] (picks expert 0 for [2, -2, ...]),
    //                 row 1 = [-1, 1, 0, 0] (picks expert 1 for [-2, 2, ...]).
    //    expert 0: SwiGLU with gate=I, up=+2*I, down=I.
    //    expert 1: SwiGLU with gate=I, up=-3*I, down=I.
    let weights = Arc::new(CheckpointWeightStore::new());
    weights
        .insert_f32(
            "model",
            "blocks.0.moe.gate.weight",
            [2, 4],
            &[1.0, -1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
        )
        .unwrap();
    weights
        .insert_f32(
            "model",
            "blocks.0.moe.experts.0.gate_proj.weight",
            [4, 4],
            &diag_matrix(4, 1.0),
        )
        .unwrap();
    weights
        .insert_f32(
            "model",
            "blocks.0.moe.experts.0.up_proj.weight",
            [4, 4],
            &diag_matrix(4, 2.0),
        )
        .unwrap();
    weights
        .insert_f32(
            "model",
            "blocks.0.moe.experts.0.down_proj.weight",
            [4, 4],
            &diag_matrix(4, 1.0),
        )
        .unwrap();
    weights
        .insert_f32(
            "model",
            "blocks.0.moe.experts.1.gate_proj.weight",
            [4, 4],
            &diag_matrix(4, 1.0),
        )
        .unwrap();
    weights
        .insert_f32(
            "model",
            "blocks.0.moe.experts.1.up_proj.weight",
            [4, 4],
            &diag_matrix(4, -3.0),
        )
        .unwrap();
    weights
        .insert_f32(
            "model",
            "blocks.0.moe.experts.1.down_proj.weight",
            [4, 4],
            &diag_matrix(4, 1.0),
        )
        .unwrap();

    let mut session = cpu_session(weights, "consumer-routed", "step_routed");
    let query = format!("{row_chunk2_0},{row_chunk2_1}");

    let (out, live_before_drop) = {
        let mut host = SessionRequestHost::new(&mut session).with_text_role(
            "embedder",
            TensorFsEmbedderRole {
                checkpoint: Arc::clone(&checkpoint),
            },
        );
        // Arm commit failure on the tentative `write_slice` state cache update!
        host.fail_next_commit_on_slot(0);
        let tok = host.dispatch_token();

        let out = with_request(&mut host, |req| {
            block_on(reg.dispatch_typed(
                &tok,
                consumer_routed_stateful::STEP_ROUTED,
                req,
                consumer_routed_stateful::RoutedInput {
                    token_query: query,
                    cache_slots: 3,
                    write_pos: 1,
                    expect_abort_rollback: true,
                },
            ))
        })
        .expect("routed stateful consumer must succeed");
        let live = host.session().tensor_store().live_tensor_count();
        (out, live)
    };

    // Bounded residency: tiny live tensor count during request, 0 after host drop!
    assert!(
        live_before_drop <= 6,
        "routed stateful consumer residency must stay bounded, got {live_before_drop}"
    );
    assert_eq!(session.tensor_store().live_tensor_count(), 0);

    // Verify chunk-2 `read_rows` gathered both rows from beyond the 64 MiB boundary!
    let expected_gathered: Vec<f32> = tok_expert0
        .iter()
        .chain(tok_expert1.iter())
        .copied()
        .collect();
    assert_eq!(out.gathered_rows, expected_gathered);

    // Verify disjoint expert routing matches exact analytical SwiGLU outputs!
    let swiglu = |x: f32, scale: f32| (x / (1.0_f32 + (-x).exp())) * (scale * x);
    let expected_tok0: Vec<f32> = tok_expert0.iter().map(|&x| swiglu(x, 2.0)).collect();
    let expected_tok1: Vec<f32> = tok_expert1.iter().map(|&x| swiglu(x, -3.0)).collect();
    assert!(
        checked_max_abs_diff_f32(&out.routed_out[0..4], &expected_tok0).unwrap() < 1e-4,
        "token 0 must route strictly to expert 0: got {:?}, expected {:?}",
        &out.routed_out[0..4],
        expected_tok0
    );
    assert!(
        checked_max_abs_diff_f32(&out.routed_out[4..8], &expected_tok1).unwrap() < 1e-4,
        "token 1 must route strictly to expert 1: got {:?}, expected {:?}",
        &out.routed_out[4..8],
        expected_tok1
    );
    assert!(out.routed_out[0] > 0.0 && out.routed_out[5] < 0.0);

    // Verify failed tentative `write_slice` rolled back cleanly (unchanged committed prefix & slot 1).
    let expected_init: Vec<f32> = (1..=12).map(|v| v as f32).collect();
    assert_eq!(
        out.cache_after_abort.as_deref(),
        Some(expected_init.as_slice()),
        "failed tentative write_slice must restore overwritten region and preserve committed prefix"
    );

    // Verify committed `write_slice` updated ONLY row 1 while leaving committed prefix row 0
    // (`[1, 2, 3, 4]`) and trailing row 2 (`[9, 10, 11, 12]`) untouched!
    assert_eq!(out.cache_version, 1);
    assert_eq!(&out.cache_after_commit[0..4], &[1.0, 2.0, 3.0, 4.0]);
    assert!(
        checked_max_abs_diff_f32(&out.cache_after_commit[4..8], &expected_tok0).unwrap() < 1e-4
    );
    assert_eq!(&out.cache_after_commit[8..12], &[9.0, 10.0, 11.0, 12.0]);
}

#[test]
fn strassen_prelude_model_choice_derive_wire_schema_and_model_inputs() {
    use strassen::__private::cozy_plugin_spec::{ModelChoice as _, ModelInputs as _};
    use strassen::prelude::*;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ModelChoice)]
    enum PreludeAudioMode {
        #[default]
        Original,
        Generate,
        #[cozy(rename = "2160p")]
        Uhd4k,
    }

    #[derive(Debug, PartialEq, ModelInputs)]
    #[cozy(entrypoint = "mix", summary = "Prelude ModelChoice test.")]
    struct PreludeMixInput {
        #[cozy(choice, default)]
        audio: PreludeAudioMode,
        #[cozy(choice)]
        opt_audio: Option<PreludeAudioMode>,
    }

    #[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, WireSchema)]
    struct PreludeMixOutput {
        chosen: PreludeAudioMode,
    }

    assert_eq!(PreludeAudioMode::CHOICES, &["original", "generate", "2160p"]);
    assert_eq!(PreludeAudioMode::Uhd4k.as_wire_str(), "2160p");
    assert_eq!(
        PreludeAudioMode::from_wire_str("audio", "generate").unwrap(),
        PreludeAudioMode::Generate
    );
    assert!(PreludeAudioMode::from_wire_str("audio", "nope").is_err());

    // WireSchema generated by StrassenModelChoice works standalone and inside #[derive(WireSchema)].
    assert_eq!(
        PreludeAudioMode::wire_schema_json(),
        serde_json::json!({ "literal": ["original", "generate", "2160p"] })
    );
    assert_eq!(
        PreludeMixOutput::wire_schema_json(),
        serde_json::json!({
            "kind": "record",
            "fields": [{
                "name": "chosen",
                "schema": { "literal": ["original", "generate", "2160p"] },
            }],
        })
    );

    // Works inside #[derive(strassen::prelude::ModelInputs)] end-to-end.
    let parsed = PreludeMixInput::from_wire_value(serde_json::json!({
        "opt_audio": "2160p"
    }))
    .expect("prelude ModelInputs parses ModelChoice");
    assert_eq!(parsed.audio, PreludeAudioMode::Original);
    assert_eq!(parsed.opt_audio, Some(PreludeAudioMode::Uhd4k));
    let roundtrip = PreludeMixInput::from_wire_value(parsed.to_wire_value().unwrap())
        .expect("wire round-trip succeeds");
    assert_eq!(roundtrip, parsed);
}
