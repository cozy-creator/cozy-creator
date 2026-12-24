//! Milestone 1 integration proof suite for `cr-445` (`strassen` native LLM API + `qwen-lm::qwen3`).
//!
//! Strict author-boundary discipline:
//! - Every user/caller function inside `mod user_pkg` imports **ONLY `strassen::prelude::*` and
//!   `qwen_lm::qwen3`** — ZERO `Engine`, `AuthorSession`, `SessionRequestHost`, `varena`,
//!   `DeviceTensorStore`, `HardwareBudget`, or backend imports!
//! - The test harness below wires `AuthorSession` + `SessionRequestHost` + `with_request` and
//!   verifies every Milestone 1 & `GEMINI-NEXT-8.md` §4 invariant.

#![forbid(unsafe_code)]

use std::future::{Future, IntoFuture};
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{
    AuthorError, AuthorSession, CheckpointWeightStore, OperationId, RequestSpec,
};
use strassen::exec::planner::VMM_PAGE_GRANULARITY_BYTES;
use strassen::prelude::{
    Bounded, Chat, DetokenizeOpts, DraftPolicy, GenerateOptions, Grammar, LayerPack, Part,
    Penalties, Reasoning, Sampling, StopReason, Stream, Tap, Taps, TextEncode, TokenizeOpts,
    Tokens, Turn, Usage, UserPart,
};
use strassen::tokenizer::Tokenizer;
use strassen::{Engine, HardwareBudget, SmArch};
use qwen_lm::qwen3::{self, Qwen3Config};

// ============================================================================
// Prelude-only user package module (statically proves ZERO raw backend access!)
// ============================================================================

mod user_pkg {
    use strassen::prelude::*;
    use qwen_lm::qwen3;

    pub(super) struct EncodeAndConsumeOutcome {
        pub(super) hidden_shape: Vec<usize>,
        pub(super) layer_shapes: Vec<Vec<usize>>,
        pub(super) downstream_shape: Vec<usize>,
        pub(super) layer0_head: Vec<f32>,
        pub(super) layer1_head: Vec<f32>,
        pub(super) padded_tail_zero: bool,
        pub(super) downstream_vals: Vec<f32>,
        pub(super) mask_len: usize,
        pub(super) backend_id: String,
    }

    /// Encode a prompt headlessly with `&qwen3::MODEL` (NO LM head weights in checkpoint!) into
    /// selected mixed taps `[BlockOut(0), FinalNorm]` and feed `encoded.hidden` directly into a
    /// downstream DiT projection on device.
    pub(super) async fn encode_and_consume(
        req: &mut Request<'_>,
        prompt: &str,
        drop_prefix: u32,
        pad_to: u32,
        on_after_encode: impl FnOnce(),
    ) -> Result<EncodeAndConsumeOutcome> {
        let spec = TextEncode::chat(&qwen3::MODEL, prompt)
            .with_taps(Taps::new(
                vec![Tap::BlockOut(0), Tap::FinalNorm],
                LayerPack::Concat,
            ))
            .with_drop_prefix(drop_prefix)
            .with_pad_to(pad_to);

        let encoded = req.encode_text("text_encoder", &spec).await?;
        let hidden_shape = encoded.hidden.shape().to_vec();
        let layer_shapes: Vec<Vec<usize>> =
            encoded.layers.iter().map(|t| t.shape().to_vec()).collect();
        let mask_len = encoded.mask.as_ref().map_or(0, |m| m.shape()[1]);

        // Notify harness to zero transfer counters right before the downstream `req.compute`
        // so we prove ZERO H2D / ZERO D2H copies between `encode_text` and downstream compute!
        on_after_encode();

        let downstream = req
            .compute(&encoded.hidden, |ops, h| {
                ops.slot("dit")?.linear("cond_proj", h, 16)
            })
            .await?;
        let downstream_shape = downstream.shape().to_vec();

        let layer0_vals = req.readback(&encoded.layers[0]).await?.to_f32()?;
        let layer1_vals = req.readback(&encoded.layers[1]).await?.to_f32()?;
        let downstream_vals = req.readback(&downstream).await?.to_f32()?;

        let d = encoded.layers[0].shape()[2];
        let last_row_start = (pad_to as usize - 1) * d;
        let padded_tail_zero = layer0_vals[last_row_start..last_row_start + d]
            .iter()
            .all(|&v| v == 0.0)
            && layer1_vals[last_row_start..last_row_start + d]
                .iter()
                .all(|&v| v == 0.0);

        Ok(EncodeAndConsumeOutcome {
            hidden_shape,
            layer_shapes,
            downstream_shape,
            layer0_head: layer0_vals[..d].to_vec(),
            layer1_head: layer1_vals[..d].to_vec(),
            padded_tail_zero,
            downstream_vals: downstream_vals[..16].to_vec(),
            mask_len,
            backend_id: encoded.meta.backend_id,
        })
    }

    /// Run a templated chat through `req.template` -> `req.session("llm").reusable()` ->
    /// `req.generate` and return the committed result, stream events, and session cursors.
    pub(super) async fn run_templated_chat(
        req: &mut Request<'_>,
        chat: &Chat<'_>,
        opts: &GenerateOptions,
    ) -> Result<(Generated, Vec<TextDelta>, usize, usize, bool)> {
        let prompt = req.template("llm", &qwen3::MODEL, chat)?;
        let mut session = req.session("llm").reusable();
        let mut generating = req.generate(&mut session, &prompt, &qwen3::MODEL, opts);
        let events = generating.drain_events();
        let out = generating.await?;
        let committed_len = session.tokens().len();
        let consumed_len = session.consumed();
        let snapshot_refused = session.snapshot().await.is_err();
        Ok((out, events, committed_len, consumed_len, snapshot_refused))
    }

    /// Tokenize text via `req.tokenize` returning checked `Tokens` and bind directly into
    /// `req.compute(&tokens, ...)` as `[n]` `I32`.
    pub(super) async fn ops_native_embed(req: &mut Request<'_>, text: &str) -> Result<Vec<usize>> {
        let toks = req.tokenize("text_encoder", text, &TokenizeOpts::default())?;
        let out = req
            .compute(&toks, |ops, ids| {
                ops.slot("text_encoder")?.embedding("token_embd", ids)
            })
            .await?;
        Ok(out.shape().to_vec())
    }
}

// ============================================================================
// Deterministic Test Fixtures & Helpers
// ============================================================================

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

fn make_vocab() -> Vec<String> {
    let mut v: Vec<String> = [
        "<unk>",
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "system",
        "user",
        "assistant",
        "hello",
        "alpine",
        "lake",
        "secret",
        "step",
        "reply",
        "ok",
        "followup",
        "completely",
        "different",
        "unrelated",
        "alpha",
        "E",
        "N",
        "D",
        "tail",
        "loop",
        "alt",
        "branchA",
        "branchB",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let idx = 0usize;
    let mut k = idx;
    while v.len() < 64 {
        v.push(format!("w{k}"));
        k += 1;
    }
    v
}

fn make_tokenizer() -> Tokenizer {
    let owned = make_vocab();
    let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
    Tokenizer::from_whitespace_vocab(&refs)
}

fn det_weights(seed: usize, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let h = ((seed * 131 + i * 37 + 17) % 101) as f32 - 50.0;
            h * scale
        })
        .collect()
}

fn default_qwen3_config() -> Qwen3Config {
    Qwen3Config {
        layers: 2,
        hidden_size: 16,
        heads: 4,
        kv_heads: 2,
        head_dim: 4,
        intermediate_size: 32,
        vocab_size: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        tie_word_embeddings: false,
        fused_qkv: false,
        qkv_bias: false,
        max_position_embeddings: None,
    }
}

fn populate_qwen3_weights(
    store: &CheckpointWeightStore,
    slot: &str,
    cfg: &Qwen3Config,
    include_lm_head: bool,
) {
    let h = cfg.hidden_size;
    let q_dim = cfg.heads * cfg.head_dim;
    let kv_dim = cfg.kv_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;

    store
        .insert_f32(
            slot,
            "token_embd.weight",
            [cfg.vocab_size, h],
            &det_weights(1, cfg.vocab_size * h, 0.05),
        )
        .unwrap();

    for i in 0..cfg.layers {
        let s = i + 1;
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_norm.weight"),
                [h],
                &vec![1.0; h],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_q.weight"),
                [q_dim, h],
                &det_weights(s * 11, q_dim * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_k.weight"),
                [kv_dim, h],
                &det_weights(s * 13, kv_dim * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_v.weight"),
                [kv_dim, h],
                &det_weights(s * 17, kv_dim * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_q_norm.weight"),
                [cfg.head_dim],
                &vec![1.0; cfg.head_dim],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_k_norm.weight"),
                [cfg.head_dim],
                &vec![1.0; cfg.head_dim],
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.attn_output.weight"),
                [h, q_dim],
                &det_weights(s * 19, h * q_dim, 0.03),
            )
            .unwrap();
        store
            .insert_f32(slot, format!("blk.{i}.ffn_norm.weight"), [h], &vec![1.0; h])
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.ffn_gate.weight"),
                [inter, h],
                &det_weights(s * 23, inter * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.ffn_up.weight"),
                [inter, h],
                &det_weights(s * 29, inter * h, 0.03),
            )
            .unwrap();
        store
            .insert_f32(
                slot,
                format!("blk.{i}.ffn_down.weight"),
                [h, inter],
                &det_weights(s * 31, h * inter, 0.03),
            )
            .unwrap();
    }

    store
        .insert_f32(slot, "output_norm.weight", [h], &vec![1.0; h])
        .unwrap();

    if include_lm_head {
        // Keep `<|endoftext|>` (id 1) and `<|im_end|>` (id 3) strongly negative bias via small
        // negative weights so long 64-token decode tests cross the 256-cell boundary cleanly!
        let mut head = det_weights(97, cfg.vocab_size * h, 0.04);
        for eos_id in [1usize, 3usize] {
            for d in 0..h {
                head[eos_id * h + d] = -0.25;
            }
        }
        store
            .insert_f32(slot, "output.weight", [cfg.vocab_size, h], &head)
            .unwrap();
    }
}

fn cpu_session(store: Arc<CheckpointWeightStore>, cap_bytes: Option<u64>) -> AuthorSession {
    let budget = HardwareBudget {
        usable_vram_bytes: cap_bytes.unwrap_or(256 * 1024 * 1024),
        vram_cap_bytes: cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let spec = RequestSpec::new(1, OperationId::new("strassen-llm", "m1"), budget);
    let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec);
    session.rebind_weights(store);
    // Give cache tests fixed credit even on hosts whose global memory budget is zero.
    session
        .backend_mut()
        .set_host_ram_tier_budget(varena::PinnedHostBudget::with_limit(1 << 20));
    session
}

// ============================================================================
// Test 1: Headless Qwen3 Encoding WITHOUT LM Head + 0 Host Copy + varena Eviction
// ============================================================================

#[test]
fn m1_headless_qwen3_encode_without_lm_head_and_zero_host_copy_downstream() {
    let cfg = default_qwen3_config();
    let store = Arc::new(CheckpointWeightStore::new());
    // CRITICAL: `include_lm_head = false` — ZERO `output.weight` in checkpoint!
    populate_qwen3_weights(&store, "text_encoder", &cfg, false);
    // Downstream DiT projection taking concatenated `[BlockOut(0), FinalNorm]` = `2 * 16 = 32 -> 16`.
    store
        .insert_f32(
            "dit",
            "cond_proj.weight",
            [16, 32],
            &det_weights(7, 16 * 32, 0.05),
        )
        .unwrap();
    // Large warm DiT image weight to exercise shared `varena`/`Engine` eviction (`GEMINI-NEXT-8.md` §4).
    store
        .insert_f32(
            "dit",
            "warm_img_proj.weight",
            [16, 16],
            &det_weights(13, 16 * 16, 0.05),
        )
        .unwrap();

    // Tight VRAM cap (5 VMM pages = 10 MiB) so warm DiT + text_encoder share ONE authority and
    // evict idle pinned weights cleanly on transition without OOM!
    let mut session = cpu_session(store, Some(5 * VMM_PAGE_GRANULARITY_BYTES));
    let tok = make_tokenizer();

    let mut host = SessionRequestHost::new(&mut session)
        .with_slot_config("text_encoder", &cfg)
        .unwrap()
        .with_tokenizer("text_encoder", tok)
        .with_declared_role("dit");

    // Step 1: Warm a DiT image stage first so its weights are pinned in the shared backend.
    with_request(&mut host, |req| {
        block_on(async {
            let img_lat = req
                .import(strassen::author::HostTensor::from_f32(&[0.5; 16], [1, 16])?)
                .await?;
            let _ = req
                .compute(&img_lat, |ops, x| {
                    ops.slot("dit")?.linear("warm_img_proj", x, 16)
                })
                .await?;
            strassen::prelude::Result::Ok(())
        })
    })
    .unwrap();
    let evicted_before_te = host.session().stats().pinned_weights_evicted_total;

    // Step 2: Run headless `req.encode_text("text_encoder", &TextEncode::chat(&qwen3::MODEL, ...))`
    // and feed `encoded.hidden` into a second `req.compute` with ZERO host round-trips!
    let (hidden_shape, layer_shapes, backend_id, ds_shape, l0, l1, ds_vals) =
        with_request(&mut host, |req| {
            block_on(async {
                let spec = TextEncode::chat(&qwen3::MODEL, "alpine lake")
                    .with_taps(Taps::new(
                        vec![Tap::BlockOut(0), Tap::FinalNorm],
                        LayerPack::Concat,
                    ))
                    .with_drop_prefix(1)
                    .with_pad_to(10);
                let encoded = req.encode_text("text_encoder", &spec).await?;
                let downstream = req
                    .compute(&encoded.hidden, |ops, h| {
                        ops.slot("dit")?.linear("cond_proj", h, 16)
                    })
                    .await?;
                let l0 = req.readback(&encoded.layers[0]).await?.to_f32()?;
                let l1 = req.readback(&encoded.layers[1]).await?.to_f32()?;
                let ds = req.readback(&downstream).await?.to_f32()?;
                let hidden_shape = encoded.hidden.shape().to_vec();
                let layer_shapes: Vec<Vec<usize>> =
                    encoded.layers.iter().map(|t| t.shape().to_vec()).collect();
                strassen::prelude::Result::Ok((
                    hidden_shape,
                    layer_shapes,
                    encoded.meta.backend_id,
                    downstream.shape().to_vec(),
                    l0,
                    l1,
                    ds,
                ))
            })
        })
        .expect("headless Qwen3 encode without LM head must succeed");

    // Verify the downstream `req.compute(&encoded.hidden, ...)` ran with 0 H2D & 0 D2H on its graph!
    let io_hist = host.run_io_history();
    assert!(io_hist.len() >= 3);
    let (ds_h2d, ds_d2h) = *io_hist.last().unwrap();
    assert_eq!(
        ds_h2d, 0,
        "downstream req.compute must consume device-resident encoded.hidden with 0 B H2D"
    );
    assert_eq!(
        ds_d2h, 0,
        "downstream req.compute must keep output device-resident with 0 B D2H"
    );
    assert_eq!(hidden_shape, vec![1, 10, 32]);
    assert_eq!(layer_shapes, vec![vec![1, 10, 16], vec![1, 10, 16]]);
    assert_eq!(ds_shape, vec![1, 10, 16]);
    assert_eq!(backend_id, "strassen-llm");
    assert!(ds_vals.iter().all(|v| v.is_finite()));
    assert_ne!(
        &l0[..16],
        &l1[..16],
        "BlockOut(0) and FinalNorm taps must capture distinct layer representations"
    );
    // Padded row 9 must be exact zero on both taps.
    assert!(l0[9 * 16..10 * 16].iter().all(|&v| v == 0.0));
    assert!(l1[9 * 16..10 * 16].iter().all(|&v| v == 0.0));

    // Shared `varena`/`Engine` weight eviction check (`GEMINI-NEXT-8.md` §4):
    // transitioning warm `dit` -> `text_encoder` -> `dit` MUST evict idle weights cleanly!
    assert!(
        host.session().stats().pinned_weights_evicted_total > evicted_before_te,
        "shared Engine/varena authority must evict idle DiT/TE pinned weights across stages"
    );

    // Also prove prelude-only `user_pkg::encode_and_consume` + `user_pkg::ops_native_embed`
    // (`Tokens` implements `Bindings<'r>` -> `[n]` I32!) + negative controls.
    with_request(&mut host, |req| {
        block_on(async {
            let pkg_out = user_pkg::encode_and_consume(req, "alpine lake", 1, 10, || {}).await?;
            assert_eq!(pkg_out.hidden_shape, vec![1, 10, 32]);
            assert_eq!(pkg_out.layer_shapes, vec![vec![1, 10, 16], vec![1, 10, 16]]);
            assert_eq!(pkg_out.downstream_shape, vec![1, 10, 16]);
            assert_ne!(pkg_out.layer0_head, pkg_out.layer1_head);
            assert!(pkg_out.downstream_vals.iter().all(|v| v.is_finite()));
            assert_eq!(pkg_out.mask_len, 10);
            assert!(pkg_out.padded_tail_zero);
            assert_eq!(pkg_out.backend_id, "strassen-llm");

            let emb_shape = user_pkg::ops_native_embed(req, "alpine lake").await?;
            assert_eq!(emb_shape, vec![2, 16]);

            // Negative control 1: unknown tap site fails cleanly.
            let bad_tap = TextEncode::raw(&qwen3::MODEL, "alpine lake")
                .with_taps(Taps::single(Tap::Named("nonexistent_tap", None)));
            assert!(req.encode_text("text_encoder", &bad_tap).await.is_err());

            // Negative control 2: attempting `generate` on a headless checkpoint without LM head
            // fails loudly with `AuthorError::MissingWeight`.
            let prompt = req.tokenize("text_encoder", "alpine lake", &TokenizeOpts::default())?;
            let mut s = req.session("text_encoder");
            let gen_err = req
                .generate(&mut s, &prompt, &qwen3::MODEL, &GenerateOptions::default())
                .await;
            assert!(
                matches!(gen_err, Err(AuthorError::MissingWeight { ref key, .. }) if key == "output.weight"),
                "expected MissingWeight(output.weight), got {gen_err:?}"
            );
            strassen::prelude::Result::Ok(())
        })
    })
    .unwrap();
}

// ============================================================================
// Test 2: Templated 64-Token Chat Crossing a 256-Cell Boundary (0 Per-Token Re-Records!)
// ============================================================================

#[test]
fn m1_qwen3_chat_64_tokens_crossing_256_cell_boundary_zero_rerecords() {
    let cfg = default_qwen3_config();
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen3_weights(&store, "llm", &cfg, true);

    let mut session = cpu_session(store, None);
    let tok = make_tokenizer();
    let mut host = SessionRequestHost::new(&mut session)
        .with_slot_config("llm", &cfg)
        .unwrap()
        .with_tokenizer("llm", tok);

    // Construct a 192-word user prompt so templated token count sits cleanly around ~200
    // (strictly < 256), guaranteeing 64 decode tokens cross the 256-cell bucket boundary!
    let words: Vec<String> = (0..192).map(|i| format!("w{}", i % 30)).collect();
    let long_user_msg = words.join(" ");

    let opts = GenerateOptions {
        sampling: Sampling::Greedy,
        penalties: Penalties::default(),
        max_tokens: 64,
        thinking_limit: None,
        stop: Bounded::empty(),
        stop_tokens: Bounded::empty(),
        grammar: None,
        draft: DraftPolicy::Off,
        stream: Stream::Parts,
    };

    let (generated, events, committed_len, consumed_len, snapshot_refused) =
        with_request(&mut host, |req| {
            block_on(async {
                let user_parts = [UserPart::Text(&long_user_msg)];
                let turns = [Turn::System("hello"), Turn::User(&user_parts)];
                let chat = Chat {
                    turns: &turns,
                    generation_prompt: true,
                    reasoning: Reasoning::Default,
                    tools: None,
                };
                user_pkg::run_templated_chat(req, &chat, &opts).await
            })
        })
        .expect("64-token templated chat crossing 256-cell boundary must succeed");

    let prompt_len = generated.usage.prompt as usize;
    assert!(
        prompt_len >= 198 && prompt_len < 256,
        "expected prompt length in [198, 256) so 64 tokens cross 256, got {prompt_len}"
    );
    assert!(
        prompt_len + 64 > 256,
        "prompt ({prompt_len}) + 64 must cross the 256-cell KV boundary"
    );
    assert_eq!(generated.tokens.len(), 64);
    assert_eq!(generated.stop, StopReason::MaxTokens);
    assert_eq!(
        generated.usage,
        Usage {
            prompt: prompt_len as u32,
            cached: 0,
            generated: 64,
            drafted: 0,
            accepted: 0,
        }
    );

    // Two-cursor invariant: H == C + 1 (last generated token is pending consumption), so
    // `session.snapshot()` refuses rather than exposing a shorter KV cache as complete!
    assert_eq!(committed_len, prompt_len + 64);
    assert_eq!(consumed_len, prompt_len + 63);
    assert!(snapshot_refused);

    // Recording & KV invariants:
    // ONLY 3 total recordings: 1 prefill + 1 decode@256 + 1 decode@512 (0 per-token re-records!).
    let stats = host.llm_stats();
    assert_eq!(
        stats.graph_recordings, 3,
        "expected exactly 3 structural recordings (prefill, decode@256, decode@512), got {stats:?}"
    );
    assert_eq!(
        stats.graph_reuses, 62,
        "decode@256 is recorded before the prompt is read, decode@512 on its way: {stats:?}"
    );
    assert_eq!(
        stats.kv_grows, 1,
        "crossing 256-cell boundary must trigger exactly 1 KV bucket grow (256 -> 512)"
    );
    assert_eq!(
        stats.in_place_kv_writes, 64,
        "prefill + 63 decode forwards must all update KV IN PLACE with 0 full-KV copies"
    );
    assert_eq!(stats.cow_kv_writes, 0);

    // Stream delta monotonicity & lossless concatenation check.
    assert!(!events.is_empty());
    let mut streamed_text = String::new();
    for (idx, ev) in events.iter().enumerate() {
        assert_eq!(ev.seq, idx as u64);
        if let Part::Text(s) = &ev.part {
            streamed_text.push_str(s);
        }
    }
    assert_eq!(streamed_text, generated.text);
}

// ============================================================================
// Test 3: Stop-String Holdback, Greedy Penalties, Grammar & Seeded Sampling
// ============================================================================

#[test]
fn m1_stop_string_holdback_greedy_penalties_grammar_and_sampling() {
    let tok = make_tokenizer();
    let cfg = Qwen3Config {
        layers: 1,
        hidden_size: 8,
        heads: 2,
        kv_heads: 2,
        head_dim: 4,
        intermediate_size: 8,
        vocab_size: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        tie_word_embeddings: false,
        fused_qkv: false,
        qkv_bias: false,
        max_position_embeddings: None,
    };

    // Build a deterministic 1-layer residual Qwen3 checkpoint whose attention & FFN outputs are 0
    // so `token_embd -> output_norm -> output` implements an exact state machine:
    //   hello -> alpha -> E -> N -> D -> tail
    //   loop  -> loop (logit 10) vs alt (logit 8)   [tests Greedy + presence penalty!]
    let store = Arc::new(CheckpointWeightStore::new());
    let h = cfg.hidden_size;
    let mut emb = vec![0.0_f32; cfg.vocab_size * h];
    let mut out_w = vec![0.0_f32; cfg.vocab_size * h];

    let id_of = |w: &str| tok.token_to_id(w).unwrap() as usize;
    let id_hello = id_of("hello");
    let id_alpha = id_of("alpha");
    let id_e = id_of("E");
    let id_n = id_of("N");
    let id_d = id_of("D");
    let id_tail = id_of("tail");
    let id_loop = id_of("loop");
    let id_alt = id_of("alt");

    // Assign orthogonal basis vectors to each token in the chain.
    emb[id_hello * h] = 1.0;
    emb[id_alpha * h + 1] = 1.0;
    emb[id_e * h + 2] = 1.0;
    emb[id_n * h + 3] = 1.0;
    emb[id_d * h + 4] = 1.0;
    emb[id_tail * h + 5] = 1.0;
    emb[id_loop * h + 6] = 1.0;
    emb[id_alt * h + 7] = 1.0;

    // Output transitions:
    out_w[id_alpha * h] = 10.0; // hello -> alpha
    out_w[id_e * h + 1] = 10.0; // alpha -> E
    out_w[id_n * h + 2] = 10.0; // E -> N
    out_w[id_d * h + 3] = 10.0; // N -> D
    out_w[id_tail * h + 4] = 10.0; // D -> tail
    out_w[id_tail * h + 5] = 10.0; // tail -> tail
    out_w[id_loop * h + 6] = 10.0; // loop -> loop (logit 10 * sqrt(8) ~ 28.3)
    out_w[id_alt * h + 6] = 8.0; // loop -> alt (logit 8 * sqrt(8) ~ 22.6)
    out_w[id_alt * h + 7] = 10.0; // alt -> alt

    store
        .insert_f32("llm", "token_embd.weight", [cfg.vocab_size, h], &emb)
        .unwrap();
    store
        .insert_f32("llm", "blk.0.attn_norm.weight", [h], &vec![1.0; h])
        .unwrap();
    store
        .insert_f32("llm", "blk.0.attn_q.weight", [h, h], &vec![0.0; h * h])
        .unwrap();
    store
        .insert_f32("llm", "blk.0.attn_k.weight", [h, h], &vec![0.0; h * h])
        .unwrap();
    store
        .insert_f32("llm", "blk.0.attn_v.weight", [h, h], &vec![0.0; h * h])
        .unwrap();
    store
        .insert_f32(
            "llm",
            "blk.0.attn_q_norm.weight",
            [cfg.head_dim],
            &vec![1.0; cfg.head_dim],
        )
        .unwrap();
    store
        .insert_f32(
            "llm",
            "blk.0.attn_k_norm.weight",
            [cfg.head_dim],
            &vec![1.0; cfg.head_dim],
        )
        .unwrap();
    store
        .insert_f32("llm", "blk.0.attn_output.weight", [h, h], &vec![0.0; h * h])
        .unwrap();
    store
        .insert_f32("llm", "blk.0.ffn_norm.weight", [h], &vec![1.0; h])
        .unwrap();
    store
        .insert_f32("llm", "blk.0.ffn_gate.weight", [h, h], &vec![0.0; h * h])
        .unwrap();
    store
        .insert_f32("llm", "blk.0.ffn_up.weight", [h, h], &vec![0.0; h * h])
        .unwrap();
    store
        .insert_f32("llm", "blk.0.ffn_down.weight", [h, h], &vec![0.0; h * h])
        .unwrap();
    store
        .insert_f32("llm", "output_norm.weight", [h], &vec![1.0; h])
        .unwrap();
    store
        .insert_f32("llm", "output.weight", [cfg.vocab_size, h], &out_w)
        .unwrap();

    let mut session = cpu_session(store, None);
    let mut host = SessionRequestHost::new(&mut session)
        .with_slot_config("llm", &cfg)
        .unwrap()
        .with_tokenizer("llm", tok);

    with_request(&mut host, |req| {
        block_on(async {
            // 1. Stop-string holdback: `"alpha"`, `"E"`, `"N"`, `"D"` with `stop = ["END"]`.
            let prompt_hello = Tokens::from_ids(&[id_hello as u32]);
            let mut s_stop = req.session("llm");
            let opts_stop = GenerateOptions {
                sampling: Sampling::Greedy,
                penalties: Penalties::default(),
                max_tokens: 16,
                thinking_limit: None,
                stop: Bounded::new(vec!["END".to_owned()])?,
                stop_tokens: Bounded::empty(),
                grammar: None,
                draft: DraftPolicy::Off,
                stream: Stream::Parts,
            };
            let mut gen_stop = req.generate(&mut s_stop, &prompt_hello, &qwen3::MODEL, &opts_stop);
            let deltas = gen_stop.drain_events();
            let out_stop = gen_stop.await?;
            assert_eq!(out_stop.stop, StopReason::StopString("END".to_owned()));
            assert_eq!(
                out_stop.text, "alpha",
                "stop string 'END' and its partial prefixes 'E'/'EN' must NEVER leak into text"
            );
            let joined_deltas: String = deltas
                .iter()
                .filter_map(|d| match &d.part {
                    Part::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(joined_deltas, "alpha");
            assert_eq!(
                out_stop.tokens,
                vec![id_alpha as u32, id_e as u32, id_n as u32, id_d as u32]
            );

            // 2. Penalties applied BEFORE Greedy selection (Klein enhancer contract!).
            let prompt_loop = Tokens::from_ids(&[id_loop as u32]);
            let mut s_no_pen = req.session("llm");
            let out_no_pen = req
                .generate(
                    &mut s_no_pen,
                    &prompt_loop,
                    &qwen3::MODEL,
                    &GenerateOptions {
                        max_tokens: 2,
                        ..GenerateOptions::default()
                    },
                )
                .await?;
            assert_eq!(out_no_pen.tokens, vec![id_loop as u32, id_loop as u32]);

            let mut s_pen = req.session("llm");
            let out_pen = req
                .generate(
                    &mut s_pen,
                    &prompt_loop,
                    &qwen3::MODEL,
                    &GenerateOptions {
                        sampling: Sampling::Greedy,
                        penalties: Penalties {
                            presence: 10.0,
                            frequency: 0.0,
                            repeat: 1.0,
                            last_n: 64,
                        },
                        max_tokens: 2,
                        ..GenerateOptions::default()
                    },
                )
                .await?;
            assert_eq!(
                out_pen.tokens,
                vec![id_loop as u32, id_alt as u32],
                "presence applies before Greedy selection, and only to what the reply already said"
            );

            // 3. Grammar::Tokens constrains selection strictly to allowed token IDs.
            let mut s_gram = req.session("llm");
            let out_gram = req
                .generate(
                    &mut s_gram,
                    &prompt_hello,
                    &qwen3::MODEL,
                    &GenerateOptions {
                        max_tokens: 3,
                        grammar: Some(Grammar::Tokens(vec![id_tail as u32, id_alt as u32])),
                        ..GenerateOptions::default()
                    },
                )
                .await?;
            assert!(
                out_gram
                    .tokens
                    .iter()
                    .all(|&id| id == id_tail as u32 || id == id_alt as u32)
            );

            // 4. Grammar::JsonSchema refuses incomplete/non-JSON final output!
            let mut s_json = req.session("llm");
            let json_res = req
                .generate(
                    &mut s_json,
                    &prompt_hello,
                    &qwen3::MODEL,
                    &GenerateOptions {
                        max_tokens: 2,
                        grammar: Some(Grammar::json_schema(
                            r#"{"type":"object","required":["ok"]}"#.to_owned(),
                        )),
                        ..GenerateOptions::default()
                    },
                )
                .await;
            assert!(
                json_res.is_err(),
                "non-JSON/truncated output must NEVER pass Grammar::JsonSchema final validation"
            );

            // 5. Deterministic seeded stochastic sampling produces identical tokens across runs.
            let sample_opts = GenerateOptions {
                sampling: Sampling::Sample {
                    temperature: 0.9,
                    top_k: 8,
                    top_p: 0.95,
                    min_p: 0.01,
                    seed: 1337,
                },
                max_tokens: 4,
                ..GenerateOptions::default()
            };
            let mut s_rng_a = req.session("llm");
            let mut s_rng_b = req.session("llm");
            let out_a = req
                .generate(&mut s_rng_a, &prompt_hello, &qwen3::MODEL, &sample_opts)
                .await?;
            let out_b = req
                .generate(&mut s_rng_b, &prompt_hello, &qwen3::MODEL, &sample_opts)
                .await?;
            assert_eq!(out_a.tokens.len(), 4);
            assert_eq!(
                out_a.tokens, out_b.tokens,
                "deterministic seed must produce bit-identical sampled tokens across fresh sessions"
            );
            let detok = req.detokenize("llm", &out_a.tokens, &DetokenizeOpts::default())?;
            assert!(!detok.is_empty());
            strassen::prelude::Result::Ok(())
        })
    })
    .unwrap();
}

// ============================================================================
// Test 4: Prefix Cache (Full Hit Without Saved Logits, Dropped Thinking, Miss)
//         + `Session::fork()` Copy-on-Write Isolation
// ============================================================================

#[test]
fn m1_prefix_cache_full_hit_dropped_thinking_miss_and_fork_cow_isolation() {
    let cfg = default_qwen3_config();
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen3_weights(&store, "llm", &cfg, true);

    let mut session = cpu_session(store, None);
    let tok = make_tokenizer();
    let mut host = SessionRequestHost::new(&mut session)
        .with_slot_config("llm", &cfg)
        .unwrap()
        .with_tokenizer("llm", tok);

    let greedy_4 = GenerateOptions {
        sampling: Sampling::Greedy,
        max_tokens: 4,
        ..GenerateOptions::default()
    };

    // 4A. Full prefix hit WITHOUT saved logits!
    let (uncached_t1, full_hit_t1) = with_request(&mut host, |req| {
        block_on(async {
            let u1 = [UserPart::Text("alpine lake")];
            let turns = [Turn::System("hello"), Turn::User(&u1)];
            let chat = Chat {
                turns: &turns,
                generation_prompt: true,
                reasoning: Reasoning::Default,
                tools: None,
            };
            let prompt = req.template("llm", &qwen3::MODEL, &chat)?;
            let mut s1 = req.session("llm").reusable();
            let r1 = req
                .generate(&mut s1, &prompt, &qwen3::MODEL, &greedy_4)
                .await?;
            assert_eq!(r1.usage.cached, 0);

            // Brand-new reusable session with IDENTICAL prompt: cache has NO saved logits, so it
            // restores `prompt.len() - 1` cached rows and re-evaluates ONLY the last token!
            let mut s2 = req.session("llm").reusable();
            let r2 = req
                .generate(&mut s2, &prompt, &qwen3::MODEL, &greedy_4)
                .await?;
            assert_eq!(
                r2.usage.cached,
                r2.usage.prompt - 1,
                "full prefix hit without saved logits must restore prompt-1 and re-evaluate final token"
            );
            assert_eq!(
                r2.tokens, r1.tokens,
                "full prefix hit must produce bit-identical tokens to uncached prefill"
            );
            strassen::prelude::Result::Ok((r1, r2))
        })
    })
    .unwrap();
    assert_eq!(uncached_t1.tokens, full_hit_t1.tokens);
    assert!(host.llm_stats().prefix_cache_hits >= 1);

    // 4B. Template dropping earlier thinking on a later real User turn!
    with_request(&mut host, |req| {
        block_on(async {
            let u1 = [UserPart::Text("alpine lake")];
            let a1 = [
                Part::Thinking("secret step".to_owned()),
                Part::Text("reply".to_owned()),
            ];
            let u2 = [UserPart::Text("followup")];

            // Turn 1 (tool continuation): NO later User turn -> keeps `<think>secret step</think>`!
            let turns_t1 = [
                Turn::System("hello"),
                Turn::User(&u1),
                Turn::Assistant(&a1),
                Turn::Tool {
                    id: "t1",
                    content: &[UserPart::Text("ok")],
                },
            ];
            let p1 = req.template(
                "llm",
                &qwen3::MODEL,
                &Chat {
                    turns: &turns_t1,
                    generation_prompt: true,
                    reasoning: Reasoning::Default,
                    tools: None,
                },
            )?;
            let mut s_t1 = req.session("llm").reusable();
            let _ = req
                .generate(&mut s_t1, &p1, &qwen3::MODEL, &greedy_4)
                .await?;

            // Turn 2 (new real User turn): template DROPS earlier thinking from `a1`!
            let turns_t2 = [
                Turn::System("hello"),
                Turn::User(&u1),
                Turn::Assistant(&a1),
                Turn::User(&u2),
            ];
            let p2 = req.template(
                "llm",
                &qwen3::MODEL,
                &Chat {
                    turns: &turns_t2,
                    generation_prompt: true,
                    reasoning: Reasoning::Default,
                    tools: None,
                },
            )?;
            assert!(
                !p2.effective_prompt_contains_secret_thinking(&req.detokenize(
                    "llm",
                    p2.ids(),
                    &DetokenizeOpts {
                        skip_special_tokens: false
                    }
                )?),
                "Turn 2 template must drop earlier assistant thinking"
            );

            // Compare reusable cached run vs uncached baseline on `p2`!
            let mut s_cached = req.session("llm").reusable();
            let out_cached = req
                .generate(&mut s_cached, &p2, &qwen3::MODEL, &greedy_4)
                .await?;
            assert!(
                out_cached.usage.cached > 0 && out_cached.usage.cached < p1.len() as u32,
                "dropped-thinking Turn 2 must hit shared prefix before thinking and replay suffix (cached={}, p1={})",
                out_cached.usage.cached,
                p1.len()
            );

            let mut s_fresh = req.session("llm"); // NOT reusable -> guaranteed fresh prefill!
            let out_fresh = req
                .generate(&mut s_fresh, &p2, &qwen3::MODEL, &greedy_4)
                .await?;
            assert_eq!(out_fresh.usage.cached, 0);
            assert_eq!(
                out_cached.tokens, out_fresh.tokens,
                "reused prefix before dropped thinking must match fresh uncached replay identically"
            );

            // 4C. Completely different conversation MUST miss the prefix cache!
            let u_diff = [UserPart::Text("completely different unrelated")];
            let turns_diff = [Turn::System("unrelated"), Turn::User(&u_diff)];
            let p_diff = req.template(
                "llm",
                &qwen3::MODEL,
                &Chat {
                    turns: &turns_diff,
                    generation_prompt: true,
                    reasoning: Reasoning::Default,
                    tools: None,
                },
            )?;
            let mut s_miss = req.session("llm").reusable();
            let out_miss = req
                .generate(&mut s_miss, &p_diff, &qwen3::MODEL, &greedy_4)
                .await?;
            // Notice: `<|im_start|> system` matches only the 2-token system header, OR if we use
            // a raw non-templated prompt starting with a different first token, `cached == 0`!
            let p_raw_miss = req.tokenize("llm", "unrelated different", &TokenizeOpts::default())?;
            let mut s_raw_miss = req.session("llm").reusable();
            let out_raw_miss = req
                .generate(&mut s_raw_miss, &p_raw_miss, &qwen3::MODEL, &greedy_4)
                .await?;
            assert_eq!(
                out_raw_miss.usage.cached, 0,
                "unrelated conversation must completely miss prefix cache"
            );
            let _ = out_miss;
            strassen::prelude::Result::Ok(())
        })
    })
    .unwrap();
    assert!(host.llm_stats().prefix_cache_misses >= 1);

    // 4D. `Session::fork()` Copy-on-Write Isolation!
    let cow_before = host.llm_stats().cow_kv_writes;
    with_request(&mut host, |req| {
        block_on(async {
            let shared_prompt = req.tokenize("llm", "hello alpine lake", &TokenizeOpts::default())?;
            let mut parent = req.session("llm");
            let _ = req
                .generate(
                    &mut parent,
                    &shared_prompt,
                    &qwen3::MODEL,
                    &GenerateOptions {
                        max_tokens: 1,
                        ..GenerateOptions::default()
                    },
                )
                .await?;

            // Fork right after prefilling the shared prompt (zero-copy lease!).
            let mut child = parent.fork()?;

            // Advance `parent` with branch A extension.
            let mut prompt_a = shared_prompt.clone();
            let ext_a = req.tokenize("llm", "branchA alpha", &TokenizeOpts::default())?;
            prompt_a.extend(&ext_a)?;
            let out_a = req
                .generate(&mut parent, &prompt_a, &qwen3::MODEL, &greedy_4)
                .await?;

            // Advance `child` with branch B extension.
            let mut prompt_b = shared_prompt.clone();
            let ext_b = req.tokenize("llm", "branchB tail", &TokenizeOpts::default())?;
            prompt_b.extend(&ext_b)?;
            let out_b = req
                .generate(&mut child, &prompt_b, &qwen3::MODEL, &greedy_4)
                .await?;

            // Independent fresh oracle for branch B (never touched branch A!).
            let mut oracle_b = req.session("llm");
            let out_oracle_b = req
                .generate(&mut oracle_b, &prompt_b, &qwen3::MODEL, &greedy_4)
                .await?;

            assert_eq!(
                out_b.tokens, out_oracle_b.tokens,
                "forked child branch B must match independent fresh oracle bit-for-bit after parent mutated branch A!"
            );
            assert_eq!(out_b.usage.cached, shared_prompt.len() as u32);
            assert_ne!(parent.tokens(), child.tokens());
            let _ = out_a;
            strassen::prelude::Result::Ok(())
        })
    })
    .unwrap();
    assert!(
        host.llm_stats().cow_kv_writes > cow_before,
        "mutating forked sessions must trigger COW KV detach to preserve sibling immutability"
    );
}

trait EffectivePromptExt {
    fn effective_prompt_contains_secret_thinking(&self, decoded: &str) -> bool;
}
impl EffectivePromptExt for Tokens {
    fn effective_prompt_contains_secret_thinking(&self, decoded: &str) -> bool {
        decoded.contains("secret") || decoded.contains("<think>")
    }
}

// ============================================================================
// Test 5: Zero Raw Backend Imports in `crates/models/qwen-lm/src/`
// ============================================================================

#[test]
fn m1_zero_raw_backend_imports_in_qwen_lm_src() {
    let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let strassen_internal = concat!("strassen::", "internal");
    let forbidden = [
        "Engine",
        "CudaExecBackend",
        "LiveExecBackend",
        "varena",
        "cuda_ffi",
        "AuthorSession",
        "SessionRequestHost",
        "DeviceTensorStore",
        "HardwareBudget",
        "PlanLadder",
        "strassen::exec",
        strassen_internal,
        "DispatchToken",
    ];
    let mut checked = 0usize;
    for entry in std::fs::read_dir(&src_dir).expect("read crates/models/qwen-lm/src") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        checked += 1;
        let content = std::fs::read_to_string(&path).unwrap();
        assert!(
            content.contains("#![forbid(unsafe_code)]"),
            "{} must declare #![forbid(unsafe_code)]",
            path.display()
        );
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            for bad in forbidden {
                assert!(
                    !trimmed.contains(bad),
                    "forbidden raw backend reference '{bad}' in {}: {trimmed}",
                    path.display()
                );
            }
        }
    }
    assert!(checked >= 2, "expected at least lib.rs and qwen3.rs");
}

// ============================================================================
// Test 6: HuggingFace `config.json` + `tokenizer.json` + `tokenizer_config.json`
//         + Safetensors Directory Loading with HF -> GGUF Aliasing & Headless Strip
// ============================================================================

#[test]
fn m1_hf_config_tokenizer_and_safetensors_dir_end_to_end() {
    use strassen::author::{SafetensorsMountOptions, WeightResolver};

    // 1. Parse Qwen3-0.6B-style HF `config.json` (including `head_dim * heads != hidden_size`!).
    let qwen3_06b_cfg = serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": false,
        "head_dim": 128,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_attention_heads": 16,
        "num_hidden_layers": 28,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": true,
        "vocab_size": 151936
    });
    let parsed_06b =
        Qwen3Config::from_hf_config_json(&serde_json::to_vec(&qwen3_06b_cfg).unwrap()).unwrap();
    assert_eq!(parsed_06b.layers, 28);
    assert_eq!(parsed_06b.hidden_size, 1024);
    assert_eq!(parsed_06b.heads, 16);
    assert_eq!(parsed_06b.kv_heads, 8);
    assert_eq!(parsed_06b.head_dim, 128);
    assert_eq!(parsed_06b.intermediate_size, 3072);
    assert_eq!(parsed_06b.vocab_size, 151936);
    assert!(parsed_06b.tie_word_embeddings);
    assert!(!parsed_06b.qkv_bias);

    // 2. Build a tiny real HuggingFace safetensors directory (`config.json`, `tokenizer.json`,
    //    `tokenizer_config.json`, `model.safetensors`) with HF tensor keys and run BOTH headless
    //    encode (with LM head stripped!) and templated chat generation through `user_pkg`!
    let tiny_cfg_json = serde_json::json!({
        "num_hidden_layers": 2,
        "hidden_size": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "intermediate_size": 32,
        "vocab_size": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": false,
        "attention_bias": false
    });
    let cfg =
        Qwen3Config::from_hf_config_json(&serde_json::to_vec(&tiny_cfg_json).unwrap()).unwrap();

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec_pretty(&tiny_cfg_json).unwrap(),
    )
    .unwrap();

    let tok_json = serde_json::json!({
        "added_tokens": [
            {"id": 0, "content": "<|endoftext|>", "special": true},
            {"id": 1, "content": "<|im_start|>", "special": true},
            {"id": 2, "content": "<|im_end|>", "special": true},
            {"id": 3, "content": "<think>", "special": false},
            {"id": 4, "content": "</think>", "special": false}
        ],
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "decoder": {"type": "Plain"},
        "model": {
            "type": "Whitespace",
            "vocab": {
                "<|endoftext|>": 0,
                "<|im_start|>": 1,
                "<|im_end|>": 2,
                "<think>": 3,
                "</think>": 4,
                "system": 5,
                "user": 6,
                "assistant": 7,
                "alpine": 8,
                "lake": 9,
                "hello": 10,
                "world": 11,
                "a": 12,
                "b": 13,
                "c": 14,
                "d": 15
            },
            "merges": []
        }
    });
    let tok_cfg_json = serde_json::json!({
        "bos_token": null,
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    });
    let tok_bytes = serde_json::to_vec(&tok_json).unwrap();
    let tok_cfg_bytes = serde_json::to_vec(&tok_cfg_json).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), &tok_bytes).unwrap();
    std::fs::write(dir.path().join("tokenizer_config.json"), &tok_cfg_bytes).unwrap();

    // Serialize HF-named weights into `model.safetensors`.
    let f32_to_le = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let h = cfg.hidden_size;
    let q_dim = cfg.heads * cfg.head_dim;
    let kv_dim = cfg.kv_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;

    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut push_t = |name: String, shape: Vec<usize>, vals: &[f32]| {
        let raw = f32_to_le(vals);
        let start = payload.len();
        payload.extend_from_slice(&raw);
        let end = payload.len();
        header.insert(
            name,
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    };

    push_t(
        "model.embed_tokens.weight".into(),
        vec![cfg.vocab_size, h],
        &det_weights(1, cfg.vocab_size * h, 0.05),
    );
    for i in 0..cfg.layers {
        let s = i + 1;
        push_t(
            format!("model.layers.{i}.input_layernorm.weight"),
            vec![h],
            &vec![1.0; h],
        );
        push_t(
            format!("model.layers.{i}.self_attn.q_proj.weight"),
            vec![q_dim, h],
            &det_weights(s * 11, q_dim * h, 0.03),
        );
        push_t(
            format!("model.layers.{i}.self_attn.k_proj.weight"),
            vec![kv_dim, h],
            &det_weights(s * 13, kv_dim * h, 0.03),
        );
        push_t(
            format!("model.layers.{i}.self_attn.v_proj.weight"),
            vec![kv_dim, h],
            &det_weights(s * 17, kv_dim * h, 0.03),
        );
        push_t(
            format!("model.layers.{i}.self_attn.q_norm.weight"),
            vec![cfg.head_dim],
            &vec![1.0; cfg.head_dim],
        );
        push_t(
            format!("model.layers.{i}.self_attn.k_norm.weight"),
            vec![cfg.head_dim],
            &vec![1.0; cfg.head_dim],
        );
        push_t(
            format!("model.layers.{i}.self_attn.o_proj.weight"),
            vec![h, q_dim],
            &det_weights(s * 19, h * q_dim, 0.03),
        );
        push_t(
            format!("model.layers.{i}.post_attention_layernorm.weight"),
            vec![h],
            &vec![1.0; h],
        );
        push_t(
            format!("model.layers.{i}.mlp.gate_proj.weight"),
            vec![inter, h],
            &det_weights(s * 23, inter * h, 0.03),
        );
        push_t(
            format!("model.layers.{i}.mlp.up_proj.weight"),
            vec![inter, h],
            &det_weights(s * 29, inter * h, 0.03),
        );
        push_t(
            format!("model.layers.{i}.mlp.down_proj.weight"),
            vec![h, inter],
            &det_weights(s * 31, h * inter, 0.03),
        );
    }
    push_t("model.norm.weight".into(), vec![h], &vec![1.0; h]);
    let mut lm_head = det_weights(97, cfg.vocab_size * h, 0.04);
    for eos_id in [0usize, 2usize] {
        for d in 0..h {
            lm_head[eos_id * h + d] = -0.35;
        }
    }
    push_t("lm_head.weight".into(), vec![cfg.vocab_size, h], &lm_head);

    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut st_buf = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    st_buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    st_buf.extend_from_slice(&header_bytes);
    st_buf.extend_from_slice(&payload);
    std::fs::write(dir.path().join("model.safetensors"), &st_buf).unwrap();

    // Mount `"text_encoder"` WITHOUT LM head and `"llm"` WITH LM head from the exact same HF dir!
    let store = Arc::new(CheckpointWeightStore::new());
    store
        .mount_safetensors_dir(
            "text_encoder",
            dir.path(),
            SafetensorsMountOptions::new()
                .with_key_map(qwen_lm::hf_llm_to_gguf_key)
                .without_lm_head(),
        )
        .unwrap();
    store
        .mount_safetensors_dir(
            "llm",
            dir.path(),
            SafetensorsMountOptions::new().with_key_map(qwen_lm::hf_llm_to_gguf_key),
        )
        .unwrap();
    store
        .insert_f32(
            "dit",
            "cond_proj.weight",
            [16, 32],
            &det_weights(7, 16 * 32, 0.05),
        )
        .unwrap();

    assert!(!store.contains("text_encoder", "output.weight"));
    assert!(!store.contains("text_encoder", "lm_head.weight"));
    assert!(store.contains("llm", "output.weight"));

    let mut session = cpu_session(store, None);
    let mut host = SessionRequestHost::new(&mut session)
        .with_slot_config("text_encoder", &cfg)
        .unwrap()
        .with_slot_config("llm", &cfg)
        .unwrap()
        .with_hf_tokenizer_json("text_encoder", &tok_bytes, Some(&tok_cfg_bytes))
        .unwrap()
        .with_hf_tokenizer_dir("llm", dir.path())
        .unwrap()
        .with_declared_role("dit")
        .with_capture_prefill_logits(true);

    // Headless encode + downstream consume on HF-aliased weights with ZERO LM head!
    let enc_out = with_request(&mut host, |req| {
        block_on(user_pkg::encode_and_consume(req, "alpine lake", 0, 8, || {}))
    })
    .unwrap();
    assert_eq!(enc_out.hidden_shape, vec![1, 8, 32]);
    assert!(enc_out.padded_tail_zero);

    // Templated chat generation + prefill logits capture + timing stats!
    let opts = GenerateOptions {
        sampling: Sampling::Greedy,
        max_tokens: 4,
        stream: Stream::Parts,
        ..GenerateOptions::default()
    };
    let (generated, _, _, _, _) = with_request(&mut host, |req| {
        block_on(async {
            let parts = [UserPart::Text("alpine lake")];
            let turns = [Turn::System("hello"), Turn::User(&parts)];
            let chat = Chat {
                turns: &turns,
                generation_prompt: true,
                reasoning: Reasoning::Default,
                tools: None,
            };
            user_pkg::run_templated_chat(req, &chat, &opts).await
        })
    })
    .unwrap();
    assert_eq!(generated.tokens.len(), 4);
    assert_eq!(
        host.last_prefill_logits().map(|l| l.len()),
        Some(cfg.vocab_size)
    );
    assert!(!host.executed_kernels().is_empty());
    assert!(host.llm_stats().last_prefill_tokens > 0);
    assert_eq!(host.llm_stats().last_decode_steps, 3);
}

#[test]
fn repeat_penalty_covers_the_conversation_and_presence_only_the_reply() {
    // Regression control (cr-445 / Claude Part-1 Bug 4): token #0 occurring at position 0 must
    // STILL be penalized at position 100 (well beyond the old hardcoded 64-token window!).
    let tok = make_tokenizer();
    let cfg = Qwen3Config {
        layers: 1,
        hidden_size: 8,
        heads: 2,
        kv_heads: 2,
        head_dim: 4,
        intermediate_size: 8,
        vocab_size: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        tie_word_embeddings: false,
        fused_qkv: false,
        qkv_bias: false,
        max_position_embeddings: Some(256),
    };

    // Deterministic 1-layer residual checkpoint where zero attention/FFN weights make output
    // logits depend solely on the last token's embedding:
    //   `hello` (token #0) and `alt` get competing logits (10.0 vs 8.5) on `tail`.
    //   Without penalty (or if window were truncated at 64), `tail` at pos 100 picks `hello`.
    //   With default full-sequence `Penalties { presence: 3.0, ..Default::default() }`, `hello`
    //   at pos 0 is penalized to 7.0 < 8.5, so `tail` picks `alt`!
    let store = Arc::new(CheckpointWeightStore::new());
    let h = cfg.hidden_size;
    let mut emb = vec![0.0_f32; cfg.vocab_size * h];
    let mut out_w = vec![0.0_f32; cfg.vocab_size * h];
    let id_hello = tok.token_to_id("hello").unwrap() as usize;
    let id_alt = tok.token_to_id("alt").unwrap() as usize;
    let id_tail = tok.token_to_id("tail").unwrap() as usize;

    for t in 0..cfg.vocab_size {
        emb[t * h] = 1.0;
    }
    emb[id_tail * h] = 0.0;
    emb[id_tail * h + 1] = 1.0;
    let s = (h as f32).sqrt();
    out_w[id_hello * h + 1] = 10.0 / s;
    out_w[id_alt * h + 1] = 8.5 / s;

    store
        .insert_f32("llm", "token_embd.weight", [cfg.vocab_size, h], &emb)
        .unwrap();
    store
        .insert_f32("llm", "blk.0.attn_norm.weight", [h], &vec![1.0; h])
        .unwrap();
    for k in [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
    ] {
        store
            .insert_f32("llm", k, [h, h], &vec![0.0; h * h])
            .unwrap();
    }
    store
        .insert_f32("llm", "blk.0.attn_q_norm.weight", [4], &vec![1.0; 4])
        .unwrap();
    store
        .insert_f32("llm", "blk.0.attn_k_norm.weight", [4], &vec![1.0; 4])
        .unwrap();
    store
        .insert_f32("llm", "blk.0.ffn_norm.weight", [h], &vec![1.0; h])
        .unwrap();
    store
        .insert_f32("llm", "output_norm.weight", [h], &vec![1.0; h])
        .unwrap();
    store
        .insert_f32("llm", "output.weight", [cfg.vocab_size, h], &out_w)
        .unwrap();

    // Prompt has `hello` at position 0, followed by 99 `alpha` filler tokens, ending with `tail`
    // at position 100 (distance 100 > 64!).
    let mut prompt_words = Vec::with_capacity(101);
    prompt_words.push("hello");
    prompt_words.extend(std::iter::repeat_n("alpha", 99));
    prompt_words.push("tail");
    let prompt_str = prompt_words.join(" ");

    let mut session = cpu_session(Arc::clone(&store), None);
    let mut host = SessionRequestHost::new(&mut session)
        .with_slot_config("llm", &cfg)
        .unwrap()
        .with_tokenizer("llm", tok);

    // Control 1: no penalty -> picks `hello` (10.0 > 8.5).
    let no_pen = GenerateOptions {
        sampling: Sampling::Greedy,
        penalties: Penalties::default(),
        max_tokens: 1,
        ..GenerateOptions::default()
    };
    let out_unpen = with_request(&mut host, |req| {
        let toks = req.tokenize("llm", &prompt_str, &TokenizeOpts::default())?;
        assert!(
            toks.len() >= 100,
            "prompt must exceed 64 tokens (got {})",
            toks.len()
        );
        let mut s = req.session("llm");
        block_on(req.generate(&mut s, &toks, &qwen3::MODEL, &no_pen))
    })
    .unwrap();
    assert_eq!(out_unpen.tokens, vec![id_hello as u32]);

    // Control 2: `presence: 3.0` would drop `hello` to 7.0 < 8.5, but only the prompt said it.
    let with_presence = GenerateOptions {
        sampling: Sampling::Greedy,
        penalties: Penalties {
            presence: 3.0,
            ..Penalties::default()
        },
        max_tokens: 1,
        ..GenerateOptions::default()
    };
    let out_pres = with_request(&mut host, |req| {
        let toks = req.tokenize("llm", &prompt_str, &TokenizeOpts::default())?;
        let mut s = req.session("llm");
        block_on(req.generate(&mut s, &toks, &qwen3::MODEL, &with_presence))
    })
    .unwrap();
    assert_eq!(
        out_pres.tokens,
        vec![id_hello as u32],
        "the user's own words are not penalized"
    );

    // Control 3: `Penalties::default()` with `repeat: 1.5` -> `hello` at pos 0 IS penalized
    // (`10.0 / 1.5 = 6.67 < 8.5`), so `alt` wins!
    let with_repeat = GenerateOptions {
        sampling: Sampling::Greedy,
        penalties: Penalties {
            repeat: 1.5,
            ..Penalties::default()
        },
        max_tokens: 1,
        ..GenerateOptions::default()
    };
    let out_rep = with_request(&mut host, |req| {
        let toks = req.tokenize("llm", &prompt_str, &TokenizeOpts::default())?;
        let mut s = req.session("llm");
        block_on(req.generate(&mut s, &toks, &qwen3::MODEL, &with_repeat))
    })
    .unwrap();
    assert_eq!(
        out_rep.tokens,
        vec![id_alt as u32],
        "token #0 must still be penalized by repeat penalty at token #100!"
    );
}

#[test]
fn unmarked_encoder_calls_bypass_a_populated_entry() {
    let cfg = default_qwen3_config();
    let store = Arc::new(CheckpointWeightStore::new());
    populate_qwen3_weights(&store, "text_encoder", &cfg, false);
    let mut session = cpu_session(store, None);
    for (iteration, expected_hits) in [0, 0, 0, 1].into_iter().enumerate() {
        let mut host = SessionRequestHost::new(&mut session)
            .with_slot_config("text_encoder", &cfg)
            .unwrap()
            .with_tokenizer("text_encoder", make_tokenizer());
        with_request(&mut host, |req| {
            block_on(async {
                let spec = TextEncode::chat(&qwen3::MODEL, "alpine lake")
                    .with_taps(Taps::single(Tap::FinalNorm));
                match iteration {
                    0 | 3 => drop(req.reusable().encode_text("text_encoder", &spec).await?),
                    1 => drop(req.encode_text("text_encoder", &spec).await?),
                    _ => drop(req.encode_texts("text_encoder", &[spec]).await?),
                }
                strassen::prelude::Result::Ok(())
            })
        })
        .unwrap();
        drop(host);
        assert_eq!(
            session.reusable_cache_hits(),
            expected_hits,
            "call {iteration}"
        );
        assert_eq!(session.reusable_cache_misses(), 1, "call {iteration}");
    }
}

#[test]
fn host_author_session_auto_mounts_native_qwen3_cozytensors_and_encodes_on_device() {
    use std::collections::BTreeMap;

    use strassen::prelude::TextEncode;
    use strassen::WeightResolver;
    use strassen_model::{HostAuthorSession, LocalRunHarness};
    use tensorfs::format::{
        ALIGN, Body, ClassRef, Component, Dtype as CozyDtype, Header, Location, Metadata,
        Tensor as CozyTensor,
    };

    qwen_lm::register_global_architectures();

    let dir = tempfile::tempdir().unwrap();
    let store_fs = tensorfs::store::Store::shared(dir.path()).unwrap();

    let mut chunk_bytes: Vec<u8> = Vec::new();
    let mut tensors = Vec::new();
    let mut push_f32 = |key: &str, shape: Vec<u64>, val: f32| {
        let aligned = (chunk_bytes.len() as u64).next_multiple_of(ALIGN);
        chunk_bytes.resize(aligned as usize, 0);
        let offset = chunk_bytes.len() as u64;
        let numel: usize = shape.iter().map(|&d| d as usize).product();
        for i in 0..numel {
            let v = val + ((i % 7) as f32) * 0.01;
            chunk_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let length = (numel * 4) as u64;
        tensors.push(CozyTensor {
            key: key.to_owned(),
            dtype: CozyDtype::F32,
            shape,
            body: Body::Data(Location {
                chunk: 0,
                offset,
                length,
            }),
        });
    };

    push_f32("model.embed_tokens.weight", vec![16, 8], 0.1);
    push_f32("model.layers.0.input_layernorm.weight", vec![8], 1.0);
    push_f32("model.layers.0.self_attn.q_proj.weight", vec![8, 8], 0.05);
    push_f32("model.layers.0.self_attn.k_proj.weight", vec![4, 8], 0.05);
    push_f32("model.layers.0.self_attn.v_proj.weight", vec![4, 8], 0.05);
    push_f32("model.layers.0.self_attn.q_norm.weight", vec![4], 1.0);
    push_f32("model.layers.0.self_attn.k_norm.weight", vec![4], 1.0);
    push_f32("model.layers.0.self_attn.o_proj.weight", vec![8, 8], 0.05);
    push_f32("model.layers.0.post_attention_layernorm.weight", vec![8], 1.0);
    push_f32("model.layers.0.mlp.gate_proj.weight", vec![16, 8], 0.05);
    push_f32("model.layers.0.mlp.up_proj.weight", vec![16, 8], 0.05);
    push_f32("model.layers.0.mlp.down_proj.weight", vec![8, 16], 0.05);
    push_f32("model.norm.weight", vec![8], 1.0);
    let final_len = (chunk_bytes.len() as u64).next_multiple_of(ALIGN);
    chunk_bytes.resize(final_len as usize, 0);
    let chunk_ref = store_fs.put_bytes(&chunk_bytes).unwrap();

    let cfg_map = serde_json::json!({
        "architectures": ["Qwen3Model"],
        "model_type": "qwen3",
        "num_hidden_layers": 1,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "vocab_size": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0
    })
    .as_object()
    .unwrap()
    .clone();
    let vocab_bytes = serde_json::to_vec(&serde_json::json!({
        "h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "ll": 5, "hello": 6, "Ġ": 7, "w": 8,
        "r": 9, "d": 10, "a": 11, "b": 12, "c": 13, "x": 14, "y": 15
    }))
    .unwrap();
    let merges_bytes = b"#version: 0.2\nh e\nl l\n".to_vec();

    let mut assets = BTreeMap::new();
    assets.insert(
        "processor/vocab.json".into(),
        store_fs.put_bytes(&vocab_bytes).unwrap(),
    );
    assets.insert(
        "processor/merges.txt".into(),
        store_fs.put_bytes(&merges_bytes).unwrap(),
    );

    let te_comp = Component {
        name: "text_encoder".into(),
        class: ClassRef::new("transformers", "4.57.0", "Qwen3Model"),
        config: cfg_map,
        tensors,
        assets,
        config_file: None,
    };
    let hdr = Header::new(vec![chunk_ref], None, vec![te_comp], Metadata::new()).unwrap();
    let href = store_fs.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
    let ckpt = Arc::new(store_fs.checkpoint(&href).unwrap());

    let mut harness = LocalRunHarness::new();
    harness
        .weights
        .insert_checkpoint("text_encoder", Arc::clone(&ckpt), Some("text_encoder".into()));

    let ws = Arc::new(CheckpointWeightStore::new());
    let mut eye = vec![0.0_f32; 64];
    for i in 0..8 {
        eye[i * 8 + i] = 1.0;
    }
    ws.insert_f32("model", "dit_proj.weight", [8, 8], &eye)
        .unwrap();

    let engine = Arc::clone(&harness.engine);
    let mut ctx = harness.ctx().unwrap();
    let mut host = HostAuthorSession::open_cpu(engine, Arc::clone(&ws)).unwrap();
    let mounted = host
        .try_mount_native_text_encoder_from_ctx(&ctx, "text_encoder")
        .unwrap();
    assert!(mounted.is_some());
    assert!(host.has_native_text_encoder("text_encoder"));
    assert!(ws.contains("text_encoder", "token_embd.weight"));
    assert!(ws.contains("text_encoder", "blk.0.attn_q.weight"));

    let (backend_id, shape, vals) = host
        .run_request(&mut ctx, 1, |req| {
            Box::pin(async move {
                let enc = req
                    .encode_text(
                        "text_encoder",
                        &TextEncode::raw(&qwen3::MODEL, "he").with_special(false, false),
                    )
                    .await?;
                let y = req
                    .compute(&enc.hidden, |ops, h| ops.linear("dit_proj", h, 8))
                    .await?;
                let rb = req.readback(&y).await?;
                Ok((enc.meta.backend_id, rb.desc().shape.clone(), rb.to_f32()?))
            })
        })
        .unwrap();

    assert_eq!(backend_id, "strassen-llm");
    assert_eq!(shape, vec![1, 1, 8]);
    assert!(vals.iter().all(|v| v.is_finite()));
    assert!(vals.iter().any(|&v| v.abs() > 1e-4));
}
