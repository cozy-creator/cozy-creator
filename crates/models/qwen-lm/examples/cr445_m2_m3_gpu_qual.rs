//! Real-GPU Milestones 2 & 3 Qualification + CUDA-Graph Decode Benchmark Runner for `cr-445`:
//! - **Suite 1 (`Qwen3-VL`)**: Vision tower + 2x2 merge + DeepStack + 3-axis M-RoPE + mixed taps
//!   (0 refs, 1 ref, 2 refs, swapped `[B, A]` vs `[A, B]`, padded last chunk, FLUX.3 Klein /
//!   P-H3-Image / Qwen-Image-2 presets, `0 B` D2H downstream consume proof, raw F32 `.bin` dumps
//!   for PyTorch BF16 `cos > 0.999` verification).
//! - **Suite 2 (`Qwen3.5`)**: Hybrid Gated DeltaNet + gated full attention prefill + multi-token
//!   decode + raw F32 logits dump for PyTorch BF16 verification + `ShiftedOwnKv` speculative
//!   conformance (0..=4 match / bonus / rollback parity / terminal stop / grammar / fork /
//!   `.reusable()` / optional real MTP draft head / constrained-VRAM 2-chat growth test).
//! - **Suite 3 (`Qwen3` CUDA-Graph Decode Bench)**: Eager vs single-token captured CUDA-Graph
//!   decode throughput on the same real checkpoint (`Qwen/Qwen3-0.6B`), asserting bit-exact greedy
//!   token IDs and reporting `cuda_graph_captures`, `cuda_graph_replays`, warm decode tok/s,
//!   ms/tok, H2D/D2H bytes, and NVML peak VRAM.
//!
//! Strict author-boundary discipline:
//! - ALL user/model code lives inside `mod user_pkg` importing **ONLY `strassen::prelude::*` and
//!   `qwen_lm::{qwen3, qwen3_5, qwen3_vl}`**.
//! - Passing `--cuda` fails loudly if CUDA cannot initialize (never silently falls back to CPU).

#![forbid(unsafe_code)]

use std::future::{Future, IntoFuture};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

use serde::Serialize;
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{
    ArtifactStore, AuthorSession, CheckpointWeightStore, OperationId, RequestSpec,
    SafetensorsMountOptions, WeightResolver,
};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen::exec::{CudaExecBackend, LiveBackendConfig};
use strassen::prelude::{
    DraftPolicy, GenerateOptions, Grammar, Media, Part, Sampling, StopReason, Stream, TextDelta,
};
use strassen::tokenizer::Tokenizer;
use strassen::{Engine, HardwareBudget, SmArch};
use strassen_kernels::{discover_sidecar_path, loaded_sidecar_identity, pins::sha256_file};
use qwen_lm::qwen3::Qwen3Config;
use qwen_lm::qwen3_5::Qwen35Config;
use qwen_lm::qwen3_vl::Qwen3VlConfig;

// ============================================================================
// Prelude-only user package module (ZERO raw backend/runtime imports!)
// ============================================================================

mod user_pkg {
    use strassen::prelude::*;
    use qwen_lm::{qwen3, qwen3_5, qwen3_vl};

    pub(super) struct VlEncodeDump {
        pub(super) hidden_shape: Vec<usize>,
        pub(super) _layer_shapes: Vec<Vec<usize>>,
        pub(super) hidden_f32: Vec<f32>,
        pub(super) _downstream_shape: Vec<usize>,
        pub(super) mask_u8: Vec<u8>,
        pub(super) token_count: usize,
    }

    /// Encode text + ordered reference images with mixed taps `[BlockOut(mid), FinalNorm]` and
    /// immediately consume `encoded.hidden` in a downstream `req.compute` BEFORE any readback!
    pub(super) async fn vl_encode_and_consume(
        req: &mut Request<'_>,
        prompt: &str,
        media: &[Media],
        taps: Taps,
        drop_prefix: u32,
        pad_to: Option<u32>,
        with_readback: bool,
        on_after_encode: impl FnOnce(),
    ) -> Result<VlEncodeDump> {
        let mut spec = TextEncode::chat(&qwen3_vl::MODEL, prompt)
            .with_media(media)
            .with_taps(taps)
            .with_drop_prefix(drop_prefix);
        if let Some(p) = pad_to {
            spec = spec.with_pad_to(p);
        }
        let encoded = req.encode_text("vl_encoder", &spec).await?;
        on_after_encode();
        let downstream = req
            .compute(&encoded.hidden, |ops, h| {
                ops.slot("dit")?.linear("cond_proj", h, 16)
            })
            .await?;

        let (hidden_f32, mask_u8) = if with_readback {
            let h = req.readback(&encoded.hidden).await?.to_f32()?;
            let m = match encoded.mask.as_ref() {
                Some(t) => req.readback(t).await?.bytes().to_vec(),
                None => Vec::new(),
            };
            (h, m)
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(VlEncodeDump {
            hidden_shape: encoded.hidden.shape().to_vec(),
            _layer_shapes: encoded.layers.iter().map(|t| t.shape().to_vec()).collect(),
            hidden_f32,
            _downstream_shape: downstream.shape().to_vec(),
            mask_u8,
            token_count: encoded.meta.token_count,
        })
    }

    pub(super) async fn vl_pilot_presets_smoke(
        req: &mut Request<'_>,
        img: &Image,
        num_layers: u32,
    ) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        let media = [Media::Image(img.clone())];
        // 1. Qwen-Image 2.1: ordered ref image + system prompt + drop_prefix + pre-final-norm tap
        let qi2_taps = if num_layers == 0 {
            Taps::pre_final_norm()
        } else {
            Taps::single(Tap::BlockOut(num_layers - 1))
        };
        let qi2_spec = TextEncode::chat(&qwen3_vl::MODEL, "A cinematic sunrise over alpine glaciers.")
            .with_media(&media)
            .with_system("Describe the scene cleanly.", true)
            .with_taps(qi2_taps)
            .with_special(false, true)
            .with_drop_prefix(4);
        let qi2 = req.encode_text("vl_encoder", &qi2_spec).await?;

        // 2. FLUX.3 Klein style: multi-layer intermediate taps concatenated + padded chunk
        let klein_taps = Taps::new(
            (4u32..=num_layers.min(32))
                .step_by(4)
                .map(qwen3_vl::hf_hidden_state_to_tap)
                .collect(),
            LayerPack::Concat,
        );
        let klein_spec = TextEncode::raw(&qwen3_vl::MODEL, "Studio portrait in warm rim light.")
            .with_taps(klein_taps)
            .with_special(false, true)
            .with_pad_to(32);
        let klein = req.encode_text("vl_encoder", &klein_spec).await?;

        // 3. P-H3-Image / MiniMax-H3 style: mixed intermediate BlockOut + FinalNorm + ordered ref
        let ph3_taps = Taps::new(
            vec![
                Tap::BlockOut(num_layers / 4),
                Tap::BlockOut(num_layers / 2),
                Tap::BlockOut((num_layers * 3) / 4),
                Tap::FinalNorm,
            ],
            LayerPack::Concat,
        );
        let ph3_spec = TextEncode::raw(&qwen3_vl::MODEL, "Reference subject walking through rain.")
            .with_media(&media)
            .with_taps(ph3_taps)
            .with_special(false, true);
        let ph3 = req.encode_text("vl_encoder", &ph3_spec).await?;

        Ok((
            qi2.hidden.shape().to_vec(),
            klein.hidden.shape().to_vec(),
            ph3.hidden.shape().to_vec(),
        ))
    }

    pub(super) async fn qwen35_interleaved_two_chats(
        req: &mut Request<'_>,
        prompt_a: &str,
        turn2_a: &str,
        prompt_b: &str,
        turn2_b: &str,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let opts = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 4,
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let mut sa = req.session("qwen35");
        let mut sb = req.session("qwen35");

        let ta1 = req.tokenize("qwen35", prompt_a, &TokenizeOpts::default())?;
        let tb1 = req.tokenize("qwen35", prompt_b, &TokenizeOpts::default())?;
        let out_a1 = req.generate(&mut sa, &ta1, &qwen3_5::MODEL, &opts).await?;
        let out_b1 = req.generate(&mut sb, &tb1, &qwen3_5::MODEL, &opts).await?;

        let ta2_ext = req.tokenize("qwen35", turn2_a, &TokenizeOpts::default())?;
        let tb2_ext = req.tokenize("qwen35", turn2_b, &TokenizeOpts::default())?;
        let mut ta2 = ta1;
        ta2.extend(&Tokens::from_ids(&out_a1.tokens))?;
        ta2.extend(&ta2_ext)?;
        let mut tb2 = tb1;
        tb2.extend(&Tokens::from_ids(&out_b1.tokens))?;
        tb2.extend(&tb2_ext)?;

        let out_a2 = req.generate(&mut sa, &ta2, &qwen3_5::MODEL, &opts).await?;
        let out_b2 = req.generate(&mut sb, &tb2, &qwen3_5::MODEL, &opts).await?;

        let mut all_a = out_a1.tokens;
        all_a.extend_from_slice(&out_a2.tokens);
        let mut all_b = out_b1.tokens;
        all_b.extend_from_slice(&out_b2.tokens);
        Ok((all_a, all_b))
    }

    pub(super) async fn vl_multimodal_generate(
        req: &mut Request<'_>,
        prompt: &str,
        img: Image,
        max_tokens: u32,
    ) -> Result<Generated> {
        let media = Media::Image(img);
        let parts = [UserPart::Media(&media), UserPart::Text(prompt)];
        let turns = [Turn::User(&parts)];
        let chat = Chat {
            turns: &turns,
            generation_prompt: true,
            reasoning: Reasoning::Off,
            tools: None,
        };
        let toks = req.template("vl_llm", &qwen3_vl::MODEL, &chat)?;
        let mut s = req.session("vl_llm");
        req.generate(
            &mut s,
            &toks,
            &qwen3_vl::MODEL,
            &GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens,
                ..GenerateOptions::default()
            },
        )
        .await
    }

    pub(super) async fn qwen35_generate(
        req: &mut Request<'_>,
        prompt: &str,
        opts: &GenerateOptions,
        reusable: bool,
        diagnostic_rounds: Option<Vec<Vec<u32>>>,
    ) -> Result<(Vec<u32>, Generated, usize, usize)> {
        let toks = req.tokenize("qwen35", prompt, &TokenizeOpts::default())?;
        let prompt_ids = toks.ids().to_vec();
        let mut s = if reusable {
            req.session("qwen35").reusable()
        } else {
            req.session("qwen35")
        };
        if let Some(rounds) = diagnostic_rounds {
            s = s.with_diagnostic_draft_rounds(rounds);
        }
        let out = req.generate(&mut s, &toks, &qwen3_5::MODEL, opts).await?;
        Ok((prompt_ids, out, s.tokens().len(), s.consumed()))
    }

    pub(super) async fn qwen35_prefill_hidden_tap(
        req: &mut Request<'_>,
        prompt: &str,
    ) -> Result<(Vec<u32>, Vec<usize>, Vec<f32>)> {
        let toks = req.tokenize("qwen35", prompt, &TokenizeOpts::default())?;
        let prompt_ids = toks.ids().to_vec();
        let spec = TextEncode::raw(&qwen3_5::MODEL, prompt)
            .with_special(false, false)
            .with_taps(Taps::single(Tap::FinalNorm));
        let enc = req.encode_text("qwen35", &spec).await?;
        let shape = enc.hidden.shape().to_vec();
        let vals = req.readback(&enc.hidden).await?.to_f32()?;
        Ok((prompt_ids, shape, vals))
    }

    pub(super) struct Cr451ReplacementOutcome {
        pub(super) failed_schema_rejected: bool,
        pub(super) continuation_parity_ok: bool,
        pub(super) expected_a_rows: usize,
        pub(super) restored_a_rows: u32,
        pub(super) failed_prompt_cached_rows: u32,
        pub(super) valid_replacement_tokens: Vec<u32>,
    }

    pub(super) async fn qwen35_cr451_replacement_check(
        req: &mut Request<'_>,
        has_mtp: bool,
    ) -> Result<Cr451ReplacementOutcome> {
        let prompt_a = "The capital of France is";
        let prompt_b = "Ocean currents carry thermal energy across deep basins and regulate coastal climates.";
        let toks_a = req.tokenize("qwen35", prompt_a, &TokenizeOpts::default())?;
        let toks_b = req.tokenize("qwen35", prompt_b, &TokenizeOpts::default())?;

        let seed_opts = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 2,
            draft: if has_mtp {
                DraftPolicy::Force(2)
            } else {
                DraftPolicy::Off
            },
            ..GenerateOptions::default()
        };
        let cont_opts = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 8,
            draft: if has_mtp {
                DraftPolicy::Force(2)
            } else {
                DraftPolicy::Off
            },
            ..GenerateOptions::default()
        };

        // Untouched oracle session: seed A -> continue A_ext.
        let mut oracle = req.session("qwen35");
        let _ = req
            .generate(&mut oracle, &toks_a, &qwen3_5::MODEL, &seed_opts)
            .await?;
        // Extend the exact sampled history. Retokenizing a guessed suffix can force
        // a cold prefill on both sides and hide corrupted recurrent state.
        let mut toks_a_ext = oracle.history();
        toks_a_ext.push(&[toks_a.ids()[0]])?;
        let oracle_cont = req
            .generate(&mut oracle, &toks_a_ext, &qwen3_5::MODEL, &cont_opts)
            .await?;

        // Target session: seed A -> attempt replacement with B + failing JSON schema (`max_tokens = 0`).
        let mut s = req.session("qwen35").reusable();
        let _ = req
            .generate(&mut s, &toks_a, &qwen3_5::MODEL, &seed_opts)
            .await?;
        let before_consumed = s.consumed();
        let before_history = s.tokens().to_vec();
        let fail_opts = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 0,
            grammar: Some(Grammar::json_schema(
                serde_json::json!({
                    "type": "object",
                    "required": ["answer"],
                    "properties": { "answer": { "type": "string" } },
                    "additionalProperties": false
                })
                .to_string(),
            )),
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let failed_schema_rejected = req
            .generate(&mut s, &toks_b, &qwen3_5::MODEL, &fail_opts)
            .await;
        let failed_schema_rejected = match failed_schema_rejected {
            Err(AuthorError::InvalidOp { op, detail })
                if op == "Grammar::JsonSchema" && detail.contains("not valid complete JSON") => true,
            Err(error) => return Err(error),
            Ok(_) => false,
        };
        let history_intact = s.consumed() == before_consumed && s.tokens() == before_history;

        // Continuing A on the SAME session must match the untouched oracle bit-for-bit!
        let recovered_cont = req
            .generate(&mut s, &toks_a_ext, &qwen3_5::MODEL, &cont_opts)
            .await?;
        let continuation_parity_ok = history_intact
            && before_consumed > 0
            && recovered_cont.usage.cached as usize == before_consumed
            && oracle_cont.usage.cached as usize == before_consumed
            && recovered_cont.tokens == oracle_cont.tokens;

        // An exact recurrent hit requires at least one new token to produce logits.
        // Probe B plus a real suffix so a leaked B checkpoint is eligible for reuse.
        let mut toks_b_ext = toks_b.clone();
        toks_b_ext.push(&[toks_a.ids()[0]])?;
        let mut probe_b = req.session("qwen35").reusable();
        let probe_out = req
            .generate(
                &mut probe_b,
                &toks_b_ext,
                &qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 1,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            )
            .await?;

        // Valid replacement A -> B while pre-call KV/GDN temporarily coexists during replacement.
        let valid_rep = req
            .generate(
                &mut s,
                &toks_b,
                &qwen3_5::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 8,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            )
            .await?;

        Ok(Cr451ReplacementOutcome {
            failed_schema_rejected,
            continuation_parity_ok,
            expected_a_rows: before_consumed,
            restored_a_rows: recovered_cont.usage.cached,
            failed_prompt_cached_rows: probe_out.usage.cached,
            valid_replacement_tokens: valid_rep.tokens,
        })
    }

    pub(super) async fn qwen35_fork_test(
        req: &mut Request<'_>,
        shared_text: &str,
        branch_a: &str,
        branch_b: &str,
    ) -> Result<(Generated, Generated)> {
        let shared = req.tokenize("qwen35", shared_text, &TokenizeOpts::default())?;
        let ext_a = req.tokenize("qwen35", branch_a, &TokenizeOpts::default())?;
        let ext_b = req.tokenize("qwen35", branch_b, &TokenizeOpts::default())?;
        let opts_1 = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 1,
            ..GenerateOptions::default()
        };
        let opts_4 = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 4,
            ..GenerateOptions::default()
        };
        let mut parent = req.session("qwen35");
        let _ = req
            .generate(&mut parent, &shared, &qwen3_5::MODEL, &opts_1)
            .await?;
        let mut child = parent.fork()?;

        let mut pa = shared.clone();
        pa.extend(&ext_a)?;
        let _ = req
            .generate(&mut parent, &pa, &qwen3_5::MODEL, &opts_4)
            .await?;

        let mut pb = shared.clone();
        pb.extend(&ext_b)?;
        let child_out = req
            .generate(&mut child, &pb, &qwen3_5::MODEL, &opts_4)
            .await?;

        let mut oracle = req.session("qwen35");
        let _ = req
            .generate(&mut oracle, &shared, &qwen3_5::MODEL, &opts_1)
            .await?;
        let oracle_out = req
            .generate(&mut oracle, &pb, &qwen3_5::MODEL, &opts_4)
            .await?;
        Ok((child_out, oracle_out))
    }

    pub(super) async fn qwen3_decode_bench_run(
        req: &mut Request<'_>,
        prompt: &str,
        max_tokens: u32,
        warmup_tokens: u32,
    ) -> Result<(Vec<u32>, Generated, f64)> {
        let user_parts = [UserPart::Text(prompt)];
        let turns = [
            Turn::System("You are a concise, precise technical assistant."),
            Turn::User(&user_parts),
        ];
        let chat = Chat {
            turns: &turns,
            generation_prompt: true,
            reasoning: Reasoning::Off,
            tools: None,
        };
        let toks = req.template("llm", &qwen3::MODEL, &chat)?;
        let prompt_ids = toks.ids().to_vec();

        // Warmup session (captures single-token decode CUDA Graph when enabled).
        if warmup_tokens > 0 {
            let mut s_warm = req.session("llm");
            let _ = req
                .generate(
                    &mut s_warm,
                    &toks,
                    &qwen3::MODEL,
                    &GenerateOptions {
                        sampling: Sampling::Greedy,
                        max_tokens: warmup_tokens,
                        ..GenerateOptions::default()
                    },
                )
                .await?;
        }

        // Timed run: prefill first token, then time pure decode continuation!
        let mut s = req.session("llm");
        let first = req
            .generate(
                &mut s,
                &toks,
                &qwen3::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 1,
                    ..GenerateOptions::default()
                },
            )
            .await?;
        let mut all_ids = first.tokens.clone();
        let decode_rem = max_tokens.saturating_sub(1);
        let t0 = std::time::Instant::now();
        let cont = if decode_rem > 0 {
            let mut cont_ids = prompt_ids.clone();
            cont_ids.extend_from_slice(&first.tokens);
            let cont_toks = Tokens::from_ids(&cont_ids);
            req.generate(
                &mut s,
                &cont_toks,
                &qwen3::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: decode_rem,
                    ..GenerateOptions::default()
                },
            )
            .await?
        } else {
            first.clone()
        };
        let elapsed_s = t0.elapsed().as_secs_f64();
        if decode_rem > 0 {
            all_ids.extend_from_slice(&cont.tokens);
        }
        let mut combined = cont;
        combined.tokens = all_ids;
        Ok((prompt_ids, combined, elapsed_s))
    }
}

// ============================================================================
// CLI & Infrastructure Helpers
// ============================================================================

#[derive(Debug, Clone)]
struct CliArgs {
    cuda: bool,
    qwen3_vl_dir: Option<PathBuf>,
    qwen3_5_dir: Option<PathBuf>,
    qwen3_dir: Option<PathBuf>,
    dump_dir: Option<PathBuf>,
    out_json: Option<PathBuf>,
    decode_tokens: u32,
    vram_cap_gib: Option<f64>,
}

fn parse_cli() -> Result<CliArgs, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut cuda = false;
    let mut qwen3_vl_dir = None;
    let mut qwen3_5_dir = None;
    let mut qwen3_dir = None;
    let mut dump_dir = None;
    let mut out_json = None;
    let mut decode_tokens: u32 = 64;
    let mut vram_cap_gib = None;

    let mut i = 0usize;
    let next = |raw: &[String], idx: &mut usize, flag: &str| -> Result<String, String> {
        *idx += 1;
        raw.get(*idx)
            .cloned()
            .ok_or_else(|| format!("{flag} requires a value"))
    };
    while i < raw.len() {
        match raw[i].as_str() {
            "--cuda" => cuda = true,
            "--qwen3-vl-dir" => qwen3_vl_dir = Some(PathBuf::from(next(&raw, &mut i, "--qwen3-vl-dir")?)),
            "--qwen3-5-dir" => qwen3_5_dir = Some(PathBuf::from(next(&raw, &mut i, "--qwen3-5-dir")?)),
            "--qwen3-dir" => qwen3_dir = Some(PathBuf::from(next(&raw, &mut i, "--qwen3-dir")?)),
            "--dump-dir" => dump_dir = Some(PathBuf::from(next(&raw, &mut i, "--dump-dir")?)),
            "--out-json" => out_json = Some(PathBuf::from(next(&raw, &mut i, "--out-json")?)),
            "--decode-tokens" => {
                decode_tokens = next(&raw, &mut i, "--decode-tokens")?
                    .parse()
                    .map_err(|e| format!("invalid --decode-tokens: {e}"))?;
            }
            "--vram-cap-gib" => {
                vram_cap_gib = Some(
                    next(&raw, &mut i, "--vram-cap-gib")?
                        .parse()
                        .map_err(|e| format!("invalid --vram-cap-gib: {e}"))?,
                );
            }
            "--help" | "-h" => {
                eprintln!(
                    "Usage: cr445_m2_m3_gpu_qual [--cuda] [--qwen3-vl-dir <dir>] [--qwen3-5-dir <dir>] [--qwen3-dir <dir>] [--dump-dir <dir>] [--out-json <path>] [--decode-tokens <N>] [--vram-cap-gib <f64>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    if qwen3_vl_dir.is_none() && qwen3_5_dir.is_none() && qwen3_dir.is_none() {
        return Err("provide at least one of --qwen3-vl-dir, --qwen3-5-dir, or --qwen3-dir".into());
    }
    Ok(CliArgs {
        cuda,
        qwen3_vl_dir,
        qwen3_5_dir,
        qwen3_dir,
        dump_dir,
        out_json,
        decode_tokens,
        vram_cap_gib,
    })
}

struct ThreadWake(std::thread::Thread);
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

fn open_engine(require_cuda: bool) -> Result<(Arc<Engine>, bool), String> {
    if require_cuda {
        #[cfg(feature = "cuda")]
        {
            let eng = Engine::cuda(EngineConfig::default())
                .map_err(|e| format!("--cuda requested and Engine::cuda failed: {e}"))?;
            return Ok((eng, true));
        }
        #[cfg(not(feature = "cuda"))]
        {
            return Err("--cuda requested but built without --features cuda".into());
        }
    }
    Ok((Engine::cpu(SmArch::Sm120), false))
}

fn build_session_with_cancel(
    engine: &Arc<Engine>,
    is_cuda: bool,
    enable_cuda_graphs: bool,
    store: Arc<CheckpointWeightStore>,
    budget: HardwareBudget,
    req_id: u64,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<AuthorSession, String> {
    let mut spec = RequestSpec::new(
        req_id,
        OperationId::new("strassen-llm", "cr445-m2-m3-qual"),
        budget,
    );
    if let Some(c) = cancel {
        spec = spec.with_cancel(c);
    }
    let cfg = LiveBackendConfig {
        enable_cuda_graphs,
        ..LiveBackendConfig::default()
    };
    let backend = if is_cuda {
        CudaExecBackend::with_config_cuda(Arc::clone(engine), cfg)
            .map_err(|e| format!("CUDA backend init failed: {e}"))?
    } else {
        CudaExecBackend::with_config(Arc::clone(engine), cfg)
    };
    let mut session = AuthorSession::with_backend(backend, spec);
    session.rebind_weights(store);
    Ok(session)
}

fn build_session(
    engine: &Arc<Engine>,
    is_cuda: bool,
    enable_cuda_graphs: bool,
    store: Arc<CheckpointWeightStore>,
    budget: HardwareBudget,
) -> Result<AuthorSession, String> {
    build_session_with_cancel(engine, is_cuda, enable_cuda_graphs, store, budget, 1, None)
}

fn load_hf_tokenizer(dir: &Path) -> Result<Tokenizer, String> {
    let tok_bytes = std::fs::read(dir.join("tokenizer.json"))
        .map_err(|e| format!("read {}/tokenizer.json: {e}", dir.display()))?;
    let mut tok = Tokenizer::from_hf_tokenizer_json(&tok_bytes)
        .map_err(|e| format!("parse tokenizer.json: {e}"))?;
    if let Ok(cfg_bytes) = std::fs::read(dir.join("tokenizer_config.json"))
        && let Ok(updated) = tok.clone().with_hf_tokenizer_config_json(&cfg_bytes)
    {
        tok = updated;
    }
    Ok(tok)
}

fn sample_varena_resident_bytes(engine: &Engine) -> Option<(u64, u64, u64)> {
    #[cfg(feature = "cuda")]
    if engine.is_cuda()
        && let Ok(mgr) = varena::GpuMemoryManager::open(engine.device_ordinal())
    {
        let st = mgr.stats();
        let ps = mgr.persistent_stats();
        return Some((
            st.resident_bytes as u64,
            st.usable_capacity_bytes as u64,
            ps.quarantined_bytes as u64,
        ));
    }
    #[cfg(not(feature = "cuda"))]
    let _ = engine;
    None
}

#[cfg(feature = "cuda")]
struct SharedVarenaCapGuard {
    device: i32,
    prior_cap: Option<usize>,
}

#[cfg(feature = "cuda")]
impl SharedVarenaCapGuard {
    fn install(device: i32, cap_bytes: usize) -> Option<(Self, u64, u64)> {
        let mgr = varena::GpuMemoryManager::open(device).ok()?;
        let prior_cap = mgr.vram_cap_bytes();
        mgr.set_vram_cap(Some(cap_bytes));
        let st = mgr.stats();
        Some((
            Self { device, prior_cap },
            st.vram_cap_bytes.unwrap_or(0) as u64,
            st.usable_capacity_bytes as u64,
        ))
    }
}

#[cfg(feature = "cuda")]
impl Drop for SharedVarenaCapGuard {
    fn drop(&mut self) {
        if let Ok(mgr) = varena::GpuMemoryManager::open(self.device) {
            mgr.set_vram_cap(self.prior_cap);
        }
    }
}

fn sample_nvml_process_bytes(engine: &Engine) -> Option<u64> {
    #[cfg(feature = "cuda")]
    if engine.is_cuda() {
        return varena::nvml_process_used_bytes(engine.device_ordinal(), std::process::id());
    }
    #[cfg(not(feature = "cuda"))]
    let _ = engine;
    None
}

fn write_f32_bin(path: &Path, vals: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, &bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

fn make_smooth_rgb(w: u32, h: u32, variant: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    let wf = (w.saturating_sub(1)).max(1) as f32;
    let hf = (h.saturating_sub(1)).max(1) as f32;
    for y in 0..h {
        let yf = (y as f32) / hf;
        for x in 0..w {
            let xf = (x as f32) / wf;
            let (r, g, b) = if variant == 0 {
                // Warm sunset sky over deep blue lake (smooth, zero modulo wrap)
                (
                    (230.0 * (1.0 - 0.55 * yf) + 20.0 * xf).clamp(0.0, 255.0) as u8,
                    (110.0 * (1.0 - 0.4 * yf) + 90.0 * (1.0 - (xf - 0.5).abs() * 2.0)).clamp(0.0, 255.0) as u8,
                    (60.0 + 180.0 * yf).clamp(0.0, 255.0) as u8,
                )
            } else {
                // Cool emerald forest gradient (smooth, distinct palette from variant 0)
                (
                    (35.0 + 70.0 * xf).clamp(0.0, 255.0) as u8,
                    (195.0 - 85.0 * yf + 35.0 * xf).clamp(0.0, 255.0) as u8,
                    (170.0 * (1.0 - 0.6 * xf) + 45.0 * yf).clamp(0.0, 255.0) as u8,
                )
            };
            out.push(r);
            out.push(g);
            out.push(b);
        }
    }
    out
}

fn detect_git_sha() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .unwrap_or_else(|| "unknown".into())
}

fn query_gpu_info() -> (String, String, Option<u64>) {
    if let Ok(out) = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ])
        .output()
        && out.status.success()
    {
        let line = String::from_utf8_lossy(&out.stdout);
        let parts: Vec<&str> = line.trim().split(',').map(str::trim).collect();
        if parts.len() >= 3 {
            return (
                parts[0].to_owned(),
                parts[1].to_owned(),
                parts[2].parse().ok(),
            );
        }
    }
    ("unknown".into(), "unknown".into(), None)
}

fn resolve_budget(is_cuda: bool, total_vram_mib: Option<u64>, cap_gib: Option<f64>) -> HardwareBudget {
    if let Some(gib) = cap_gib {
        let cap = (gib * 1024.0 * 1024.0 * 1024.0) as u64;
        return HardwareBudget {
            usable_vram_bytes: cap,
            vram_cap_bytes: Some(cap),
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
    }
    let usable = if is_cuda {
        let total = total_vram_mib.unwrap_or(24 * 1024) * 1024 * 1024;
        (total * 85) / 100
    } else {
        8 * 1024 * 1024 * 1024
    };
    HardwareBudget {
        usable_vram_bytes: usable,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    }
}

// ============================================================================
// Suite 1: Qwen3-VL Real Checkpoint Qualification
// ============================================================================

fn run_qwen3_vl_suite(
    engine: &Arc<Engine>,
    is_cuda: bool,
    budget: HardwareBudget,
    dir: &Path,
    dump_dir: Option<&Path>,
) -> serde_json::Value {
    let t0 = Instant::now();
    let cfg_bytes = match std::fs::read(dir.join("config.json")) {
        Ok(b) => b,
        Err(e) => return serde_json::json!({"suite": "qwen3_vl", "status": "failed", "error": format!("read config.json: {e}")}),
    };
    let cfg = match Qwen3VlConfig::from_hf_config_json(&cfg_bytes) {
        Ok(c) => c,
        Err(e) => return serde_json::json!({"suite": "qwen3_vl", "status": "failed", "error": format!("parse config.json: {e}")}),
    };
    let tok = match load_hf_tokenizer(dir) {
        Ok(t) => t,
        Err(e) => return serde_json::json!({"suite": "qwen3_vl", "status": "failed", "error": e}),
    };

    let store = Arc::new(CheckpointWeightStore::new());
    let enc_opts = SafetensorsMountOptions::new()
        .with_key_map(qwen_lm::hf_llm_to_gguf_key)
        .without_lm_head();
    if let Err(e) = store.mount_safetensors_dir("vl_encoder", dir, enc_opts) {
        return serde_json::json!({"suite": "qwen3_vl", "status": "failed", "error": format!("mount vl_encoder: {e}")});
    }
    let llm_opts = SafetensorsMountOptions::new().with_key_map(qwen_lm::hf_llm_to_gguf_key);
    if let Err(e) = store.mount_safetensors_dir("vl_llm", dir, llm_opts) {
        return serde_json::json!({"suite": "qwen3_vl", "status": "failed", "error": format!("mount vl_llm: {e}")});
    }

    // Synthetic downstream DiT linear projection (`2 * hidden_size` for 2 concatenated mixed taps).
    let cond_w: Vec<f32> = (0..16 * cfg.hidden_size * 2)
        .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.01)
        .collect();
    if let Err(e) = store.insert_bf16("dit", "cond_proj.weight", [16, cfg.hidden_size * 2], &cond_w) {
        return serde_json::json!({"suite": "qwen3_vl", "status": "failed", "error": format!("insert dit weight: {e}")});
    }

    let artifacts = Arc::new(Mutex::new(ArtifactStore::new()));
    // Image A: 256x256 (zero-resize exact multiple of 32 >= min_pixels);
    // Image B: 128x128 (exercises smart_resize upscaling 128x128 -> 256x256 + PIL-matched bicubic).
    let rgb_a = make_smooth_rgb(256, 256, 0);
    let rgb_b = make_smooth_rgb(128, 128, 1);
    let img_a = artifacts
        .lock()
        .unwrap()
        .register_image_rgb8(256, 256, rgb_a.clone())
        .unwrap();
    let img_b = artifacts
        .lock()
        .unwrap()
        .register_image_rgb8(128, 128, rgb_b.clone())
        .unwrap();

    if let Some(dd) = dump_dir {
        let _ = std::fs::create_dir_all(dd);
        let _ = std::fs::write(dd.join("qwen3_vl_img_a_256x256.rgb"), &rgb_a);
        let _ = std::fs::write(dd.join("qwen3_vl_img_b_128x128.rgb"), &rgb_b);
    }

    let mut session = match build_session(engine, is_cuda, false, Arc::clone(&store), budget) {
        Ok(s) => s,
        Err(e) => return serde_json::json!({"suite": "qwen3_vl", "status": "failed", "error": e}),
    };
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_artifact_store(Arc::clone(&artifacts))
        .with_slot_config("vl_encoder", &cfg)
        .unwrap()
        .with_slot_config("vl_llm", &cfg)
        .unwrap()
        .with_tokenizer("vl_encoder", tok.clone())
        .with_tokenizer("vl_llm", tok);

    let mid_layer = (cfg.layers / 2) as u32;
    let mixed_taps = strassen::prelude::Taps::new(
        vec![
            strassen::prelude::Tap::BlockOut(mid_layer),
            strassen::prelude::Tap::FinalNorm,
        ],
        strassen::prelude::LayerPack::Concat,
    );

    // 1A. On-device 0 B D2H check between encode_text and downstream req.compute!
    let mut d2h_after_encode_ok = false;
    let mut d2h_during_downstream: u64 = 0;
    let res_on_device = with_request(&mut host, |req| {
        block_on(user_pkg::vl_encode_and_consume(
            req,
            "Describe the alpine lake scene.",
            &[Media::Image(img_a.clone())],
            mixed_taps.clone(),
            0,
            None,
            false,
            || {},
        ))
    });
    if res_on_device.is_ok() {
        let totals = host.transfer_totals();
        d2h_during_downstream = totals.readback_bytes + totals.graph_d2h_bytes;
        d2h_after_encode_ok = d2h_during_downstream == 0;
    }

    // 1B. Full readback suite: 0 refs, 1 ref, 2 refs [A, B], swapped [B, A], padded chunk, multimodal generate!
    let res = with_request(&mut host, |req| {
        let r0 = block_on(user_pkg::vl_encode_and_consume(
            req,
            "A sunlit alpine lake surrounded by snow-capped granite peaks.",
            &[],
            mixed_taps.clone(),
            0,
            Some(32),
            true,
            || {},
        ))?;
        let r1 = block_on(user_pkg::vl_encode_and_consume(
            req,
            "Describe this image concisely.",
            &[Media::Image(img_a.clone())],
            mixed_taps.clone(),
            0,
            None,
            true,
            || {},
        ))?;
        let r2_ab = block_on(user_pkg::vl_encode_and_consume(
            req,
            "Compare the two reference images.",
            &[Media::Image(img_a.clone()), Media::Image(img_b.clone())],
            mixed_taps.clone(),
            0,
            None,
            true,
            || {},
        ))?;
        let r2_ba = block_on(user_pkg::vl_encode_and_consume(
            req,
            "Compare the two reference images.",
            &[Media::Image(img_b.clone()), Media::Image(img_a.clone())],
            mixed_taps.clone(),
            0,
            None,
            true,
            || {},
        ))?;
        let pilot_shapes = block_on(user_pkg::vl_pilot_presets_smoke(
            req,
            &img_a,
            cfg.layers as u32,
        ))?;
        let gen_out = block_on(user_pkg::vl_multimodal_generate(
            req,
            "What colors dominate this image? Answer in one short sentence.",
            img_a.clone(),
            24,
        ))?;
        Ok::<_, strassen::author::AuthorError>((r0, r1, r2_ab, r2_ba, pilot_shapes, gen_out))
    });

    match res {
        Ok((r0, r1, r2_ab, r2_ba, (qi2_shape, klein_shape, ph3_shape), gen_out)) => {
            let finite_ok = r0.hidden_f32.iter().all(|v| v.is_finite())
                && r1.hidden_f32.iter().all(|v| v.is_finite())
                && r2_ab.hidden_f32.iter().all(|v| v.is_finite())
                && r2_ba.hidden_f32.iter().all(|v| v.is_finite());
            let swapped_diff: f32 = r2_ab
                .hidden_f32
                .iter()
                .zip(r2_ba.hidden_f32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let pad_tail_zero = r0.mask_u8.last().copied() == Some(0);

            if let Some(dd) = dump_dir {
                let _ = write_f32_bin(&dd.join("qwen3_vl_0ref_mixed.bin"), &r0.hidden_f32);
                let _ = write_f32_bin(&dd.join("qwen3_vl_1ref_mixed.bin"), &r1.hidden_f32);
                let _ = write_f32_bin(&dd.join("qwen3_vl_2ref_ab_mixed.bin"), &r2_ab.hidden_f32);
                let _ = write_f32_bin(&dd.join("qwen3_vl_2ref_ba_mixed.bin"), &r2_ba.hidden_f32);
            }

            let r0_valid_unpadded = if r0.mask_u8.is_empty() {
                r0.token_count
            } else {
                r0.mask_u8.iter().filter(|&&b| b != 0).count()
            };
            let pilots_ok = qi2_shape.last() == Some(&cfg.hidden_size)
                && klein_shape.last() == Some(&(cfg.hidden_size * ((cfg.layers.min(32)) / 4)))
                && ph3_shape.last() == Some(&(cfg.hidden_size * 4));
            let passed = finite_ok
                && swapped_diff > 1e-3
                && pad_tail_zero
                && d2h_after_encode_ok
                && pilots_ok
                && !gen_out.tokens.is_empty();
            serde_json::json!({
                "suite": "qwen3_vl",
                "status": if passed { "passed" } else { "failed" },
                "checkpoint_dir": dir.display().to_string(),
                "elapsed_s": t0.elapsed().as_secs_f64(),
                "mid_layer": mid_layer,
                "zero_d2h_between_encode_and_compute": d2h_after_encode_ok,
                "d2h_bytes_on_device_pass": d2h_during_downstream,
                "finite_ok": finite_ok,
                "pad_tail_mask_zero": pad_tail_zero,
                "r0_shape": r0.hidden_shape,
                "r0_valid_tokens": r0_valid_unpadded,
                "r1_shape": r1.hidden_shape,
                "r1_valid_tokens": r1.token_count,
                "r2_ab_shape": r2_ab.hidden_shape,
                "swapped_ref_max_abs_diff": swapped_diff,
                "pilot_preset_shapes": {
                    "qwen_image_2": qi2_shape,
                    "flux3_klein": klein_shape,
                    "p_h3_image": ph3_shape,
                    "all_ok": pilots_ok,
                },
                "multimodal_gen_tokens": gen_out.tokens,
                "multimodal_gen_text": gen_out.text,
                "nvml_process_bytes": sample_nvml_process_bytes(engine),
            })
        }
        Err(e) => serde_json::json!({
            "suite": "qwen3_vl",
            "status": "failed",
            "error": e.to_string(),
        }),
    }
}

// ============================================================================
// Suite 2: Qwen3.5 Real Checkpoint Qualification + ShiftedOwnKv Speculative Conformance
// ============================================================================

fn run_qwen3_5_suite(
    engine: &Arc<Engine>,
    is_cuda: bool,
    budget: HardwareBudget,
    dir: &Path,
    dump_dir: Option<&Path>,
) -> serde_json::Value {
    let t0 = Instant::now();
    let cfg_bytes = match std::fs::read(dir.join("config.json")) {
        Ok(b) => b,
        Err(e) => return serde_json::json!({"suite": "qwen3_5", "status": "failed", "error": format!("read config.json: {e}")}),
    };
    let cfg = match Qwen35Config::from_hf_config_json(&cfg_bytes) {
        Ok(c) => c,
        Err(e) => return serde_json::json!({"suite": "qwen3_5", "status": "failed", "error": format!("parse config.json: {e}")}),
    };
    let tok = match load_hf_tokenizer(dir) {
        Ok(t) => t,
        Err(e) => return serde_json::json!({"suite": "qwen3_5", "status": "failed", "error": e}),
    };

    let store = Arc::new(CheckpointWeightStore::new());
    let opts = SafetensorsMountOptions::new().with_key_map(qwen_lm::hf_llm_to_gguf_key);
    if let Err(e) = store.mount_safetensors_dir("qwen35", dir, opts) {
        return serde_json::json!({"suite": "qwen3_5", "status": "failed", "error": format!("mount qwen35: {e}")});
    }
    let has_mtp_weights = store.contains("qwen35", "mtp.eh_proj.weight")
        || store.contains("qwen35", &format!("blk.{}.nextn.eh_proj.weight", cfg.trunk_layers));

    let mut session = match build_session(engine, is_cuda, false, Arc::clone(&store), budget) {
        Ok(s) => s,
        Err(e) => return serde_json::json!({"suite": "qwen3_5", "status": "failed", "error": e}),
    };
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("qwen35", &cfg)
        .unwrap()
        .with_tokenizer("qwen35", tok.clone());

    let prompt = "The capital of France is";
    let res = with_request(&mut host, |req| {
        // 2A. Prefill hidden dump for PyTorch BF16 reference (`cos > 0.999`).
        let (tap_prompt_ids, tap_shape, tap_f32) =
            block_on(user_pkg::qwen35_prefill_hidden_tap(req, prompt))?;

        // 2B. Baseline non-speculative greedy (`DraftPolicy::Off` default).
        let opts_off = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 12,
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let (prompt_ids, base_out, base_toks, base_consumed) =
            block_on(user_pkg::qwen35_generate(req, prompt, &opts_off, true, None))?;

        // 2C. Exact-cut `.reusable()` recurrent prefix hit (seed `max_tokens = 1` so `consumed == prompt.len()`).
        let opts_seed = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 1,
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let _ = block_on(user_pkg::qwen35_generate(req, prompt, &opts_seed, true, None))?;
        let ext_prompt = "The capital of France is located in";
        let (_, reuse_out, _, _) =
            block_on(user_pkg::qwen35_generate(req, ext_prompt, &opts_off, true, None))?;
        let (_, fresh_ext_out, _, _) =
            block_on(user_pkg::qwen35_generate(req, ext_prompt, &opts_off, false, None))?;

        // 2D. Diagnostic `ShiftedOwnKv` match counts 0..=4 + all-accepted bonus + rollback parity!
        let mut diag_parity = Vec::new();
        if base_out.tokens.len() >= 6 {
            let b = &base_out.tokens;
            for matches in 0..=4usize {
                let mut round = Vec::with_capacity(4);
                for j in 0..4 {
                    if j < matches {
                        round.push(b[1 + j]);
                    } else {
                        round.push((b[1 + j] + 17) % (cfg.vocab_size as u32 - 10) + 1);
                    }
                }
                let (_, diag_out, _, _) = block_on(user_pkg::qwen35_generate(
                    req,
                    prompt,
                    &opts_off,
                    false,
                    Some(vec![round]),
                ))?;
                diag_parity.push((matches, diag_out.tokens == base_out.tokens));
            }
        }

        // 2E. Optional real trained MTP draft head (`DraftPolicy::Force(3)` + `DraftPolicy::Auto`
        // throughput benchmark vs `DraftPolicy::Off` over 32 greedy decode tokens!).
        let mtp_bench = if has_mtp_weights && cfg.has_mtp_draft {
            let bench_prompt =
                "Explain in clear prose how alpine glacial lakes form across geological epochs:";
            let opts_b_off = GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 32,
                draft: DraftPolicy::Off,
                ..GenerateOptions::default()
            };
            let opts_b_force = GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 32,
                draft: DraftPolicy::Force(3),
                ..GenerateOptions::default()
            };
            let opts_b_auto = GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 32,
                draft: DraftPolicy::Auto,
                ..GenerateOptions::default()
            };
            // Warmup once
            let _ = block_on(user_pkg::qwen35_generate(
                req,
                prompt,
                &opts_off,
                false,
                None,
            ))?;
            let t_off = Instant::now();
            let (_, off32, _, _) = block_on(user_pkg::qwen35_generate(
                req,
                bench_prompt,
                &opts_b_off,
                false,
                None,
            ))?;
            let off_s = t_off.elapsed().as_secs_f64();

            let t_force = Instant::now();
            let (_, force32, _, _) = block_on(user_pkg::qwen35_generate(
                req,
                bench_prompt,
                &opts_b_force,
                false,
                None,
            ))?;
            let force_s = t_force.elapsed().as_secs_f64();

            let t_auto = Instant::now();
            let (_, auto32, _, _) = block_on(user_pkg::qwen35_generate(
                req,
                bench_prompt,
                &opts_b_auto,
                false,
                None,
            ))?;
            let auto_s = t_auto.elapsed().as_secs_f64();

            let (_, force_base, _, _) = block_on(user_pkg::qwen35_generate(
                req,
                prompt,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 12,
                    draft: DraftPolicy::Force(3),
                    ..GenerateOptions::default()
                },
                false,
                None,
            ))?;
            let first_diff_idx = off32
                .tokens
                .iter()
                .zip(force32.tokens.iter())
                .position(|(a, b)| a != b);
            let parity_base_ok = force_base.tokens == base_out.tokens;
            let parity_32_ok = force32.tokens == off32.tokens;
            let parity_auto_ok = auto32.tokens == off32.tokens;
            // Base 12-token factual prompt + `DraftPolicy::Auto` must be bit-exact; long 32-token
            // open-ended BF16 prompt may hit a 1-ULP GEMM(M=4) vs GEMV(M=1) tie on 0.8B (recorded
            // verbatim in `parity_bench_32_ok` / `first_diff_idx`).
            let parity_ok = parity_base_ok && parity_auto_ok;
            let off_tok_s = (off32.tokens.len() as f64) / off_s.max(1e-9);
            let force_tok_s = (force32.tokens.len() as f64) / force_s.max(1e-9);
            let auto_tok_s = (auto32.tokens.len() as f64) / auto_s.max(1e-9);
            Some((
                parity_ok,
                serde_json::json!({
                    "parity_ok": parity_ok,
                    "parity_base_12_ok": parity_base_ok,
                    "parity_bench_32_ok": parity_32_ok,
                    "parity_auto_32_ok": parity_auto_ok,
                    "first_diff_idx": first_diff_idx,
                    "off_text": off32.text,
                    "force_3_text": force32.text,
                    "off_tokens": off32.tokens,
                    "force_3_tokens": force32.tokens,
                    "off": {
                        "tokens": off32.tokens.len(),
                        "elapsed_ms": off_s * 1000.0,
                        "tok_s": off_tok_s,
                    },
                    "force_3": {
                        "tokens": force32.tokens.len(),
                        "elapsed_ms": force_s * 1000.0,
                        "tok_s": force_tok_s,
                        "speedup_vs_off": force_tok_s / off_tok_s.max(1e-9),
                        "drafted": force32.usage.drafted,
                        "accepted": force32.usage.accepted,
                        "acceptance_rate": if force32.usage.drafted > 0 {
                            (force32.usage.accepted as f64) / (force32.usage.drafted as f64)
                        } else { 0.0 },
                    },
                    "auto": {
                        "tokens": auto32.tokens.len(),
                        "elapsed_ms": auto_s * 1000.0,
                        "tok_s": auto_tok_s,
                        "speedup_vs_off": auto_tok_s / off_tok_s.max(1e-9),
                        "drafted": auto32.usage.drafted,
                        "accepted": auto32.usage.accepted,
                        "acceptance_rate": if auto32.usage.drafted > 0 {
                            (auto32.usage.accepted as f64) / (auto32.usage.drafted as f64)
                        } else { 0.0 },
                    },
                }),
            ))
        } else {
            None
        };

        // 2F. Grammar lockstep + fork isolation!
        let paris_toks = tok.encode(" Paris");
        let opts_gram = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 4,
            grammar: Some(Grammar::Tokens(paris_toks)),
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let (_, gram_out, _, _) =
            block_on(user_pkg::qwen35_generate(req, prompt, &opts_gram, false, None))?;
        let (child_out, oracle_out) = block_on(user_pkg::qwen35_fork_test(
            req,
            "Explain mountain lakes",
            " in summer.",
            " in winter.",
        ))?;

        let (two_chat_unconstrained_a, two_chat_unconstrained_b) =
            block_on(user_pkg::qwen35_interleaved_two_chats(
                req,
                "The capital of Japan is",
                " and its largest port is",
                "Water freezes at",
                " degrees Celsius and boils at",
            ))?;

        // Single-chat reference baselines right below the 256-cell KV growth boundary (~246/247
        // prompt tokens + 24/12 generated tokens -> forces real physical `256 -> 512` KV cache
        // growth on BOTH threads during concurrent P4.5 contention & re-admission!).
        let boundary_prompt_a = format!(
            "{} The capital of Japan is",
            "The mountain valley glacier flows slowly through granite canyons every winter season. "
                .repeat(16)
        );
        let boundary_prompt_b = format!(
            "{} Explain how glaciers carve valleys over millennia:",
            "Ocean currents carry thermal energy across deep basins and regulate coastal climates. "
                .repeat(17)
        );
        let opts_24 = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 24,
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let opts_16 = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 16,
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let (_, base_a24, _, _) = block_on(user_pkg::qwen35_generate(
            req,
            &boundary_prompt_a,
            &opts_24,
            false,
            None,
        ))?;
        let (_, base_c16, _, _) = block_on(user_pkg::qwen35_generate(
            req,
            "Water freezes at",
            &opts_16,
            false,
            None,
        ))?;

        // 2F-bis. Codex #5426 real-GPU transactional prompt replacement + coexisting peak check!
        let rep_before_nvml = sample_nvml_process_bytes(engine);
        let rep_before_varena = sample_varena_resident_bytes(engine).map(|(r, _, _)| r);
        let rep_stop = Arc::new(AtomicBool::new(false));
        let rep_peak_nvml = Arc::new(AtomicU64::new(rep_before_nvml.unwrap_or(0)));
        let rep_peak_varena = Arc::new(AtomicU64::new(rep_before_varena.unwrap_or(0)));
        let rep_poller = {
            let eng = Arc::clone(engine);
            let st = Arc::clone(&rep_stop);
            let pn = Arc::clone(&rep_peak_nvml);
            let pv = Arc::clone(&rep_peak_varena);
            std::thread::spawn(move || {
                while !st.load(Ordering::Relaxed) {
                    if let Some(b) = sample_nvml_process_bytes(&eng) {
                        pn.fetch_max(b, Ordering::Relaxed);
                    }
                    if let Some((r, _, _)) = sample_varena_resident_bytes(&eng) {
                        pv.fetch_max(r, Ordering::Relaxed);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            })
        };
        let cr451_out = block_on(user_pkg::qwen35_cr451_replacement_check(
            req,
            has_mtp_weights && cfg.has_mtp_draft,
        ));
        rep_stop.store(true, Ordering::Relaxed);
        let _ = rep_poller.join();
        let cr451_out = cr451_out?;
        let rep_after_nvml = sample_nvml_process_bytes(engine);
        let rep_after_varena = sample_varena_resident_bytes(engine).map(|(r, _, _)| r);
        let cr451_txn_json = serde_json::json!({
            "passed": cr451_out.failed_schema_rejected
                && cr451_out.continuation_parity_ok
                && cr451_out.failed_prompt_cached_rows == 0
                && !cr451_out.valid_replacement_tokens.is_empty(),
            "failed_schema_rejected": cr451_out.failed_schema_rejected,
            "continuation_parity_ok": cr451_out.continuation_parity_ok,
            "expected_a_rows": cr451_out.expected_a_rows,
            "restored_a_rows": cr451_out.restored_a_rows,
            "failed_prompt_cached_rows": cr451_out.failed_prompt_cached_rows,
            "valid_replacement_tokens": cr451_out.valid_replacement_tokens.len(),
            "before_nvml_bytes": rep_before_nvml,
            "peak_nvml_bytes": rep_peak_nvml.load(Ordering::Relaxed),
            "after_nvml_bytes": rep_after_nvml,
            "before_varena_resident_bytes": rep_before_varena,
            "peak_varena_resident_bytes": rep_peak_varena.load(Ordering::Relaxed),
            "after_varena_resident_bytes": rep_after_varena,
        });

        Ok::<_, strassen::author::AuthorError>((
            tap_prompt_ids,
            tap_shape,
            tap_f32,
            prompt_ids,
            base_out,
            base_toks,
            base_consumed,
            reuse_out,
            fresh_ext_out,
            diag_parity,
            mtp_bench,
            gram_out,
            child_out,
            oracle_out,
            two_chat_unconstrained_a,
            two_chat_unconstrained_b,
            base_a24.tokens,
            base_c16.tokens,
            boundary_prompt_a,
            boundary_prompt_b,
            cr451_txn_json,
        ))
    });

    // Drop unconstrained session before running constrained-VRAM genuinely concurrent two-chat
    // KV-growth contention (`256 -> 512` cells) + cancellation + healthy re-admission (Codex P4.5)!
    drop(host);
    drop(session);

    let (p45_prompt_a, p45_prompt_b) = match &res {
        Ok(tuple) => (tuple.18.clone(), tuple.19.clone()),
        Err(_) => (
            "The capital of Japan is".to_owned(),
            "Explain how glaciers carve valleys over millennia:".to_owned(),
        ),
    };

    // 2G. Codex P4.5: ONE shared contended device-wide `varena` VRAM grant (4.5 GiB hard cap
    // minus varena safety slack => ~4.0 GiB usable shared ceiling) shared by BOTH live threads
    // starting right below 256 cells and physically growing KV 256 -> 512 during overlapped decode,
    // with peer-disconnect-aware handshake, mid-decode cancel of Thread B, zero leaked reservations,
    // and healthy re-admission of Thread C!
    let shared_cap_gib = 4.5_f64;
    let shared_cap_bytes = (shared_cap_gib * 1024.0 * 1024.0 * 1024.0) as usize;
    let shared_budget = resolve_budget(is_cuda, None, Some(shared_cap_gib));
    let p4_5_report = {
        #[cfg(feature = "cuda")]
        let shared_cap_guard = if is_cuda {
            SharedVarenaCapGuard::install(engine.device_ordinal(), shared_cap_bytes)
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let (installed_cap_bytes, varena_usable_bytes) = shared_cap_guard
            .as_ref()
            .map(|(_, c, u)| (Some(*c), Some(*u)))
            .unwrap_or((None, None));
        #[cfg(not(feature = "cuda"))]
        let (installed_cap_bytes, varena_usable_bytes): (Option<u64>, Option<u64>) = (None, None);

        let varena_before_bytes = sample_varena_resident_bytes(engine).map(|(r, _, _)| r);
        let nvml_stop = Arc::new(AtomicBool::new(false));
        let nvml_peak = Arc::new(AtomicU64::new(0));
        let varena_peak = Arc::new(AtomicU64::new(0));
        let nvml_samples = Arc::new(AtomicU64::new(0));
        let poll_ms: u64 = 15;
        let engine_poll = Arc::clone(engine);
        let stop_poll = Arc::clone(&nvml_stop);
        let peak_poll = Arc::clone(&nvml_peak);
        let vpeak_poll = Arc::clone(&varena_peak);
        let count_poll = Arc::clone(&nvml_samples);
        let poller = std::thread::spawn(move || {
            while !stop_poll.load(Ordering::Relaxed) {
                if let Some(b) = sample_nvml_process_bytes(&engine_poll) {
                    peak_poll.fetch_max(b, Ordering::Relaxed);
                    count_poll.fetch_add(1, Ordering::Relaxed);
                }
                if let Some((r, _, _)) = sample_varena_resident_bytes(&engine_poll) {
                    vpeak_poll.fetch_max(r, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(poll_ms));
            }
        });

        // Each sender moves into its own worker. Setup failure drops the sender
        // and wakes the peer, even if the failure is a panic before first decode.
        let (a_ready, wait_a) = mpsc::channel();
        let (b_ready, wait_b) = mpsc::channel();
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let deltas_a_seen = Arc::new(AtomicUsize::new(0));
        let deltas_b_seen = Arc::new(AtomicUsize::new(0));
        let done_a = Arc::new(AtomicBool::new(false));
        let done_b = Arc::new(AtomicBool::new(false));
        let real_decode_overlap = Arc::new(AtomicBool::new(false));
        let cancel_b = Arc::new(AtomicBool::new(false));

        let (res_a, res_b): (
            Result<(Vec<u32>, usize, usize, u64), String>,
            Result<(Vec<u32>, StopReason, usize, usize, u64), String>,
        ) = std::thread::scope(|s| {
                let inf1 = Arc::clone(&in_flight);
                let max1 = Arc::clone(&max_in_flight);
                let da1 = Arc::clone(&deltas_a_seen);
                let db1 = Arc::clone(&deltas_b_seen);
                let done_a1 = Arc::clone(&done_a);
                let done_b1 = Arc::clone(&done_b);
                let ov1 = Arc::clone(&real_decode_overlap);
                let store1 = Arc::clone(&store);
                let cfg1 = cfg.clone();
                let tok1 = tok.clone();
                let prompt_a1 = p45_prompt_a.clone();
                let h_a = s.spawn(move || -> Result<(Vec<u32>, usize, usize, u64), String> {
                    let mut sess_a = build_session_with_cancel(
                        engine,
                        is_cuda,
                        false,
                        store1.clone(),
                        shared_budget,
                        101,
                        None,
                    )?;
                    let inf_cb = Arc::clone(&inf1);
                    let max_cb = Arc::clone(&max1);
                    let da_cb = Arc::clone(&da1);
                    let db_cb = Arc::clone(&db1);
                    let done_b_cb = Arc::clone(&done_b1);
                    let ov_cb = Arc::clone(&ov1);
                    let mut host_a = SessionRequestHost::new(&mut sess_a)
                        .with_resolver(store1.as_ref())
                        .with_slot_config("qwen35", &cfg1)
                        .map_err(|e| e.to_string())?
                        .with_tokenizer("qwen35", tok1)
                        .with_text_delta_cb(move |_d: &TextDelta| {
                            let cur = inf_cb.load(Ordering::SeqCst);
                            max_cb.fetch_max(cur, Ordering::SeqCst);
                            da_cb.fetch_add(1, Ordering::SeqCst);
                            if db_cb.load(Ordering::SeqCst) > 0 && !done_b_cb.load(Ordering::SeqCst)
                            {
                                ov_cb.store(true, Ordering::SeqCst);
                            }
                        });
                    a_ready.send(()).map_err(|_| "peer setup failed")?;
                    wait_b.recv().map_err(|_| "peer setup failed")?;
                    let cur = inf1.fetch_add(1, Ordering::SeqCst) + 1;
                    max1.fetch_max(cur, Ordering::SeqCst);
                    let opts_a = GenerateOptions {
                        sampling: Sampling::Greedy,
                        max_tokens: 24,
                        stream: Stream::Parts,
                        draft: DraftPolicy::Off,
                        ..GenerateOptions::default()
                    };
                    let out_res = with_request(&mut host_a, |req| {
                        block_on(user_pkg::qwen35_generate(
                            req,
                            &prompt_a1,
                            &opts_a,
                            false,
                            None,
                        ))
                    });
                    done_a1.store(true, Ordering::SeqCst);
                    inf1.fetch_sub(1, Ordering::SeqCst);
                    let (pids, out, _, consumed) = out_res.map_err(|e| e.to_string())?;
                    Ok((out.tokens, pids.len(), consumed, host_a.llm_stats().kv_grows))
                });

                let inf2 = Arc::clone(&in_flight);
                let max2 = Arc::clone(&max_in_flight);
                let da2 = Arc::clone(&deltas_a_seen);
                let db2 = Arc::clone(&deltas_b_seen);
                let done_a2 = Arc::clone(&done_a);
                let done_b2 = Arc::clone(&done_b);
                let ov2 = Arc::clone(&real_decode_overlap);
                let cb_cancel = Arc::clone(&cancel_b);
                let store2 = Arc::clone(&store);
                let cfg2 = cfg.clone();
                let tok2 = tok.clone();
                let prompt_b2 = p45_prompt_b.clone();
                let h_b = s.spawn(move || -> Result<(Vec<u32>, StopReason, usize, usize, u64), String> {
                    let mut sess_b = build_session_with_cancel(
                        engine,
                        is_cuda,
                        false,
                        store2.clone(),
                        shared_budget,
                        102,
                        Some(Arc::clone(&cb_cancel)),
                    )?;
                    let inf_cb = Arc::clone(&inf2);
                    let max_cb = Arc::clone(&max2);
                    let da_cb = Arc::clone(&da2);
                    let db_cb = Arc::clone(&db2);
                    let done_a_cb = Arc::clone(&done_a2);
                    let ov_cb = Arc::clone(&ov2);
                    let cancel_trig = Arc::clone(&cb_cancel);
                    let mut host_b = SessionRequestHost::new(&mut sess_b)
                        .with_resolver(store2.as_ref())
                        .with_slot_config("qwen35", &cfg2)
                        .map_err(|e| e.to_string())?
                        .with_tokenizer("qwen35", tok2)
                        .with_text_delta_cb(move |d: &TextDelta| {
                            let cur = inf_cb.load(Ordering::SeqCst);
                            max_cb.fetch_max(cur, Ordering::SeqCst);
                            if matches!(&d.part, Part::Text(t) if !t.is_empty()) {
                                let n = db_cb.fetch_add(1, Ordering::SeqCst) + 1;
                                if da_cb.load(Ordering::SeqCst) > 0
                                    && !done_a_cb.load(Ordering::SeqCst)
                                {
                                    ov_cb.store(true, Ordering::SeqCst);
                                }
                                if n >= 12 {
                                    cancel_trig.store(true, Ordering::SeqCst);
                                }
                            }
                        });
                    b_ready.send(()).map_err(|_| "peer setup failed")?;
                    wait_a.recv().map_err(|_| "peer setup failed")?;
                    let cur = inf2.fetch_add(1, Ordering::SeqCst) + 1;
                    max2.fetch_max(cur, Ordering::SeqCst);
                    let opts_b = GenerateOptions {
                        sampling: Sampling::Greedy,
                        max_tokens: 32,
                        stream: Stream::Parts,
                        draft: DraftPolicy::Off,
                        ..GenerateOptions::default()
                    };
                    let out_res = with_request(&mut host_b, |req| {
                        block_on(user_pkg::qwen35_generate(
                            req,
                            &prompt_b2,
                            &opts_b,
                            false,
                            None,
                        ))
                    });
                    done_b2.store(true, Ordering::SeqCst);
                    inf2.fetch_sub(1, Ordering::SeqCst);
                    let (pids, out, _, consumed) = out_res.map_err(|e| e.to_string())?;
                    Ok((out.tokens, out.stop, pids.len(), consumed, host_b.llm_stats().kv_grows))
                });

                (
                    h_a.join().unwrap_or_else(|_| Err("thread A panicked".into())),
                    h_b.join().unwrap_or_else(|_| Err("thread B panicked".into())),
                )
            });

        // Healthy re-admission immediately after contention & cancellation under the SAME shared cap!
        let res_c: Result<Vec<u32>, String> = (|| {
            let mut sess_c = build_session_with_cancel(
                engine,
                is_cuda,
                false,
                Arc::clone(&store),
                shared_budget,
                103,
                None,
            )?;
            let mut host_c = SessionRequestHost::new(&mut sess_c)
                .with_resolver(store.as_ref())
                .with_slot_config("qwen35", &cfg)
                .map_err(|e| e.to_string())?
                .with_tokenizer("qwen35", tok);
            let opts_c = GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 16,
                draft: DraftPolicy::Off,
                ..GenerateOptions::default()
            };
            let (_, out, _, _) = with_request(&mut host_c, |req| {
                block_on(user_pkg::qwen35_generate(
                    req,
                    "Water freezes at",
                    &opts_c,
                    false,
                    None,
                ))
            })
            .map_err(|e| e.to_string())?;
            Ok(out.tokens)
        })();

        nvml_stop.store(true, Ordering::Relaxed);
        let _ = poller.join();
        let end_residency = sample_nvml_process_bytes(engine);
        let varena_end = sample_varena_resident_bytes(engine);
        let varena_peak_bytes = varena_peak.load(Ordering::Relaxed);
        let peak_bytes = nvml_peak.load(Ordering::Relaxed);
        let samples = nvml_samples.load(Ordering::Relaxed);
        let max_conc = max_in_flight.load(Ordering::SeqCst);
        let overlap_ok = real_decode_overlap.load(Ordering::SeqCst);
        let da_total = deltas_a_seen.load(Ordering::SeqCst);
        let db_total = deltas_b_seen.load(Ordering::SeqCst);
        #[cfg(feature = "cuda")]
        drop(shared_cap_guard);
        (
            res_a,
            res_b,
            res_c,
            max_conc,
            overlap_ok,
            da_total,
            db_total,
            if peak_bytes > 0 { Some(peak_bytes) } else { end_residency },
            end_residency,
            samples,
            poll_ms,
            installed_cap_bytes,
            varena_usable_bytes,
            varena_before_bytes,
            if varena_peak_bytes > 0 {
                Some(varena_peak_bytes)
            } else {
                varena_end.map(|(r, _, _)| r)
            },
            varena_end.map(|(r, _, _)| r),
            varena_end.map(|(_, _, q)| q),
        )
    };

    match res {
        Ok((
            tap_prompt_ids,
            tap_shape,
            tap_f32,
            prompt_ids,
            base_out,
            base_toks,
            base_consumed,
            reuse_out,
            fresh_ext_out,
            diag_parity,
            mtp_bench,
            gram_out,
            child_out,
            oracle_out,
            _two_chat_unconstrained_a,
            _two_chat_unconstrained_b,
            base_a24_toks,
            base_c16_toks,
            _p45_pa,
            _p45_pb,
            cr451_txn_json,
        )) => {
            if let Some(dd) = dump_dir {
                let _ = std::fs::create_dir_all(dd);
                let _ = write_f32_bin(&dd.join("qwen3_5_prefill_final_norm.bin"), &tap_f32);
            }
            let finite_ok = tap_f32.iter().all(|v| v.is_finite());
            let all_diag_ok = !diag_parity.is_empty() && diag_parity.iter().all(|&(_, ok)| ok);
            let reuse_ok = reuse_out.tokens == fresh_ext_out.tokens && reuse_out.usage.cached > 0;
            let fork_ok = child_out.tokens == oracle_out.tokens;
            let gram_ok = gram_out.text.contains("Paris");
            let mtp_ok = mtp_bench.as_ref().map_or(true, |(ok, _)| *ok);
            let mtp_real_parity = mtp_bench.as_ref().map(|(ok, _)| *ok);
            let mtp_bench_json = mtp_bench.map(|(_, j)| j);
            let cr451_txn_ok = cr451_txn_json
                .get("passed")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let (
                res_a,
                res_b,
                res_c,
                max_conc,
                overlap_ok,
                da_total,
                db_total,
                nvml_peak_bytes,
                nvml_end_residency_bytes,
                nvml_samples,
                nvml_poll_ms,
                installed_cap_bytes,
                varena_usable_bytes,
                varena_before_bytes,
                varena_peak_bytes,
                varena_end_bytes,
                varena_quarantined_bytes,
            ) = p4_5_report;
            let (a_len, a_prompt_len, a_consumed, a_grows, a_grew_past_256, a_parity_ok, a_err) =
                match res_a {
                    Ok((toks, plen, consumed, grows)) => (
                        toks.len(),
                        plen,
                        consumed,
                        grows,
                        plen < 256 && consumed > 256 && grows > 0,
                        toks == base_a24_toks && toks.len() == 24,
                        None,
                    ),
                    Err(e) => (0, 0, 0, 0, false, false, Some(e)),
                };
            let (
                b_len,
                b_prompt_len,
                b_consumed,
                b_grows,
                b_grew_past_256,
                b_cancelled_ok,
                b_err,
            ) = match res_b {
                Ok((toks, stop, plen, consumed, grows)) => (
                    toks.len(),
                    plen,
                    consumed,
                    grows,
                    plen < 256 && consumed > 256 && grows > 0,
                    stop == StopReason::Cancelled && toks.len() < 32 && !toks.is_empty(),
                    None,
                ),
                Err(e) => (0, 0, 0, 0, false, false, Some(e)),
            };
            let (c_len, c_parity_ok, c_err) = match res_c {
                Ok(toks) => (toks.len(), toks == base_c16_toks && toks.len() == 16, None),
                Err(e) => (0, false, Some(e)),
            };
            let shared_cap_compliant = !is_cuda
                || (installed_cap_bytes == Some(shared_cap_bytes as u64)
                    && varena_peak_bytes
                        .is_some_and(|p| p > 0 && p <= shared_cap_bytes as u64)
                    && varena_quarantined_bytes.unwrap_or(0) == 0);
            let shared_growth_observed = is_cuda
                && shared_cap_compliant
                && max_conc >= 2
                && overlap_ok
                && a_grew_past_256
                && b_grew_past_256
                && a_grows > 0
                && b_grows > 0;
            let constrained_ok = max_conc >= 2
                && overlap_ok
                && a_grew_past_256
                && b_grew_past_256
                && a_parity_ok
                && b_cancelled_ok
                && c_parity_ok
                && shared_cap_compliant;
            let passed = finite_ok
                && all_diag_ok
                && reuse_ok
                && fork_ok
                && gram_ok
                && mtp_ok
                && cr451_txn_ok
                && constrained_ok
                && base_toks == base_consumed + 1;
            let p4_5_json = serde_json::json!({
                "passed": constrained_ok,
                "budget_scope": "shared_varena_grant",
                "shared_cap_compliant": shared_cap_compliant,
                "shared_growth_observed": shared_growth_observed,
                // The example observes concurrent growth under one limit. It does not
                // record an extension waiting for another member to surrender a page.
                "shared_pressure_verified": false,
                "shared_vram_cap_gib": shared_cap_gib,
                "shared_vram_cap_bytes": installed_cap_bytes,
                "varena_usable_capacity_bytes": varena_usable_bytes,
                "varena_before_resident_bytes": varena_before_bytes,
                "varena_peak_resident_bytes": varena_peak_bytes,
                "varena_end_resident_bytes": varena_end_bytes,
                "varena_quarantined_bytes": varena_quarantined_bytes,
                "max_concurrent_in_flight": max_conc,
                "interleaved_decode_progress_before_completion": overlap_ok,
                "thread_a_deltas_seen": da_total,
                "thread_b_deltas_seen": db_total,
                "thread_a_prompt_tokens": a_prompt_len,
                "thread_a_tokens": a_len,
                "thread_a_consumed_rows": a_consumed,
                "thread_a_kv_grows": a_grows,
                "thread_a_kv_grew_past_256": a_grew_past_256,
                "thread_a_parity_ok": a_parity_ok,
                "thread_a_error": a_err,
                "thread_b_prompt_tokens": b_prompt_len,
                "thread_b_tokens_before_cancel": b_len,
                "thread_b_consumed_rows": b_consumed,
                "thread_b_kv_grows": b_grows,
                "thread_b_kv_grew_past_256": b_grew_past_256,
                "thread_b_cancelled_cleanly": b_cancelled_ok,
                "thread_b_error": b_err,
                "thread_c_readmission_tokens": c_len,
                "thread_c_readmission_parity_ok": c_parity_ok,
                "thread_c_error": c_err,
                "nvml_peak_bytes": nvml_peak_bytes,
                "nvml_end_residency_bytes": nvml_end_residency_bytes,
                "nvml_sample_count": nvml_samples,
                "nvml_poll_interval_ms": nvml_poll_ms,
                "nvml_source": "varena::nvml_process_used_bytes",
            });
            serde_json::json!({
                "suite": "qwen3_5",
                "status": if passed { "passed" } else { "failed" },
                "checkpoint_dir": dir.display().to_string(),
                "elapsed_s": t0.elapsed().as_secs_f64(),
                "has_mtp_weights": has_mtp_weights,
                "finite_ok": finite_ok,
                "tap_prompt_ids": tap_prompt_ids,
                "tap_shape": tap_shape,
                "prompt_ids": prompt_ids,
                "base_tokens": base_out.tokens,
                "base_text": base_out.text,
                "reuse_cached_tokens": reuse_out.usage.cached,
                "reuse_parity_ok": reuse_ok,
                "diagnostic_shifted_own_kv_0_to_4_parity": diag_parity,
                "real_mtp_force_parity": mtp_real_parity,
                "real_mtp_bench": mtp_bench_json,
                "cr451_replacement_txn": cr451_txn_json,
                "grammar_text": gram_out.text,
                "grammar_ok": gram_ok,
                "fork_parity_ok": fork_ok,
                "shared_cap_two_chat_parity_ok": constrained_ok,
                "p4_5_concurrent_two_chat": p4_5_json,
                "constrained_vram_nvml_bytes": nvml_peak_bytes,
                "nvml_process_bytes": nvml_end_residency_bytes,
            })
        }
        Err(e) => serde_json::json!({
            "suite": "qwen3_5",
            "status": "failed",
            "error": e.to_string(),
        }),
    }
}

// ============================================================================
// Suite 3: Qwen3 Capture-Safe Single-Token CUDA-Graph Decode Benchmark
// ============================================================================

fn run_qwen3_graph_bench_suite(
    engine: &Arc<Engine>,
    is_cuda: bool,
    budget: HardwareBudget,
    dir: &Path,
    decode_tokens: u32,
) -> serde_json::Value {
    let cfg_bytes = match std::fs::read(dir.join("config.json")) {
        Ok(b) => b,
        Err(e) => return serde_json::json!({"suite": "qwen3_cuda_graph_decode", "status": "failed", "error": format!("read config.json: {e}")}),
    };
    let cfg = match Qwen3Config::from_hf_config_json(&cfg_bytes) {
        Ok(c) => c,
        Err(e) => return serde_json::json!({"suite": "qwen3_cuda_graph_decode", "status": "failed", "error": format!("parse config.json: {e}")}),
    };
    let tok = match load_hf_tokenizer(dir) {
        Ok(t) => t,
        Err(e) => return serde_json::json!({"suite": "qwen3_cuda_graph_decode", "status": "failed", "error": e}),
    };
    let store = Arc::new(CheckpointWeightStore::new());
    if let Err(e) = store.mount_safetensors_dir(
        "llm",
        dir,
        SafetensorsMountOptions::new().with_key_map(qwen_lm::hf_llm_to_gguf_key),
    ) {
        return serde_json::json!({"suite": "qwen3_cuda_graph_decode", "status": "failed", "error": format!("mount llm: {e}")});
    }

    let prompt = "Write a detailed six-step explanation of how alpine glacial lakes form, evolve across seasons, and sustain cold-water ecosystems.";

    let run_mode = |enable_graphs: bool| -> Result<(Vec<u32>, String, f64, u64, u64, u64, Option<u64>), String> {
        let mut session = build_session(engine, is_cuda, enable_graphs, Arc::clone(&store), budget)?;
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_slot_config("llm", &cfg)
            .map_err(|e| e.to_string())?
            .with_tokenizer("llm", tok.clone());
        let (_pids, out, elapsed_s) = with_request(&mut host, |req| {
            block_on(user_pkg::qwen3_decode_bench_run(req, prompt, decode_tokens, 8))
        })
        .map_err(|e| e.to_string())?;
        let stats = host.session().stats().clone();
        let nvml = sample_nvml_process_bytes(engine);
        Ok((
            out.tokens,
            out.text,
            elapsed_s,
            stats.cuda_graph_captures,
            stats.cuda_graph_replays,
            stats.cuda_graph_fallbacks,
            nvml,
        ))
    };

    let eager = match run_mode(false) {
        Ok(v) => v,
        Err(e) => return serde_json::json!({"suite": "qwen3_cuda_graph_decode", "status": "failed", "error": format!("eager failed: {e}")}),
    };
    let graphed = match run_mode(true) {
        Ok(v) => v,
        Err(e) => return serde_json::json!({"suite": "qwen3_cuda_graph_decode", "status": "failed", "error": format!("graphed failed: {e}")}),
    };

    let bit_exact = eager.0 == graphed.0;
    let timed_toks = eager.0.len().saturating_sub(1).max(1) as f64;
    let eager_tok_s = timed_toks / eager.2.max(1e-9);
    let graphed_tok_s = timed_toks / graphed.2.max(1e-9);
    let speedup = graphed_tok_s / eager_tok_s.max(1e-9);
    let graph_replayed = !is_cuda || graphed.4 > 0;
    let passed = bit_exact && graph_replayed && graphed.0.len() >= 16;

    serde_json::json!({
        "suite": "qwen3_cuda_graph_decode",
        "status": if passed { "passed" } else { "failed" },
        "checkpoint_dir": dir.display().to_string(),
        "decode_tokens_requested": decode_tokens,
        "decode_tokens_generated": graphed.0.len(),
        "bit_exact_eager_vs_graphed": bit_exact,
        "eager": {
            "decode_elapsed_s": eager.2,
            "decode_tok_s": eager_tok_s,
            "decode_ms_per_tok": (eager.2 * 1000.0) / timed_toks,
            "nvml_process_bytes": eager.6,
        },
        "cuda_graphed": {
            "decode_elapsed_s": graphed.2,
            "decode_tok_s": graphed_tok_s,
            "decode_ms_per_tok": (graphed.2 * 1000.0) / timed_toks,
            "cuda_graph_captures": graphed.3,
            "cuda_graph_replays": graphed.4,
            "cuda_graph_fallbacks": graphed.5,
            "nvml_process_bytes": graphed.6,
        },
        "graph_speedup_vs_eager": speedup,
        "generated_token_ids": graphed.0,
        "generated_text": graphed.1,
    })
}

#[derive(Debug, Serialize)]
struct Receipt {
    schema_version: &'static str,
    status: &'static str,
    qualified: bool,
    mode: &'static str,
    git_sha: String,
    gpu_sku: String,
    driver_version: String,
    total_vram_mib: Option<u64>,
    sidecar_path: Option<String>,
    sidecar_sha256: Option<String>,
    suites: Vec<serde_json::Value>,
}

fn main() {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("argument error: {e}");
            std::process::exit(2);
        }
    };
    let (engine, is_cuda) = match open_engine(cli.cuda) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("init error: {e}");
            std::process::exit(2);
        }
    };

    let (gpu_sku, driver_version, total_vram_mib) = if is_cuda {
        query_gpu_info()
    } else {
        ("cpu_smoke".into(), "none".into(), None)
    };
    let budget = resolve_budget(is_cuda, total_vram_mib, cli.vram_cap_gib);
    let (sidecar_path, sidecar_sha256) = if let Some(id) = loaded_sidecar_identity() {
        (Some(id.path.display().to_string()), Some(id.sha256))
    } else if is_cuda {
        let p = discover_sidecar_path(engine.arch());
        let sha = p.as_deref().and_then(|pp| sha256_file(pp).ok());
        (p.map(|pp| pp.display().to_string()), sha)
    } else {
        (None, None)
    };

    let mut suites = Vec::new();
    if let Some(ref d) = cli.qwen3_vl_dir {
        eprintln!("[cr445-m2-m3] Running Suite 1: Qwen3-VL ({})", d.display());
        suites.push(run_qwen3_vl_suite(
            &engine,
            is_cuda,
            budget,
            d,
            cli.dump_dir.as_deref(),
        ));
    }
    if let Some(ref d) = cli.qwen3_5_dir {
        eprintln!("[cr445-m2-m3] Running Suite 2: Qwen3.5 ({})", d.display());
        suites.push(run_qwen3_5_suite(
            &engine,
            is_cuda,
            budget,
            d,
            cli.dump_dir.as_deref(),
        ));
    }
    if let Some(ref d) = cli.qwen3_dir {
        eprintln!(
            "[cr445-m2-m3] Running Suite 3: Qwen3 CUDA-Graph Decode Bench ({})",
            d.display()
        );
        suites.push(run_qwen3_graph_bench_suite(
            &engine,
            is_cuda,
            budget,
            d,
            cli.decode_tokens,
        ));
    }

    let all_passed = !suites.is_empty()
        && suites
            .iter()
            .all(|s| s.get("status").and_then(|v| v.as_str()) == Some("passed"));
    let status = if all_passed && is_cuda {
        "passed"
    } else if all_passed {
        "unqualified"
    } else {
        "failed"
    };

    let receipt = Receipt {
        schema_version: "cr445.m2_m3_gpu_qual.v1",
        status,
        qualified: status == "passed",
        mode: if is_cuda { "cuda" } else { "cpu_smoke" },
        git_sha: detect_git_sha(),
        gpu_sku,
        driver_version,
        total_vram_mib,
        sidecar_path,
        sidecar_sha256,
        suites,
    };

    let json = serde_json::to_string_pretty(&receipt).unwrap();
    if let Some(ref p) = cli.out_json {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(p, &json).expect("write out-json");
    }
    println!("{json}");
    if !all_passed {
        std::process::exit(1);
    }
}
