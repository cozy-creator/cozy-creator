//! Real-GPU Milestone 1 Qualification Runner for `cr-445` (`strassen` native LLM API +
//! `strassen-llm::qwen3`).
//!
//! Strict author-boundary discipline:
//! - ALL user-facing Qwen3 inference code lives inside `mod user_pkg` importing **ONLY
//!   `strassen::prelude::*` and `strassen_llm::qwen3`** (ZERO `Engine`, `AuthorSession`,
//!   `SessionRequestHost`, `varena`, `LiveExecBackend`, `tensorfs`, or backend imports!).
//! - Supports loading real checkpoints from BOTH local HuggingFace `.safetensors` directories
//!   (`--checkpoint-dir`) AND TensorFS stores (`--tensorfs-store`, `--checkpoint`, `--component`).
//! - Passing `--cuda` fails loudly if CUDA cannot initialize (NEVER silently falls back to CPU).
//!
//! Example invocations:
//! ```text
//! cargo run --release -p strassen-llm --features cuda --example cr445_qwen3_gpu_qual -- \
//!   --checkpoint-dir /path/to/Qwen3-0.6B --cuda --cross-256-boundary --decode-tokens 64 \
//!   --out-json reports/strassen-conformance/cr445-m1-qwen3-0.6b.json \
//!   --dump-dir /tmp/cr445-m1-dumps
//!
//! cargo run --release -p strassen-llm --features cuda --example cr445_qwen3_gpu_qual -- \
//!   --tensorfs-store ~/.cozy/store --checkpoint circlestone-labs/anima@1.0.0 \
//!   --component text_encoder --strip-lm-head --cuda \
//!   --out-json reports/strassen-conformance/cr445-m1-anima-te.json
//! ```

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::{Future, IntoFuture};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

use serde::Serialize;
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{
    AuthorError, AuthorSession, CheckpointMount, CheckpointWeightStore, GgufMetadata,
    GgufMountOptions, OperationId, RequestSpec, SafetensorsMountOptions, WeightResolver,
};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen::exec::graph::WeightEncoding;
use strassen::exec::{CudaExecBackend, LiveBackendConfig};
#[cfg(feature = "cuda")]
use strassen::internal::cuda_ffi::CudaDriver;
use strassen::prelude::{
    Bounded, DraftPolicy, GenerateOptions, Part, Penalties, Reasoning, Sampling, StopReason,
    Stream, TokenKind,
};
use strassen::tokenizer::Tokenizer;
use strassen::{Engine, HardwareBudget, SmArch};
use strassen_kernels::{discover_sidecar_path, loaded_sidecar_identity, pins::sha256_file};
use strassen_llm::qwen3::Qwen3Config;
use tensorfs::store::{Checkpoint, ReadOnlyStore};

// ============================================================================
// Prelude-only user package module (ZERO raw backend/runtime imports!)
// ============================================================================

mod user_pkg {
    use strassen::prelude::*;
    use strassen_llm::qwen3;

    pub(super) struct OnDeviceEncodeShapes {
        pub(super) hidden_shape: Vec<usize>,
        pub(super) layer_shapes: Vec<Vec<usize>>,
        pub(super) mask_shape: Vec<usize>,
        pub(super) downstream_shape: Vec<usize>,
        pub(super) backend_id: String,
    }

    pub(super) struct ReadbackEncodeData {
        pub(super) hidden_shape: Vec<usize>,
        pub(super) layer_shapes: Vec<Vec<usize>>,
        pub(super) mask_shape: Vec<usize>,
        pub(super) downstream_shape: Vec<usize>,
        pub(super) hidden_f32: Vec<f32>,
        pub(super) tap_mid_f32: Vec<f32>,
        pub(super) tap_final_f32: Vec<f32>,
        pub(super) downstream_f32: Vec<f32>,
        pub(super) mask_u8: Vec<u8>,
        pub(super) meta: TextMeta,
    }

    pub(super) struct ChatRunOutcome {
        pub(super) prompt_ids: Vec<u32>,
        pub(super) generated: Generated,
        pub(super) events: Vec<TextDelta>,
        pub(super) committed_len: usize,
        pub(super) consumed_len: usize,
        pub(super) snapshot_refused: bool,
    }

    pub(super) struct PrefixAndForkOutcome {
        pub(super) full_hit_first: Generated,
        pub(super) full_hit_second: Generated,
        pub(super) thinking_turn1_prompt_len: usize,
        pub(super) thinking_turn2_prompt_len: usize,
        pub(super) thinking_turn2_decoded_prompt: String,
        pub(super) thinking_drop_cached: Generated,
        pub(super) thinking_drop_fresh: Generated,
        pub(super) unrelated_miss: Generated,
        pub(super) fork_shared_len: usize,
        pub(super) fork_parent_tokens: Vec<u32>,
        pub(super) fork_child_tokens: Vec<u32>,
        pub(super) fork_child_out: Generated,
        pub(super) fork_oracle_split_out: Generated,
        pub(super) fork_oracle_single_out: Generated,
    }

    /// Pass 1A: encode with mixed taps `[BlockOut(mid_layer), FinalNorm]` and immediately consume
    /// `encoded.hidden` in a downstream `req.compute` WITHOUT any `req.readback` calls so the host
    /// can prove strictly `0 B` H2D/D2H between encoder and consumer.
    pub(super) async fn encode_and_consume_on_device(
        req: &mut Request<'_>,
        prompt: &str,
        mid_layer: u32,
        drop_prefix: u32,
        pad_to: Option<u32>,
    ) -> Result<OnDeviceEncodeShapes> {
        let mut spec = TextEncode::chat(&qwen3::MODEL, prompt)
            .with_taps(Taps::new(
                vec![Tap::BlockOut(mid_layer), Tap::FinalNorm],
                LayerPack::Concat,
            ))
            .with_drop_prefix(drop_prefix);
        if let Some(p) = pad_to {
            spec = spec.with_pad_to(p);
        }

        let encoded = req.encode_text("text_encoder", &spec).await?;
        let downstream = req
            .compute(&encoded.hidden, |ops, h| {
                ops.slot("dit")?.linear("cond_proj", h, 16)
            })
            .await?;

        Ok(OnDeviceEncodeShapes {
            hidden_shape: encoded.hidden.shape().to_vec(),
            layer_shapes: encoded.layers.iter().map(|t| t.shape().to_vec()).collect(),
            mask_shape: encoded
                .mask
                .as_ref()
                .map_or_else(Vec::new, |m| m.shape().to_vec()),
            downstream_shape: downstream.shape().to_vec(),
            backend_id: encoded.meta.backend_id,
        })
    }

    /// Pass 1B: run the same mixed-tap headless encode + downstream consume and explicitly read
    /// back tensors for finiteness, shape, row-map verification, and optional `.bin` dumps.
    pub(super) async fn encode_and_consume_with_readback(
        req: &mut Request<'_>,
        prompt: &str,
        mid_layer: u32,
        drop_prefix: u32,
        pad_to: Option<u32>,
    ) -> Result<ReadbackEncodeData> {
        let mut spec = TextEncode::chat(&qwen3::MODEL, prompt)
            .with_taps(Taps::new(
                vec![Tap::BlockOut(mid_layer), Tap::FinalNorm],
                LayerPack::Concat,
            ))
            .with_drop_prefix(drop_prefix);
        if let Some(p) = pad_to {
            spec = spec.with_pad_to(p);
        }

        let encoded = req.encode_text("text_encoder", &spec).await?;
        let downstream = req
            .compute(&encoded.hidden, |ops, h| {
                ops.slot("dit")?.linear("cond_proj", h, 16)
            })
            .await?;

        let hidden_f32 = req.readback(&encoded.hidden).await?.to_f32()?;
        let tap_mid_f32 = req.readback(&encoded.layers[0]).await?.to_f32()?;
        let tap_final_f32 = req.readback(&encoded.layers[1]).await?.to_f32()?;
        let downstream_f32 = req.readback(&downstream).await?.to_f32()?;
        let mask_u8 = match encoded.mask.as_ref() {
            Some(m) => req.readback(m).await?.bytes().to_vec(),
            None => Vec::new(),
        };

        Ok(ReadbackEncodeData {
            hidden_shape: encoded.hidden.shape().to_vec(),
            layer_shapes: encoded.layers.iter().map(|t| t.shape().to_vec()).collect(),
            mask_shape: encoded
                .mask
                .as_ref()
                .map_or_else(Vec::new, |m| m.shape().to_vec()),
            downstream_shape: downstream.shape().to_vec(),
            hidden_f32,
            tap_mid_f32,
            tap_final_f32,
            downstream_f32,
            mask_u8,
            meta: encoded.meta,
        })
    }

    /// Pass 1C negative control: attempting `req.generate` on a headless slot with ZERO LM head
    /// weights must fail cleanly with `AuthorError::MissingWeight`.
    pub(super) async fn attempt_headless_generate(
        req: &mut Request<'_>,
        prompt: &str,
    ) -> Result<Generated> {
        let toks = req.tokenize("text_encoder", prompt, &TokenizeOpts::default())?;
        let mut s = req.session("text_encoder");
        req.generate(
            &mut s,
            &toks,
            &qwen3::MODEL,
            &GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 1,
                ..GenerateOptions::default()
            },
        )
        .await
    }

    /// Render a templated chat via `req.template` to inspect exact token count before running.
    pub(super) fn template_chat_tokens(
        req: &Request<'_>,
        system: &str,
        user: &str,
        reasoning: Reasoning,
    ) -> Result<Tokens> {
        let user_parts = [UserPart::Text(user)];
        let turns = [Turn::System(system), Turn::User(&user_parts)];
        let chat = Chat {
            turns: &turns,
            generation_prompt: true,
            reasoning,
            tools: None,
        };
        req.template("llm", &qwen3::MODEL, &chat)
    }

    /// Case 2: templated chat via `req.template` -> `req.session("llm")` ->
    /// `req.generate` with greedy sampling.
    pub(super) async fn run_templated_chat(
        req: &mut Request<'_>,
        system: &str,
        user: &str,
        reasoning: Reasoning,
        opts: &GenerateOptions,
        reusable: bool,
    ) -> Result<ChatRunOutcome> {
        let prompt = template_chat_tokens(req, system, user, reasoning)?;
        let prompt_ids = prompt.ids().to_vec();
        let mut session = if reusable {
            req.session("llm").reusable()
        } else {
            req.session("llm")
        };
        let mut generating = req.generate(&mut session, &prompt, &qwen3::MODEL, opts);
        let events = generating.drain_events();
        let generated = generating.await?;
        let committed_len = session.tokens().len();
        let consumed_len = session.consumed();
        let snapshot_refused = session.snapshot().await.is_err();
        Ok(ChatRunOutcome {
            prompt_ids,
            generated,
            events,
            committed_len,
            consumed_len,
            snapshot_refused,
        })
    }

    /// Case 3: `.reusable()` full prefix hit without saved logits, thinking-drop partial hit,
    /// unrelated conversation miss, and `Session::fork()` copy-on-write isolation.
    pub(super) async fn run_prefix_and_fork_suite(
        req: &mut Request<'_>,
        system: &str,
        reasoning: Reasoning,
    ) -> Result<PrefixAndForkOutcome> {
        let greedy_8 = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 8,
            ..GenerateOptions::default()
        };
        let greedy_4 = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens: 4,
            ..GenerateOptions::default()
        };

        // 3A. Full prefix hit WITHOUT saved logits.
        let p_full = template_chat_tokens(
            req,
            system,
            "State the capital of France and name the river flowing through it.",
            reasoning,
        )?;
        let mut s_first = req.session("llm").reusable();
        let full_hit_first = req
            .generate(&mut s_first, &p_full, &qwen3::MODEL, &greedy_8)
            .await?;

        let mut s_second = req.session("llm").reusable();
        let full_hit_second = req
            .generate(&mut s_second, &p_full, &qwen3::MODEL, &greedy_8)
            .await?;

        // 3B. Thinking-drop partial hit on a subsequent real `Turn::User`.
        let u1 = [UserPart::Text(
            "Explain briefly why alpine lakes are typically very clear.",
        )];
        let a1 = [
            Part::Thinking("secret internal reasoning chain for lake clarity".to_owned()),
            Part::Text("Alpine lakes stay clear because of cold water and low nutrients.".to_owned()),
        ];
        let u2 = [UserPart::Text("Restate that in five words.")];

        let turns_t1 = [
            Turn::System(system),
            Turn::User(&u1),
            Turn::Assistant(&a1),
            Turn::Tool {
                id: "t1",
                content: "verified",
            },
        ];
        let p_t1 = req.template(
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
            .generate(&mut s_t1, &p_t1, &qwen3::MODEL, &greedy_4)
            .await?;

        let turns_t2 = [
            Turn::System(system),
            Turn::User(&u1),
            Turn::Assistant(&a1),
            Turn::User(&u2),
        ];
        let p_t2 = req.template(
            "llm",
            &qwen3::MODEL,
            &Chat {
                turns: &turns_t2,
                generation_prompt: true,
                reasoning: Reasoning::Default,
                tools: None,
            },
        )?;
        let thinking_turn2_decoded_prompt = req.detokenize(
            "llm",
            p_t2.ids(),
            &DetokenizeOpts {
                skip_special_tokens: false,
            },
        )?;
        let mut s_t2_cached = req.session("llm").reusable();
        let thinking_drop_cached = req
            .generate(&mut s_t2_cached, &p_t2, &qwen3::MODEL, &greedy_4)
            .await?;

        let mut s_t2_fresh = req.session("llm");
        let thinking_drop_fresh = req
            .generate(&mut s_t2_fresh, &p_t2, &qwen3::MODEL, &greedy_4)
            .await?;

        // 3C. Completely unrelated raw conversation MUST miss prefix cache (`cached == 0`).
        let p_miss = req.tokenize(
            "llm",
            "Zirconium alloys resist high-temperature corrosion in pressurized vessels.",
            &TokenizeOpts::default(),
        )?;
        let mut s_miss = req.session("llm").reusable();
        let unrelated_miss = req
            .generate(&mut s_miss, &p_miss, &qwen3::MODEL, &greedy_4)
            .await?;

        // 3D. `Session::fork()` copy-on-write isolation!
        let shared = req.tokenize(
            "llm",
            "Compare seasonal hydrology across mountain watersheds.",
            &TokenizeOpts::default(),
        )?;
        let fork_shared_len = shared.len();
        let mut parent = req.session("llm");
        let _ = req
            .generate(
                &mut parent,
                &shared,
                &qwen3::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 1,
                    ..GenerateOptions::default()
                },
            )
            .await?;
        let mut child = parent.fork()?;

        let mut prompt_a = shared.clone();
        let ext_a = req.tokenize(
            "llm",
            " Focus specifically on alpine glaciers and winter snowpack melt.",
            &TokenizeOpts::default(),
        )?;
        prompt_a.extend(&ext_a)?;
        let _ = req
            .generate(&mut parent, &prompt_a, &qwen3::MODEL, &greedy_4)
            .await?;

        let mut prompt_b = shared.clone();
        let ext_b = req.tokenize(
            "llm",
            " Focus specifically on coastal river deltas and tidal estuaries.",
            &TokenizeOpts::default(),
        )?;
        prompt_b.extend(&ext_b)?;
        let fork_child_out = req
            .generate(&mut child, &prompt_b, &qwen3::MODEL, &greedy_4)
            .await?;

        // Split-schedule oracle: identical kernel M-shape sequence as `child` without ever
        // touching `prompt_a` -> MUST match `fork_child_out` bit-for-bit even on BF16 GPU!
        let mut oracle_split = req.session("llm");
        let _ = req
            .generate(
                &mut oracle_split,
                &shared,
                &qwen3::MODEL,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 1,
                    ..GenerateOptions::default()
                },
            )
            .await?;
        let fork_oracle_split_out = req
            .generate(&mut oracle_split, &prompt_b, &qwen3::MODEL, &greedy_4)
            .await?;

        let mut oracle_single = req.session("llm");
        let fork_oracle_single_out = req
            .generate(&mut oracle_single, &prompt_b, &qwen3::MODEL, &greedy_4)
            .await?;

        Ok(PrefixAndForkOutcome {
            full_hit_first,
            full_hit_second,
            thinking_turn1_prompt_len: p_t1.len(),
            thinking_turn2_prompt_len: p_t2.len(),
            thinking_turn2_decoded_prompt,
            thinking_drop_cached,
            thinking_drop_fresh,
            unrelated_miss,
            fork_shared_len,
            fork_parent_tokens: parent.tokens().to_vec(),
            fork_child_tokens: child.tokens().to_vec(),
            fork_child_out,
            fork_oracle_split_out,
            fork_oracle_single_out,
        })
    }
}

// ============================================================================
// CLI Arguments, Minimal Local Executor, Hardware / Sidecar / NVML Helpers
// ============================================================================

#[derive(Debug, Clone)]
enum CheckpointCliSource {
    HfDir(PathBuf),
    GgufFile(PathBuf),
    TensorFs {
        store_path: PathBuf,
        checkpoint: String,
        component: String,
    },
}

#[derive(Debug, Clone)]
struct CliArgs {
    source: CheckpointCliSource,
    strip_lm_head: bool,
    cuda: bool,
    vram_cap_gib: Option<f64>,
    out_json: Option<PathBuf>,
    dump_dir: Option<PathBuf>,
    prompt: String,
    chat_prompt: String,
    system_prompt: String,
    decode_tokens: u32,
    cross_256_boundary: bool,
    reasoning: Reasoning,
}

fn print_usage() {
    eprintln!(
        "Usage: cr445_qwen3_gpu_qual \\\n\
         \t(--checkpoint-dir <dir> | --gguf-file <path> | --tensorfs-store <path> --checkpoint <digest-or-ref> --component <name>) \\\n\
         \t[--strip-lm-head] [--cuda] [--vram-cap-gib <f64>] \\\n\
         \t[--out-json <path>] [--dump-dir <dir>] \\\n\
         \t[--prompt <str>] [--chat-prompt <str>] [--system-prompt <str>] \\\n\
         \t[--decode-tokens <N>] [--cross-256-boundary] [--reasoning <default|off|on>]"
    );
}

fn parse_cli() -> Result<CliArgs, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut checkpoint_dir: Option<PathBuf> = None;
    let mut gguf_file: Option<PathBuf> = None;
    let mut tensorfs_store: Option<PathBuf> = None;
    let mut checkpoint_ref: Option<String> = None;
    let mut component: Option<String> = None;
    let mut strip_lm_head = false;
    let mut cuda = false;
    let mut vram_cap_gib: Option<f64> = None;
    let mut out_json: Option<PathBuf> = None;
    let mut dump_dir: Option<PathBuf> = None;
    let mut prompt = "A sunlit alpine lake surrounded by snow-capped granite peaks at dawn, crisp reflections in calm water.".to_owned();
    let mut chat_prompt = "Write a detailed six-step explanation of how alpine glacial lakes form, evolve across seasons, and sustain cold-water ecosystems.".to_owned();
    let mut system_prompt = "You are a concise, precise technical assistant.".to_owned();
    let mut decode_tokens: u32 = 64;
    let mut cross_256_boundary = false;
    let mut reasoning = Reasoning::Default;

    let mut i = 0usize;
    let next_val = |raw: &[String], idx: &mut usize, flag: &str| -> Result<String, String> {
        *idx += 1;
        raw.get(*idx)
            .cloned()
            .ok_or_else(|| format!("{flag} requires a value"))
    };

    while i < raw.len() {
        let arg = &raw[i];
        if arg == "--help" || arg == "-h" {
            print_usage();
            std::process::exit(0);
        } else if arg == "--checkpoint-dir" {
            checkpoint_dir = Some(PathBuf::from(next_val(&raw, &mut i, "--checkpoint-dir")?));
        } else if let Some(v) = arg.strip_prefix("--checkpoint-dir=") {
            checkpoint_dir = Some(PathBuf::from(v));
        } else if arg == "--gguf-file" {
            gguf_file = Some(PathBuf::from(next_val(&raw, &mut i, "--gguf-file")?));
        } else if let Some(v) = arg.strip_prefix("--gguf-file=") {
            gguf_file = Some(PathBuf::from(v));
        } else if arg == "--tensorfs-store" {
            tensorfs_store = Some(PathBuf::from(next_val(&raw, &mut i, "--tensorfs-store")?));
        } else if let Some(v) = arg.strip_prefix("--tensorfs-store=") {
            tensorfs_store = Some(PathBuf::from(v));
        } else if arg == "--checkpoint" {
            checkpoint_ref = Some(next_val(&raw, &mut i, "--checkpoint")?);
        } else if let Some(v) = arg.strip_prefix("--checkpoint=") {
            checkpoint_ref = Some(v.to_owned());
        } else if arg == "--component" {
            component = Some(next_val(&raw, &mut i, "--component")?);
        } else if let Some(v) = arg.strip_prefix("--component=") {
            component = Some(v.to_owned());
        } else if arg == "--strip-lm-head" {
            strip_lm_head = true;
        } else if arg == "--cuda" {
            cuda = true;
        } else if arg == "--vram-cap-gib" {
            let s = next_val(&raw, &mut i, "--vram-cap-gib")?;
            let v: f64 = s
                .parse()
                .map_err(|_| format!("invalid --vram-cap-gib '{s}'"))?;
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("--vram-cap-gib must be positive finite, got {v}"));
            }
            vram_cap_gib = Some(v);
        } else if let Some(v) = arg.strip_prefix("--vram-cap-gib=") {
            let parsed: f64 = v
                .parse()
                .map_err(|_| format!("invalid --vram-cap-gib '{v}'"))?;
            if !parsed.is_finite() || parsed <= 0.0 {
                return Err(format!(
                    "--vram-cap-gib must be positive finite, got {parsed}"
                ));
            }
            vram_cap_gib = Some(parsed);
        } else if arg == "--out-json" {
            out_json = Some(PathBuf::from(next_val(&raw, &mut i, "--out-json")?));
        } else if let Some(v) = arg.strip_prefix("--out-json=") {
            out_json = Some(PathBuf::from(v));
        } else if arg == "--dump-dir" {
            dump_dir = Some(PathBuf::from(next_val(&raw, &mut i, "--dump-dir")?));
        } else if let Some(v) = arg.strip_prefix("--dump-dir=") {
            dump_dir = Some(PathBuf::from(v));
        } else if arg == "--prompt" {
            prompt = next_val(&raw, &mut i, "--prompt")?;
        } else if let Some(v) = arg.strip_prefix("--prompt=") {
            prompt = v.to_owned();
        } else if arg == "--chat-prompt" {
            chat_prompt = next_val(&raw, &mut i, "--chat-prompt")?;
        } else if let Some(v) = arg.strip_prefix("--chat-prompt=") {
            chat_prompt = v.to_owned();
        } else if arg == "--system-prompt" {
            system_prompt = next_val(&raw, &mut i, "--system-prompt")?;
        } else if let Some(v) = arg.strip_prefix("--system-prompt=") {
            system_prompt = v.to_owned();
        } else if arg == "--decode-tokens" {
            let s = next_val(&raw, &mut i, "--decode-tokens")?;
            decode_tokens = s
                .parse()
                .map_err(|_| format!("invalid --decode-tokens '{s}'"))?;
            if decode_tokens == 0 {
                return Err("--decode-tokens must be >= 1".to_owned());
            }
        } else if let Some(v) = arg.strip_prefix("--decode-tokens=") {
            decode_tokens = v
                .parse()
                .map_err(|_| format!("invalid --decode-tokens '{v}'"))?;
            if decode_tokens == 0 {
                return Err("--decode-tokens must be >= 1".to_owned());
            }
        } else if arg == "--cross-256-boundary" {
            cross_256_boundary = true;
        } else if arg == "--reasoning" {
            let s = next_val(&raw, &mut i, "--reasoning")?;
            reasoning = parse_reasoning(&s)?;
        } else if let Some(v) = arg.strip_prefix("--reasoning=") {
            reasoning = parse_reasoning(v)?;
        } else {
            return Err(format!("unknown argument: {arg}"));
        }
        i += 1;
    }

    let source = match (
        checkpoint_dir,
        gguf_file,
        tensorfs_store,
        checkpoint_ref,
        component,
    ) {
        (Some(dir), None, None, None, None) => CheckpointCliSource::HfDir(dir),
        (None, Some(path), None, None, None) => CheckpointCliSource::GgufFile(path),
        (None, None, Some(store_path), Some(checkpoint), Some(component)) => {
            CheckpointCliSource::TensorFs {
                store_path,
                checkpoint,
                component,
            }
        }
        (Some(_), Some(_), _, _, _)
        | (Some(_), _, Some(_), _, _)
        | (Some(_), _, _, Some(_), _)
        | (Some(_), _, _, _, Some(_))
        | (_, Some(_), Some(_), _, _)
        | (_, Some(_), _, Some(_), _)
        | (_, Some(_), _, _, Some(_)) => {
            return Err(
                "--checkpoint-dir, --gguf-file, and --tensorfs-store/--checkpoint/--component are mutually exclusive"
                    .to_owned(),
            );
        }
        _ => {
            return Err(
                "must provide one of: --checkpoint-dir <dir>, --gguf-file <path>, OR all three of --tensorfs-store <path> --checkpoint <digest-or-ref> --component <name>"
                    .to_owned(),
            );
        }
    };

    Ok(CliArgs {
        source,
        strip_lm_head,
        cuda,
        vram_cap_gib,
        out_json,
        dump_dir,
        prompt,
        chat_prompt,
        system_prompt,
        decode_tokens,
        cross_256_boundary,
        reasoning,
    })
}

fn parse_reasoning(raw: &str) -> Result<Reasoning, String> {
    match raw.to_ascii_lowercase().as_str() {
        "default" => Ok(Reasoning::Default),
        "off" => Ok(Reasoning::Off),
        "on" => Ok(Reasoning::On),
        other => Err(format!(
            "invalid --reasoning '{other}' (expected default, off, or on)"
        )),
    }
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
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}

fn open_engine(require_cuda: bool) -> Result<(Arc<Engine>, bool), String> {
    if require_cuda {
        #[cfg(feature = "cuda")]
        {
            let eng = Engine::cuda(EngineConfig::default()).map_err(|e| {
                format!("--cuda requested and CUDA Engine::cuda initialization failed: {e}")
            })?;
            return Ok((eng, true));
        }
        #[cfg(not(feature = "cuda"))]
        {
            return Err(
                "--cuda requested but binary was built without --features cuda (rebuild with `-p strassen-llm --features cuda`)"
                    .to_owned(),
            );
        }
    }
    Ok((Engine::cpu(SmArch::Sm120), false))
}

fn build_session(
    engine: &Arc<Engine>,
    is_cuda: bool,
    store: Arc<CheckpointWeightStore>,
    budget: HardwareBudget,
) -> Result<AuthorSession, String> {
    let spec = RequestSpec::new(1, OperationId::new("strassen-llm", "cr445-m1-qual"), budget);
    let backend = if is_cuda {
        CudaExecBackend::with_config_cuda(Arc::clone(engine), LiveBackendConfig::default())
            .map_err(|e| format!("CUDA backend initialization failed: {e}"))?
    } else {
        CudaExecBackend::with_config(Arc::clone(engine), LiveBackendConfig::default())
    };
    let mut session = AuthorSession::with_backend(backend, spec);
    session.rebind_weights(store);
    Ok(session)
}

fn cuda_device_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        if let Ok(drv) = CudaDriver::load()
            && let Ok(n) = drv.device_count()
            && n > 0
        {
            return n as usize;
        }
    }
    0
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

fn detect_git_sha() -> String {
    if let Some(sha) = option_env!("COZY_GIT_SHA")
        && !sha.trim().is_empty()
    {
        return sha.trim().to_owned();
    }
    if let Ok(sha) = std::env::var("COZY_GIT_SHA")
        && !sha.trim().is_empty()
    {
        return sha.trim().to_owned();
    }
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_owned())
}

fn query_nvidia_smi_info() -> (String, String, String, Option<u64>) {
    let mut sku = "unknown".to_owned();
    let mut driver = "unknown".to_owned();
    let mut cuda = "unknown".to_owned();
    let mut total_mib: Option<u64> = None;

    if let Ok(out) = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ])
        .output()
        && out.status.success()
        && let Ok(text) = String::from_utf8(out.stdout)
        && let Some(line) = text.lines().next()
    {
        let mut parts = line.split(',').map(str::trim);
        if let Some(n) = parts.next().filter(|s| !s.is_empty()) {
            sku = n.to_owned();
        }
        if let Some(d) = parts.next().filter(|s| !s.is_empty()) {
            driver = d.to_owned();
        }
        if let Some(m) = parts.next().and_then(|s| s.parse::<u64>().ok()) {
            total_mib = Some(m);
        }
    }

    if let Ok(out) = std::process::Command::new("nvidia-smi").output()
        && out.status.success()
        && let Ok(text) = String::from_utf8(out.stdout)
        && let Some(pos) = text.find("CUDA Version:")
    {
        let rest = &text[pos + "CUDA Version:".len()..];
        if let Some(ver) = rest.split_whitespace().next() {
            let clean = ver.trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
            if !clean.is_empty() {
                cuda = clean.to_owned();
            }
        }
    }

    (sku, driver, cuda, total_mib)
}

fn resolve_budget(is_cuda: bool, total_vram_mib: Option<u64>, cap_gib: Option<f64>) -> HardwareBudget {
    if let Some(gib) = cap_gib {
        let bytes = (gib * 1024.0 * 1024.0 * 1024.0) as u64;
        return HardwareBudget {
            usable_vram_bytes: bytes,
            vram_cap_bytes: Some(bytes),
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
    }
    let usable = if is_cuda {
        total_vram_mib
            .map(|mib| (mib.saturating_mul(1024 * 1024) * 85) / 100)
            .unwrap_or(20 * 1024 * 1024 * 1024)
    } else {
        2 * 1024 * 1024 * 1024
    };
    HardwareBudget {
        usable_vram_bytes: usable,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    }
}

#[derive(Debug, Serialize)]
struct HardwareInfo {
    gpu_count: usize,
    gpu_sku: String,
    sm_arch: String,
    driver_version: String,
    cuda_version: String,
    total_vram_mib: Option<u64>,
}

#[derive(Debug, Serialize)]
struct SidecarInfo {
    path: Option<String>,
    sha256: Option<String>,
}

fn query_sidecar_info(engine: &Engine, is_cuda: bool) -> SidecarInfo {
    if let Some(id) = loaded_sidecar_identity() {
        return SidecarInfo {
            path: Some(id.path.display().to_string()),
            sha256: Some(id.sha256),
        };
    }
    #[cfg(feature = "cuda")]
    if let Some(bundle) = engine.sidecar_bundle() {
        let arch = bundle.built_sm();
        let path = discover_sidecar_path(arch)
            .or_else(|| {
                let p = PathBuf::from("/usr/local/lib/cozy/strassen").join(arch.sidecar_filename());
                p.is_file().then_some(p)
            })
            .map(|p| p.display().to_string());
        return SidecarInfo {
            path,
            sha256: Some(bundle.sha256().to_owned()),
        };
    }
    if is_cuda {
        let arch = engine.arch();
        let candidate = discover_sidecar_path(arch).or_else(|| {
            let p = PathBuf::from("/usr/local/lib/cozy/strassen").join(arch.sidecar_filename());
            p.is_file().then_some(p)
        });
        if let Some(p) = candidate {
            let sha = sha256_file(&p).ok();
            return SidecarInfo {
                path: Some(p.display().to_string()),
                sha256: sha,
            };
        }
    }
    SidecarInfo {
        path: None,
        sha256: None,
    }
}

// ============================================================================
// Checkpoint Resolution (HF Safetensors Directory + TensorFS Store)
// ============================================================================

enum CheckpointBacking {
    HfDir(PathBuf),
    GgufFile(PathBuf),
    TensorFs {
        checkpoint: Arc<Checkpoint>,
        component: String,
    },
}

struct LoadedCheckpoint {
    source_kind: &'static str,
    identity: serde_json::Value,
    config: Qwen3Config,
    tokenizer: Tokenizer,
    backing: CheckpointBacking,
}

impl LoadedCheckpoint {
    fn open(source: &CheckpointCliSource) -> Result<Self, String> {
        match source {
            CheckpointCliSource::HfDir(dir) => Self::open_hf_dir(dir),
            CheckpointCliSource::GgufFile(path) => Self::open_gguf_file(path),
            CheckpointCliSource::TensorFs {
                store_path,
                checkpoint,
                component,
            } => Self::open_tensorfs(store_path, checkpoint, component),
        }
    }

    fn open_gguf_file(path: &Path) -> Result<Self, String> {
        let meta = GgufMetadata::from_file(path)
            .map_err(|e| format!("parse GGUF metadata '{}': {e}", path.display()))?;
        let cfg_bytes = meta
            .to_hf_config_json()
            .map_err(|e| format!("synthesize Qwen3Config from GGUF '{}': {e}", path.display()))?;
        let config = Qwen3Config::from_hf_config_json(&cfg_bytes)
            .map_err(|e| format!("parse GGUF Qwen3Config '{}': {e}", path.display()))?;
        let tokenizer = meta
            .build_tokenizer()
            .map_err(|e| format!("build tokenizer from GGUF '{}': {e}", path.display()))?;
        let file_bytes = std::fs::metadata(path).map(|m| m.len()).ok();
        let identity = serde_json::json!({
            "kind": "gguf_file",
            "path": path.display().to_string(),
            "gguf_version": meta.version,
            "architecture": meta.architecture,
            "tensor_count": meta.tensor_count,
            "file_bytes": file_bytes,
            "tie_word_embeddings": meta.tie_word_embeddings,
            "has_chat_template": tokenizer.chat_template().is_some(),
            "tokenizer_vocab_size": tokenizer.vocab_size(),
        });
        Ok(Self {
            source_kind: "gguf_file",
            identity,
            config,
            tokenizer,
            backing: CheckpointBacking::GgufFile(path.to_path_buf()),
        })
    }

    fn open_hf_dir(dir: &Path) -> Result<Self, String> {
        let cfg_path = dir.join("config.json");
        let cfg_bytes = std::fs::read(&cfg_path)
            .map_err(|e| format!("read HF config '{}': {e}", cfg_path.display()))?;
        let config = Qwen3Config::from_hf_config_json(&cfg_bytes)
            .map_err(|e| format!("parse HF config '{}': {e}", cfg_path.display()))?;
        let tokenizer = Tokenizer::from_hf_dir(dir)
            .map_err(|e| format!("load HF tokenizer from '{}': {e}", dir.display()))?;

        let has_index = dir.join("model.safetensors.index.json").is_file();
        let has_single = dir.join("model.safetensors").is_file();
        let identity = serde_json::json!({
            "kind": "hf_safetensors_dir",
            "dir": dir.display().to_string(),
            "has_index": has_index,
            "has_single_safetensors": has_single,
            "has_chat_template": tokenizer.chat_template().is_some(),
            "tokenizer_vocab_size": tokenizer.vocab_size(),
        });

        Ok(Self {
            source_kind: "hf_safetensors_dir",
            identity,
            config,
            tokenizer,
            backing: CheckpointBacking::HfDir(dir.to_path_buf()),
        })
    }

    fn open_tensorfs(
        store_path: &Path,
        ckpt_spec: &str,
        component: &str,
    ) -> Result<Self, String> {
        let store = ReadOnlyStore::open(store_path)
            .map_err(|e| format!("open TensorFS store '{}': {e}", store_path.display()))?;
        let (checkpoint, resolved_sha, resolved_lane) =
            open_tensorfs_checkpoint(&store, ckpt_spec)?;
        let checkpoint = Arc::new(checkpoint);

        let comp = checkpoint
            .component(component)
            .map_err(|e| format!("missing TensorFS component '{component}': {e}"))?;

        let cfg_bytes = match checkpoint.asset(component, "config.json") {
            Ok(bytes) => bytes,
            Err(_) => serde_json::to_vec(&comp.config).map_err(|e| {
                format!("serialize component '{component}' config metadata: {e}")
            })?,
        };
        let config = Qwen3Config::from_hf_config_json(&cfg_bytes)
            .map_err(|e| format!("parse Qwen3Config for component '{component}': {e}"))?;

        let tokenizer = load_tokenizer_from_tensorfs(&checkpoint, component)?;
        let weights_fp = checkpoint.component_weights_fingerprint(component).ok();

        let identity = serde_json::json!({
            "kind": "tensorfs_store",
            "store_path": store_path.display().to_string(),
            "checkpoint_spec": ckpt_spec,
            "resolved_sha256": resolved_sha,
            "resolved_lane": resolved_lane,
            "component": component,
            "component_weights_fingerprint": weights_fp,
            "has_chat_template": tokenizer.chat_template().is_some(),
            "tokenizer_vocab_size": tokenizer.vocab_size(),
        });

        Ok(Self {
            source_kind: "tensorfs_store",
            identity,
            config,
            tokenizer,
            backing: CheckpointBacking::TensorFs {
                checkpoint,
                component: component.to_owned(),
            },
        })
    }

    fn mount_slot(
        &self,
        store: &CheckpointWeightStore,
        slot: &str,
        strip_lm_head: bool,
    ) -> Result<usize, String> {
        match &self.backing {
            CheckpointBacking::HfDir(dir) => {
                let mut opts = SafetensorsMountOptions::new().with_hf_llm_aliases();
                if strip_lm_head {
                    opts = opts.without_lm_head();
                }
                store
                    .mount_safetensors_dir(slot, dir, opts)
                    .map_err(|e| format!("mount HF safetensors dir '{}': {e}", dir.display()))
            }
            CheckpointBacking::GgufFile(path) => {
                let mut opts = GgufMountOptions::new().with_hf_llm_aliases();
                if strip_lm_head {
                    opts = opts.without_lm_head();
                }
                store
                    .mount_gguf_file(slot, path, opts)
                    .map_err(|e| format!("mount GGUF file '{}': {e}", path.display()))?;
                Ok(store.slot_key_count(slot))
            }
            CheckpointBacking::TensorFs {
                checkpoint,
                component,
            } => {
                let mut mount =
                    CheckpointMount::new(slot, Arc::clone(checkpoint), component.clone())
                        .with_hf_llm_aliases();
                if strip_lm_head {
                    mount = mount.without_lm_head();
                }
                store
                    .mount(mount)
                    .map_err(|e| format!("mount TensorFS component '{component}': {e}"))?;
                Ok(store.slot_key_count(slot))
            }
        }
    }
}

fn open_tensorfs_checkpoint(
    store: &ReadOnlyStore,
    spec: &str,
) -> Result<(Checkpoint, String, Option<String>), String> {
    let trimmed = spec.trim();
    let hex_candidate = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
    if hex_candidate.len() == 64 && hex_candidate.bytes().all(|b| b.is_ascii_hexdigit()) {
        let digest = hex_candidate.to_ascii_lowercase();
        let ck = store
            .checkpoint_by_digest(&digest)
            .map_err(|e| format!("open TensorFS checkpoint digest '{digest}': {e}"))?;
        return Ok((ck, digest, None));
    }

    // Parse `<org>/<name>[@<version>][:<lane>]`.
    let (base_and_ver, requested_lane) = match trimmed.rsplit_once(':') {
        Some((lhs, lane)) if !lane.is_empty() && !lane.contains('/') => (lhs, Some(lane)),
        _ => (trimmed, None),
    };
    let (model_name, requested_ver) = match base_and_ver.rsplit_once('@') {
        Some((name, ver)) if !ver.is_empty() => (name, Some(ver)),
        _ => (base_and_ver, None),
    };

    let model = store
        .get_ref(model_name)
        .map_err(|e| format!("read TensorFS ref '{model_name}': {e}"))?
        .ok_or_else(|| format!("TensorFS ref '{model_name}' not found in store"))?;

    let release = if let Some(ver) = requested_ver {
        model
            .releases
            .iter()
            .find(|r| r.version == ver)
            .ok_or_else(|| format!("version '{ver}' not found on TensorFS ref '{model_name}'"))?
    } else {
        model
            .releases
            .last()
            .ok_or_else(|| format!("TensorFS ref '{model_name}' has no releases"))?
    };

    let (lane_name, obj_ref) = if let Some(lane) = requested_lane {
        let r = release.lanes.get(lane).ok_or_else(|| {
            let avail: Vec<&str> = release.lanes.keys().map(String::as_str).collect();
            format!(
                "lane '{lane}' not found on '{model_name}@{}' (available: {avail:?})",
                release.version
            )
        })?;
        (lane.to_owned(), r)
    } else {
        let preferred = ["q8_0", "q4_k", "int8", "int8.convrot", "default", "bf16", "fp16"];
        preferred
            .iter()
            .find_map(|&p| release.lanes.get(p).map(|r| (p.to_owned(), r)))
            .or_else(|| release.lanes.iter().next().map(|(k, v)| (k.clone(), v)))
            .ok_or_else(|| {
                format!(
                    "release '{model_name}@{}' has no lanes",
                    release.version
                )
            })?
    };

    let ck = store
        .checkpoint_by_digest(&obj_ref.sha256)
        .map_err(|e| format!("open TensorFS checkpoint '{}': {e}", obj_ref.sha256))?;
    Ok((ck, obj_ref.sha256.clone(), Some(lane_name)))
}

fn find_tensorfs_asset(ck: &Checkpoint, primary_component: &str, name: &str) -> Option<Vec<u8>> {
    if let Ok(bytes) = ck.asset(primary_component, name) {
        return Some(bytes);
    }
    let priority = ["tokenizer", "processor", "text_encoder", "language_model"];
    for cand in priority {
        if cand != primary_component
            && let Ok(bytes) = ck.asset(cand, name)
        {
            return Some(bytes);
        }
    }
    for comp in ck.components() {
        if comp.name != primary_component
            && let Ok(bytes) = ck.asset(&comp.name, name)
        {
            return Some(bytes);
        }
    }
    None
}

fn load_tokenizer_from_tensorfs(
    ck: &Checkpoint,
    primary_component: &str,
) -> Result<Tokenizer, String> {
    let tok_bytes = find_tensorfs_asset(ck, primary_component, "tokenizer.json").ok_or_else(|| {
        format!(
            "TensorFS checkpoint missing 'tokenizer.json' asset in '{primary_component}' or sibling components"
        )
    })?;
    let mut tok = Tokenizer::from_hf_tokenizer_json(&tok_bytes)
        .map_err(|e| format!("parse TensorFS tokenizer.json: {e}"))?;
    if let Some(cfg_bytes) = find_tensorfs_asset(ck, primary_component, "tokenizer_config.json") {
        tok = tok
            .with_hf_tokenizer_config_json(&cfg_bytes)
            .map_err(|e| format!("parse TensorFS tokenizer_config.json: {e}"))?;
    }
    if tok.chat_template().is_none()
        && let Some(jinja_bytes) = find_tensorfs_asset(ck, primary_component, "chat_template.jinja")
        && let Ok(s) = String::from_utf8(jinja_bytes)
        && !s.trim().is_empty()
    {
        tok = tok.with_chat_template(s);
    }
    Ok(tok)
}

// ============================================================================
// Math, Lane Classification, and Binary Dump Utilities
// ============================================================================

fn det_weights(seed: usize, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let h = ((seed.wrapping_mul(131) + i.wrapping_mul(37) + 17) % 101) as f32 - 50.0;
            h * scale
        })
        .collect()
}

fn insert_downstream_proj(
    store: &CheckpointWeightStore,
    embed_encoding: WeightEncoding,
    in_dim: usize,
    out_dim: usize,
) -> Result<(), String> {
    let vals = det_weights(42, out_dim * in_dim, 0.02);
    match embed_encoding {
        WeightEncoding::F32 => store
            .insert_f32("dit", "cond_proj.weight", [out_dim, in_dim], &vals)
            .map_err(|e| e.to_string())?,
        WeightEncoding::F16 => store
            .insert_f16("dit", "cond_proj.weight", [out_dim, in_dim], &vals)
            .map_err(|e| e.to_string())?,
        _ => store
            .insert_bf16("dit", "cond_proj.weight", [out_dim, in_dim], &vals)
            .map_err(|e| e.to_string())?,
    };
    Ok(())
}

fn classify_dispatched_lanes(
    kernels: &BTreeSet<String>,
    encodings: &BTreeMap<WeightEncoding, usize>,
) -> Vec<String> {
    let mut lanes = BTreeSet::new();
    for k in kernels {
        if k.contains("ggml_q8_0") {
            lanes.insert("ggml.q8_0".to_owned());
        } else if k.contains("ggml_q4k") {
            lanes.insert("ggml.q4_k".to_owned());
        } else if k.contains("int8") {
            lanes.insert("int8.convrot".to_owned());
        } else if k.contains("fp8") {
            lanes.insert("fp8.rowwise".to_owned());
        } else if k.contains("nvfp4") {
            lanes.insert("nvfp4".to_owned());
        } else if k.contains("bf16") {
            lanes.insert("bf16".to_owned());
        } else if k.contains("f16") {
            lanes.insert("f16".to_owned());
        } else if k.starts_with("cpu_ref_") {
            lanes.insert("cpu_ref".to_owned());
        } else if k.contains("f32") {
            lanes.insert("f32".to_owned());
        }
    }
    if lanes.is_empty() {
        for &enc in encodings.keys() {
            lanes.insert(enc.to_string());
        }
    }
    lanes.into_iter().collect()
}

fn encoding_histogram_json(encodings: &BTreeMap<WeightEncoding, usize>) -> BTreeMap<String, usize> {
    encodings
        .iter()
        .map(|(k, &v)| (k.to_string(), v))
        .collect()
}

fn top_k_logits(logits: &[f32], tok: &Tokenizer, k: usize) -> Vec<serde_json::Value> {
    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v))
        .collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    indexed.truncate(k);
    indexed
        .into_iter()
        .map(|(id, val)| {
            serde_json::json!({
                "token_id": id,
                "logit": val,
                "piece": tok.decode(&[id as u32], false),
            })
        })
        .collect()
}

fn write_f32_bin(path: &Path, data: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, &bytes).map_err(|e| format!("write '{}': {e}", path.display()))
}

fn write_u32_bin(path: &Path, data: &[u32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, &bytes).map_err(|e| format!("write '{}': {e}", path.display()))
}

fn count_nonfinite_unmasked_rows(vals: &[f32], row_width: usize, mask: &[u8]) -> usize {
    let mut bad = 0usize;
    for (row_idx, &m) in mask.iter().enumerate() {
        if m == 0 {
            continue;
        }
        let start = row_idx.saturating_mul(row_width);
        let end = start.saturating_add(row_width).min(vals.len());
        for &v in &vals[start..end] {
            if !v.is_finite() {
                bad += 1;
            }
        }
    }
    bad
}

fn count_nonzero_masked_rows(vals: &[f32], row_width: usize, mask: &[u8]) -> usize {
    let mut bad = 0usize;
    for (row_idx, &m) in mask.iter().enumerate() {
        if m != 0 {
            continue;
        }
        let start = row_idx.saturating_mul(row_width);
        let end = start.saturating_add(row_width).min(vals.len());
        for &v in &vals[start..end] {
            if v != 0.0 {
                bad += 1;
            }
        }
    }
    bad
}

fn pad_prompt_for_256_boundary(
    host: &mut SessionRequestHost<'_>,
    system: &str,
    base_prompt: &str,
    reasoning: Reasoning,
    decode_tokens: u32,
) -> Result<(String, usize), String> {
    let target_min = 256usize
        .saturating_sub(decode_tokens as usize)
        .saturating_add(12)
        .clamp(200, 230);
    let target_max = 242usize;
    let context_sentences = [
        "Background note on alpine watersheds: high-elevation cirque basins accumulate winter snowpack that feeds glacial meltwater into cold oligotrophic lakes throughout late spring and summer.",
        "Thermal stratification develops during summer months, separating sunlit epilimnion layers from dense cold hypolimnion water until autumn cooling triggers complete vertical turnover.",
        "Granite bedrock and moraine dams limit dissolved mineral runoff, keeping water clarity exceptionally high while constraining primary productivity to specialized cold-water organisms.",
        "Hydrological gauge records track inflow, evaporation, and outlet discharge across decades to quantify how shifting snowlines alter alpine basin storage and downstream stream temperatures.",
    ];

    let measure = |host: &mut SessionRequestHost<'_>, candidate: &str| -> Result<usize, String> {
        with_request(host, |req| {
            user_pkg::template_chat_tokens(req, system, candidate, reasoning).map(|t| t.len())
        })
        .map_err(|e| format!("template length probe failed: {e}"))
    };

    let mut cur = base_prompt.to_owned();
    let mut len = measure(host, &cur)?;
    let mut idx = 0usize;
    while len < target_min && idx < 32 {
        let sentence = context_sentences[idx % context_sentences.len()];
        let candidate = format!("{cur}\n\nContext {n}: {sentence}", n = idx + 1);
        let next_len = measure(host, &candidate)?;
        if next_len > target_max {
            // Fine-grained word padding to land inside `[target_min, target_max]` strictly < 256!
            let words: Vec<&str> = sentence.split_whitespace().collect();
            let mut prefix = format!("{cur}\n\nContext {}:", idx + 1);
            for w in words {
                let try_next = format!("{prefix} {w}");
                let l = measure(host, &try_next)?;
                if l >= 250 {
                    break;
                }
                prefix = try_next;
                len = l;
                if len >= target_min {
                    break;
                }
            }
            cur = prefix;
            break;
        }
        cur = candidate;
        len = next_len;
        idx += 1;
    }

    if len >= 256 {
        return Err(format!(
            "--cross-256-boundary prompt already has {len} tokens (>= 256); pass a shorter --chat-prompt"
        ));
    }
    Ok((cur, len))
}

// ============================================================================
// Receipt Schema
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum CaseStatus {
    Passed,
    Failed,
    RefusedExpected,
}

#[derive(Debug, Serialize)]
struct CaseReceipt {
    name: &'static str,
    status: CaseStatus,
    dispatched_lanes: Vec<String>,
    kernels_used: Vec<String>,
    transfers_h2d_bytes: u64,
    transfers_d2h_bytes: u64,
    peak_vram_plan_bytes: u64,
    peak_vram_nvml_bytes: Option<u64>,
    detail: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct ReceiptSummary {
    total: usize,
    passed: usize,
    failed: usize,
    refused_expected: usize,
}

#[derive(Debug, Serialize)]
struct QualificationReceipt {
    schema_version: &'static str,
    status: &'static str,
    qualified: bool,
    mode: &'static str,
    cuda_feature_enabled: bool,
    git_sha: String,
    hardware: HardwareInfo,
    sidecar: SidecarInfo,
    checkpoint: serde_json::Value,
    config: Qwen3Config,
    summary: ReceiptSummary,
    cases: Vec<CaseReceipt>,
}

// ============================================================================
// Gate Accumulation State (Case 4)
// ============================================================================

#[derive(Default)]
struct GateAudit {
    case1_shapes_ok: bool,
    case1_row_map_ok: bool,
    case1_unmasked_nonfinite: usize,
    case1_masked_nonzero: usize,
    case1_taps_distinct: bool,
    case2_checked: bool,
    case2_logits_shape_ok: bool,
    case2_logits_nonfinite: usize,
    case2_stream_ok: bool,
    case2_boundary_ok: bool,
    failures: Vec<String>,
}

struct DumpBundle {
    mid_layer: u32,
    drop_prefix: u32,
    pad_to: u32,
    case1_prompt: String,
    case1_effective_prompt: String,
    case1_hidden_shape: Vec<usize>,
    case1_layer_shapes: Vec<Vec<usize>>,
    case1_hidden_f32: Vec<f32>,
    case1_tap_mid_f32: Vec<f32>,
    case1_tap_final_f32: Vec<f32>,
    case2_chat_prompt: Option<String>,
    case2_prompt_ids: Vec<u32>,
    case2_generated_ids: Vec<u32>,
    case2_decoded_text: Option<String>,
    case2_prefill_logits: Option<Vec<f32>>,
    case2_top_k_logits: Vec<serde_json::Value>,
}

// ============================================================================
// Main Qualification Entrypoint
// ============================================================================

fn main() {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("argument error: {err}");
            print_usage();
            std::process::exit(2);
        }
    };

    let (engine, is_cuda) = match open_engine(cli.cuda) {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("initialization error: {err}");
            std::process::exit(2);
        }
    };

    let (gpu_sku, driver_version, cuda_version, total_vram_mib) = if is_cuda {
        query_nvidia_smi_info()
    } else {
        ("cpu_smoke".to_owned(), "none".to_owned(), "none".to_owned(), None)
    };
    let hardware = HardwareInfo {
        gpu_count: if is_cuda { cuda_device_count().max(1) } else { 0 },
        gpu_sku,
        sm_arch: if is_cuda {
            engine.arch().as_str().to_owned()
        } else {
            "none".to_owned()
        },
        driver_version,
        cuda_version,
        total_vram_mib,
    };
    let sidecar = query_sidecar_info(&engine, is_cuda);
    let git_sha = detect_git_sha();
    let budget = resolve_budget(is_cuda, total_vram_mib, cli.vram_cap_gib);

    let loaded = match LoadedCheckpoint::open(&cli.source) {
        Ok(ck) => ck,
        Err(err) => {
            eprintln!("checkpoint load error: {err}");
            std::process::exit(2);
        }
    };

    let mut gate = GateAudit::default();
    let mut cases = Vec::with_capacity(4);
    let mut dump_bundle: Option<DumpBundle> = None;

    // ------------------------------------------------------------------------
    // Case 1: Headless Encode (LM Head REMOVED) + Downstream On-Device Consume
    // ------------------------------------------------------------------------
    let case1 = run_case_1_headless_encode(
        &engine,
        is_cuda,
        budget,
        &loaded,
        &cli.prompt,
        &mut gate,
        &mut dump_bundle,
    );
    cases.push(case1);

    // ------------------------------------------------------------------------
    // Case 2: Templated 64-Token Chat Crossing 256-Cell Boundary
    // Case 3: `.reusable()` Prefix Reuse + Thinking-Drop Partial Hit + Miss + `Session::fork()`
    // ------------------------------------------------------------------------
    let (case2, case3) = run_cases_2_and_3_chat_and_prefix(
        &engine,
        is_cuda,
        budget,
        &loaded,
        &cli,
        &mut gate,
        &mut dump_bundle,
    );
    cases.push(case2);
    cases.push(case3);

    // ------------------------------------------------------------------------
    // Case 4: Nonfinite / Shape / Row-Map Gate
    // ------------------------------------------------------------------------
    let case4 = build_case_4_gate(&gate, sample_nvml_process_bytes(&engine));
    cases.push(case4);

    // Optional `--dump-dir` raw F32 `.bin` + manifest export for external comparator scripts.
    if let Some(ref dump_dir) = cli.dump_dir
        && let Some(ref bundle) = dump_bundle
        && let Err(err) = write_dump_dir(dump_dir, bundle, &loaded, &git_sha)
    {
        eprintln!("dump export error: {err}");
        std::process::exit(2);
    }

    let mut summary = ReceiptSummary {
        total: cases.len(),
        passed: 0,
        failed: 0,
        refused_expected: 0,
    };
    for c in &cases {
        match c.status {
            CaseStatus::Passed => summary.passed += 1,
            CaseStatus::Failed => summary.failed += 1,
            CaseStatus::RefusedExpected => summary.refused_expected += 1,
        }
    }

    let top_status = if summary.failed > 0 {
        "failed"
    } else if !is_cuda {
        "unqualified"
    } else {
        "passed"
    };
    let qualified = top_status == "passed" && gate.failures.is_empty();

    let receipt = QualificationReceipt {
        schema_version: "cr445.m1_qwen3_gpu_qual.v1",
        status: top_status,
        qualified,
        mode: if is_cuda { "cuda" } else { "cpu_smoke" },
        cuda_feature_enabled: cfg!(feature = "cuda"),
        git_sha,
        hardware,
        sidecar,
        checkpoint: loaded.identity,
        config: loaded.config,
        summary,
        cases,
    };

    let json = serde_json::to_string_pretty(&receipt).expect("serialize qualification receipt");
    if let Some(ref out_path) = cli.out_json {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty())
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            eprintln!("failed to create output dir '{}': {err}", parent.display());
            std::process::exit(2);
        }
        if let Err(err) = std::fs::write(out_path, format!("{json}\n")) {
            eprintln!("failed to write receipt '{}': {err}", out_path.display());
            std::process::exit(2);
        }
    }
    println!("{json}");

    if receipt.summary.failed > 0 || (cli.cuda && !receipt.qualified) {
        std::process::exit(1);
    }
}

fn run_case_1_headless_encode(
    engine: &Arc<Engine>,
    is_cuda: bool,
    budget: HardwareBudget,
    loaded: &LoadedCheckpoint,
    prompt: &str,
    gate: &mut GateAudit,
    dump_bundle: &mut Option<DumpBundle>,
) -> CaseReceipt {
    let name = "headless_encode_and_downstream_consume";
    let res: Result<CaseReceipt, String> = (|| {
        let store = Arc::new(CheckpointWeightStore::new());
        // Always strip LM head weights for Case 1 to prove headless encode needs ZERO LM head!
        let mounted_count = loaded.mount_slot(&store, "text_encoder", true)?;
        if store.contains("text_encoder", "output.weight")
            || store.contains("text_encoder", "lm_head.weight")
        {
            return Err("headless text_encoder slot unexpectedly contains LM head weight".into());
        }

        let emb_meta = store
            .resolve("text_encoder", "token_embd.weight")
            .map_err(|e| format!("resolve token_embd.weight: {e}"))?;
        let mid_layer = (loaded.config.layers / 2) as u32;
        let concat_dim = loaded.config.hidden_size * 2;
        insert_downstream_proj(&store, emb_meta.encoding, concat_dim, 16)?;

        let mut te_cfg = loaded.config.clone();
        // Force `tie_word_embeddings = false` on the headless slot so Pass 1C negative control
        // proves attempting `generate` fails loudly with `MissingWeight("output.weight")`.
        te_cfg.tie_word_embeddings = false;

        let encodings = store.slot_weight_encodings("text_encoder");
        let mut session = build_session(engine, is_cuda, Arc::clone(&store), budget)?;
        let mut host = SessionRequestHost::new(&mut session)
            .with_slot_config("text_encoder", &te_cfg)
            .map_err(|e| e.to_string())?
            .with_tokenizer("text_encoder", loaded.tokenizer.clone())
            .with_declared_role("dit");

        // Choose pad_to cleanly > kept tokens so we verify exact zero-padded tail rows!
        let est_tokens = loaded.tokenizer.encode(prompt).len() + 8;
        let drop_prefix = 0u32;
        let pad_to = (est_tokens + 4) as u32;

        // Pass 1A: Zero transfer counters and run encode_text -> downstream req.compute with
        // ZERO readbacks to verify strictly 0 B H2D & 0 B D2H between them!
        host.clear_transfer_totals();
        host.clear_run_io_history();
        host.clear_executed_kernels();
        host.clear_peak_plan_vram_bytes();
        let on_dev = with_request(&mut host, |req| {
            block_on(user_pkg::encode_and_consume_on_device(
                req,
                prompt,
                mid_layer,
                drop_prefix,
                Some(pad_to),
            ))
        })
        .map_err(|e| format!("headless encode_and_consume_on_device failed: {e}"))?;

        let totals_on_dev = host.transfer_totals();
        let io_hist = host.run_io_history().to_vec();
        if io_hist.len() < 2 {
            return Err(format!(
                "expected >= 2 graph runs (encode + downstream), got {}",
                io_hist.len()
            ));
        }
        let (encode_h2d, encode_d2h) = io_hist[io_hist.len() - 2];
        let (downstream_h2d, downstream_d2h) = *io_hist.last().unwrap();
        if encode_d2h != 0 {
            return Err(format!(
                "encode_text performed unexpected D2H copy ({encode_d2h} B)"
            ));
        }
        if downstream_h2d != 0 || downstream_d2h != 0 {
            return Err(format!(
                "downstream req.compute expected (0, 0) H2D/D2H, got ({downstream_h2d}, {downstream_d2h})"
            ));
        }
        if totals_on_dev.total_d2h_bytes() != 0 {
            return Err(format!(
                "zero-readback encode+consume reported non-zero D2H total ({} B)",
                totals_on_dev.total_d2h_bytes()
            ));
        }

        // Pass 1B: Read back tensors for finiteness, shape, row-map checks, and optional dumps.
        let rb = with_request(&mut host, |req| {
            block_on(user_pkg::encode_and_consume_with_readback(
                req,
                prompt,
                mid_layer,
                drop_prefix,
                Some(pad_to),
            ))
        })
        .map_err(|e| format!("headless encode_and_consume_with_readback failed: {e}"))?;

        // Pass 1C: Negative control — `req.generate` on headless slot MUST refuse MissingWeight!
        let neg_res = with_request(&mut host, |req| {
            block_on(user_pkg::attempt_headless_generate(req, prompt))
        });
        let headless_generate_refused = matches!(
            neg_res,
            Err(AuthorError::MissingWeight { ref key, .. }) if key == "output.weight"
        );
        if !headless_generate_refused {
            return Err(format!(
                "expected MissingWeight(output.weight) on headless generate, got {neg_res:?}"
            ));
        }

        // Validate shapes, row map, finiteness, and padded-tail zeros!
        let out_len = rb.meta.token_count;
        let expected_hidden = vec![1usize, out_len, concat_dim];
        let expected_layer = vec![1usize, out_len, loaded.config.hidden_size];
        let expected_mask = vec![1usize, out_len];
        let expected_ds = vec![1usize, out_len, 16];
        gate.case1_shapes_ok = rb.hidden_shape == expected_hidden
            && rb.layer_shapes == vec![expected_layer.clone(), expected_layer]
            && rb.mask_shape == expected_mask
            && rb.downstream_shape == expected_ds
            && on_dev.hidden_shape == expected_hidden
            && on_dev.downstream_shape == expected_ds;
        if !gate.case1_shapes_ok {
            gate.failures.push(format!(
                "Case 1 shape mismatch: hidden={:?} layers={:?} mask={:?} downstream={:?}",
                rb.hidden_shape, rb.layer_shapes, rb.mask_shape, rb.downstream_shape
            ));
        }

        let kept_from_mask = rb.mask_u8.iter().filter(|&&b| b != 0).count();
        let row_map_matches = rb.meta.kinds.len() == out_len
            && rb.mask_u8.len() == out_len
            && rb
                .meta
                .kinds
                .iter()
                .zip(rb.mask_u8.iter())
                .all(|(&k, &m)| if m != 0 { k != TokenKind::Pad } else { k == TokenKind::Pad });
        gate.case1_row_map_ok = row_map_matches && kept_from_mask > 0;
        if !gate.case1_row_map_ok {
            gate.failures.push(format!(
                "Case 1 row map mismatch: out_len={out_len}, kinds_len={}, mask_len={}, kept={kept_from_mask}",
                rb.meta.kinds.len(),
                rb.mask_u8.len()
            ));
        }

        let h = loaded.config.hidden_size;
        let nonfinite = count_nonfinite_unmasked_rows(&rb.hidden_f32, concat_dim, &rb.mask_u8)
            + count_nonfinite_unmasked_rows(&rb.tap_mid_f32, h, &rb.mask_u8)
            + count_nonfinite_unmasked_rows(&rb.tap_final_f32, h, &rb.mask_u8)
            + count_nonfinite_unmasked_rows(&rb.downstream_f32, 16, &rb.mask_u8);
        let masked_nonzero = count_nonzero_masked_rows(&rb.tap_mid_f32, h, &rb.mask_u8)
            + count_nonzero_masked_rows(&rb.tap_final_f32, h, &rb.mask_u8);
        gate.case1_unmasked_nonfinite = nonfinite;
        gate.case1_masked_nonzero = masked_nonzero;
        if nonfinite > 0 {
            gate.failures
                .push(format!("Case 1 detected {nonfinite} non-finite unmasked value(s)"));
        }
        if masked_nonzero > 0 {
            gate.failures
                .push(format!("Case 1 detected {masked_nonzero} non-zero padded-tail value(s)"));
        }

        gate.case1_taps_distinct = rb.tap_mid_f32.len() >= h
            && rb.tap_final_f32.len() >= h
            && rb.tap_mid_f32[..h] != rb.tap_final_f32[..h];
        if !gate.case1_taps_distinct {
            gate.failures
                .push("Case 1 BlockOut(mid) and FinalNorm taps were identical".to_owned());
        }

        let kernels: Vec<String> = host.executed_kernels().iter().cloned().collect();
        let lanes = classify_dispatched_lanes(host.executed_kernels(), &encodings);
        let peak_nvml = sample_nvml_process_bytes(engine);
        let peak_plan = host.peak_plan_vram_bytes();

        *dump_bundle = Some(DumpBundle {
            mid_layer,
            drop_prefix,
            pad_to,
            case1_prompt: prompt.to_owned(),
            case1_effective_prompt: rb.meta.effective_prompt.clone(),
            case1_hidden_shape: rb.hidden_shape.clone(),
            case1_layer_shapes: rb.layer_shapes.clone(),
            case1_hidden_f32: rb.hidden_f32,
            case1_tap_mid_f32: rb.tap_mid_f32,
            case1_tap_final_f32: rb.tap_final_f32,
            case2_chat_prompt: None,
            case2_prompt_ids: Vec::new(),
            case2_generated_ids: Vec::new(),
            case2_decoded_text: None,
            case2_prefill_logits: None,
            case2_top_k_logits: Vec::new(),
        });

        let ok = gate.case1_shapes_ok
            && gate.case1_row_map_ok
            && gate.case1_unmasked_nonfinite == 0
            && gate.case1_masked_nonzero == 0
            && gate.case1_taps_distinct;

        Ok(CaseReceipt {
            name,
            status: if ok {
                CaseStatus::Passed
            } else {
                CaseStatus::Failed
            },
            dispatched_lanes: lanes,
            kernels_used: kernels,
            transfers_h2d_bytes: totals_on_dev.total_h2d_bytes(),
            transfers_d2h_bytes: totals_on_dev.total_d2h_bytes(),
            peak_vram_plan_bytes: peak_plan,
            peak_vram_nvml_bytes: peak_nvml,
            detail: serde_json::json!({
                "mounted_keys": mounted_count,
                "lm_head_absent": true,
                "headless_generate_refused": headless_generate_refused,
                "backend_id": on_dev.backend_id,
                "taps": [format!("BlockOut({mid_layer})"), "FinalNorm"],
                "hidden_shape": on_dev.hidden_shape,
                "layer_shapes": on_dev.layer_shapes,
                "mask_shape": on_dev.mask_shape,
                "downstream_shape": on_dev.downstream_shape,
                "kept_tokens": kept_from_mask,
                "padded_total_tokens": out_len,
                "encode_graph_h2d_bytes": encode_h2d,
                "encode_graph_d2h_bytes": encode_d2h,
                "downstream_graph_h2d_bytes": downstream_h2d,
                "downstream_graph_d2h_bytes": downstream_d2h,
                "unmasked_nonfinite_count": nonfinite,
                "masked_nonzero_count": masked_nonzero,
                "taps_distinct": gate.case1_taps_distinct,
                "weight_encodings": encoding_histogram_json(&encodings),
            }),
            error: (!ok).then(|| "Case 1 finiteness/shape/row-map verification failed".to_owned()),
        })
    })();

    match res {
        Ok(receipt) => receipt,
        Err(err) => {
            gate.failures.push(format!("Case 1 error: {err}"));
            CaseReceipt {
                name,
                status: CaseStatus::Failed,
                dispatched_lanes: Vec::new(),
                kernels_used: Vec::new(),
                transfers_h2d_bytes: 0,
                transfers_d2h_bytes: 0,
                peak_vram_plan_bytes: 0,
                peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
                detail: serde_json::json!({}),
                error: Some(err),
            }
        }
    }
}

fn run_cases_2_and_3_chat_and_prefix(
    engine: &Arc<Engine>,
    is_cuda: bool,
    budget: HardwareBudget,
    loaded: &LoadedCheckpoint,
    cli: &CliArgs,
    gate: &mut GateAudit,
    dump_bundle: &mut Option<DumpBundle>,
) -> (CaseReceipt, CaseReceipt) {
    let c2_name = "templated_chat_decode_256_boundary";
    let c3_name = "reusable_prefix_thinking_drop_miss_and_fork";

    if cli.strip_lm_head {
        let detail = serde_json::json!({
            "reason": "--strip-lm-head passed: LM head weights stripped for headless-only qualification"
        });
        return (
            CaseReceipt {
                name: c2_name,
                status: CaseStatus::RefusedExpected,
                dispatched_lanes: Vec::new(),
                kernels_used: Vec::new(),
                transfers_h2d_bytes: 0,
                transfers_d2h_bytes: 0,
                peak_vram_plan_bytes: 0,
                peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
                detail: detail.clone(),
                error: None,
            },
            CaseReceipt {
                name: c3_name,
                status: CaseStatus::RefusedExpected,
                dispatched_lanes: Vec::new(),
                kernels_used: Vec::new(),
                transfers_h2d_bytes: 0,
                transfers_d2h_bytes: 0,
                peak_vram_plan_bytes: 0,
                peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
                detail,
                error: None,
            },
        );
    }

    let store = Arc::new(CheckpointWeightStore::new());
    if let Err(err) = loaded.mount_slot(&store, "llm", false) {
        gate.failures.push(format!("LLM mount error: {err}"));
        let mk_fail = |name: &'static str, msg: String| CaseReceipt {
            name,
            status: CaseStatus::Failed,
            dispatched_lanes: Vec::new(),
            kernels_used: Vec::new(),
            transfers_h2d_bytes: 0,
            transfers_d2h_bytes: 0,
            peak_vram_plan_bytes: 0,
            peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
            detail: serde_json::json!({}),
            error: Some(msg),
        };
        return (mk_fail(c2_name, err.clone()), mk_fail(c3_name, err));
    }

    // If the checkpoint is headless (no LM head and not tied), refuse cleanly as expected when
    // `--tensorfs-store` targets a headless text_encoder component like Anima's!
    let has_lm_head = store.contains("llm", "output.weight") || loaded.config.tie_word_embeddings;
    if !has_lm_head {
        let msg = "checkpoint has no output.weight/lm_head.weight and tie_word_embeddings=false (headless text encoder)".to_owned();
        let detail = serde_json::json!({ "reason": msg });
        return (
            CaseReceipt {
                name: c2_name,
                status: CaseStatus::RefusedExpected,
                dispatched_lanes: Vec::new(),
                kernels_used: Vec::new(),
                transfers_h2d_bytes: 0,
                transfers_d2h_bytes: 0,
                peak_vram_plan_bytes: 0,
                peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
                detail: detail.clone(),
                error: None,
            },
            CaseReceipt {
                name: c3_name,
                status: CaseStatus::RefusedExpected,
                dispatched_lanes: Vec::new(),
                kernels_used: Vec::new(),
                transfers_h2d_bytes: 0,
                transfers_d2h_bytes: 0,
                peak_vram_plan_bytes: 0,
                peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
                detail,
                error: None,
            },
        );
    }

    let encodings = store.slot_weight_encodings("llm");
    let mut session = match build_session(engine, is_cuda, Arc::clone(&store), budget) {
        Ok(s) => s,
        Err(err) => {
            gate.failures.push(format!("LLM session init error: {err}"));
            let mk_fail = |name: &'static str, msg: String| CaseReceipt {
                name,
                status: CaseStatus::Failed,
                dispatched_lanes: Vec::new(),
                kernels_used: Vec::new(),
                transfers_h2d_bytes: 0,
                transfers_d2h_bytes: 0,
                peak_vram_plan_bytes: 0,
                peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
                detail: serde_json::json!({}),
                error: Some(msg),
            };
            return (mk_fail(c2_name, err.clone()), mk_fail(c3_name, err));
        }
    };

    let mut host = match SessionRequestHost::new(&mut session)
        .with_slot_config("llm", &loaded.config)
        .map(|h| {
            h.with_tokenizer("llm", loaded.tokenizer.clone())
                .with_capture_prefill_logits(true)
        }) {
        Ok(h) => h,
        Err(err) => {
            let msg = err.to_string();
            gate.failures.push(format!("LLM host init error: {msg}"));
            let mk_fail = |name: &'static str, m: String| CaseReceipt {
                name,
                status: CaseStatus::Failed,
                dispatched_lanes: Vec::new(),
                kernels_used: Vec::new(),
                transfers_h2d_bytes: 0,
                transfers_d2h_bytes: 0,
                peak_vram_plan_bytes: 0,
                peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
                detail: serde_json::json!({}),
                error: Some(m),
            };
            return (mk_fail(c2_name, msg.clone()), mk_fail(c3_name, msg));
        }
    };

    // --- Case 2 ---
    let case2 = (|| -> Result<CaseReceipt, String> {
        let effective_chat_prompt = if cli.cross_256_boundary {
            pad_prompt_for_256_boundary(
                &mut host,
                &cli.system_prompt,
                &cli.chat_prompt,
                cli.reasoning,
                cli.decode_tokens,
            )?
            .0
        } else {
            cli.chat_prompt.clone()
        };

        host.clear_transfer_totals();
        host.clear_run_io_history();
        host.clear_llm_stats();
        host.clear_executed_kernels();
        host.clear_peak_plan_vram_bytes();
        host.clear_last_prefill_logits();
        let cg_cap_before = host.session().stats().cuda_graph_captures;
        let cg_rep_before = host.session().stats().cuda_graph_replays;
        let cg_fb_before = host.session().stats().cuda_graph_fallbacks;

        let opts = GenerateOptions {
            sampling: Sampling::Greedy,
            penalties: Penalties::default(),
            max_tokens: cli.decode_tokens,
            stop: Bounded::empty(),
            stop_tokens: Bounded::empty(),
            grammar: None,
            draft: DraftPolicy::Off,
            stream: Stream::Parts,
        };

        let out = with_request(&mut host, |req| {
            block_on(user_pkg::run_templated_chat(
                req,
                &cli.system_prompt,
                &effective_chat_prompt,
                cli.reasoning,
                &opts,
                true,
            ))
        })
        .map_err(|e| format!("Case 2 templated chat failed: {e}"))?;

        let llm_stats = host.llm_stats();
        let totals = host.transfer_totals();
        let backend_stats = host.session().stats().clone();
        let cg_captures = backend_stats
            .cuda_graph_captures
            .saturating_sub(cg_cap_before);
        let cg_replays = backend_stats
            .cuda_graph_replays
            .saturating_sub(cg_rep_before);
        let cg_fallbacks = backend_stats
            .cuda_graph_fallbacks
            .saturating_sub(cg_fb_before);

        let prefill_logits = host
            .last_prefill_logits()
            .ok_or_else(|| "Case 2 missing captured prefill logits".to_owned())?
            .to_vec();

        gate.case2_checked = true;
        gate.case2_logits_shape_ok = prefill_logits.len() == loaded.config.vocab_size;
        gate.case2_logits_nonfinite = prefill_logits.iter().filter(|v| !v.is_finite()).count();
        if !gate.case2_logits_shape_ok {
            gate.failures.push(format!(
                "Case 2 prefill logits len {} != vocab_size {}",
                prefill_logits.len(),
                loaded.config.vocab_size
            ));
        }
        if gate.case2_logits_nonfinite > 0 {
            gate.failures.push(format!(
                "Case 2 detected {} non-finite prefill logit(s)",
                gate.case2_logits_nonfinite
            ));
        }

        // Verify stream delta monotonicity & lossless text concatenation.
        let mut streamed_text = String::new();
        let mut seq_ok = true;
        for (idx, ev) in out.events.iter().enumerate() {
            if ev.seq != idx as u64 {
                seq_ok = false;
            }
            if let Part::Text(s) = &ev.part {
                streamed_text.push_str(s);
            }
        }
        gate.case2_stream_ok = seq_ok && streamed_text == out.generated.text;
        if !gate.case2_stream_ok {
            gate.failures.push(
                "Case 2 stream deltas were non-monotonic or disagreed with generated.text".into(),
            );
        }

        let prompt_len = out.generated.usage.prompt as usize;
        let gen_len = out.generated.tokens.len();
        let crossed_256 = prompt_len < 256 && prompt_len + gen_len > 256;
        let boundary_ok = if cli.cross_256_boundary {
            crossed_256
                && llm_stats.kv_grows >= 1
                && llm_stats.graph_recordings <= 3
                && llm_stats.cow_kv_writes == 0
        } else {
            llm_stats.graph_recordings <= 3
        };
        gate.case2_boundary_ok = boundary_ok;
        if !boundary_ok {
            gate.failures.push(format!(
                "Case 2 boundary/recording invariant failed: prompt_len={prompt_len}, gen_len={gen_len}, crossed_256={crossed_256}, recordings={}, kv_grows={}",
                llm_stats.graph_recordings, llm_stats.kv_grows
            ));
        }

        // Two-cursor invariant when stopping on `MaxTokens`: H == C + 1 and snapshot refuses!
        let two_cursor_ok = if out.generated.stop == StopReason::MaxTokens && gen_len > 0 {
            out.committed_len == prompt_len + gen_len
                && out.consumed_len == prompt_len + gen_len - 1
                && out.snapshot_refused
        } else {
            true
        };
        if !two_cursor_ok {
            gate.failures.push(format!(
                "Case 2 two-cursor invariant failed: committed={}, consumed={}, snapshot_refused={}",
                out.committed_len, out.consumed_len, out.snapshot_refused
            ));
        }

        let ttft_ms = llm_stats.last_ttft_us as f64 / 1000.0;
        let first_visible_text_ms = llm_stats.last_first_visible_text_us as f64 / 1000.0;
        let prefill_ms = llm_stats.last_prefill_us as f64 / 1000.0;
        let decode_ms = llm_stats.last_decode_us as f64 / 1000.0;
        let prefill_tok_s = if llm_stats.last_prefill_us > 0 {
            (llm_stats.last_prefill_tokens as f64) / (llm_stats.last_prefill_us as f64 / 1_000_000.0)
        } else {
            0.0
        };
        let decode_tok_s = if llm_stats.last_decode_us > 0 {
            (llm_stats.last_decode_steps as f64) / (llm_stats.last_decode_us as f64 / 1_000_000.0)
        } else {
            0.0
        };

        // Warm steady-state run on a fresh non-reusable session (weights pinned + plans cached,
        // zero prefix-cache reuse) for apples-to-apples throughput comparison vs `llama-bench`.
        host.set_capture_prefill_logits(false);
        host.clear_llm_stats();
        let warm_out = with_request(&mut host, |req| {
            block_on(user_pkg::run_templated_chat(
                req,
                &cli.system_prompt,
                &effective_chat_prompt,
                cli.reasoning,
                &opts,
                false,
            ))
        })
        .map_err(|e| format!("Case 2 warm steady-state chat failed: {e}"))?;
        let warm_stats = host.llm_stats();
        let warm_tokens_match_cold = warm_out.generated.tokens == out.generated.tokens;
        let warm_ttft_ms = warm_stats.last_ttft_us as f64 / 1000.0;
        let warm_prefill_ms = warm_stats.last_prefill_us as f64 / 1000.0;
        let warm_decode_ms = warm_stats.last_decode_us as f64 / 1000.0;
        let warm_prefill_tok_s = if warm_stats.last_prefill_us > 0 {
            (warm_stats.last_prefill_tokens as f64)
                / (warm_stats.last_prefill_us as f64 / 1_000_000.0)
        } else {
            0.0
        };
        let warm_decode_tok_s = if warm_stats.last_decode_us > 0 {
            (warm_stats.last_decode_steps as f64)
                / (warm_stats.last_decode_us as f64 / 1_000_000.0)
        } else {
            0.0
        };

        let top10 = top_k_logits(&prefill_logits, &loaded.tokenizer, 10);
        if let Some(bundle) = dump_bundle.as_mut() {
            bundle.case2_chat_prompt = Some(effective_chat_prompt.clone());
            bundle.case2_prompt_ids = out.prompt_ids.clone();
            bundle.case2_generated_ids = out.generated.tokens.clone();
            bundle.case2_decoded_text = Some(out.generated.text.clone());
            bundle.case2_prefill_logits = Some(prefill_logits);
            bundle.case2_top_k_logits = top10.clone();
        }

        let kernels: Vec<String> = host.executed_kernels().iter().cloned().collect();
        let lanes = classify_dispatched_lanes(host.executed_kernels(), &encodings);
        let peak_nvml = sample_nvml_process_bytes(engine);
        let peak_plan = host.peak_plan_vram_bytes();
        let ok = gate.case2_logits_shape_ok
            && gate.case2_logits_nonfinite == 0
            && gate.case2_stream_ok
            && gate.case2_boundary_ok
            && two_cursor_ok;

        Ok(CaseReceipt {
            name: c2_name,
            status: if ok {
                CaseStatus::Passed
            } else {
                CaseStatus::Failed
            },
            dispatched_lanes: lanes,
            kernels_used: kernels,
            transfers_h2d_bytes: totals.total_h2d_bytes(),
            transfers_d2h_bytes: totals.total_d2h_bytes(),
            peak_vram_plan_bytes: peak_plan,
            peak_vram_nvml_bytes: peak_nvml,
            detail: serde_json::json!({
                "prompt_tokens": prompt_len,
                "generated_tokens_count": gen_len,
                "crossed_256_boundary": crossed_256,
                "stop_reason": out.generated.stop,
                "usage": out.generated.usage,
                "committed_len": out.committed_len,
                "consumed_len": out.consumed_len,
                "snapshot_refused_with_pending_token": out.snapshot_refused,
                "warm_graph_recordings": llm_stats.graph_recordings,
                "warm_graph_reuses": llm_stats.graph_reuses,
                "kv_grows": llm_stats.kv_grows,
                "in_place_kv_writes": llm_stats.in_place_kv_writes,
                "cow_kv_writes": llm_stats.cow_kv_writes,
                "cuda_graph_captures": cg_captures,
                "cuda_graph_replays": cg_replays,
                "cuda_graph_fallbacks": cg_fallbacks,
                "ttft_ms": ttft_ms,
                "first_visible_text_ms": first_visible_text_ms,
                "prefill_ms": prefill_ms,
                "prefill_tok_s": prefill_tok_s,
                "decode_ms": decode_ms,
                "decode_steps": llm_stats.last_decode_steps,
                "decode_tok_s": decode_tok_s,
                "warm_ttft_ms": warm_ttft_ms,
                "warm_prefill_ms": warm_prefill_ms,
                "warm_prefill_tok_s": warm_prefill_tok_s,
                "warm_decode_ms": warm_decode_ms,
                "warm_decode_tok_s": warm_decode_tok_s,
                "warm_tokens_match_cold": warm_tokens_match_cold,
                "stream_event_count": out.events.len(),
                "top_k_prefill_logits": top10,
                "token_ids": out.generated.tokens,
                "decoded_text": out.generated.text,
                "parts": out.generated.parts,
                "weight_encodings": encoding_histogram_json(&encodings),
            }),
            error: (!ok).then(|| "Case 2 invariants failed".to_owned()),
        })
    })()
    .unwrap_or_else(|err| {
        gate.failures.push(format!("Case 2 error: {err}"));
        CaseReceipt {
            name: c2_name,
            status: CaseStatus::Failed,
            dispatched_lanes: Vec::new(),
            kernels_used: Vec::new(),
            transfers_h2d_bytes: 0,
            transfers_d2h_bytes: 0,
            peak_vram_plan_bytes: 0,
            peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
            detail: serde_json::json!({}),
            error: Some(err),
        }
    });

    // --- Case 3 ---
    let case3 = (|| -> Result<CaseReceipt, String> {
        host.set_capture_prefill_logits(false);
        host.clear_transfer_totals();
        host.clear_llm_stats();
        host.clear_executed_kernels();
        host.clear_peak_plan_vram_bytes();
        host.session_mut().clear_llm_prefix_cache();

        let out = with_request(&mut host, |req| {
            block_on(user_pkg::run_prefix_and_fork_suite(
                req,
                &cli.system_prompt,
                cli.reasoning,
            ))
        })
        .map_err(|e| format!("Case 3 prefix/fork suite failed: {e}"))?;

        let stats = host.llm_stats();
        let totals = host.transfer_totals();

        // 3A: Full prefix hit without saved logits restores `prompt - 1`.
        let full_hit_cached_ok = out.full_hit_first.usage.cached == 0
            && out.full_hit_second.usage.cached == out.full_hit_second.usage.prompt.saturating_sub(1);
        let full_hit_tokens_match = out.full_hit_first.tokens == out.full_hit_second.tokens;

        // 3B: Thinking-drop partial hit drops `<think>` & secret text and hits partial prefix.
        let thinking_dropped_ok = !out
            .thinking_turn2_decoded_prompt
            .contains("secret internal reasoning chain")
            && !out.thinking_turn2_decoded_prompt.contains("<think>");
        let partial_hit_ok = out.thinking_drop_cached.usage.cached > 0
            && (out.thinking_drop_cached.usage.cached as usize) < out.thinking_turn1_prompt_len
            && out.thinking_drop_fresh.usage.cached == 0;
        let partial_tokens_match =
            out.thinking_drop_cached.tokens == out.thinking_drop_fresh.tokens;

        // 3C: Unrelated raw prompt misses completely (`cached == 0`).
        let miss_ok = out.unrelated_miss.usage.cached == 0 && stats.prefix_cache_misses >= 2;

        // 3D: Fork COW isolation — `child` matches split-schedule oracle bit-for-bit!
        let fork_cached_ok = out.fork_child_out.usage.cached as usize == out.fork_shared_len;
        let fork_cow_triggered = stats.cow_kv_writes >= 1;
        let fork_split_exact_match =
            out.fork_child_out.tokens == out.fork_oracle_split_out.tokens;
        let fork_single_match = out.fork_child_out.tokens == out.fork_oracle_single_out.tokens;
        let fork_diverged = out.fork_parent_tokens != out.fork_child_tokens;

        let ok = full_hit_cached_ok
            && full_hit_tokens_match
            && thinking_dropped_ok
            && partial_hit_ok
            && partial_tokens_match
            && miss_ok
            && fork_cached_ok
            && fork_cow_triggered
            && fork_split_exact_match
            && fork_diverged
            && stats.prefix_cache_hits >= 2;

        if !ok {
            gate.failures.push(format!(
                "Case 3 failure: full_hit_cached={full_hit_cached_ok} full_hit_tokens={full_hit_tokens_match} \
                 thinking_dropped={thinking_dropped_ok} partial_hit={partial_hit_ok} partial_tokens={partial_tokens_match} \
                 miss={miss_ok} fork_cached={fork_cached_ok} fork_cow={fork_cow_triggered} \
                 fork_split_exact={fork_split_exact_match} fork_diverged={fork_diverged} stats={stats:?}"
            ));
        }

        let kernels: Vec<String> = host.executed_kernels().iter().cloned().collect();
        let lanes = classify_dispatched_lanes(host.executed_kernels(), &encodings);

        Ok(CaseReceipt {
            name: c3_name,
            status: if ok {
                CaseStatus::Passed
            } else {
                CaseStatus::Failed
            },
            dispatched_lanes: lanes,
            kernels_used: kernels,
            transfers_h2d_bytes: totals.total_h2d_bytes(),
            transfers_d2h_bytes: totals.total_d2h_bytes(),
            peak_vram_plan_bytes: host.peak_plan_vram_bytes(),
            peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
            detail: serde_json::json!({
                "prefix_cache_hits": stats.prefix_cache_hits,
                "prefix_cache_misses": stats.prefix_cache_misses,
                "cow_kv_writes": stats.cow_kv_writes,
                "in_place_kv_writes": stats.in_place_kv_writes,
                "full_hit": {
                    "first_usage": out.full_hit_first.usage,
                    "second_usage": out.full_hit_second.usage,
                    "cached_equals_prompt_minus_1": full_hit_cached_ok,
                    "tokens_match": full_hit_tokens_match,
                },
                "thinking_drop_partial_hit": {
                    "turn1_prompt_len": out.thinking_turn1_prompt_len,
                    "turn2_prompt_len": out.thinking_turn2_prompt_len,
                    "thinking_dropped_from_turn2_prompt": thinking_dropped_ok,
                    "cached_usage": out.thinking_drop_cached.usage,
                    "fresh_usage": out.thinking_drop_fresh.usage,
                    "partial_hit_ok": partial_hit_ok,
                    "tokens_match_fresh": partial_tokens_match,
                },
                "unrelated_miss": {
                    "usage": out.unrelated_miss.usage,
                    "miss_ok": miss_ok,
                },
                "session_fork_cow": {
                    "shared_len": out.fork_shared_len,
                    "child_usage": out.fork_child_out.usage,
                    "child_tokens": out.fork_child_out.tokens,
                    "oracle_split_tokens": out.fork_oracle_split_out.tokens,
                    "oracle_single_tokens": out.fork_oracle_single_out.tokens,
                    "split_oracle_exact_match": fork_split_exact_match,
                    "single_oracle_exact_match": fork_single_match,
                    "cow_triggered": fork_cow_triggered,
                    "branches_diverged": fork_diverged,
                },
            }),
            error: (!ok).then(|| "Case 3 prefix reuse / thinking-drop / fork invariant failed".to_owned()),
        })
    })()
    .unwrap_or_else(|err| {
        gate.failures.push(format!("Case 3 error: {err}"));
        CaseReceipt {
            name: c3_name,
            status: CaseStatus::Failed,
            dispatched_lanes: Vec::new(),
            kernels_used: Vec::new(),
            transfers_h2d_bytes: 0,
            transfers_d2h_bytes: 0,
            peak_vram_plan_bytes: 0,
            peak_vram_nvml_bytes: sample_nvml_process_bytes(engine),
            detail: serde_json::json!({}),
            error: Some(err),
        }
    });

    (case2, case3)
}

fn build_case_4_gate(gate: &GateAudit, peak_nvml: Option<u64>) -> CaseReceipt {
    let ok = gate.failures.is_empty()
        && gate.case1_shapes_ok
        && gate.case1_row_map_ok
        && gate.case1_unmasked_nonfinite == 0
        && gate.case1_masked_nonzero == 0
        && gate.case1_taps_distinct
        && (!gate.case2_checked
            || (gate.case2_logits_shape_ok
                && gate.case2_logits_nonfinite == 0
                && gate.case2_stream_ok
                && gate.case2_boundary_ok));

    CaseReceipt {
        name: "nonfinite_shape_rowmap_gate",
        status: if ok {
            CaseStatus::Passed
        } else {
            CaseStatus::Failed
        },
        dispatched_lanes: Vec::new(),
        kernels_used: Vec::new(),
        transfers_h2d_bytes: 0,
        transfers_d2h_bytes: 0,
        peak_vram_plan_bytes: 0,
        peak_vram_nvml_bytes: peak_nvml,
        detail: serde_json::json!({
            "case1_shapes_ok": gate.case1_shapes_ok,
            "case1_row_map_ok": gate.case1_row_map_ok,
            "case1_unmasked_nonfinite": gate.case1_unmasked_nonfinite,
            "case1_masked_nonzero": gate.case1_masked_nonzero,
            "case1_taps_distinct": gate.case1_taps_distinct,
            "case2_checked": gate.case2_checked,
            "case2_logits_shape_ok": gate.case2_logits_shape_ok,
            "case2_logits_nonfinite": gate.case2_logits_nonfinite,
            "case2_stream_ok": gate.case2_stream_ok,
            "case2_boundary_ok": gate.case2_boundary_ok,
            "failure_reasons": gate.failures,
        }),
        error: (!ok).then(|| gate.failures.join("; ")),
    }
}

fn write_dump_dir(
    dir: &Path,
    bundle: &DumpBundle,
    loaded: &LoadedCheckpoint,
    git_sha: &str,
) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("create dump dir '{}': {e}", dir.display()))?;

    write_f32_bin(&dir.join("tap_block_mid.f32.bin"), &bundle.case1_tap_mid_f32)?;
    write_f32_bin(&dir.join("tap_final_norm.f32.bin"), &bundle.case1_tap_final_f32)?;
    write_f32_bin(&dir.join("encoded_hidden.f32.bin"), &bundle.case1_hidden_f32)?;

    let mut files = vec![
        "tap_block_mid.f32.bin",
        "tap_final_norm.f32.bin",
        "encoded_hidden.f32.bin",
    ];
    if let Some(ref logits) = bundle.case2_prefill_logits {
        write_f32_bin(&dir.join("prefill_logits.f32.bin"), logits)?;
        files.push("prefill_logits.f32.bin");
    }
    if !bundle.case2_generated_ids.is_empty() {
        write_u32_bin(
            &dir.join("generated_tokens.u32.bin"),
            &bundle.case2_generated_ids,
        )?;
        files.push("generated_tokens.u32.bin");
    }

    let manifest = serde_json::json!({
        "schema_version": "cr445.m1_dump_manifest.v1",
        "git_sha": git_sha,
        "source_kind": loaded.source_kind,
        "checkpoint": loaded.identity,
        "config": loaded.config,
        "files": files,
        "case1_encode": {
            "prompt": bundle.case1_prompt,
            "effective_prompt": bundle.case1_effective_prompt,
            "mid_layer": bundle.mid_layer,
            "drop_prefix": bundle.drop_prefix,
            "pad_to": bundle.pad_to,
            "hidden_shape": bundle.case1_hidden_shape,
            "layer_shapes": bundle.case1_layer_shapes,
            "tap_block_mid_len": bundle.case1_tap_mid_f32.len(),
            "tap_final_norm_len": bundle.case1_tap_final_f32.len(),
            "encoded_hidden_len": bundle.case1_hidden_f32.len(),
        },
        "case2_chat": {
            "chat_prompt": bundle.case2_chat_prompt,
            "prompt_token_ids": bundle.case2_prompt_ids,
            "generated_token_ids": bundle.case2_generated_ids,
            "decoded_text": bundle.case2_decoded_text,
            "prefill_logits_len": bundle.case2_prefill_logits.as_ref().map(Vec::len),
            "top_k_prefill_logits": bundle.case2_top_k_logits,
        }
    });
    let manifest_bytes =
        serde_json::to_vec_pretty(&manifest).map_err(|e| format!("serialize dump manifest: {e}"))?;
    std::fs::write(dir.join("dump_manifest.json"), manifest_bytes)
        .map_err(|e| format!("write dump_manifest.json: {e}"))
}
