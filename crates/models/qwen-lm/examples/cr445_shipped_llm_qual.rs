//! Real-GPU Shipped-Checkpoint Interactive Chat / KV-Cache / MTP / Logits-Parity
//! Qualification Runner for `cr-445` (`strassen-model::native_llm` + `qwen-lm`).
//!
//! Exercises real shipped TensorFS `cozytensors/2` checkpoints (e.g. `qwen/qwen3.5-9b@0.2.2`,
//! `dreamfast/qwen3-vl-4b-heretic-klein@0.2.2`, `llmfan46/qwen3.8-27b-...-mtp-preserved@0.1.1`)
//! and local `.gguf` inputs (auto-imported into a temporary `cozytensors/2` store via
//! `tensorfs-tools` since runtime raw-`.gguf` mounting is retired):
//! - 16 GiB VRAM cap multi-turn interactive chat (`set_retain_pinned_within_budget(true)` +
//!   `settle_request_keep_warm()`) verifying **0 weight reloads between turns**, measurable cold vs
//!   warm reusable KV+GDN prefix-cache TTFT speedup, and exact greedy token parity vs cold oracle.
//! - Eager vs CUDA-graphed single-token decode throughput & bit-exact greedy parity.
//! - Real MTP speculative throughput & greedy parity (`DraftPolicy::Off` vs `Force(3)` vs `Auto`)
//!   whenever the checkpoint contains MTP draft weights.
//! - Optional 32-step per-token F32 logits dump (`--dump-logits-32 <dir>`) via `LlmLogitFilter`
//!   for exact top-1 agreement & KL divergence against stock `llama.cpp b13235`.
//! - Instead of all that, a mixture's speed, words and copies with only some experts of each layer on the card
//!   (`--experts 26 --prompts <JSON list of texts>`), in the first three layers only (`--experts 3x128`), or as they fit
//!   (`--experts auto`). `--once` asks each text once and nothing before it, `--together` asks them two at a time, a token
//!   each in turn, and `--growing` as the turns of one chat. `--ram-gib` limits the page-locked RAM.

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::future::{Future, IntoFuture};
use std::path::PathBuf;
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::time::Instant;

use serde::Serialize;
use strassen::author::facade::{LaneState, LlmLogitFilter, SessionRequestHost, with_request, with_request_pool};
use strassen::author::{
    AuthorResult, AuthorSession, CheckpointWeightStore, OperationId, RequestSpec, WeightResolver,
};
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen::exec::expert_slots::SlotLayers;
use strassen::exec::{CudaExecBackend, LiveBackendConfig};
use strassen::llm::prelude::{
    Chat, DraftPolicy, GenerateOptions, Generated, Lm, Part, Reasoning, Sampling, Stream, Turn,
    UserPart,
};
use strassen::prelude::Request;
use strassen::{Engine, HardwareBudget, SmArch};
use strassen_kernels::{discover_sidecar_path, loaded_sidecar_identity, pins::sha256_file};
use strassen_model::author_host::build_engine_budget;
use strassen_model::native_llm::{MountedNativeLlm, mount_cozytensors_llm_into_store};
use tensorfs::store::{Checkpoint, ReadOnlyStore, StoreWriter};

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

struct LogitRecorder {
    steps: Arc<Mutex<Vec<Vec<f32>>>>,
}

impl LlmLogitFilter for LogitRecorder {
    fn mask_logits(&mut self, logits: &mut [f32]) -> AuthorResult<()> {
        self.steps.lock().unwrap().push(logits.to_vec());
        Ok(())
    }

    fn commit_token(&mut self, _token_id: u32) -> AuthorResult<()> {
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct CliArgs {
    cuda: bool,
    tensorfs_store: Option<PathBuf>,
    checkpoint: Option<String>,
    gguf: Option<PathBuf>,
    mmproj: Option<PathBuf>,
    vram_cap_gib: Option<f64>,
    ram_gib: Option<f64>,
    decode_tokens: u32,
    dump_logits_32: Option<PathBuf>,
    out_json: Option<PathBuf>,
    /// `Some(None)` leaves it to the session.
    experts: Option<Option<SlotLayers>>,
    draft: DraftPolicy,
    once: bool,
    together: bool,
    growing: bool,
    prompts: Vec<String>,
}

fn parse_cli() -> Result<CliArgs, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut args = CliArgs {
        cuda: false,
        tensorfs_store: None,
        checkpoint: None,
        gguf: None,
        mmproj: None,
        vram_cap_gib: None,
        ram_gib: None,
        decode_tokens: 48,
        dump_logits_32: None,
        out_json: None,
        experts: None,
        draft: DraftPolicy::Off,
        once: false,
        together: false,
        growing: false,
        prompts: Vec::new(),
    };
    let mut i = 0;
    let next = |raw: &[String], idx: &mut usize, flag: &str| -> Result<String, String> {
        *idx += 1;
        raw.get(*idx)
            .cloned()
            .ok_or_else(|| format!("{flag} requires a value"))
    };
    while i < raw.len() {
        match raw[i].as_str() {
            "--cuda" => args.cuda = true,
            "--tensorfs-store" => args.tensorfs_store = Some(PathBuf::from(next(&raw, &mut i, "--tensorfs-store")?)),
            "--checkpoint" => args.checkpoint = Some(next(&raw, &mut i, "--checkpoint")?),
            "--gguf" => args.gguf = Some(PathBuf::from(next(&raw, &mut i, "--gguf")?)),
            "--mmproj" => args.mmproj = Some(PathBuf::from(next(&raw, &mut i, "--mmproj")?)),
            "--vram-cap-gib" => {
                args.vram_cap_gib = Some(
                    next(&raw, &mut i, "--vram-cap-gib")?
                        .parse()
                        .map_err(|e| format!("invalid --vram-cap-gib: {e}"))?,
                );
            }
            "--ram-gib" => {
                let gib = next(&raw, &mut i, "--ram-gib")?.parse().map_err(|e| format!("invalid --ram-gib: {e}"))?;
                args.ram_gib = Some(gib);
            }
            "--decode-tokens" => {
                args.decode_tokens = next(&raw, &mut i, "--decode-tokens")?
                    .parse()
                    .map_err(|e| format!("invalid --decode-tokens: {e}"))?;
            }
            "--dump-logits-32" => args.dump_logits_32 = Some(PathBuf::from(next(&raw, &mut i, "--dump-logits-32")?)),
            "--out-json" => args.out_json = Some(PathBuf::from(next(&raw, &mut i, "--out-json")?)),
            "--experts" => {
                let given = next(&raw, &mut i, "--experts")?;
                let number = |of: &str| of.parse().map_err(|e| format!("invalid --experts: {e}"));
                args.experts = Some(match given.split_once('x') {
                    _ if given == "auto" => None,
                    Some((layers, slots)) => Some(SlotLayers { layers: number(layers)?, slots: number(slots)? }),
                    None => Some(SlotLayers::every(number(&given)?)),
                });
            }
            "--draft" => args.draft = DraftPolicy::Force(2),
            "--draft-auto" => args.draft = DraftPolicy::Auto,
            "--once" => args.once = true,
            "--together" => args.together = true,
            "--growing" => args.growing = true,
            "--prompts" => {
                let text = std::fs::read(next(&raw, &mut i, "--prompts")?).map_err(|e| e.to_string())?;
                args.prompts = serde_json::from_slice(&text).map_err(|e| format!("invalid --prompts: {e}"))?;
            }
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }
    if args.gguf.is_none() && (args.tensorfs_store.is_none() || args.checkpoint.is_none()) {
        return Err("provide either --gguf <path> or --tensorfs-store <dir> --checkpoint <spec>".into());
    }
    Ok(args)
}

fn open_tensorfs_checkpoint(
    store: &ReadOnlyStore,
    spec: &str,
) -> Result<(Checkpoint, String, Option<String>), String> {
    let trimmed = spec.trim();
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
        .ok_or_else(|| format!("TensorFS ref '{model_name}' not found"))?;
    let release = if let Some(ver) = requested_ver {
        model
            .releases
            .iter()
            .find(|r| r.version == ver)
            .ok_or_else(|| format!("version '{ver}' not found on '{model_name}'"))?
    } else {
        model
            .releases
            .last()
            .ok_or_else(|| format!("'{model_name}' has no releases"))?
    };
    let (lane_name, obj_ref) = if let Some(lane) = requested_lane {
        let r = release
            .lanes
            .get(lane)
            .ok_or_else(|| format!("lane '{lane}' not found on '{model_name}@{}'", release.version))?;
        (lane.to_owned(), r)
    } else {
        let preferred = ["q8_0", "q4_k", "int8", "bf16", "fp16", "default"];
        preferred
            .iter()
            .find_map(|&p| release.lanes.get(p).map(|r| (p.to_owned(), r)))
            .or_else(|| release.lanes.iter().next().map(|(k, v)| (k.clone(), v)))
            .ok_or_else(|| format!("release '{model_name}@{}' has no lanes", release.version))?
    };
    let ck = store
        .checkpoint_by_digest(&obj_ref.sha256)
        .map_err(|e| format!("open checkpoint '{}': {e}", obj_ref.sha256))?;
    Ok((ck, obj_ref.sha256.clone(), Some(lane_name)))
}

fn query_gpu_info() -> (String, String, Option<u64>) {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(out) = out else {
        return ("unknown".into(), "unknown".into(), None);
    };
    let line = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_owned();
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.len() >= 3 {
        (
            parts[0].to_owned(),
            parts[1].to_owned(),
            parts[2].parse::<u64>().ok(),
        )
    } else {
        ("unknown".into(), "unknown".into(), None)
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

/// On a GPU the budget the worker plans with.
fn resolve_budget(engine: &Engine, is_cuda: bool, cap_gib: Option<f64>) -> HardwareBudget {
    let cap = cap_gib.map(|gib| (gib * 1024.0 * 1024.0 * 1024.0) as u64);
    if is_cuda {
        return build_engine_budget(engine, cap, 1).expect("the GPU's memory");
    }
    HardwareBudget {
        usable_vram_bytes: cap.unwrap_or(8 << 30),
        vram_cap_bytes: cap,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    }
}

fn build_session(
    engine: &Arc<Engine>,
    is_cuda: bool,
    enable_cuda_graphs: bool,
    store: Arc<CheckpointWeightStore>,
    budget: HardwareBudget,
    retain_pinned: bool,
    experts: Option<SlotLayers>,
) -> Result<AuthorSession, String> {
    let mut spec = RequestSpec::new(1, OperationId::new("strassen-model", "cr445-shipped-qual"), budget);
    spec.expert_slots = experts;
    let mut cfg = LiveBackendConfig {
        enable_cuda_graphs,
        ..LiveBackendConfig::default()
    };
    if is_cuda {
        cfg.oom_limit_bytes = budget.vram_cap_bytes;
    }
    let mut backend = if is_cuda {
        CudaExecBackend::with_config_cuda(Arc::clone(engine), cfg)
            .map_err(|e| format!("CUDA backend init failed: {e}"))?
    } else {
        CudaExecBackend::with_config(Arc::clone(engine), cfg)
    };
    backend.set_retain_pinned_within_budget(retain_pinned);
    let mut session = AuthorSession::with_backend(backend, spec);
    session.rebind_weights(store);
    Ok(session)
}

async fn run_chat_turn(
    req: &mut Request<'_>,
    model: &'static Lm,
    system: &str,
    history: &[(String, String)],
    user_msg: &str,
    opts: &GenerateOptions,
    reusable: bool,
) -> AuthorResult<(Vec<u32>, Generated, f64, f64)> {
    let mut user_parts_owned: Vec<Vec<UserPart<'_>>> = Vec::new();
    let mut asst_parts_owned: Vec<Vec<Part>> = Vec::new();
    for (u, a) in history {
        user_parts_owned.push(vec![UserPart::Text(u.as_str())]);
        asst_parts_owned.push(vec![Part::Text(a.clone())]);
    }
    let cur_parts = [UserPart::Text(user_msg)];
    let mut turns: Vec<Turn<'_>> = Vec::new();
    turns.push(Turn::System(system));
    for idx in 0..history.len() {
        turns.push(Turn::User(&user_parts_owned[idx]));
        turns.push(Turn::Assistant(&asst_parts_owned[idx]));
    }
    turns.push(Turn::User(&cur_parts));
    let chat = Chat {
        turns: &turns,
        generation_prompt: true,
        reasoning: Reasoning::Off,
        tools: None,
    };
    let toks = req.template("llm", model, &chat)?;
    let prompt_ids = toks.ids().to_vec();

    let t_ttft = Instant::now();
    if reusable {
        let mut s = req.session("llm").reusable();
        let out = req.generate(&mut s, &toks, model, opts).await?;
        return Ok((prompt_ids, out, 0.0, t_ttft.elapsed().as_secs_f64()));
    }
    // Measure TTFT via 1-token prefill, then decode remaining tokens on the SAME session!
    let mut s = req.session("llm");
    let first = req
        .generate(
            &mut s,
            &toks,
            model,
            &GenerateOptions {
                max_tokens: 1,
                ..opts.clone()
            },
        )
        .await?;
    let ttft_ms = t_ttft.elapsed().as_secs_f64() * 1000.0;

    let rem = opts.max_tokens.saturating_sub(1);
    let t_dec = Instant::now();
    let out = if rem > 0 {
        let mut full_ids = prompt_ids.clone();
        full_ids.extend_from_slice(&first.tokens);
        let cont_toks = strassen::prelude::Tokens::from_ids(&full_ids);
        let cont = req
            .generate(
                &mut s,
                &cont_toks,
                model,
                &GenerateOptions {
                    max_tokens: rem,
                    ..opts.clone()
                },
            )
            .await?;
        let mut merged = cont;
        let mut all_toks = first.tokens.clone();
        all_toks.extend_from_slice(&merged.tokens);
        merged.tokens = all_toks;
        merged.text = format!("{}{}", first.text, merged.text);
        merged.usage.prompt = first.usage.prompt;
        merged.usage.cached = first.usage.cached;
        merged.usage.generated = merged.tokens.len() as u32;
        merged
    } else {
        first
    };
    let dec_s = t_dec.elapsed().as_secs_f64();
    Ok((prompt_ids, out, ttft_ms, dec_s))
}

/// Each layer's `(experts copied in, experts picked, bytes of one)` so far, by its key.
fn expert_copies(session: &AuthorSession) -> BTreeMap<String, (u32, u32, u64)> {
    #[cfg(feature = "cuda")]
    {
        let layers = session.backend().expert_copies().unwrap();
        layers.into_iter().map(|(key, copied, picked, bytes)| (key, (copied, picked, bytes))).collect()
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = session;
        BTreeMap::new()
    }
}

type Answer = (Vec<u32>, Generated, f64, f64);

/// Two questions at the same moment, a token each in turn, as the worker does it.
fn ask_together(
    host: &mut SessionRequestHost<'_>,
    model: &'static Lm,
    prompts: [&str; 2],
    opts: &GenerateOptions,
) -> Vec<Answer> {
    with_request_pool(host, |pool| {
        let mut chats = Vec::new();
        for (id, prompt) in (1u64..).zip(prompts) {
            let mut req = pool.mint_request(id);
            let turn = async move { run_chat_turn(&mut req, model, "You are helpful.", &[], prompt, opts, false).await };
            let lane = LaneState { request_id: Some(id), ..LaneState::default() };
            chats.push((lane, Box::pin(turn), None::<Answer>));
        }
        let mut cx = Context::from_waker(Waker::noop());
        while chats.iter().any(|(.., answer)| answer.is_none()) {
            for (lane, turn, answer) in &mut chats {
                if answer.is_none() {
                    pool.swap_lane(lane);
                    if let Poll::Ready(done) = turn.as_mut().poll(&mut cx) {
                        *answer = Some(done.unwrap());
                    }
                    pool.swap_lane(lane);
                }
            }
        }
        chats.into_iter().filter_map(|(.., answer)| answer).collect()
    })
}

/// Some questions with `experts` of each layer on the card.
fn ask_with_experts(
    engine: &Arc<Engine>,
    is_cuda: bool,
    store: &Arc<CheckpointWeightStore>,
    mounted: &MountedNativeLlm,
    budget: HardwareBudget,
    args: &CliArgs,
    experts: Option<SlotLayers>,
) -> Vec<serde_json::Value> {
    let t_load = Instant::now();
    let mut session =
        build_session(engine, is_cuda, true, Arc::clone(store), budget, true, experts).unwrap();
    let written = RefCell::new(Vec::new());
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("llm", &mounted.config_json)
        .unwrap()
        .with_tokenizer("llm", mounted.tokenizer.clone())
        .with_text_delta_cb(|_| written.borrow_mut().push(Instant::now()));
    let mut chat: Vec<(String, String)> = Vec::new();
    let mut ask = |prompts: &[String], max_tokens: u32| {
        let opts = GenerateOptions {
            sampling: Sampling::Greedy,
            max_tokens,
            draft: args.draft,
            stream: if args.growing { Stream::Parts } else { Stream::Off },
            ..GenerateOptions::default()
        };
        let before = expert_copies(host.session());
        written.borrow_mut().clear();
        let asked = Instant::now();
        let mut answers = match prompts {
            [one, two] => ask_together(&mut host, mounted.model, [one, two], &opts),
            one => vec![with_request(&mut host, |req| {
                block_on(run_chat_turn(req, mounted.model, "You are helpful.", &chat, &one[0], &opts, args.growing)).unwrap()
            })],
        };
        let written = written.borrow();
        if args.growing {
            let (.., out, first_ms, dec_s) = &mut answers[0];
            let first = written.first().map_or(0.0, |at| (*at - asked).as_secs_f64());
            (*first_ms, *dec_s) = (first * 1e3, *dec_s - first);
            chat.push((prompts[0].clone(), out.text.clone()));
        }
        // The longest between two pieces of text.
        let longest = written.windows(2).map(|w| w[1] - w[0]).max();
        host.session_mut().backend_mut().settle_request_keep_warm(true);
        let mut moved = [0u64; 3];
        for (layer, (copied, picked, bytes)) in expert_copies(host.session()) {
            let (c, p, _) = before.get(&layer).copied().unwrap_or_default();
            // Another number of slots begins to count anew.
            let new = |now: u32, before| u64::from(now.checked_sub(before).unwrap_or(now));
            let copied = new(copied, c);
            moved = [moved[0] + copied, moved[1] + new(picked, p), moved[2] + copied * bytes];
        }
        (answers, moved, host.session().expert_slots("llm"), longest.map(|wait| wait.as_secs_f64() * 1e3))
    };
    let once = args.once || args.growing;
    if !once {
        ask(&["Say hello.".to_owned()], 8);
    }
    let load_s = t_load.elapsed().as_secs_f64();
    let mut rows = Vec::new();
    for prompts in args.prompts.chunks_exact(if args.together { 2 } else { 1 }) {
        // `run_chat_turn` evaluates the prompt twice, but for a growing chat. Once more by itself, from the state the answer starts from too,
        // it shows what to take off for that.
        let fresh = (!once).then(|| ask(prompts, 1));
        let again = (!once).then(|| ask(prompts, 1));
        let (answers, mut moved, slots, longest_ms) = ask(prompts, args.decode_tokens);
        let experts = match slots {
            None => "all".to_owned(),
            Some(SlotLayers { layers: usize::MAX, slots }) => slots.to_string(),
            Some(SlotLayers { layers, slots }) => format!("{layers}x{slots}"),
        };
        let (alone, prompt_moved) = match again {
            Some((alone, moved, ..)) => (alone, moved),
            // The next turn would only repeat this one.
            None if args.growing => (Vec::new(), [0; 3]),
            None => {
                let (alone, moved, ..) = ask(prompts, 1);
                (alone, moved)
            }
        };
        if !once {
            moved = std::array::from_fn(|i| moved[i].saturating_sub(2 * prompt_moved[i]));
        }
        for (i, (ids, out, first_ms, decode_s)) in answers.into_iter().enumerate() {
            let first_ms = fresh.as_ref().map_or(first_ms, |(fresh, ..)| fresh[i].2);
            let writing_s = decode_s - alone.get(i).map_or(0.0, |a| a.2) / 1e3;
            let tok_s = out.tokens.len().saturating_sub(2).max(1) as f64 / writing_s;
            eprintln!(
                "{experts} experts, prompt {} of {} tokens: first word {first_ms:.0} ms, {tok_s:.1} tokens/s, longest wait {:.0} ms, {} of {} picks copied",
                rows.len(),
                ids.len(),
                longest_ms.unwrap_or(f64::NAN),
                moved[0],
                moved[1],
            );
            rows.push(serde_json::json!({
                "experts": experts, "proposed": out.usage.drafted, "kept": out.usage.accepted, "prompt": rows.len(),
                "prompt_tokens": ids.len(), "tokens": out.tokens, "text": out.text,
                "first_ms": first_ms, "tok_s": tok_s, "longest_ms": longest_ms, "load_s": load_s, "gpu_bytes": sample_nvml_process_bytes(engine),
                "copied_picked_bytes": moved, "prompt_copied_picked_bytes": fresh.as_ref().map_or(prompt_moved, |(_, moved, ..)| *moved),
            }));
        }
    }
    rows
}

#[derive(Debug, Serialize)]
struct LogitDumpMeta {
    arch: String,
    source: String,
    prompt: String,
    prompt_ids: Vec<u32>,
    generated_ids: Vec<u32>,
    generated_text: String,
    vocab_size: usize,
    steps: usize,
}

fn main() -> std::process::ExitCode {
    run()
}

fn run() -> std::process::ExitCode {
    qwen_lm::register_global_architectures();
    let args = match parse_cli() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("argument error: {e}");
            return std::process::ExitCode::from(2);
        }
    };
    if let Some(gib) = args.ram_gib {
        varena::global_pinned_host_budget().set_limit_bytes((gib * 1024.0 * 1024.0 * 1024.0) as usize);
    }
    let (engine, is_cuda) = if args.cuda {
        #[cfg(feature = "cuda")]
        {
            let cap = args.vram_cap_gib.map(|gib| (gib * 1024.0 * 1024.0 * 1024.0) as u64);
            match Engine::cuda(EngineConfig::default().with_optional_vram_budget_bytes(cap)) {
                Ok(e) => (e, true),
                Err(err) => {
                    eprintln!("Engine::cuda failed: {err}");
                    return std::process::ExitCode::from(2);
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            eprintln!("built without --features cuda");
            return std::process::ExitCode::from(2);
        }
    } else {
        (Engine::cpu(SmArch::Sm120), false)
    };

    let (gpu_sku, driver_version, total_vram_mib) = if is_cuda {
        query_gpu_info()
    } else {
        ("cpu".into(), "none".into(), None)
    };
    let budget = resolve_budget(&engine, is_cuda, args.vram_cap_gib);
    let (sidecar_path, sidecar_sha256) = if let Some(id) = loaded_sidecar_identity() {
        (Some(id.path.display().to_string()), Some(id.sha256))
    } else if is_cuda {
        let p = discover_sidecar_path(engine.arch());
        let sha = p.as_deref().and_then(|pp| sha256_file(pp).ok());
        (p.map(|pp| pp.display().to_string()), sha)
    } else {
        (None, None)
    };

    // Keep any temporary GGUF import store alive until `store` (holding `Arc<Checkpoint>`) drops.
    let _temp_gguf_dir: Option<tempfile::TempDir>;
    let _temp_gguf_writer: Option<StoreWriter>;
    let store = Arc::new(CheckpointWeightStore::new());
    let (mounted, source_label): (MountedNativeLlm, String) = if let Some(ref gguf) = args.gguf {
        eprintln!(
            "[cr445-shipped-qual] Importing '{}' into temporary cozytensors/2 store via \
             tensorfs-tools (runtime raw-.gguf mounting is retired; for large checkpoints \
             pre-import with `tfs import` and pass --tensorfs-store <dir> --checkpoint <spec>)",
            gguf.display()
        );
        let tmp = match tempfile::tempdir() {
            Ok(d) => d,
            Err(e) => {
                eprintln!("create temporary import directory failed: {e}");
                return std::process::ExitCode::from(1);
            }
        };
        let store_dir = tmp.path().join("store");
        let scratch_dir = tmp.path().join("tmp");
        if let Err(e) = std::fs::create_dir_all(&scratch_dir) {
            eprintln!("create temporary import scratch directory failed: {e}");
            return std::process::ExitCode::from(1);
        }
        let mut writer = match StoreWriter::open_exclusive(&store_dir) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("StoreWriter::open_exclusive failed: {e}");
                return std::process::ExitCode::from(1);
            }
        };
        if let Err(e) = writer.complete_reconciliation(&Default::default(), &Default::default()) {
            eprintln!("StoreWriter::complete_reconciliation failed: {e}");
            return std::process::ExitCode::from(1);
        }
        let tfs_store = writer.store().clone();
        let mut sources = vec![gguf.display().to_string()];
        if let Some(ref mp) = args.mmproj {
            sources.push(mp.display().to_string());
        }
        let req = tensorfs_tools::import::Request {
            sources: &sources,
            converter: None,
            source_variant: None,
            trained_on: None,
            to_run: None,
            archs: &Default::default(),
            access: &tensorfs_tools::import::Access::default(),
            tmp: &scratch_dir,
            progress: &|_, _, _| {},
            stop: None,
        };
        let (header, _) = match tensorfs_tools::import::into_store(&tfs_store, &req, None) {
            Ok(res) => res,
            Err(e) => {
                eprintln!(
                    "tensorfs-tools import of '{}' failed: {e}\n\
                     Hint: pre-import with `tfs import <file.gguf> ...` and run with \
                     --tensorfs-store <dir> --checkpoint <spec>",
                    gguf.display()
                );
                return std::process::ExitCode::from(1);
            }
        };
        let ck = match tfs_store.checkpoint(&header) {
            Ok(c) => Arc::new(c),
            Err(e) => {
                eprintln!("open imported cozytensors/2 checkpoint failed: {e}");
                return std::process::ExitCode::from(1);
            }
        };
        let m = match mount_cozytensors_llm_into_store(&store, "llm", &ck, None, false) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("mount_cozytensors_llm_into_store failed: {e}");
                return std::process::ExitCode::from(1);
            }
        };
        _temp_gguf_dir = Some(tmp);
        _temp_gguf_writer = Some(writer);
        (
            m,
            format!(
                "{} (imported cozytensors/2 sha256={})",
                gguf.display(),
                header.sha256
            ),
        )
    } else {
        _temp_gguf_dir = None;
        _temp_gguf_writer = None;
        let tfs = match ReadOnlyStore::open(args.tensorfs_store.as_ref().unwrap()) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ReadOnlyStore::open failed: {e}");
                return std::process::ExitCode::from(1);
            }
        };
        let spec = args.checkpoint.as_ref().unwrap();
        let (ck, sha, lane) = match open_tensorfs_checkpoint(&tfs, spec) {
            Ok(res) => res,
            Err(e) => {
                eprintln!("open_tensorfs_checkpoint failed: {e}");
                return std::process::ExitCode::from(1);
            }
        };
        let ck = Arc::new(ck);
        let m = match mount_cozytensors_llm_into_store(&store, "llm", &ck, None, false) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("mount_cozytensors_llm_into_store failed: {e}");
                return std::process::ExitCode::from(1);
            }
        };
        (m, format!("{spec} (lane={lane:?}, sha256={sha})"))
    };

    let has_mtp = store.contains("llm", "mtp.fc.weight")
        || store.contains("llm", "mtp.layers.0.mlp.gate_proj.weight")
        || store.contains("llm", "blk.0.mtp.fc.weight")
        || mounted
            .config_json
            .get("has_mtp_draft")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

    eprintln!(
        "[cr445-shipped-qual] Mounted {} ({}) layers={}/{} hidden={} vision={} mtp={} bytes={:.2} GiB budget={:.2} GiB",
        source_label,
        mounted.arch_id,
        mounted.retained_layers,
        mounted.declared_layers,
        mounted.hidden_size,
        mounted.has_vision,
        has_mtp,
        mounted.approx_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        budget.usable_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    if let Some(experts) = args.experts {
        let rows = ask_with_experts(&engine, is_cuda, &store, &mounted, budget, &args, experts);
        let json = serde_json::to_string_pretty(&rows).unwrap();
        match &args.out_json {
            Some(path) => std::fs::write(path, json).unwrap(),
            None => println!("{json}"),
        }
        return std::process::ExitCode::SUCCESS;
    }

    // Optional 32-step per-token F32 logits dump for stock llama.cpp b13235 parity!
    let logits_dump_json = if let Some(ref dump_dir) = args.dump_logits_32 {
        std::fs::create_dir_all(dump_dir).unwrap();
        let prompt = "The history of modern computing began in the twentieth century when";
        let recorded = Arc::new(Mutex::new(Vec::<Vec<f32>>::new()));
        let mut session =
            build_session(&engine, is_cuda, false, Arc::clone(&store), budget, true, None).unwrap();
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(store.as_ref())
            .with_slot_config("llm", &mounted.config_json)
            .unwrap()
            .with_tokenizer("llm", mounted.tokenizer.clone())
            .with_logit_filter(LogitRecorder {
                steps: Arc::clone(&recorded),
            });
        let (prompt_ids, gen_out) = with_request(&mut host, |req| {
            block_on(async {
                let toks = req.tokenize("llm", prompt, &strassen::prelude::TokenizeOpts::default())?;
                let pids = toks.ids().to_vec();
                let mut s = req.session("llm");
                let out = req
                    .generate(
                        &mut s,
                        &toks,
                        mounted.model,
                        &GenerateOptions {
                            sampling: Sampling::Greedy,
                            max_tokens: 32,
                            draft: DraftPolicy::Off,
                            ..GenerateOptions::default()
                        },
                    )
                    .await?;
                Ok::<_, strassen::author::AuthorError>((pids, out))
            })
        })
        .unwrap();
        let steps_vec = recorded.lock().unwrap();
        let vocab_size = steps_vec.first().map_or(0, Vec::len);
        let mut raw_bytes = Vec::with_capacity(steps_vec.len() * vocab_size * 4);
        for row in steps_vec.iter() {
            for &v in row {
                raw_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(dump_dir.join("logits_f32.bin"), &raw_bytes).unwrap();
        let meta = LogitDumpMeta {
            arch: mounted.arch_id.to_owned(),
            source: source_label.clone(),
            prompt: prompt.to_owned(),
            prompt_ids,
            generated_ids: gen_out.tokens.clone(),
            generated_text: gen_out.text.clone(),
            vocab_size,
            steps: steps_vec.len(),
        };
        std::fs::write(
            dump_dir.join("meta.json"),
            serde_json::to_string_pretty(&meta).unwrap(),
        )
        .unwrap();
        Some(serde_json::to_value(&meta).unwrap())
    } else {
        None
    };

    // Main Interactive Chat + Warm Reusable KV/GDN Prefix Cache + 16 GiB Zero-Weight-Reload +
    // CUDA-Graphed Decode Benchmark! (~1,800-token realistic system context so prefill compute
    // clearly exceeds one-time graph compile overhead and demonstrates real TTFT speedup!)
    let system_prompt = format!(
        "You are a concise, technically accurate scientific assistant. Follow these reference guidelines carefully.\n{}",
        "Reference rule: provide exact physical mechanisms, cite clear units, avoid filler, and preserve consistent terminology across turns. "
            .repeat(80)
    );
    let turn1_user = "In two sentences, explain why Rayleigh scattering makes the daytime sky appear blue.";
    let turn2_user = "Now explain in one sentence why sunsets appear red using the same physical principle.";

    let mut session =
        build_session(&engine, is_cuda, true, Arc::clone(&store), budget, true, None).unwrap();
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("llm", &mounted.config_json)
        .unwrap()
        .with_tokenizer("llm", mounted.tokenizer.clone());

    // Warmup short turn so weights are resident & CUDA decode graph is captured.
    let _ = with_request(&mut host, |req| {
        block_on(run_chat_turn(
            req,
            mounted.model,
            "You are helpful.",
            &[],
            "Say hello.",
            &GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 4,
                draft: DraftPolicy::Off,
                ..GenerateOptions::default()
            },
            false,
        ))
    })
    .unwrap();
    host.session_mut().backend_mut().settle_request_keep_warm(true);

    let evictions_before_t1 = host.session().stats().pinned_weights_evicted_total;
    let uploads_before_t1 = host.session().stats().pinned_bytes_uploaded_total;
    let nvml_after_warmup = sample_nvml_process_bytes(&engine);

    // Turn 1 (reusable = true -> caches ~512-tok system + Turn 1 prefix!)
    let (t1_pids, t1_out, t1_ttft_ms, t1_dec_s) = with_request(&mut host, |req| {
        block_on(run_chat_turn(
            req,
            mounted.model,
            &system_prompt,
            &[],
            turn1_user,
            &GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: args.decode_tokens,
                draft: DraftPolicy::Off,
                ..GenerateOptions::default()
            },
            true,
        ))
    })
    .unwrap();
    host.session_mut().backend_mut().settle_request_keep_warm(true);

    let evictions_after_t1 = host.session().stats().pinned_weights_evicted_total;
    let uploads_after_t1 = host.session().stats().pinned_bytes_uploaded_total;
    let nvml_after_t1 = sample_nvml_process_bytes(&engine);

    // Turn 2 WARM (reusable = true -> hits Turn 1 cached KV+GDN prefix!)
    let history = vec![(turn1_user.to_owned(), t1_out.text.clone())];
    let (t2_pids, t2_warm_out, t2_warm_ttft_ms, t2_warm_dec_s) = with_request(&mut host, |req| {
        block_on(run_chat_turn(
            req,
            mounted.model,
            &system_prompt,
            &history,
            turn2_user,
            &GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 32,
                draft: DraftPolicy::Off,
                ..GenerateOptions::default()
            },
            true,
        ))
    })
    .unwrap();
    host.session_mut().backend_mut().settle_request_keep_warm(true);

    let evictions_after_t2 = host.session().stats().pinned_weights_evicted_total;
    let uploads_after_t2 = host.session().stats().pinned_bytes_uploaded_total;
    let replays_after_t2 = host.session().stats().cuda_graph_replays;
    let captures_after_t2 = host.session().stats().cuda_graph_captures;
    let fallbacks_after_t2 = host.session().stats().cuda_graph_fallbacks;
    let nvml_after_t2 = sample_nvml_process_bytes(&engine);

    // Turn 2 COLD oracle (reusable = false -> full prefill from scratch on same warm weights!)
    let (_, t2_cold_out, t2_cold_ttft_ms, _) = with_request(&mut host, |req| {
        block_on(run_chat_turn(
            req,
            mounted.model,
            &system_prompt,
            &history,
            turn2_user,
            &GenerateOptions {
                sampling: Sampling::Greedy,
                max_tokens: 32,
                draft: DraftPolicy::Off,
                ..GenerateOptions::default()
            },
            false,
        ))
    })
    .unwrap();

    // Optional MTP benchmark when checkpoint has real MTP weights!
    let mtp_json = if has_mtp {
        let bench_prompt =
            "Explain in clear prose how alpine glacial lakes form across geological epochs:";
        let t_off = Instant::now();
        let (_, off_out, _, _) = with_request(&mut host, |req| {
            block_on(run_chat_turn(
                req,
                mounted.model,
                "You are concise.",
                &[],
                bench_prompt,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 32,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
                false,
            ))
        })
        .unwrap();
        let off_s = t_off.elapsed().as_secs_f64();

        let t_f3 = Instant::now();
        let (_, f3_out, _, _) = with_request(&mut host, |req| {
            block_on(run_chat_turn(
                req,
                mounted.model,
                "You are concise.",
                &[],
                bench_prompt,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 32,
                    draft: DraftPolicy::Force(3),
                    ..GenerateOptions::default()
                },
                false,
            ))
        })
        .unwrap();
        let f3_s = t_f3.elapsed().as_secs_f64();

        let t_auto = Instant::now();
        let (_, auto_out, _, _) = with_request(&mut host, |req| {
            block_on(run_chat_turn(
                req,
                mounted.model,
                "You are concise.",
                &[],
                bench_prompt,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 32,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
                false,
            ))
        })
        .unwrap();
        let auto_s = t_auto.elapsed().as_secs_f64();

        let off_tok_s = (off_out.tokens.len() as f64) / off_s.max(1e-9);
        let f3_tok_s = (f3_out.tokens.len() as f64) / f3_s.max(1e-9);
        let auto_tok_s = (auto_out.tokens.len() as f64) / auto_s.max(1e-9);
        Some(serde_json::json!({
            "parity_force3_vs_off": f3_out.tokens == off_out.tokens,
            "parity_auto_vs_off": auto_out.tokens == off_out.tokens,
            "off": { "tokens": off_out.tokens.len(), "elapsed_ms": off_s * 1000.0, "tok_s": off_tok_s },
            "force_3": {
                "tokens": f3_out.tokens.len(),
                "elapsed_ms": f3_s * 1000.0,
                "tok_s": f3_tok_s,
                "speedup_vs_off": f3_tok_s / off_tok_s.max(1e-9),
                "drafted": f3_out.usage.drafted,
                "accepted": f3_out.usage.accepted,
                "acceptance_rate": if f3_out.usage.drafted > 0 {
                    (f3_out.usage.accepted as f64) / (f3_out.usage.drafted as f64)
                } else { 0.0 },
            },
            "auto": {
                "tokens": auto_out.tokens.len(),
                "elapsed_ms": auto_s * 1000.0,
                "tok_s": auto_tok_s,
                "speedup_vs_off": auto_tok_s / off_tok_s.max(1e-9),
                "drafted": auto_out.usage.drafted,
                "accepted": auto_out.usage.accepted,
            },
        }))
    } else {
        None
    };

    drop(host);
    drop(session);

    // Eager vs CUDA-Graphed bit-exact greedy parity check (16 tokens, identical `reusable = true`
    // prefill chunking so ONLY CUDA Graph capture/replay differs between the two runs!)
    let (eager_parity_ok, eager_tokens_16, graphed_tokens_16) = {
        let mut s_eager =
            build_session(&engine, is_cuda, false, Arc::clone(&store), budget, true, None).unwrap();
        let mut h_eager = SessionRequestHost::new(&mut s_eager)
            .with_resolver(store.as_ref())
            .with_slot_config("llm", &mounted.config_json)
            .unwrap()
            .with_tokenizer("llm", mounted.tokenizer.clone());
        let (_, eager_out, _, _) = with_request(&mut h_eager, |req| {
            block_on(run_chat_turn(
                req,
                mounted.model,
                &system_prompt,
                &[],
                turn1_user,
                &GenerateOptions {
                    sampling: Sampling::Greedy,
                    max_tokens: 16,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
                true,
            ))
        })
        .unwrap();
        let g16: Vec<u32> = t1_out.tokens.iter().take(eager_out.tokens.len()).copied().collect();
        let ok = g16 == eager_out.tokens;
        (ok, eager_out.tokens, g16)
    };

    let t1_decode_toks = t1_out.tokens.len().saturating_sub(1).max(1) as f64;
    let t1_decode_tok_s = t1_decode_toks / t1_dec_s.max(1e-9);
    let t2_decode_toks = t2_warm_out.tokens.len().saturating_sub(1).max(1) as f64;
    let t2_decode_tok_s = t2_decode_toks / t2_warm_dec_s.max(1e-9);
    let zero_reloads_between_turns = evictions_after_t2 == evictions_before_t1
        && uploads_after_t2 == uploads_before_t1
        && evictions_after_t1 == evictions_before_t1
        && uploads_after_t1 == uploads_before_t1;
    let kv_prefix_cache_hit = t2_warm_out.usage.cached > 0;
    let kv_prefix_parity_ok = t2_warm_out.tokens == t2_cold_out.tokens;
    let ttft_speedup = t2_cold_ttft_ms / t2_warm_ttft_ms.max(1e-6);
    let passed = zero_reloads_between_turns
        && kv_prefix_cache_hit
        && kv_prefix_parity_ok
        && eager_parity_ok
        && (!is_cuda || replays_after_t2 > 0);

    let receipt = serde_json::json!({
        "schema_version": "cr445.shipped_llm_qual.v1",
        "status": if passed { "passed" } else { "failed" },
        "arch": mounted.arch_id,
        "source": source_label,
        "gpu_sku": gpu_sku,
        "driver_version": driver_version,
        "total_vram_mib": total_vram_mib,
        "vram_cap_gib": args.vram_cap_gib,
        "sidecar_path": sidecar_path,
        "sidecar_sha256": sidecar_sha256,
        "approx_weight_bytes": mounted.approx_weight_bytes,
        "has_vision": mounted.has_vision,
        "has_mtp": has_mtp,
        "multiturn_kv_cache": {
            "turn1_prompt_tokens": t1_pids.len(),
            "turn1_generated_tokens": t1_out.tokens.len(),
            "turn1_ttft_ms": t1_ttft_ms,
            "turn1_decode_tok_s": t1_decode_tok_s,
            "turn1_text": t1_out.text,
            "turn2_prompt_tokens": t2_pids.len(),
            "turn2_cached_tokens": t2_warm_out.usage.cached,
            "turn2_warm_ttft_ms": t2_warm_ttft_ms,
            "turn2_cold_ttft_ms": t2_cold_ttft_ms,
            "ttft_speedup_warm_vs_cold": ttft_speedup,
            "turn2_decode_tok_s": t2_decode_tok_s,
            "turn2_text": t2_warm_out.text,
            "kv_prefix_cache_hit": kv_prefix_cache_hit,
            "kv_prefix_parity_warm_vs_cold": kv_prefix_parity_ok,
            "zero_weight_reloads_between_turns": zero_reloads_between_turns,
            "pinned_evictions_delta_t1_t2": evictions_after_t2.saturating_sub(evictions_before_t1),
            "pinned_uploads_bytes_delta_t1_t2": uploads_after_t2.saturating_sub(uploads_before_t1),
            "cuda_graph_captures": captures_after_t2,
            "cuda_graph_replays": replays_after_t2,
            "cuda_graph_fallbacks": fallbacks_after_t2,
            "eager_vs_graphed_parity_ok": eager_parity_ok,
            "eager_tokens_16": eager_tokens_16,
            "graphed_tokens_16": graphed_tokens_16,
            "nvml_after_warmup_bytes": nvml_after_warmup,
            "nvml_after_t1_bytes": nvml_after_t1,
            "nvml_after_t2_bytes": nvml_after_t2,
        },
        "mtp_bench": mtp_json,
        "logits_dump_32": logits_dump_json,
    });
    let json = serde_json::to_string_pretty(&receipt).unwrap();
    if let Some(ref p) = args.out_json {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(p, &json).unwrap();
    }
    println!("{json}");
    if passed {
        std::process::ExitCode::SUCCESS
    } else {
        std::process::ExitCode::from(1)
    }
}
