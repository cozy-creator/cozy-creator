//! cr-776, from cr-526's: a language model's logits at one prompt and its answers to a few questions, greedily. Runs as an example of `crates/models/qwen-lm`.
//! harness <store folder#sha256 of an import> <out.json> <cpu|cuda> <logit steps> <tokens per answer> <questions> <GiB of the card, 0: all> <GiB of locked RAM, 0: no limit> <drafts a round, 0: none>

use std::future::IntoFuture;
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::time::Instant;

use strassen::author::facade::{LlmLogitFilter, SessionRequestHost, with_request};
use strassen::author::{AuthorResult, AuthorSession, CheckpointWeightStore, OperationId, RequestSpec};
use strassen::exec::{CudaExecBackend, LiveBackendConfig};
use strassen::prelude::*;
use strassen::llm::prelude::*;
use strassen::{Engine, HardwareBudget};
use strassen_model::author_host::build_engine_budget;
use strassen_model::native_llm::mount_cozytensors_llm_into_store;

const PROMPT: &str = "The history of modern computing began in the twentieth century when";
const QUESTIONS: [&str; 10] = [
    "Name three rivers in France.",
    "What is 347 * 29? Work it out step by step.",
    "Explain why the sky is blue to a child.",
    "Translate 'good morning, how are you?' into German and Japanese.",
    "Write a SQL query that finds the second highest salary.",
    "Which planets have rings?",
    "Write a Python class for an LRU cache with get and put in O(1).",
    "Tell me about the history of paper.",
    "Is 1009 a prime number? Give a reason.",
    "Write a haiku about rain, then say what a haiku is.",
];

struct Recorder(Arc<Mutex<Vec<u8>>>);

impl LlmLogitFilter for Recorder {
    fn mask_logits(&mut self, logits: &mut [f32]) -> AuthorResult<()> {
        self.0.lock().unwrap().extend(logits.iter().flat_map(|v| v.to_le_bytes()));
        Ok(())
    }
    fn commit_token(&mut self, _: u32) -> AuthorResult<()> {
        Ok(())
    }
}

struct Unpark(std::thread::Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: IntoFuture>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut future = pin!(future.into_future());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut Context::from_waker(&waker)) {
            return value;
        }
        std::thread::park();
    }
}

fn greedy(max_tokens: u32, drafts: u32) -> GenerateOptions {
    let draft = if drafts == 0 { DraftPolicy::Off } else { DraftPolicy::Force(drafts as _) };
    GenerateOptions { sampling: Sampling::Greedy, max_tokens, draft, ..GenerateOptions::default() }
}

fn session(engine: &Arc<Engine>, cuda: bool, weights: &Arc<CheckpointWeightStore>, cap: Option<u64>) -> AuthorSession {
    let budget = match cuda {
        true => build_engine_budget(engine, cap, 1).expect("the GPU's memory"),
        false => HardwareBudget { usable_vram_bytes: 12 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 },
    };
    let mut config = LiveBackendConfig { enable_cuda_graphs: true, ..LiveBackendConfig::default() };
    let mut backend = match cuda {
        true => {
            config.oom_limit_bytes = budget.vram_cap_bytes;
            CudaExecBackend::with_config_cuda(Arc::clone(engine), config).unwrap()
        }
        false => CudaExecBackend::with_config(Arc::clone(engine), config),
    };
    backend.set_retain_pinned_within_budget(true);
    let mut session = AuthorSession::with_backend(backend, RequestSpec::new(1, OperationId::new("qwen-lm", "cr776"), budget));
    session.rebind_weights(Arc::clone(weights));
    session
}

#[cfg(feature = "cuda")]
fn cuda(cap: Option<u64>) -> Arc<Engine> {
    Engine::cuda(strassen::engine::EngineConfig::default().with_optional_vram_budget_bytes(cap)).unwrap()
}
#[cfg(not(feature = "cuda"))]
fn cuda(_: Option<u64>) -> Arc<Engine> {
    panic!("built without --features cuda")
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [source, out, on, steps, tokens, questions, card, ram, drafts] = &args[..] else {
        panic!("harness <store folder#sha256> <out.json> <cpu|cuda> <logit steps> <tokens per answer> <questions> <GiB of the card> <GiB of locked RAM> <drafts>")
    };
    let on_cuda = on == "cuda";
    let gib = |text: &str| Some((text.parse::<f64>().unwrap() * f64::from(1 << 30)) as u64).filter(|bytes| *bytes > 0);
    let (cap, drafts) = (gib(card), drafts.parse::<u32>().unwrap());
    if let Some(bytes) = gib(ram) {
        varena::global_pinned_host_budget().set_limit_bytes(bytes as usize);
    }
    qwen_lm::register_global_architectures();
    let engine = if on_cuda { cuda(cap) } else { Engine::cpu(strassen::SmArch::Sm120) };
    let weights = Arc::new(CheckpointWeightStore::new());
    let (store, digest) = source.split_once('#').expect("store folder#sha256");
    let store = tensorfs::store::ReadOnlyStore::open(store).unwrap();
    let ck = Arc::new(store.checkpoint_by_digest(digest).unwrap());
    let mounted = mount_cozytensors_llm_into_store(&weights, "llm", &ck, None, false);
    let mounted = mounted.unwrap_or_else(|e| {
        println!("refused: {e}");
        std::process::exit(3)
    });

    let recorded = Arc::new(Mutex::new(Vec::new()));
    let mut first = session(&engine, on_cuda, &weights, cap);
    let mut host = SessionRequestHost::new(&mut first)
        .with_resolver(weights.as_ref())
        .with_slot_config("llm", &mounted.config_json)
        .unwrap()
        .with_tokenizer("llm", mounted.tokenizer.clone())
        .with_logit_filter(Recorder(Arc::clone(&recorded)));
    let started = Instant::now();
    let (prompt_ids, said) = with_request(&mut host, |req| {
        block_on(async {
            let prompt = req.tokenize("llm", PROMPT, &TokenizeOpts::default())?;
            let mut s = req.session("llm");
            let said = req.generate(&mut s, &prompt, mounted.model, &greedy(steps.parse().unwrap(), 0)).await?;
            Ok::<_, strassen::author::AuthorError>((prompt.ids().to_vec(), said))
        })
    })
    .unwrap();
    drop(host);
    drop(first);
    std::fs::write(format!("{out}.logits"), &*recorded.lock().unwrap()).unwrap();
    println!("{PROMPT}{} [{:.0} s]", said.text, started.elapsed().as_secs_f64());

    let mut rest = session(&engine, on_cuda, &weights, cap);
    let mut host = SessionRequestHost::new(&mut rest)
        .with_resolver(weights.as_ref())
        .with_slot_config("llm", &mounted.config_json)
        .unwrap()
        .with_tokenizer("llm", mounted.tokenizer.clone());
    let mut answers = Vec::new();
    for question in &QUESTIONS[..questions.parse().unwrap()] {
        let started = Instant::now();
        let (ids, said) = with_request(&mut host, |req| {
            block_on(async {
                let user = [UserPart::Text(question)];
                let turns = [Turn::User(&user)];
                let chat = Chat { turns: &turns, generation_prompt: true, reasoning: Reasoning::Off, tools: None };
                let prompt = req.template("llm", mounted.model, &chat)?;
                let mut s = req.session("llm");
                let said = req.generate(&mut s, &prompt, mounted.model, &greedy(tokens.parse().unwrap(), drafts)).await?;
                Ok::<_, strassen::author::AuthorError>((prompt.ids().to_vec(), said))
            })
        })
        .unwrap();
        host.session_mut().backend_mut().settle_request_keep_warm(true);
        let seconds = started.elapsed().as_secs_f64();
        println!("\nQ: {question}\nA: {} [{} tokens, {seconds:.2} s]", said.text, said.tokens.len());
        answers.push(serde_json::json!({
            "question": question, "prompt_ids": ids, "ids": said.tokens, "text": said.text, "seconds": seconds,
            "drafted": said.usage.drafted, "kept": said.usage.accepted, "experts": format!("{:?}", host.session().expert_slots("llm")),
        }));
    }
    let doc = serde_json::json!({
        "source": source, "prompt": PROMPT, "prompt_ids": prompt_ids, "ids": said.tokens, "text": said.text, "answers": answers,
    });
    std::fs::write(out, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
}
