//! FIRST=n: only so many characters of each, to a whole word. ROOM_GIB.
//! CARD: on a card. BLOCKS: <n>-blocks.f32 too, [blocks, words, width], eight blocks a reading.
//! On the check branch only: words <store> <local/name> <out> <prompt file>...: what the package would read, on the processor. Writes <out>/<n>.f32 [words, width]; 0 is what isn't wanted.
use std::future::{Future, IntoFuture};
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use magi_2::{caption, generate};
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{AuthorSession, CheckpointWeightStore, OperationId, RequestSpec};
use strassen::prelude::*;
#[cfg(feature = "cuda")]
use strassen::{engine::EngineConfig, exec::{CudaExecBackend, LiveBackendConfig}};
use strassen::{Engine, HardwareBudget, SmArch};
use strassen_model::native_llm::mount_cozytensors_llm_into_store;

fn block_on<F: IntoFuture>(future: F) -> F::Output {
    let mut future = pin!(future.into_future());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            return value;
        }
        std::thread::yield_now();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    qwen_lm::register_global_architectures();
    let store = tensorfs::store::ReadOnlyStore::open(&args[1]).unwrap();
    let header = store.get_ref(&args[2]).unwrap().expect("no model of that name").checkpoints.last().expect("no checkpoint").clone();
    let checkpoint = Arc::new(store.at_checkpoint(&header).or_else(|_| store.checkpoint(&header)).unwrap());
    let weights = Arc::new(CheckpointWeightStore::new());
    let mounted = mount_cozytensors_llm_into_store(&weights, "text_encoder", &checkpoint, None, true).unwrap();
    let after = mounted.declared_layers as u32 - 3;
    println!("{} layers, {} kept, read after block {after}, width {}", mounted.declared_layers, mounted.retained_layers, mounted.hidden_size);
    let asked = std::iter::once(generate::NOT_WANTED.trim().to_owned()).chain(args[4..].iter().map(|f| caption::compact(std::fs::read_to_string(f).unwrap().trim())));
    let of = |name: &str| std::env::var(name).ok().and_then(|n| n.parse::<u64>().ok());
    #[cfg(feature = "cuda")]
    let engine = std::env::var_os("CARD").map(|_| Engine::cuda(EngineConfig::default()).expect("a card with its kernels"));
    let bytes = |x: &[f32]| x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    for (n, text) in asked.enumerate() {
        let text = of("FIRST").map_or(text.clone(), |n| text.split_inclusive(' ').scan(0, |at, word| { *at += word.len() as u64; (*at <= n).then_some(word) }).collect::<String>().trim_end().to_owned());
        std::fs::write(format!("{}/{n}.txt", args[3]), &text).unwrap();
        let spec = |budget| RequestSpec::new(1, OperationId::new("magi-2", "words"), budget);
        #[cfg(feature = "cuda")]
        let mut session = match &engine {
            Some(engine) => {
                let budget = strassen_model::author_host::build_engine_budget(engine, None, 1).unwrap();
                let config = LiveBackendConfig { oom_limit_bytes: budget.vram_cap_bytes, ..LiveBackendConfig::default() };
                AuthorSession::with_backend(CudaExecBackend::with_config_cuda(Arc::clone(engine), config).unwrap(), spec(budget))
            }
            None => AuthorSession::new(Engine::cpu(SmArch::Sm120), spec(HardwareBudget { usable_vram_bytes: of("ROOM_GIB").unwrap_or(40) << 30, vram_cap_bytes: None, steps: 1 })),
        };
        #[cfg(not(feature = "cuda"))]
        let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec(HardwareBudget { usable_vram_bytes: of("ROOM_GIB").unwrap_or(40) << 30, vram_cap_bytes: None, steps: 1 }));
        session.rebind_weights(Arc::clone(&weights));
        let mut host = SessionRequestHost::new(&mut session).with_resolver(weights.as_ref()).with_slot_config_json("text_encoder", mounted.config_json.clone()).with_tokenizer("text_encoder", mounted.tokenizer.clone());
        let began = std::time::Instant::now();
        let read = with_request(&mut host, |req| block_on(generate::words(req, &text, &[after]))).unwrap();
        println!("OURS {n}: {} words, {:.0} s", read.len() / mounted.hidden_size, began.elapsed().as_secs_f32());
        std::fs::write(format!("{}/{n}.f32", args[3]), bytes(&read)).unwrap();
        if std::env::var_os("BLOCKS").is_some() {
            let mut all = Vec::new();
            for some in (0..=after).collect::<Vec<_>>().chunks(8) {
                all.extend(with_request(&mut host, |req| block_on(generate::words(req, &text, some))).unwrap());
            }
            std::fs::write(format!("{}/{n}-blocks.f32", args[3]), bytes(&all)).unwrap();
        }
    }
}
