//! On the check branch only: the Flagship's text and single steps on a card, beside the maker's kept ones, through Cozy's own session.
//! film_check words <store> <local/name> <prompt.json=kept.safetensors>...
//! film_check steps <store> <local/name> <film folder>...: inputs.safetensors and the maker's step_*.safetensors. ROOM_MIB.
use std::collections::BTreeMap;
use std::future::{Future, IntoFuture};
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::time::Instant;

use magi_2::model::{Branch, transformer};
use magi_2::{TransformerConfig, config::Make, positions::Rows};
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::net::WeightResolver;
use strassen::author::{AuthorSession, CheckpointWeightStore, OperationId, RequestSpec};
use strassen::engine::EngineConfig;
use strassen::exec::graph::{OpGraph, ValId};
use strassen::exec::{CudaExecBackend, ExecInput, ExecOutputBinding, LiveBackendConfig};
use strassen::prelude::*;
use strassen::{Engine, HardwareBudget};
use strassen_model::native_llm::mount_cozytensors_llm_into_store;

type Held = BTreeMap<String, (Vec<usize>, Vec<u8>)>;

fn read(path: &std::path::Path) -> Held {
    let all = std::fs::read(path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let n = u64::from_le_bytes(all[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(&all[8..8 + n]).unwrap();
    let part = |v: &serde_json::Value| -> Vec<usize> { v.as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect() };
    head.as_object().unwrap().iter().filter(|(k, _)| *k != "__metadata__").map(|(k, v)| {
        assert_eq!(v["dtype"], "F32", "{k}");
        let at = part(&v["data_offsets"]);
        (k.clone(), (part(&v["shape"]), all[8 + n + at[0]..8 + n + at[1]].to_vec()))
    }).collect()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn rows_of(x: &[f32], channels: usize) -> Vec<f32> {
    let n = x.len() / channels;
    (0..n).flat_map(|i| (0..channels).map(move |c| x[c * n + i])).collect()
}

/// The step's graph from inputs of these rows.
fn step(c: &TransformerConfig, weights: &dyn WeightResolver, clips: &[Rows]) -> (OpGraph, Vec<[HostTensor; 2]>) {
    let f32s = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::F32);
    let mut inputs = vec![("picture's noise".to_owned(), f32s(&[1])), ("sound's noise".to_owned(), f32s(&[1]))];
    let mut tables = Vec::new();
    for (i, rows) in clips.iter().enumerate() {
        for (what, count, channels) in [("video", rows.by_kind()[0], c.channels[0]), ("audio", rows.sound, c.channels[1]), ("text", rows.text, c.channels[2])] {
            inputs.push((format!("{i}.{what}"), f32s(&[1, count, channels])));
        }
        let turns = if c.make == Make::Flagship { rows.flagship_turns(12.5, c.width / c.heads()) } else { rows.turns(c.width / c.heads()) }.unwrap();
        for (what, table) in ["cos", "sin"].into_iter().zip(&turns) {
            inputs.push((format!("{i}.{what}"), table.desc().clone()));
        }
        tables.push(turns);
    }
    let named: Vec<(&str, TensorDesc)> = inputs.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();
    let graph = Ops::record_multi(&named, weights, |ops, v| {
        let branches: Vec<Branch<'_>> = clips.iter().enumerate().map(|(i, rows)| { let v = &v[2 + 5 * i..]; Branch { given: [v[0], v[1], v[2]], turns: [v[3], v[4]], rows: *rows } }).collect();
        let heads = Attn { approx: Approx::Int8Dense, ..Attn::new(c.heads(), c.kv_heads, c.head_dim) };
        Ok(transformer(ops, c, &branches, [v[0], v[1]], |b, q, kv, sinks| b.attention_with_sinks(q, kv, sinks, &heads))?.into_iter().flatten().collect())
    }).unwrap();
    (graph, tables)
}

fn distance(ours: &[f32], theirs: &[f32]) -> f64 {
    let (off, all) = ours.iter().zip(theirs).fold((0.0, 0.0), |(off, all), (a, b)| (off + f64::from(a - b).powi(2), all + f64::from(*b).powi(2)));
    (off / all).sqrt() * 100.0
}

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
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).with_writer(std::io::stderr).init();
    let args: Vec<String> = std::env::args().collect();
    qwen_lm::register_global_architectures();
    let store = tensorfs::store::ReadOnlyStore::open(&args[2]).unwrap();
    let header = store.get_ref(&args[3]).unwrap().expect("no model of that name").checkpoints.last().expect("no checkpoint").clone();
    let checkpoint = Arc::new(store.at_checkpoint(&header).or_else(|_| store.checkpoint(&header)).unwrap());
    let engine = Engine::cuda(EngineConfig::default()).expect("a card with its kernels");
    let room = std::env::var("ROOM_MIB").ok().and_then(|n| n.parse::<u64>().ok()).unwrap_or(30_574) << 20;
    let budget = || HardwareBudget { usable_vram_bytes: room, vram_cap_bytes: Some(room), steps: 16 };
    if args[1] == "words" {
        let weights = Arc::new(CheckpointWeightStore::new());
        let mounted = mount_cozytensors_llm_into_store(&weights, "text_encoder", &checkpoint, None, true).unwrap();
        for pair in &args[4..] {
            let (prompt, kept) = pair.split_once('=').unwrap();
            let config = LiveBackendConfig { oom_limit_bytes: Some(room), ..LiveBackendConfig::default() };
            let mut session = AuthorSession::with_backend(CudaExecBackend::with_config_cuda(Arc::clone(&engine), config).unwrap(), RequestSpec::new(1, OperationId::new("magi-2", "words"), budget()));
            session.rebind_weights(Arc::clone(&weights));
            let mut host = SessionRequestHost::new(&mut session).with_resolver(weights.as_ref()).with_slot_config_json("text_encoder", mounted.config_json.clone()).with_tokenizer("text_encoder", mounted.tokenizer.clone());
            let text = std::fs::read_to_string(prompt).unwrap();
            let began = Instant::now();
            let ours = with_request(&mut host, |req| block_on(async { let words = magi_2::words(req, &text).await?; req.readback(&words).await?.to_f32() })).unwrap();
            let held = read(std::path::Path::new(kept));
            let theirs = floats(&held["prompt_embeds"].1);
            assert_eq!(ours.len(), theirs.len(), "another number of words");
            let width = held["prompt_embeds"].0[1];
            let mut each: Vec<f64> = ours.chunks_exact(width).zip(theirs.chunks_exact(width)).map(|(a, b)| distance(a, b)).collect();
            each.sort_by(f64::total_cmp);
            println!("WORDS {prompt}: {} words in {:.1} s, {:.2} % from the maker's 16 bits, the middle word {:.2} %, the worst {:.2} %", each.len(), began.elapsed().as_secs_f32(), distance(&ours, &theirs), each[each.len() / 2], each[each.len() - 1]);
        }
        return;
    }
    let c: TransformerConfig = serde_json::from_value(serde_json::to_value(&checkpoint.component("transformer").unwrap().config).unwrap()).unwrap();
    let weights = Arc::new(CheckpointWeightStore::from_checkpoint("model", checkpoint, "transformer").unwrap());
    let mut session = AuthorSession::new(Arc::clone(&engine), RequestSpec::new(1, OperationId::new("magi-2", "step"), budget()));
    session.rebind_weights(weights.clone());
    for film in args[4..].iter().map(std::path::Path::new) {
        let text = read(&film.join("inputs.safetensors"));
        let mut steps: Vec<_> = std::fs::read_dir(film).unwrap().map(|f| f.unwrap().path()).filter(|f| f.file_name().unwrap().to_str().unwrap().starts_with("step_")).collect();
        steps.sort();
        for path in &steps {
            let given = read(path);
            let shape = &given["video_latent"].0;
            let clips = [Rows { picture: [shape[1], shape[2], shape[3]], sound: given["audio_latent"].0[0], text: text["prompt_embeds"].0[0] }];
            let (graph, tables) = step(&c, weights.as_ref(), &clips);
            let time = &given["time"].1;
            let mut feed = vec![time[..4].to_vec(), time[4..8].to_vec(), bytes(&rows_of(&floats(&given["video_latent"].1), c.channels[0])), given["audio_latent"].1.clone(), text["prompt_embeds"].1.clone()];
            feed.extend(tables[0].iter().map(|table| table.bytes().to_vec()));
            let inputs: BTreeMap<ValId, ExecInput<'_>> = graph.inputs.iter().copied().zip(feed.iter().map(|x| ExecInput::Host(x))).collect();
            let outputs: BTreeMap<ValId, ExecOutputBinding> = graph.outputs.iter().map(|&output| (output, ExecOutputBinding::Host)).collect();
            let began = Instant::now();
            let (out, _) = session.execute_graph_with_bindings(&graph, &inputs, &outputs).unwrap();
            let of = |i: usize, name: &str| { let theirs = floats(&given[name].1); distance(&floats(&out.host_outputs[&graph.outputs[i]]), &if i == 0 { rows_of(&theirs, c.channels[0]) } else { theirs }) };
            println!("STEP {} {}: {} rows in {:.1} s, picture {:.2} %, sound {:.2} % from the maker's", film.display(), path.file_stem().unwrap().to_str().unwrap(), clips[0].total(), began.elapsed().as_secs_f32(), of(0, "cond_video"), of(1, "cond_audio"));
        }
    }
}
