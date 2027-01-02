//! On the check branch only: one step of the real Preview on a card, beside the maker's own code.
//! real <store> <local/name> <film>...: each film is a folder with inputs.safetensors and step_*.safetensors of the maker's. STEADY=n: so many runs of the first step, for its time.
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use magi_2::model::{Branch, transformer};
use magi_2::{TransformerConfig, positions::Rows};
use strassen::author::CheckpointWeightStore;
use strassen::author::pipeline::compile_plan_for;
use strassen::engine::EngineConfig;
use strassen::exec::{LiveBackendConfig, LiveExecBackend};
use strassen::prelude::*;
use strassen::{Engine, HardwareBudget};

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

/// `[channels, frames, lines, columns]` as rows.
fn rows_of(x: &[f32], channels: usize) -> Vec<f32> {
    let n = x.len() / channels;
    (0..n).flat_map(|i| (0..channels).map(move |c| x[c * n + i])).collect()
}

fn main() {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).with_writer(std::io::stderr).init();
    let args: Vec<String> = std::env::args().collect();
    let store = tensorfs::store::ReadOnlyStore::open(&args[1]).unwrap();
    let model = store.get_ref(&args[2]).unwrap().expect("no model of that name");
    let header = model.checkpoints.last().expect("no checkpoint").clone();
    let checkpoint = Arc::new(store.at_checkpoint(&header).or_else(|_| store.checkpoint(&header)).unwrap());
    let c: TransformerConfig = serde_json::from_value(serde_json::to_value(&checkpoint.component("transformer").unwrap().config).unwrap()).unwrap();
    println!("REAL {c:?}");
    let weights = Arc::new(CheckpointWeightStore::from_checkpoint("model", checkpoint, "transformer").unwrap());
    let engine = Engine::cuda(EngineConfig::default()).expect("a card with its kernels");
    // ROOM_GIB: how much of the card the plan may take.
    let room = std::env::var("ROOM_GIB").ok().and_then(|n| n.parse::<u64>().ok()).unwrap_or(27) << 30;
    let budget = HardwareBudget { usable_vram_bytes: room, vram_cap_bytes: Some(room), steps: 100 };
    let f32s = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::F32);
    for film in &args[3..] {
        let film = std::path::Path::new(film);
        let text = read(&film.join("inputs.safetensors"));
        let mut steps: Vec<_> = std::fs::read_dir(film).unwrap().map(|f| f.unwrap().path()).filter(|f| f.file_name().unwrap().to_str().unwrap().starts_with("step_")).collect();
        steps.sort();
        for (at, path) in steps.iter().enumerate() {
            let given = read(path);
            let shape = &given["video_latent"].0;
            let mut inputs = vec![("noise".to_owned(), f32s(&[1]))];
            let mut feed = vec![given["time"].1[..4].to_vec()];
            let mut clips = Vec::new();
            for name in ["prompt_embeds", "null_prompt_embeds"] {
                let rows = Rows { picture: [shape[1], shape[2], shape[3]], sound: given["audio_latent"].0[0], text: text[name].0[0] };
                let [cos, sin] = rows.turns(c.head_dim).unwrap();
                for (what, count, channels, x) in [
                    ("video", rows.by_kind()[0], c.channels[0], bytes(&rows_of(&floats(&given["video_latent"].1), c.channels[0]))),
                    ("audio", rows.sound, c.channels[1], given["audio_latent"].1.clone()),
                    ("text", rows.text, c.channels[2], text[name].1.clone()),
                ] {
                    inputs.push((format!("{name}.{what}"), f32s(&[1, count, channels])));
                    feed.push(x);
                }
                for (what, table) in [("cos", cos), ("sin", sin)] {
                    inputs.push((format!("{name}.{what}"), table.desc().clone()));
                    feed.push(table.bytes().to_vec());
                }
                clips.push(rows);
            }
            let named: Vec<(&str, TensorDesc)> = inputs.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();
            // SPARSE=<tau>,...: also with sparse attention in the layers with experts.
            let taus = std::env::var("SPARSE").unwrap_or_default();
            let sparse = taus.split(',').filter_map(|t| t.parse::<f32>().ok()).map(|tau| (format!("8 bits, sparse at {tau}"), Approx::Int8Dense, Some(tau)));
            for (way, approx, tau) in [("8 bits".to_owned(), Approx::Int8Dense, None), ("16 bits".to_owned(), Approx::Exact, None)].into_iter().chain(sparse) {
                // The path for 16 bits is the slow one for any mask: minutes a step.
                if way == "16 bits" && std::env::var_os("HALF").is_none() {
                    continue;
                }
                let graph = Ops::record_multi(&named, weights.as_ref(), |ops, v| {
                    let branches: Vec<Branch<'_>> = clips.iter().enumerate().map(|(i, rows)| {
                        let v = &v[1 + 5 * i..];
                        Branch { given: [v[0], v[1], v[2]], turns: [v[3], v[4]], rows: *rows }
                    }).collect();
                    let heads = Attn { approx, ..Attn::new(c.heads(), c.kv_heads, c.head_dim) };
                    // Each layer asks once for each branch, in order.
                    let asked = std::cell::Cell::new(0);
                    let made = transformer(ops, &c, &branches, v[0], |b, q, (k, v), sinks| {
                        let (layer, rows) = (asked.get() / branches.len(), branches[asked.get() % branches.len()].rows);
                        asked.set(asked.get() + 1);
                        let Some(tau) = tau.filter(|_| c.has_experts(layer)) else { return b.attention_with_sinks(q, (k, v), sinks, &heads) };
                        // Sound and words first: everybody looks at them, and they at everything.
                        let (pictures, others) = (rows.by_kind()[0], rows.total() - rows.by_kind()[0]);
                        let turned = |x| b.concat(&[b.slice(x, 1, pictures, others)?, b.slice(x, 1, 0, pictures)?], 1);
                        let heads = Attn { approx: Approx::sol_block_sparse(others, tau), ..heads };
                        let made = b.attention(turned(q)?, &[(turned(k)?, turned(v)?)], &heads)?;
                        let made = b.reshape(made, [1, rows.total(), c.heads(), c.head_dim])?;
                        b.concat(&[b.slice(made, 1, others, pictures)?, b.slice(made, 1, 0, others)?], 1)
                    })?;
                    Ok(made.into_iter().flatten().collect())
                }).unwrap();
                let mut be = LiveExecBackend::with_config(Arc::clone(&engine), LiveBackendConfig { enable_cuda_graphs: std::env::var_os("GRAPHS").is_some(), ..LiveBackendConfig::default() });
                be.bind_weight_source(weights.clone());
                let plan = match compile_plan_for(&graph, &be, &budget).and_then(|ladder| ladder.primary().cloned()) {
                    Ok(plan) => plan,
                    Err(e) => {
                        println!("REAL {film:?} {way}: NO PLAN {e:?}");
                        continue;
                    }
                };
                println!("REAL plan {way}: {:?}, peak {:.2} GiB", plan.residency_mode, plan.peak_total_vram_bytes as f64 / f64::from(1 << 30));
                let fed: BTreeMap<_, _> = graph.inputs.iter().copied().zip(feed.iter().cloned()).collect();
                let runs = if at == 0 { std::env::var("STEADY").ok().and_then(|n| n.parse().ok()).unwrap_or(1) } else { 1 };
                let mut out = None;
                for run in 0..runs {
                    let begun = Instant::now();
                    match be.execute_plan_with_graph_capture(&graph, &plan, &fed) {
                        Ok(made) => out = Some(made.outputs),
                        Err(e) => println!("REAL {way}: FAILED {e:?}"),
                    }
                    println!("REAL run {run}, {way}: {:.2} s", begun.elapsed().as_secs_f64());
                    if run == 0 {
                        strassen::exec::cuda_backend::op_clock::take();
                    }
                }
                let Some(out) = out else { continue };
                // OPS=1: what each operation took, over all runs.
                let mut ops: Vec<_> = strassen::exec::cuda_backend::op_clock::take().into_iter().collect();
                ops.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
                println!("OPS {way}: {:.0} ms in all", ops.iter().map(|op| op.1.1).sum::<f64>());
                for (what, (times, ms)) in ops.iter().take(90) {
                    println!("OPS {ms:9.1} ms {times:6} x {:8.3}  {what}", ms / f64::from(*times));
                }
                if let Some(dir) = std::env::var_os("OUT") {
                    for (i, name) in ["picture", "sound", "picture-without", "sound-without"].iter().enumerate() {
                        let name = format!("{}-{}-{name}.f32", film.file_name().unwrap().to_str().unwrap(), path.file_stem().unwrap().to_str().unwrap());
                        std::fs::write(std::path::Path::new(&dir).join(name), &out[&graph.outputs[i]]).unwrap();
                    }
                }
                let mut line = format!("REAL {} {}, attention in {way}:", film.file_name().unwrap().to_str().unwrap(), path.file_stem().unwrap().to_str().unwrap());
                for (i, name) in ["cond_video", "cond_audio", "uncond_video", "uncond_audio"].iter().enumerate() {
                    let ours = floats(&out[&graph.outputs[i]]);
                    let theirs = floats(&given[*name].1);
                    let theirs = if name.ends_with("video") { rows_of(&theirs, c.channels[0]) } else { theirs };
                    let off = (ours.iter().zip(&theirs).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / theirs.iter().map(|b| b * b).sum::<f32>()).sqrt() * 100.0;
                    line += &format!(" {name} {off:.2} %");
                }
                println!("{line}");
            }
        }
    }
}
