//! On the check branch only: single steps of the Flagship beside the original's own code.
//! flagship <store> <local/name> <film>...: each film is a folder with inputs.safetensors and step_*.safetensors of the original's; truth.safetensors, if there, is the same in 32 bits.
//! CARD: on a card, else on the processor. STEADY=n: so many runs of the first step. ROOM_GIB. FPS, 12.5 if not said. GRAPHS. SPARSE=<tau>.
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use magi_2::model::{Branch, transformer};
use magi_2::{TransformerConfig, positions::Rows};
use strassen::author::CheckpointWeightStore;
use strassen::author::pipeline::compile_plan_for;
#[cfg(feature = "cuda")]
use strassen::engine::EngineConfig;
use strassen::exec::kernels::ExecTarget;
use strassen::exec::planner::compile_plan_ladder;
use strassen::exec::{LiveBackendConfig, LiveExecBackend, execute_plan};
use strassen::prelude::*;
use strassen::{Engine, HardwareBudget, SmArch};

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

fn of(name: &str) -> Option<f64> {
    std::env::var(name).ok()?.parse().ok()
}

fn main() {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).with_writer(std::io::stderr).init();
    let args: Vec<String> = std::env::args().collect();
    let store = tensorfs::store::ReadOnlyStore::open(&args[1]).unwrap();
    let header = store.get_ref(&args[2]).unwrap().expect("no model of that name").checkpoints.last().expect("no checkpoint").clone();
    let checkpoint = Arc::new(store.at_checkpoint(&header).or_else(|_| store.checkpoint(&header)).unwrap());
    let names: Vec<String> = checkpoint.components().iter().map(|c| c.name.clone()).collect();
    let name = names.iter().find(|n| *n == "transformer").unwrap_or(&names[0]).clone();
    let c: TransformerConfig = serde_json::from_value(serde_json::to_value(&checkpoint.component(&name).unwrap().config).unwrap()).unwrap();
    println!("FLAGSHIP {name}: {c:?}");
    let weights = Arc::new(CheckpointWeightStore::from_checkpoint("model", checkpoint, &name).unwrap());
    let card = std::env::var_os("CARD").is_some();
    #[cfg(feature = "cuda")]
    let engine = if card { Engine::cuda(EngineConfig::default()).expect("a card with its kernels") } else { Engine::cpu(SmArch::Sm120) };
    #[cfg(not(feature = "cuda"))]
    let engine = Engine::cpu(SmArch::Sm120);
    let room = (of("ROOM_GIB").unwrap_or(27.0) as u64) << 30;
    let budget = HardwareBudget { usable_vram_bytes: room, vram_cap_bytes: Some(room), steps: 16 };
    let f32s = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::F32);
    for film in args[3..].iter().map(std::path::Path::new) {
        let text = read(&film.join("inputs.safetensors"));
        let mut steps: Vec<_> = std::fs::read_dir(film).unwrap().map(|f| f.unwrap().path()).filter(|f| f.file_name().unwrap().to_str().unwrap().contains("step_")).collect();
        steps.sort();
        for (at, path) in steps.iter().enumerate() {
            let given = read(path);
            let shape = &given["video_latent"].0;
            let rows = Rows { picture: [shape[1], shape[2], shape[3]], sound: given["audio_latent"].0[0], text: text["prompt_embeds"].0[0] };
            let [cos, sin] = rows.flagship_turns(of("FPS").unwrap_or(12.5) as f32, c.width / c.heads()).unwrap();
            let inputs = [
                ("picture's noise", f32s(&[1]), given["time"].1[..4].to_vec()),
                ("sound's noise", f32s(&[1]), given["time"].1[4..8].to_vec()),
                ("video", f32s(&[1, rows.by_kind()[0], c.channels[0]]), bytes(&rows_of(&floats(&given["video_latent"].1), c.channels[0]))),
                ("audio", f32s(&[1, rows.sound, c.channels[1]]), given["audio_latent"].1.clone()),
                ("text", f32s(&[1, rows.text, c.channels[2]]), text["prompt_embeds"].1.clone()),
                ("cos", cos.desc().clone(), cos.bytes().to_vec()),
                ("sin", sin.desc().clone(), sin.bytes().to_vec()),
            ];
            let named: Vec<(&str, TensorDesc)> = inputs.iter().map(|(n, d, _)| (*n, d.clone())).collect();
            let names = std::cell::RefCell::new(Vec::new());
            // DUMP=<file>: what each layer's parts are. BESIDE=<file>: beside those of another run.
            let (dump, beside) = (std::env::var("DUMP").ok(), std::env::var("BESIDE").ok());
            let look = film.join("../inside-truth.safetensors").exists() || dump.is_some() || beside.is_some();
            let truth_there = film.join("../inside-truth.safetensors").exists();
            let graph = Ops::record_multi(&named, weights.as_ref(), |ops, v| {
                let inside = std::cell::RefCell::new(Vec::new());
                let asked = std::cell::Cell::new(0);
                let tau = of("SPARSE").map(|tau| tau as f32);
                let heads = Attn { approx: if card && std::env::var_os("EXACT").is_none() { Approx::Int8Dense } else { Approx::Exact }, ..Attn::new(c.heads(), c.kv_heads, c.head_dim) };
                let branch = Branch { given: [v[2], v[3], v[4]], turns: [v[5], v[6]], rows };
                let made = transformer(ops, &c, &[branch], [v[0], v[1]], |b, q, (k, v), sinks| {
                    let layer = asked.get();
                    asked.set(layer + 1);
                    let Some(tau) = tau.filter(|_| c.has_experts(layer)) else { return b.attention_with_sinks(q, (k, v), sinks, &heads) };
                    // Sound and words first. Eight times one query head of each group, so that each has its own keys.
                    let (pictures, all, group) = (rows.by_kind()[0], rows.total(), c.heads() / c.kv_heads);
                    let turned = |x| b.concat(&[b.slice(x, 1, pictures, all - pictures)?, b.slice(x, 1, 0, pictures)?], 1);
                    let (k, v) = (turned(k)?, turned(v)?);
                    let q = b.permute(b.reshape(turned(q)?, [all, c.kv_heads, group, c.head_dim])?, &[0, 2, 1, 3])?;
                    let q = b.reshape(q, [1, all, group, c.kv_heads * c.head_dim])?;
                    let each = Attn { approx: Approx::sol_block_sparse(all - pictures, tau), ..Attn::new(c.kv_heads, c.kv_heads, c.head_dim) };
                    let made = (0..group).map(|i| {
                        let q = b.reshape(b.slice(q, 2, i, 1)?, [1, all, c.kv_heads, c.head_dim])?;
                        b.reshape(b.attention(q, &[(k, v)], &each)?, [1, all, 1, c.kv_heads * c.head_dim])
                    });
                    let made = b.reshape(b.concat(&made.collect::<Result<Vec<_>>>()?, 2)?, [all, group, c.kv_heads, c.head_dim])?;
                    let made = b.reshape(b.permute(made, &[0, 2, 1, 3])?, [1, all, c.heads(), c.head_dim])?;
                    b.concat(&[b.slice(made, 1, all - pictures, pictures)?, b.slice(made, 1, 0, all - pictures)?], 1)
                }, &inside)?;
                let mut out: Vec<_> = made.into_iter().flatten().collect();
                for (name, x) in inside.borrow_mut().drain(..).filter(|_| look) {
                    names.borrow_mut().push(name);
                    out.push(ops.cast(x, DType::F32)?);
                }
                Ok(out)
            }).unwrap();
            let fed: BTreeMap<_, _> = graph.inputs.iter().copied().zip(inputs.iter().map(|(_, _, x)| x.clone())).collect();
            let mut be = LiveExecBackend::with_config(Arc::clone(&engine), LiveBackendConfig { enable_cuda_graphs: std::env::var_os("GRAPHS").is_some(), ..LiveBackendConfig::default() });
            be.bind_weight_source(weights.clone());
            let out = if card {
                let plan = compile_plan_for(&graph, &be, &budget).and_then(|ladder| ladder.primary().cloned()).unwrap();
                println!("FLAGSHIP plan: {:?}, peak {:.2} GiB, {} rows", plan.residency_mode, plan.peak_total_vram_bytes as f64 / f64::from(1 << 30), rows.total());
                let mut out = None;
                for run in 0..if at == 0 { of("STEADY").unwrap_or(1.0) as usize } else { 1 } {
                    let begun = Instant::now();
                    out = Some(be.execute_plan_with_graph_capture(&graph, &plan, &fed).unwrap().outputs);
                    println!("FLAGSHIP run {run}: {:.2} s", begun.elapsed().as_secs_f64());
                    strassen::exec::cuda_backend::op_clock::next(None);
                    let mut ops: Vec<_> = strassen::exec::cuda_backend::op_clock::take().into_iter().collect();
                    ops.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
                    if run > 0 && !ops.is_empty() {
                        println!("OPS: {:.0} ms in all", ops.iter().map(|op| op.1.1).sum::<f64>());
                        for (what, (times, ms)) in ops.iter().take(150) {
                            println!("OPS {ms:9.1} ms {times:6} x {:8.3}  {what}", ms / f64::from(*times));
                        }
                    }
                }
                out.unwrap()
            } else {
                let plan = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap().primary().unwrap().clone();
                execute_plan(&graph, &plan, &mut be, &fed).unwrap().outputs
            };
            let truth = film.join("../truth.safetensors");
            let truth = truth.exists().then(|| read(&truth));
            let mut line = format!("FLAGSHIP {} {}:", film.file_name().unwrap().to_str().unwrap(), path.file_stem().unwrap().to_str().unwrap());
            for (i, name) in ["cond_video", "cond_audio"].iter().enumerate() {
                let ours = floats(&out[&graph.outputs[i]]);
                let wanted = |held: &Held| { let x = floats(&held[*name].1); if name.ends_with("video") { rows_of(&x, c.channels[0]) } else { x } };
                let off = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / b.iter().map(|b| b * b).sum::<f32>()).sqrt() * 100.0;
                let theirs = wanted(&given);
                line += &format!(" {name} {:.2} % from the original's", off(&ours, &theirs));
                if let Some(truth) = &truth {
                    let exact = wanted(truth);
                    line += &format!(" ({:.2} % from 32 bits, the original's 16 bits {:.2} %)", off(&ours, &exact), off(&theirs, &exact));
                }
            }
            println!("{line}");
            let all = |i: usize| floats(&out[&graph.outputs[2 + i]]);
            if let Some(to) = &dump {
                let mut file = std::io::BufWriter::new(std::fs::File::create(to).unwrap());
                (0..names.borrow().len()).for_each(|i| std::io::Write::write_all(&mut file, &bytes(&all(i))).unwrap());
            }
            if let Some(from) = &beside {
                let other = floats(&std::fs::read(from).unwrap());
                let mut start = 0;
                for (i, name) in names.borrow().iter().enumerate() {
                    let ours = all(i);
                    let theirs = &other[start..start + ours.len()];
                    start += ours.len();
                    let off = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / b.iter().map(|b| b * b).sum::<f32>().max(1e-30)).sqrt() * 100.0;
                    let (rows, each) = (rows.by_kind(), ours.len() / rows.total());
                    let (v, a) = (rows[0] * each, (rows[0] + rows[1]) * each);
                    println!("BESIDE {name}: {:.2} % (picture {:.2}, sound {:.2}, text {:.2})", off(&ours, theirs), off(&ours[..v], &theirs[..v]), off(&ours[v..a], &theirs[v..a]), off(&ours[a..], &theirs[a..]));
                }
            }
            if truth_there {
                let (truth, theirs) = (read(&film.join("../inside-truth.safetensors")), read(&film.join("../inside-16.safetensors")));
                for (i, name) in names.borrow().iter().enumerate() {
                    let ours = floats(&out[&graph.outputs[2 + i]]);
                    let Some(exact) = truth.get(name).map(|x| floats(&x.1)) else { continue };
                    let other = floats(&theirs[name].1);
                    let off = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / b.iter().map(|b| b * b).sum::<f32>()).sqrt() * 100.0;
                    let (rows, each) = (rows.by_kind(), ours.len() / rows.total());
                    let (v, a) = (rows[0] * each, (rows[0] + rows[1]) * each);
                    println!("INSIDE {name}: {:.2} % from 32 bits (picture {:.2}, sound {:.2}, text {:.2}), the original's 16 bits {:.2} %", off(&ours, &exact), off(&ours[..v], &exact[..v]), off(&ours[v..a], &exact[v..a]), off(&ours[a..], &exact[a..]), off(&other, &exact));
                }
            }
        }
    }
}
