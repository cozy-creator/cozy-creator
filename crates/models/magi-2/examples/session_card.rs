//! On the check branch only: a step as Cozy's own session takes it, with nothing said about parts: it sees for itself whether a step fits.
//! session_card <store> <local/name> [<film>]. ROOM_MIB: what the step may have, one or several after another. STEPS of each. Without a film: made-up inputs at full size.
//! With a film and COMPARE: each room's result beside the first's, and beside the first's with last bits changed in SHARE of the streams behind the first layer.
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use magi_2::model::{Branch, transformer};
use magi_2::{Experts, TransformerConfig, config::Make, positions::Rows};

use strassen::author::{AuthorSession, CheckpointWeightStore, OperationId, RequestSpec};
use strassen::engine::EngineConfig;
use strassen::exec::cuda_backend::CHANGE;
use strassen::author::net::{AuthorError, AuthorResult, WeightMeta, WeightResolver};
use strassen::exec::graph::{OpGraph, OpKind, ValId, WeightEncoding};
use strassen::exec::{ExecInput, ExecOutputBinding};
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

fn rows_of(x: &[f32], channels: usize) -> Vec<f32> {
    let n = x.len() / channels;
    (0..n).flat_map(|i| (0..channels).map(move |c| x[c * n + i])).collect()
}

fn mixed(x: u64) -> u64 {
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// A million normal numbers, read from a place of its own for each block of them.
struct Chance(Vec<f32>);

impl Chance {
    fn new() -> Self {
        let even = |i: u64| (mixed(i) >> 11) as f64 / (1u64 << 53) as f64;
        Self((0..1u64 << 20).map(|i| ((-2.0 * (1.0 - even(2 * i)).ln()).sqrt() * (std::f64::consts::TAU * even(2 * i + 1)).cos()) as f32).collect())
    }

    fn fill(&self, count: usize, dtype: DType, seed: u64) -> Vec<u8> {
        let wide = dtype.byte_size();
        let mut made = vec![0u8; count * wide];
        let each = 1 << 16;
        std::thread::scope(|scope| {
            let threads = 16;
            let per = count.div_ceil(each).div_ceil(threads).max(1) * each;
            for (t, part) in made.chunks_mut(per * wide).enumerate() {
                scope.spawn(move || {
                    for (b, block) in part.chunks_mut(each * wide).enumerate() {
                        let from = mixed(seed.wrapping_mul(1_000_003) + (t * per / each + b) as u64) as usize;
                        for (i, out) in block.chunks_mut(wide).enumerate() {
                            let n = self.0[(from + i) & ((1 << 20) - 1)];
                            if wide == 4 { out.copy_from_slice(&n.to_le_bytes()) } else { out.copy_from_slice(&strassen::toolkit::diffusion::f32_to_bf16_bits(n).to_le_bytes()) }
                        }
                    }
                });
            }
        });
        made
    }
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

struct ByName(TransformerConfig, WeightEncoding);

impl WeightResolver for ByName {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        let c = &self.0;
        let (w, s, h, d, k, e) = (c.width, 4 * c.width, c.heads(), c.head_dim, c.kv_heads, &c.experts);
        let (slice, all) = (c.experts_width() / e.heads, c.experts_width());
        let flagship = c.make == Make::Flagship;
        let plain = key.replace(".video", "").replace(".audio", "").replace(".text", "");
        let channel = |key: &str| c.channels[if key.contains("video") { 0 } else if key.contains("audio") { 1 } else { 2 }];
        let (half, f32s, int8) = (WeightEncoding::Bf16, WeightEncoding::F32, self.1);
        let ends = |end: &str| plain.ends_with(end);
        let (shape, encoding) = if key.starts_with("pre_adapter.") {
            if key.ends_with("bias") { (vec![s], f32s) } else { (vec![s, channel(key)], f32s) }
        } else if key.starts_with("post_adapter.final_linear") {
            (vec![channel(key), s], f32s)
        } else if key.starts_with("post_adapter.final_norm") {
            (vec![s], f32s)
        } else if key.starts_with("block.heads.") {
            if ends("gate.weight") { (vec![e.count, slice], half) } else if ends("expert_bias") { (vec![e.count], f32s) } else if ends("down_proj.weight") { (vec![e.count, slice, e.hidden], int8) } else if ends("gate_proj.weight") || ends("up_proj.weight") { (vec![e.count, e.hidden, slice], int8) } else { return Err(AuthorError::MissingWeight { slot: slot.into(), key: key.into() }) }
        } else if ends("merge_linear.weight") { (vec![w, all], half) }
        else if ends("split_linear.weight") { (vec![all, w], half) }
        else if plain.contains("mhc_phi_fused") { (vec![24, s], half) }
        else if ends("mhc_norm.weight") && !flagship { (vec![s], f32s) }
        else if plain.contains("mhc_alpha") && !flagship { (vec![1], f32s) }
        else if plain.contains("mhc_bias_res") { (vec![4, 4], f32s) }
        else if plain.contains("mhc_bias") { (vec![4], f32s) }
        else if ends("sinks") { (vec![1, h], f32s) }
        else if ends("q_norm.weight") || ends("k_norm.weight") { (vec![d], f32s) }
        else if ends("pre_norm.weight") { (vec![w], f32s) }
        else if ends("linear_qkv.weight") { (vec![(h + 2 * k) * d, w], half) }
        else if ends("linear_g.weight") { (vec![h, w], half) }
        else if ends("linear_proj.weight") { (vec![w, h * d], half) }
        else if ends("up_gate_proj.weight") { (vec![2 * c.dense_hidden, w], half) }
        else if ends("mlp.down_proj.weight") { (vec![w, c.dense_hidden], half) }
        else if ends("expert_fc1.weight") { (vec![2 * e.shared_hidden, w], half) }
        else if ends("expert_fc2.weight") { (vec![w, e.shared_hidden], half) }
        else { return Err(AuthorError::MissingWeight { slot: slot.into(), key: key.into() }) };
        WeightMeta::from_shape(shape, encoding)
    }
}

/// The Flagship's sizes with made-up numbers: weights of one form share their bytes, so that 281 GB take about 2 of RAM.
fn made_up(c: &TransformerConfig, graph_of: &dyn Fn(&dyn WeightResolver) -> OpGraph) -> CheckpointWeightStore {
    struct Noted(ByName, std::cell::RefCell<BTreeMap<String, WeightMeta>>);
    impl WeightResolver for Noted {
        fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
            let meta = self.0.resolve(slot, key)?;
            self.1.borrow_mut().insert(key.into(), meta.clone());
            Ok(meta)
        }
    }
    let noted = Noted(ByName(c.clone(), WeightEncoding::W4a8), std::cell::RefCell::default());
    graph_of(&noted);
    let (store, chance) = (CheckpointWeightStore::new(), Chance::new());
    let mut shared: BTreeMap<String, Arc<Vec<u8>>> = BTreeMap::new();
    let mut all = 0u64;
    for (key, meta) in noted.1.borrow().iter() {
        let shape = meta.shape.clone().unwrap();
        let wide = *shape.last().unwrap() as f32;
        let size = if shape.len() > 1 && !key.contains("bias") { wide.sqrt().recip() } else if key.contains("norm") { -1.0 } else { 0.01 };
        let bytes = shared.entry(format!("{shape:?} {:?} {size}", meta.encoding)).or_insert_with(|| {
            let count: usize = shape.iter().product();
            Arc::new(match meta.encoding {
                WeightEncoding::F32 if size < 0.0 => bytes(&vec![1.0; count]),
                WeightEncoding::F32 => bytes(&floats(&chance.fill(count, DType::F32, 7)).iter().map(|n| n * size).collect::<Vec<_>>()),
                WeightEncoding::Bf16 => floats(&chance.fill(count, DType::F32, 9)).iter().flat_map(|n| strassen::toolkit::diffusion::f32_to_bf16_bits(n * size).to_le_bytes()).collect(),
                _ => {
                    let mut all: Vec<u8> = (0..meta.bytes).map(|i| (mixed(i) >> 56) as u8).collect();
                    for part in meta.encoding.quant_layout(&shape).unwrap().parts() {
                        let at = part.offset as usize..(part.offset + part.bytes) as usize;
                        match part.role {
                            "scale" => all[at].copy_from_slice(&bytes(&vec![size / 4.0; part.bytes as usize / 4])),
                            "codebook" => all[at].copy_from_slice(&bytes(&(0..16).map(|i| i as f32 - 8.0).collect::<Vec<_>>())),
                            "group_scale" => all[at].fill(16),
                            _ => {}
                        }
                    }
                    all
                }
            })
        });
        all += bytes.len() as u64;
        store.insert_shared("model", key, shape, meta.encoding, bytes).unwrap();
    }
    println!("MADE UP: {} weights, {:.1} GB, held in {:.1}", noted.1.borrow().len(), all as f64 / 1e9, shared.values().map(|b| b.len()).sum::<usize>() as f64 / 1e9);
    store
}

fn main() {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).with_writer(std::io::stderr).init();
    let args: Vec<String> = std::env::args().collect();
    let of = |name: &str| std::env::var(name).ok();
    let sized = args[1] == "made-up";
    let (c, weights) = if sized {
        let c = TransformerConfig {
            make: Make::Flagship, layers: 40, width: 6144, head_dim: 128, query_heads: Some(64), kv_heads: 8, channels: [48, 64, 5120], outer: 2, dense_hidden: 16384,
            experts: Experts { heads: 16, count: 256, top_k: 8, hidden: 2048, shared_hidden: 2048, scale: 5.16, width: Some(8192) }, time_channels: 64,
        };
        let weights = Arc::new(made_up(&c, &|weights| step(&c, weights, &[Rows { picture: [2, 2, 2], sound: 4, text: 4 }]).0));
        (c, weights)
    } else {

        (c, weights)
    };
    let flagship = c.make == Make::Flagship;
        let plain = key.replace(".video", "").replace(".audio", "").replace(".text", "");
        let channel = |key: &str| c.channels[if key.contains("video") { 0 } else if key.contains("audio") { 1 } else { 2 }];
        let (half, f32s, int8) = (WeightEncoding::Bf16, WeightEncoding::F32, self.1);
        let ends = |end: &str| plain.ends_with(end);
        let (shape, encoding) = if key.starts_with("pre_adapter.") {
            if key.ends_with("bias") { (vec![s], f32s) } else { (vec![s, channel(key)], f32s) }
        } else if key.starts_with("post_adapter.final_linear") {
            (vec![channel(key), s], f32s)
        } else if key.starts_with("post_adapter.final_norm") {
            (vec![s], f32s)
        } else if key.starts_with("block.heads.") {
            if ends("gate.weight") { (vec![e.count, slice], half) } else if ends("expert_bias") { (vec![e.count], f32s) } else if ends("down_proj.weight") { (vec![e.count, slice, e.hidden], int8) } else if ends("gate_proj.weight") || ends("up_proj.weight") { (vec![e.count, e.hidden, slice], int8) } else { return Err(AuthorError::MissingWeight { slot: slot.into(), key: key.into() }) }
        } else if ends("merge_linear.weight") { (vec![w, all], half) }
        else if ends("split_linear.weight") { (vec![all, w], half) }
        else if plain.contains("mhc_phi_fused") { (vec![24, s], half) }
        else if ends("mhc_norm.weight") && !flagship { (vec![s], f32s) }
        else if plain.contains("mhc_alpha") && !flagship { (vec![1], f32s) }
        else if plain.contains("mhc_bias_res") { (vec![4, 4], f32s) }
        else if plain.contains("mhc_bias") { (vec![4], f32s) }
        else if ends("sinks") { (vec![1, h], f32s) }
        else if ends("q_norm.weight") || ends("k_norm.weight") { (vec![d], f32s) }
        else if ends("pre_norm.weight") { (vec![w], f32s) }
        else if ends("linear_qkv.weight") { (vec![(h + 2 * k) * d, w], half) }
        else if ends("linear_g.weight") { (vec![h, w], half) }
        else if ends("linear_proj.weight") { (vec![w, h * d], half) }
        else if ends("up_gate_proj.weight") { (vec![2 * c.dense_hidden, w], half) }
        else if ends("mlp.down_proj.weight") { (vec![w, c.dense_hidden], half) }
        else if ends("expert_fc1.weight") { (vec![2 * e.shared_hidden, w], half) }
        else if ends("expert_fc2.weight") { (vec![w, e.shared_hidden], half) }
        else { return Err(AuthorError::MissingWeight { slot: slot.into(), key: key.into() }) };
        WeightMeta::from_shape(shape, encoding)
    }
}

/// The Flagship's sizes with made-up numbers: weights of one form share their bytes, so that 281 GB take about 2 of RAM.
fn made_up(c: &TransformerConfig, graph_of: &dyn Fn(&dyn WeightResolver) -> OpGraph) -> CheckpointWeightStore {
    struct Noted(ByName, std::cell::RefCell<BTreeMap<String, WeightMeta>>);
    impl WeightResolver for Noted {
        fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
            let meta = self.0.resolve(slot, key)?;
            self.1.borrow_mut().insert(key.into(), meta.clone());
            Ok(meta)
        }
    }
    let noted = Noted(ByName(c.clone(), WeightEncoding::W4a8), std::cell::RefCell::default());
    graph_of(&noted);
    let (store, chance) = (CheckpointWeightStore::new(), Chance::new());
    let mut shared: BTreeMap<String, Arc<Vec<u8>>> = BTreeMap::new();
    let mut all = 0u64;
    for (key, meta) in noted.1.borrow().iter() {
        let shape = meta.shape.clone().unwrap();
        let wide = *shape.last().unwrap() as f32;
        let size = if shape.len() > 1 && !key.contains("bias") { wide.sqrt().recip() } else if key.contains("norm") { -1.0 } else { 0.01 };
        let bytes = shared.entry(format!("{shape:?} {:?} {size}", meta.encoding)).or_insert_with(|| {
            let count: usize = shape.iter().product();
            Arc::new(match meta.encoding {
                WeightEncoding::F32 if size < 0.0 => bytes(&vec![1.0; count]),
                WeightEncoding::F32 => bytes(&floats(&chance.fill(count, DType::F32, 7)).iter().map(|n| n * size).collect::<Vec<_>>()),
                WeightEncoding::Bf16 => floats(&chance.fill(count, DType::F32, 9)).iter().flat_map(|n| strassen::toolkit::diffusion::f32_to_bf16_bits(n * size).to_le_bytes()).collect(),
                _ => {
                    let mut all: Vec<u8> = (0..meta.bytes).map(|i| (mixed(i) >> 56) as u8).collect();
                    for part in meta.encoding.quant_layout(&shape).unwrap().parts() {
                        let at = part.offset as usize..(part.offset + part.bytes) as usize;
                        match part.role {
                            "scale" => all[at].copy_from_slice(&bytes(&vec![size / 4.0; part.bytes as usize / 4])),
                            "codebook" => all[at].copy_from_slice(&bytes(&(0..16).map(|i| i as f32 - 8.0).collect::<Vec<_>>())),
                            "group_scale" => all[at].fill(16),
                            _ => {}
                        }
                    }
                    all
                }
            })
        });
        all += bytes.len() as u64;
        store.insert_shared("model", key, shape, meta.encoding, bytes).unwrap();
    }
    println!("MADE UP: {} weights, {:.1} GB, held in {:.1}", noted.1.borrow().len(), all as f64 / 1e9, shared.values().map(|b| b.len()).sum::<usize>() as f64 / 1e9);
    store
}

fn main() {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).with_writer(std::io::stderr).init();
    let args: Vec<String> = std::env::args().collect();
    let of = |name: &str| std::env::var(name).ok();
    let store = tensorfs::store::ReadOnlyStore::open(&args[1]).unwrap();
    let header = store.get_ref(&args[2]).unwrap().expect("no model of that name").checkpoints.last().expect("no checkpoint").clone();
    let checkpoint = Arc::new(store.at_checkpoint(&header).or_else(|_| store.checkpoint(&header)).unwrap());
    let names: Vec<String> = checkpoint.components().iter().map(|c| c.name.clone()).collect();
    let name = names.iter().find(|n| *n == "transformer").unwrap_or(&names[0]).clone();
    let c: TransformerConfig = serde_json::from_value(serde_json::to_value(&checkpoint.component(&name).unwrap().config).unwrap()).unwrap();
    let weights = Arc::new(CheckpointWeightStore::from_checkpoint("model", checkpoint, &name).unwrap());
    let flagship = c.make == Make::Flagship;
    let (clips, mut feed) = match args.get(3) {
        Some(film) => {
            let film = std::path::Path::new(film);
            let text = read(&film.join("inputs.safetensors"));
            let first = std::fs::read_dir(film).unwrap().map(|f| f.unwrap().path()).filter(|f| f.file_name().unwrap().to_str().unwrap().starts_with("step_")).min().unwrap();
            let given = read(&first);
            let shape = &given["video_latent"].0;
            let texts: &[&str] = if flagship { &["prompt_embeds"] } else { &["prompt_embeds", "null_prompt_embeds"] };
            let clips: Vec<Rows> = texts.iter().map(|name| Rows { picture: [shape[1], shape[2], shape[3]], sound: given["audio_latent"].0[0], text: text[*name].0[0] }).collect();
            let time = &given["time"].1;
            let mut feed = vec![time[..4].to_vec(), if flagship { time[4..8].to_vec() } else { time[..4].to_vec() }];
            for name in texts {
                feed.extend([bytes(&rows_of(&floats(&given["video_latent"].1), c.channels[0])), given["audio_latent"].1.clone(), text[*name].1.clone(), Vec::new(), Vec::new()]);
            }
            (clips, feed)
        }
        None => (if flagship { vec![Rows { picture: [95, 32, 56], sound: 1293, text: 132 }] } else { vec![Rows { picture: [32, 32, 56], sound: 250, text: 1079 }, Rows { picture: [32, 32, 56], sound: 250, text: 429 }] }, Vec::new()),
    };
    let (graph, tables) = step(&c, weights.as_ref(), &clips);
    if feed.is_empty() {
        let chance = Chance::new();
        feed = graph.inputs.iter().map(|input| chance.fill(graph.value_desc(*input).unwrap().numel().unwrap(), DType::F32, u64::from(input.0))).collect();
        feed[0] = 1f32.to_le_bytes().to_vec();
        feed[1] = feed[0].clone();
    }
    for (i, turns) in tables.iter().enumerate() {
        turns.iter().enumerate().for_each(|(t, table)| feed[5 + 5 * i + t] = table.bytes().to_vec());
    }
    let engine = Engine::cuda(EngineConfig::default()).expect("a card with its kernels");
    let rows: usize = clips.iter().map(Rows::total).sum();
    let steps: usize = of("STEPS").map_or(3, |n| n.parse().unwrap());
    let run = |room: u64, steps: usize, what: &str| -> Option<Vec<Vec<u8>>> {
        let room_bytes = room << 20;
        let budget = HardwareBudget { usable_vram_bytes: room_bytes, vram_cap_bytes: Some(room_bytes), steps: 16 };
        let mut session = AuthorSession::new(Arc::clone(&engine), RequestSpec::new(1, OperationId::new("magi-2", "step"), budget));
        session.rebind_weights(weights.clone());
        let inputs: BTreeMap<ValId, ExecInput<'_>> = graph.inputs.iter().copied().zip(feed.iter().map(|x| ExecInput::Host(x))).collect();
        let outputs: BTreeMap<ValId, ExecOutputBinding> = graph.outputs.iter().map(|&output| (output, ExecOutputBinding::Host)).collect();
        let mut made = None;
        for n in 0..steps {
            let begun = Instant::now();
            match session.execute_graph_with_bindings(&graph, &inputs, &outputs) {
                Ok((out, receipt)) => {
                    println!("SESSION {what}{rows} rows, {room} MiB, step {n}: {:.2} s, {:?}, {} step-downs", begun.elapsed().as_secs_f64(), receipt.winning_mode, receipt.step_downs);
                    made = Some(graph.outputs.iter().map(|output| out.host_outputs[output].clone()).collect::<Vec<_>>());
                }
                Err(e) => { println!("SESSION {what}{rows} rows, {room} MiB, step {n}: FAILED {e}"); return None; }
            }
        }
        made
    };
    let rooms: Vec<u64> = of("ROOM_MIB").unwrap().split(',').map(|n| n.parse().unwrap()).collect();
    let mut whole: Option<Vec<Vec<u8>>> = None;
    let results = ["picture", "sound", "picture without", "sound without"];
    let beside = |way: &str, made: &[Vec<u8>], whole: &[Vec<u8>]| {
        if made == whole { println!("BESIDE {way}: the same bits"); }
        for (i, result) in results.iter().take(made.len()).enumerate() { println!("BESIDE {way}, {result}: {:.4} % off", distance(&floats(&made[i]), &floats(&whole[i]))); }
    };
    for &room in &rooms {
        let Some(made) = run(room, steps, "") else { continue };
        let finite = made.iter().all(|made| floats(made).iter().all(|n| n.is_finite()));
        println!("SESSION {rows} rows, {room} MiB: every number finite {finite}");
        match &whole { Some(whole) => beside(&format!("{room} MiB against {}", rooms[0]), &made, whole), None => whole = Some(made) }
    }
    let (Some(whole), Some(_)) = (&whole, of("COMPARE")) else { return };
    let share: f64 = of("SHARE").map_or(8.658e-4, |n| n.parse().unwrap());
    let streams: Vec<String> = graph.nodes.iter().filter(|node| node.name.starts_with("block.layers.0.") && matches!(node.op, OpKind::GatedStreamAdd { .. })).map(|node| node.name.clone()).collect();
    let behind: Vec<String> = streams.iter().skip(1).step_by(2).cloned().collect();
    let changed = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let count = changed.clone();
    *CHANGE.lock().unwrap() = Some((behind, Box::new(move |_, bytes| {
        let limit = (share * 2f64.powi(63)) as u64;
        let mut done = 0;
        for (i, two) in bytes.chunks_exact_mut(2).enumerate() {
            let chance = mixed(i as u64);
            let bits = u16::from_le_bytes([two[0], two[1]]);
            if chance >> 1 < limit && bits & 0x7fff != 0 && bits & 0x7f80 != 0x7f80 {
                two.copy_from_slice(&if chance & 1 == 0 { bits + 1 } else { bits - 1 }.to_le_bytes());
                done += 1;
            }
        }
        count.fetch_add(done, std::sync::atomic::Ordering::Relaxed);
    })));
    let made = run(rooms[0], 1, "last bits changed, ");
    *CHANGE.lock().unwrap() = None;
    println!("CHANGED {} numbers", changed.load(std::sync::atomic::Ordering::Relaxed));
    if let Some(made) = made { beside("last bits changed", &made, whole); }
}
