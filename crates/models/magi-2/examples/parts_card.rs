//! On the check branch only: rows in parts on a card, by the marks in cr-805.
//! parts_card alone|steps|size <store> <local/name> [<film>...]. `alone`: each kind of operation that goes in parts, by itself, whole twice and in parts.
//! `steps`: each film's first step whole, whole again, in PARTS, and whole with the last bit of the streams changed after the first layer in SHARE of the numbers.
//! `size`: single steps of the Flagship at 171,665 rows, in PARTS, from made-up inputs. ROOM_GIB, STEADY, GRAPHS.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

use magi_2::model::{Branch, transformer};
use magi_2::{TransformerConfig, config::Make, positions::Rows};
use strassen::author::CheckpointWeightStore;
use strassen::author::pipeline::compile_plan_for_with_policy;
use strassen::engine::EngineConfig;
use strassen::exec::cuda_backend::{CHANGE, WeightByteSource};
use strassen::exec::graph::{OpGraph, OpKind, ValId, WeightEncoding};
use strassen::exec::parts::{alone, nodes_in_parts, rows_in_parts};
use strassen::exec::planner::PlanSearchPolicy;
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

fn rows_of(x: &[f32], channels: usize) -> Vec<f32> {
    let n = x.len() / channels;
    (0..n).flat_map(|i| (0..channels).map(move |c| x[c * n + i])).collect()
}

fn of(name: &str) -> Option<f64> {
    std::env::var(name).ok()?.parse().ok()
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
fn step(c: &TransformerConfig, weights: &CheckpointWeightStore, clips: &[Rows]) -> (OpGraph, Vec<[HostTensor; 2]>) {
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

struct Card {
    engine: Arc<Engine>,
    weights: Arc<CheckpointWeightStore>,
    budget: HardwareBudget,
}

impl Card {
    /// The results, `times` over, and the seconds of each run.
    fn run(&self, what: &str, graph: &OpGraph, tight: bool, fed: &BTreeMap<ValId, Vec<u8>>, times: usize) -> Option<(Vec<Vec<u8>>, Vec<f64>)> {
        let mut be = LiveExecBackend::with_config(Arc::clone(&self.engine), LiveBackendConfig { enable_cuda_graphs: std::env::var_os("GRAPHS").is_some(), ..LiveBackendConfig::default() });
        be.bind_weight_source(self.weights.clone());
        let policy = PlanSearchPolicy { tight, over_operands: tight, ..PlanSearchPolicy::default() };
        let planned = Instant::now();
        let plan = match compile_plan_for_with_policy(graph, &be, &self.budget, policy).and_then(|ladder| ladder.primary().cloned()) {
            Ok(plan) => plan,
            Err(e) => { println!("NO PLAN {what}: {e}"); return None; }
        };
        if graph.nodes.len() > 100 {
            println!("PLAN {what}: {} nodes, {:?}, peak {:.2} GiB, arena {:.2} GiB, planned in {:.1} s", graph.nodes.len(), plan.residency_mode, plan.peak_total_vram_bytes as f64 / f64::from(1 << 30), plan.arena.total_arena_bytes as f64 / f64::from(1 << 30), planned.elapsed().as_secs_f64());
        }
        let (mut made, mut took) = (None, Vec::new());
        for _ in 0..times {
            let begun = Instant::now();
            match be.execute_plan_with_graph_capture(graph, &plan, fed) {
                Ok(out) => made = Some(graph.outputs.iter().map(|output| out.outputs[output].clone()).collect()),
                Err(e) => { println!("FAILED {what}: {e:?}"); return None; }
            }
            took.push(begun.elapsed().as_secs_f64());
        }
        Some((made?, took))
    }
}

/// Neighbouring numbers of a type have neighbouring places here.
fn place(bytes: &[u8]) -> i64 {
    match bytes {
        [a, b] => { let n = i64::from(i16::from_le_bytes([*a, *b])); if n < 0 { i64::from(i16::MIN) - n } else { n } }
        [a, b, c, d] => { let n = i64::from(i32::from_le_bytes([*a, *b, *c, *d])); if n < 0 { i64::from(i32::MIN) - n } else { n } }
        _ => unreachable!(),
    }
}

fn number(bytes: &[u8]) -> f64 {
    match bytes {
        [a, b] => f64::from(strassen::toolkit::diffusion::bf16_bits_to_f32(u16::from_le_bytes([*a, *b]))),
        [a, b, c, d] => f64::from(f32::from_le_bytes([*a, *b, *c, *d])),
        _ => unreachable!(),
    }
}

fn each_alone(card: &Card, graph: &OpGraph, chance: &Chance) {
    let (mut seen, mut all, mut others) = (BTreeSet::new(), 0u64, 0u64);
    let mut wrong = 0;
    for at in nodes_in_parts(graph, 16) {
        let node = &graph.nodes[at];
        let desc = |value: &ValId| graph.value_desc(*value).unwrap();
        let weight = match &node.op { OpKind::Linear { weight, .. } => Some(weight.encoding), _ => None };
        // The same operation on values of the same form, once.
        let rows = desc(&node.outputs[0]).shape.iter().copied().find(|&len| len >= 8192).unwrap_or(0);
        let of = |value: &ValId| (desc(value).shape.iter().map(|&len| if len == rows { "rows".to_owned() } else { len.to_string() }).collect::<Vec<_>>().join("x"), desc(value).dtype);
        let form = format!("{:?} {weight:?} {:?} -> {:?}", node.op.tag(), node.inputs.iter().map(of).collect::<Vec<_>>(), of(&node.outputs[0]));
        if matches!(node.op, OpKind::Slice { .. } | OpKind::Concat { .. } | OpKind::Reshape { .. }) || !seen.insert(form.clone()) {
            continue;
        }
        let parts = [2, 3, 8, 16];
        let Some((one, cuts)) = alone(graph, at, &parts) else { println!("ALONE {form}: nothing to cut"); continue };
        let fed: BTreeMap<ValId, Vec<u8>> = one.inputs.iter().map(|input| { let desc = one.value_desc(*input).unwrap(); (*input, chance.fill(desc.numel().unwrap(), desc.dtype, u64::from(input.0))) }).collect();
        let Some((whole, _)) = card.run(&form, &one, false, &fed, 1) else { wrong += 1; continue };
        let Some((again, _)) = card.run(&form, &one, false, &fed, 1) else { wrong += 1; continue };
        let product = matches!(weight, Some(WeightEncoding::Bf16 | WeightEncoding::F32 | WeightEncoding::F16));
        let wide = desc(&node.outputs[0]).dtype.byte_size();
        let mut line = format!("ALONE {form}, as {}: whole twice {}", node.name, if whole == again { "the same bits" } else { "NOT THE SAME BITS" });
        wrong += i32::from(whole != again);
        for (parts, cut) in parts.iter().zip(&cuts) {
            let Some((made, _)) = card.run(&form, cut, true, &fed, 1) else { wrong += 1; continue };
            let off: Vec<usize> = whole[0].chunks_exact(wide).zip(made[0].chunks_exact(wide)).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
            let count = whole[0].len() / wide;
            if off.is_empty() {
                line += &format!("; {parts} parts the same bits");
                if product { all += count as u64; }
                continue;
            }
            let steps = off.iter().map(|&i| place(&whole[0][i * wide..][..wide]).abs_diff(place(&made[0][i * wide..][..wide]))).max().unwrap();
            line += &format!("; {parts} parts: {} of {count} numbers differ (1 in {:.0}), by {steps} last bits at most", off.len(), count as f64 / off.len() as f64);
            if !product { wrong += 1; line += " NOT ALLOWED"; continue; }
            all += count as u64;
            others += off.len() as u64;
            // Those off by more than a last bit: beside the sum of |input x weight|, in 64 bits.
            let OpKind::Linear { in_features, out_features, weight, .. } = &node.op else { unreachable!() };
            let held = card.weights.load_weight_bytes_for_ref(weight).unwrap();
            let each = held.len() / (in_features * out_features);
            let x = &fed[&one.nodes[0].inputs[0]];
            let from = desc(&node.inputs[0]).dtype.byte_size();
            let far: Vec<usize> = off.iter().copied().filter(|&i| place(&whole[0][i * wide..][..wide]).abs_diff(place(&made[0][i * wide..][..wide])) > 1).collect();
            let mut worst = 0.0f64;
            for &i in far.iter().step_by((far.len() / 100_000).max(1)) {
                let (row, out) = (i / out_features, i % out_features);
                let sum: f64 = (0..*in_features).map(|k| (number(&x[(row * in_features + k) * from..][..from]) * number(&held[(out * in_features + k) * each..][..each])).abs()).sum();
                worst = worst.max((number(&whole[0][i * wide..][..wide]) - number(&made[0][i * wide..][..wide])).abs() / sum);
            }
            let allowed = worst <= 2f64.powi(-18);
            wrong += i32::from(!allowed);
            line += &format!(", {} by more than one, those by 2^{:.1} of their sums at most{}", far.len(), worst.max(1e-300).log2(), if allowed { "" } else { " NOT ALLOWED" });
            println!("ROWS {}: first {:?}", node.name, off.iter().take(5).map(|i| (i / out_features, i % out_features)).collect::<Vec<_>>());
        }
        println!("{line}");
    }
    println!("ALONE all: {} kinds, {wrong} not allowed; of the 16- and 32-bit products' {all} numbers {others} differ, SHARE {:.3e}", seen.len(), others as f64 / all.max(1) as f64);
}

fn distance(ours: &[f32], theirs: &[f32]) -> f64 {
    let (off, all) = ours.iter().zip(theirs).fold((0.0, 0.0), |(off, all), (a, b)| (off + f64::from(a - b).powi(2), all + f64::from(*b).powi(2)));
    (off / all).sqrt() * 100.0
}

fn main() {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).with_writer(std::io::stderr).init();
    let args: Vec<String> = std::env::args().collect();
    let store = tensorfs::store::ReadOnlyStore::open(&args[2]).unwrap();
    let header = store.get_ref(&args[3]).unwrap().expect("no model of that name").checkpoints.last().expect("no checkpoint").clone();
    let checkpoint = Arc::new(store.at_checkpoint(&header).or_else(|_| store.checkpoint(&header)).unwrap());
    let names: Vec<String> = checkpoint.components().iter().map(|c| c.name.clone()).collect();
    let name = names.iter().find(|n| *n == "transformer").unwrap_or(&names[0]).clone();
    let c: TransformerConfig = serde_json::from_value(serde_json::to_value(&checkpoint.component(&name).unwrap().config).unwrap()).unwrap();
    println!("PARTS {name}: {c:?}");
    let weights = Arc::new(CheckpointWeightStore::from_checkpoint("model", checkpoint, &name).unwrap());
    let room = (of("ROOM_GIB").unwrap_or(27.0) * f64::from(1 << 30)) as u64;
    let card = Card { engine: Engine::cuda(EngineConfig::default()).expect("a card with its kernels"), weights: weights.clone(), budget: HardwareBudget { usable_vram_bytes: room, vram_cap_bytes: Some(room), steps: 16 } };
    let chance = Chance::new();
    let parts: Vec<usize> = std::env::var("PARTS").unwrap_or("4".into()).split(',').map(|n| n.parse().unwrap()).collect();
    let flagship = c.make == Make::Flagship;
    if args[1] == "size" || (args[1] == "alone" && args.len() < 5) {
        let clips = if flagship { vec![Rows { picture: [95, 32, 56], sound: 1293, text: 132 }] } else { vec![Rows { picture: [32, 32, 56], sound: 250, text: 1079 }, Rows { picture: [32, 32, 56], sound: 250, text: 429 }] };
        let (graph, tables) = step(&c, &weights, &clips);
        if args[1] == "alone" {
            return each_alone(&card, &graph, &chance);
        }
        let mut fed: BTreeMap<ValId, Vec<u8>> = graph.inputs.iter().map(|input| (*input, chance.fill(graph.value_desc(*input).unwrap().numel().unwrap(), DType::F32, u64::from(input.0)))).collect();
        (0..2).for_each(|i| { fed.insert(graph.inputs[i], 1f32.to_le_bytes().to_vec()); });
        for (i, turns) in tables.iter().enumerate() {
            turns.iter().enumerate().for_each(|(t, table)| { fed.insert(graph.inputs[5 + 5 * i + t], table.bytes().to_vec()); });
        }
        for &parts in &parts {
            let cut = if parts == 1 { graph.clone() } else { rows_in_parts(&graph, parts).unwrap() };
            let what = format!("{} rows in {parts} parts", clips.iter().map(Rows::total).sum::<usize>());
            if let Some((made, took)) = card.run(&what, &cut, parts > 1, &fed, of("STEADY").unwrap_or(2.0) as usize) {
                let finite = made.iter().all(|made| floats(made).iter().all(|n| n.is_finite()));
                println!("SIZE {what}: {took:.2?} s, every number finite: {finite}");
            }
        }
        return;
    }
    let mut sums: BTreeMap<(String, String), (f64, usize)> = BTreeMap::new();
    for (case, film) in args[4..].iter().enumerate() {
        let film = std::path::Path::new(film);
        let text = read(&film.join("inputs.safetensors"));
        let first = std::fs::read_dir(film).unwrap().map(|f| f.unwrap().path()).filter(|f| f.file_name().unwrap().to_str().unwrap().starts_with("step_")).min().unwrap();
        let given = read(&first);
        let shape = &given["video_latent"].0;
        let texts: &[&str] = if flagship { &["prompt_embeds"] } else { &["prompt_embeds", "null_prompt_embeds"] };
        let clips: Vec<Rows> = texts.iter().map(|name| Rows { picture: [shape[1], shape[2], shape[3]], sound: given["audio_latent"].0[0], text: text[*name].0[0] }).collect();
        let (graph, tables) = step(&c, &weights, &clips);
        if args[1] == "alone" {
            return each_alone(&card, &graph, &chance);
        }
        let time = &given["time"].1;
        let mut feed = vec![time[..4].to_vec(), if flagship { time[4..8].to_vec() } else { time[..4].to_vec() }];
        for (name, turns) in texts.iter().zip(&tables) {
            feed.extend([bytes(&rows_of(&floats(&given["video_latent"].1), c.channels[0])), given["audio_latent"].1.clone(), text[*name].1.clone()]);
            feed.extend(turns.iter().map(|table| table.bytes().to_vec()));
        }
        let fed: BTreeMap<ValId, Vec<u8>> = graph.inputs.iter().copied().zip(feed).collect();
        let what = |way: &str| format!("{} {way}", film.file_name().unwrap().to_str().unwrap());
        // The streams behind the first layer: the last result there of each branch.
        let streams: Vec<String> = graph.nodes.iter().filter(|node| node.name.starts_with("block.layers.0.") && matches!(node.op, OpKind::GatedStreamAdd { .. })).map(|node| node.name.clone()).collect();
        let behind: Vec<String> = streams.iter().skip(1).step_by(2).cloned().collect();
        assert_eq!(behind.len(), clips.len(), "{streams:?}");
        // What lies there in full, by name: a run in parts writes it part by part, and the last one counts.
        let seen: Arc<std::sync::Mutex<BTreeMap<String, Vec<u8>>>> = Arc::default();
        let look = || {
            let (seen, full) = (seen.clone(), clips.iter().map(|rows| rows.total() * 4 * c.width * 2).collect::<BTreeSet<_>>());
            *CHANGE.lock().unwrap() = Some((behind.clone(), Box::new(move |name, bytes| if full.contains(&bytes.len()) { seen.lock().unwrap().insert(name.to_owned(), bytes.to_vec()); })));
        };
        look();
        let Some((whole, took)) = card.run(&what("whole"), &graph, false, &fed, if case == 0 { 2 } else { 1 }) else { continue };
        *CHANGE.lock().unwrap() = None;
        let of_whole = std::mem::take(&mut *seen.lock().unwrap());
        let mut share = 0.0f64;
        let Some((again, more)) = card.run(&what("whole again"), &graph, false, &fed, 1) else { continue };
        println!("STEP {}: {took:.2?} s, again {more:.2?} s, whole twice {}", what("whole"), if whole == again { "the same bits" } else { "NOT THE SAME BITS" });
        let results = ["picture", "sound", "picture without", "sound without"];
        let mut judge = |way: &str, made: &[Vec<u8>], borders: Option<usize>| {
            if *made == whole {
                println!("STEP {}: THE SAME BITS as whole", what(way));
            }
            for (i, result) in results.iter().take(made.len()).enumerate() {
                let (ours, theirs) = (floats(&made[i]), floats(&whole[i]));
                let off = distance(&ours, &theirs);
                let sum = sums.entry((way.to_owned(), (*result).to_owned())).or_default();
                *sum = (sum.0 + off, sum.1 + 1);
                // Rows right beside a part's border, against all.
                let (rows, clip) = (clips[i / 2], clips[i / 2].total());
                let (from, channels) = if i % 2 == 0 { (0, c.channels[0]) } else { (rows.by_kind()[0], c.channels[1]) };
                let count = ours.len() / channels;
                let each: Vec<f64> = (0..count).map(|r| (r * channels..(r + 1) * channels).map(|n| f64::from(ours[n] - theirs[n]).powi(2)).sum::<f64>().sqrt()).collect();
                let mean = |of: &[f64]| of.iter().sum::<f64>() / of.len().max(1) as f64;
                let seams = borders.map(|parts| {
                    let near: Vec<f64> = (1..parts).flat_map(|n| [(clip * n / parts) as i64 - 1, (clip * n / parts) as i64]).map(|row| row - from as i64).filter(|row| (0..count as i64).contains(row)).map(|row| each[row as usize]).collect();
                    let at = sums.entry((format!("{way}, borders against all"), (*result).to_owned())).or_default();
                    if !near.is_empty() { *at = (at.0 + mean(&near) / mean(&each).max(1e-300), at.1 + 1); }
                    format!(", {} rows at borders {:.2} times as far off as all", near.len(), mean(&near) / mean(&each).max(1e-300))
                });
                println!("STEP {} {result}: {off:.4} % off{}", what(way), seams.unwrap_or_default());
            }
        };
        for &parts in &parts {
            let cut = rows_in_parts(&graph, parts).unwrap();
            look();
            let made = card.run(&what(&format!("{parts} parts")), &cut, true, &fed, if case == 0 { 2 } else { 1 });
            *CHANGE.lock().unwrap() = None;
            let Some((made, took)) = made else { continue };
            let of_parts = std::mem::take(&mut *seen.lock().unwrap());
            let (mut off, mut all) = (0usize, 0usize);
            for (name, bytes) in &of_whole {
                off += bytes.as_chunks::<2>().0.iter().zip(of_parts[name].as_chunks::<2>().0).filter(|(a, b)| a != b).count();
                all += bytes.len() / 2;
            }
            share = off as f64 / all as f64;
            println!("SHARE {}: {off} of {all} numbers of the streams behind the first layer differ, {share:.3e}", what(&format!("{parts} parts")));
            println!("STEP {}: {took:.2?} s", what(&format!("{parts} parts")));
            judge(&format!("{parts} parts"), &made, Some(parts));
        }
        let changed = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let count = changed.clone();
        *CHANGE.lock().unwrap() = Some((behind.clone(), Box::new(move |_, bytes| {
            let limit = (share * 2f64.powi(63)) as u64;
            let mut done = 0;
            for (i, two) in bytes.chunks_exact_mut(2).enumerate() {
                let chance = mixed((case as u64) << 40 ^ i as u64);
                let bits = u16::from_le_bytes([two[0], two[1]]);
                if chance >> 1 < limit && bits & 0x7fff != 0 && bits & 0x7f80 != 0x7f80 {
                    two.copy_from_slice(&if chance & 1 == 0 { bits + 1 } else { bits - 1 }.to_le_bytes());
                    done += 1;
                }
            }
            count.fetch_add(done, std::sync::atomic::Ordering::Relaxed);
        })));
        let made = card.run(&what("whole, last bits changed"), &graph, false, &fed, 1);
        *CHANGE.lock().unwrap() = None;
        println!("CHANGED {} numbers", changed.load(std::sync::atomic::Ordering::Relaxed));
        if let Some((made, _)) = made { judge("last bits changed", &made, None); }
    }
    for ((way, result), (sum, count)) in &sums { println!("AVERAGE {way}, {result}: {:.5} over {count}", sum / *count as f64); }
    let bound = if flagship { 1.5 } else { 1.25 };
    for &parts in &parts {
        let of = |way: &str, result: &str| sums.get(&(way.to_owned(), result.to_owned())).map(|(sum, count)| sum / *count as f64);
        for result in ["picture", "sound", "picture without", "sound without"] {
            let way = format!("{parts} parts");
            let (Some(ours), Some(chance)) = (of(&way, result), of("last bits changed", result)) else { continue };
            let seams = of(&format!("{way}, borders against all"), result).unwrap_or(0.0);
            println!("VERDICT {way}, {result}: {ours:.5} against {chance:.5}, {:.2} times (at most {bound}); borders {seams:.2} (at most 1.5): {}", ours / chance, if ours <= bound * chance && seams <= 1.5 { "PASSED" } else { "MISSED" });
        }
    }
}
