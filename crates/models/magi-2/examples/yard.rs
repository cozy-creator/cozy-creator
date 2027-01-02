//! On the check branch only. yard <yard folder> <Qwen's small files> <store> <local/name>: our tokens, places and sound beside the maker's.
use std::collections::BTreeMap;
use std::sync::Arc;

use std::future::{Future, IntoFuture};
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use magi_2::{positions::Rows, sound};
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{AuthorSession, CheckpointWeightStore, OperationId, RequestSpec};
use strassen::exec::kernels::ExecTarget;
use strassen::exec::planner::compile_plan_ladder;
use strassen::exec::{LiveExecBackend, execute_plan};
use strassen::prelude::*;
use strassen::{Engine, HardwareBudget, SmArch};

type Held = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

fn read(path: &std::path::Path) -> Held {
    let all = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(all[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(&all[8..8 + n]).unwrap();
    let part = |v: &serde_json::Value| -> Vec<usize> { v.as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect() };
    head.as_object().unwrap().iter().filter(|(k, _)| *k != "__metadata__").map(|(k, v)| {
        let at = part(&v["data_offsets"]);
        (k.clone(), (part(&v["shape"]), all[8 + n + at[0]..8 + n + at[1]].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()))
    }).collect()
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

fn off(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (d, n) = a.iter().zip(b).fold((0.0, 0.0), |(d, n), (a, b)| (d + f64::from(a - b).powi(2), n + f64::from(*b).powi(2)));
    (d / n).sqrt() * 100.0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (dir, qwen) = (std::path::Path::new(&args[1]), std::path::Path::new(&args[2]));
    // The tokens of what stands before, and of the prompt behind it, each piece apart.
    let tok = strassen::tokenizer::Tokenizer::from_hf_dir(qwen).unwrap();
    for name in ["boat", "gym", "plain"] {
        let want: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join(format!("{name}.ids.json"))).unwrap()).unwrap();
        let (start, ids): (usize, Vec<u32>) = (want["start"].as_u64().unwrap() as usize, want["ids"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as u32).collect());
        let prompt = if name == "plain" { "A red fox runs 25 m through fresh snow, at 7:30. \"Hi!\"".to_owned() } else { std::fs::read_to_string(format!("yard/{name}.md")).unwrap().trim().to_owned() };
        let before: Vec<u32> = magi_2::BEFORE.iter().flat_map(|piece| tok.encode_with_special_parsing(piece, true)).collect();
        let ours: Vec<u32> = before.iter().copied().chain(tok.encode_with_special_parsing(&prompt, true)).collect();
        let first = ours.iter().zip(&ids).position(|(a, b)| a != b);
        println!("TOKENS {name}: {} before (the maker {start}), {} in all (the maker {} and 2 behind), the same: {}, first other {first:?}", before.len(), ours.len(), ids.len() - 2, ours[..] == ids[..ids.len() - 2]);
    }
    let yard = read(&dir.join("yard.safetensors"));
    // The places, as the turns that come of them: sixteen speeds.
    for (name, rows, every) in [("film", Rows { picture: [95, 32, 56], sound: 1_299, text: 40 }, 97), ("small", Rows { picture: [3, 4, 6], sound: 16, text: 5 }, 1)] {
        let places = &yard[&format!("places_{name}")].1;
        // The maker counts lines and columns from the middle inside the model, by the grid's size, which these places don't hold: so here too.
        let middle = [0.0, 0.0, (rows.picture[1] as f32 - 1.0) / 2.0, (rows.picture[2] as f32 - 1.0) / 2.0];
        let [cos, sin] = rows.flagship_turns(12.5, 96).unwrap();
        let (cos, sin) = (cos.to_f32().unwrap(), sin.to_f32().unwrap());
        let (bands, pictures) = (12, rows.by_kind()[0]);
        let mut worst = 0.0f32;
        for (i, place) in places.chunks_exact(4).enumerate() {
            let row = i * every;
            for axis in 0..4 {
                let at = place[axis] - if row < pictures { middle[axis] } else { 0.0 };
                for band in 0..bands {
                    let angle = at * (1.0 / 10_000_f32.powf(band as f32 / bands as f32));
                    let j = row * 4 * bands + axis * bands + band;
                    worst = worst.max((cos[j] - angle.cos()).abs()).max((sin[j] - angle.sin()).abs());
                }
            }
        }
        println!("PLACES {name}: {} rows, turns {worst:.1e} off at most", rows.total());
    }
    let store = tensorfs::store::ReadOnlyStore::open(&args[3]).unwrap();
    let header = store.get_ref(&args[4]).unwrap().expect("no model of that name").checkpoints.last().unwrap().clone();
    let checkpoint = Arc::new(store.at_checkpoint(&header).or_else(|_| store.checkpoint(&header)).unwrap());
    println!("COMPONENTS {:?}", checkpoint.components().iter().map(|c| (c.name.clone(), c.config.get("make").cloned())).collect::<Vec<_>>());
    let weights = Arc::new(CheckpointWeightStore::from_checkpoint("model", Arc::clone(&checkpoint), "audio_vae").unwrap());
    let run = |graph: strassen::exec::graph::OpGraph, inputs: Vec<Vec<f32>>| -> Vec<f32> {
        let budget = HardwareBudget { usable_vram_bytes: 1 << 34, vram_cap_bytes: None, steps: 1 };
        let plan = compile_plan_ladder(&graph, ExecTarget::CpuRef, &budget).unwrap().primary().unwrap().clone();
        let mut be = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        be.bind_weight_source(weights.clone());
        let fed = graph.inputs.iter().copied().zip(inputs.iter().map(|x| x.iter().flat_map(|n| n.to_le_bytes()).collect())).collect();
        let out = execute_plan(&graph, &plan, &mut be, &fed).unwrap().outputs;
        out[&graph.outputs[0]].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    };
    let f32s = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::F32);
    let latents = &yard["sound_latents"].1;
    let count = latents.len() / 64;
    let put_back: Vec<f32> = latents.iter().enumerate().map(|(i, x)| x * sound::SPREAD[i % 64] + sound::MEAN[i % 64]).collect();
    println!("STATISTICS {:.1e} % and {:.1e} % off", off(&sound::MEAN, &yard["sound_mean"].1), off(&sound::SPREAD, &yard["sound_std"].1));
    let [cos, sin] = sound::turns(count).unwrap();
    let graph = Ops::record_multi(&[("rows", f32s(&[1, count, 64])), ("cos", cos.desc().clone()), ("sin", sin.desc().clone())], weights.as_ref(), |ops, x| Ok(vec![sound::before(ops, x[0], [x[1], x[2]])?])).unwrap();
    let before = run(graph, vec![put_back, cos.to_f32().unwrap(), sin.to_f32().unwrap()]);
    println!("SOUND before the decoder: {:.4} % off", off(&before, &yard["sound_before"].1));
    let columns: Vec<f32> = (0..64).flat_map(|c| (0..count).map(move |r| (r, c))).map(|(r, c)| before[r * 64 + c]).collect();
    let graph = Ops::record_multi(&[("latents", f32s(&[1, 64, count]))], weights.as_ref(), |ops, x| Ok(vec![sound::FLAGSHIP.decode(ops, x[0])?])).unwrap();
    println!("SOUND itself: {:.4} % off", off(&run(graph, vec![columns]), &yard["sound"].1));

    // All sixteen steps as the package takes them, and the sound behind them as the package hears it, beside the maker's own loop.
    let Some(steps) = args.get(5) else { return };
    let maker = read(std::path::Path::new(steps));
    let component = checkpoint.component("transformer").unwrap();
    let transformer = Arc::new(CheckpointWeightStore::from_checkpoint("transformer", Arc::clone(&checkpoint), "transformer").unwrap());
    let budget = HardwareBudget { usable_vram_bytes: 1 << 34, vram_cap_bytes: None, steps: 16 };
    let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), RequestSpec::new(1, OperationId::new("magi-2", "steps"), budget));
    session.rebind_weights(Arc::clone(&transformer));
    let config = serde_json::to_value(&component.config).unwrap();
    let mut host = SessionRequestHost::new(&mut session).with_resolver(transformer.as_ref()).with_slot_config_json("transformer", config);
    let text = &maker["text"];
    let clip = Rows { picture: [3, 4, 6], sound: 16, text: 0 };
    let began = std::time::Instant::now();
    let made = with_request(&mut host, |req| {
        block_on(async {
            let words = req.import(HostTensor::from_f32_as(&text.1, vec![1, text.0[0], text.0[1]], DType::Bf16)?).await?;
            magi_2::denoised(req, clip, words, 42).await
        })
    })
    .unwrap();
    std::fs::write("/tmp/made.f32", made.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let (picture, sound) = made.split_at(3 * 4 * 6 * 48);
    let columns = |rows: &[f32], width: usize| -> Vec<f32> { (0..width).flat_map(|c| rows[c..].iter().step_by(width).copied().collect::<Vec<_>>()).collect() };
    println!("STEPS all 16 in {:.0} s: picture {:.3} %, sound {:.3} % off", began.elapsed().as_secs_f32(), off(&columns(picture, 48), &maker["video"].1), off(sound, &maker["audio"].1));
}
