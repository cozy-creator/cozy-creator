//! Tiny connectors and a tiny transformer with random weights, against what the makers' code computes from the same weights: Diffusers
//! for the connectors, Lightricks' `ltx_core` 1.6.3 for a transformer whose first frame is given. (Diffusers takes another time there.)

#![forbid(unsafe_code)]

use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use ltx_2_5::model::{Part, Side, TEXT_ROWS, connectors, transformer};
use ltx_2_5::positions::{Place, Tables, audio_places, video_places};
use ltx_2_5::{ConnectorsConfig, TransformerConfig};
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{AuthorSession, CheckpointWeightStore, OperationId, RequestSpec, SafetensorsMountOptions};
use strassen::prelude::*;
use strassen::{Engine, HardwareBudget, SmArch};

fn ready<F: IntoFuture>(work: F) -> F::Output {
    let mut work = pin!(work.into_future());
    loop {
        if let Poll::Ready(made) = work.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            return made;
        }
        std::thread::yield_now();
    }
}

fn data(name: &str) -> String {
    format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))
}

#[track_caller]
fn close(what: &str, ours: &[f32], theirs: &[f32], share: f32) {
    let size = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert_eq!(ours.len(), theirs.len(), "{what}");
    let off: Vec<f32> = ours.iter().zip(theirs).map(|(a, b)| a - b).collect();
    println!("{what}: off by {:.4} %", 100.0 * size(&off) / size(theirs));
    assert!(size(&off) < share * size(theirs), "{what} is off by {} of {}", size(&off), size(theirs));
}

#[test]
fn text_picture_and_sound_are_the_originals() {
    let config: serde_json::Value = serde_json::from_slice(&std::fs::read(data("ltx-tiny.json")).unwrap()).unwrap();
    let (c, t) = (ConnectorsConfig::from_json(&config["connectors"]).unwrap(), TransformerConfig::from_json(&config["transformer"]).unwrap());
    let store = Arc::new(CheckpointWeightStore::new());
    for slot in ["connectors", "dit"] {
        let named = SafetensorsMountOptions::new().with_key_map(move |key| Some(key.strip_prefix(slot)?.strip_prefix('.')?.to_owned()));
        store.mount_safetensors_files(slot, [data("ltx-tiny.safetensors")], named).unwrap();
    }
    let budget = HardwareBudget { usable_vram_bytes: 4 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
    let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), RequestSpec::new(1, OperationId::new("ltx-2.5", "originals"), budget));
    session.rebind_weights(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session).with_resolver(store.as_ref());

    let given = |name: &str| store.read_f32("dit", name).unwrap();
    let (frames, rows, columns, words, sounds) = (3, 2, 3, 5, 7);
    let tokens = frames * rows * columns;
    let kernel = DenseAttention::default();
    // In F32 to see that the sums are the same, in BF16 as on a card.
    for (dtype, share) in [(DType::F32, 1e-4), (DType::Bf16, 0.02)] {
    let input = |name: &str, shape: &[usize]| HostTensor::from_f32_as(&given(name), shape, dtype).unwrap();
    with_request(&mut host, |req| -> Result<()> {
        // The words' states, layer by layer.
        let mut inputs = vec![ready(req.import(input("states", &[1, c.text_states, words, c.text_width])))?];
        let places: Vec<f32> = (0..TEXT_ROWS).map(|row| row as f32).collect();
        let tables = [Tables::along_one_axis(&places, c.longest, c.rope_theta, c.video)?, Tables::along_one_axis(&places, c.longest, c.rope_theta, c.audio)?];
        for table in tables.iter().flat_map(Tables::inputs) {
            inputs.push(ready(req.import(table.clone()))?);
        }
        let text = ready(req.compute_many(&inputs, |ops, x| {
            let o = ops.slot("connectors")?;
            let mut rest = x[1..].iter().copied();
            let turns = [tables[0].on_card(&o, &mut rest, true)?, tables[1].on_card(&o, &mut rest, true)?];
            Ok(connectors(&o, &c, x[0], turns, &kernel)?.to_vec())
        }))?;
        for (name, text) in ["video_text", "audio_text"].into_iter().zip(&text) {
            let mut ours = ready(req.readback(text))?.to_f32()?;
            let width = ours.len() / TEXT_ROWS;
            ours.truncate(140 * width);
            // The transformer norms them.
            for row in ours.chunks_mut(width) {
                let size = (row.iter().map(|x| x * x).sum::<f32>() / width as f32 + 1e-6).sqrt();
                row.iter_mut().for_each(|x| *x /= size);
            }
            close(name, &ours, &given(name), share);
        }

        let of_step = |places: &[Place]| -> Result<[Tables; 3]> {
            let times: Vec<f32> = places.iter().map(|place| place[0]).collect();
            Ok([
                Tables::along_one_axis(&audio_places(sounds), t.longest[0], t.rope_theta, t.audio)?,
                Tables::along_one_axis(&times, t.longest[0], t.rope_theta, t.audio)?,
                Tables::of_video(places, t.longest, t.rope_theta, t.video)?,
            ])
        };
        let tables = of_step(&video_places(frames, rows, columns, 24.0, 1))?;
        let mut inputs = vec![
            ready(req.import(input("video", &[1, tokens, 128])))?,
            ready(req.import(input("audio", &[1, sounds, 128])))?,
            ready(req.import(HostTensor::from_f32(&[0.725], [1])?))?,
        ];
        inputs.extend(text);
        for table in tables.iter().flat_map(Tables::inputs) {
            inputs.push(ready(req.import(table.clone()))?);
        }
        let first = rows * columns;
        let made = [Part { tokens, noise: 1.0 }];
        let continued = [Part { tokens: first, noise: 0.0 }, Part { tokens: tokens - first, noise: 1.0 }];
        for (name, parts, stripes) in [("plain", &made[..], 1), ("given", &continued[..], 4)] {
            let step = ready(req.compute_many(&inputs, |ops, x| {
                let o = ops.slot("dit")?;
                let mut rest = x[5..].iter().copied();
                let (sound, time_turns) = (tables[0].on_card(&o, &mut rest, true)?, tables[1].on_card(&o, &mut rest, stripes < 2)?);
                let video = Side { latents: x[0], text: x[3], parts, turns: tables[2].on_card(&o, &mut rest, stripes < 2)?, time_turns };
                let audio = Side { latents: x[1], text: x[4], parts: &[Part { tokens: sounds, noise: 1.0 }], turns: sound, time_turns: sound };
                Ok(transformer(&o, &t, [video, audio], x[2], first, &kernel, stripes)?.to_vec())
            }))?;
            for (side, ours) in ["video", "audio"].into_iter().zip(&step) {
                close(&format!("{name} {side}"), &ready(req.readback(ours))?.to_f32()?, &given(&format!("{name}_{side}")), share);
            }
        }
        // A guide clip behind the video, and the same without its middle token.
        for (name, kept, stripes) in [("guided", KeptTokens::all(3), 1), ("thinned", KeptTokens::from_mask(&[true, false, true]), 4)] {
            let mut places = video_places(frames, rows, columns, 24.0, 1);
            places.extend(kept.rows(&video_places(3, 1, 1, 24.0, 2), 1)?);
            let tables = of_step(&places)?;
            let guide = kept.rows(&given("guide"), 128)?;
            let mut inputs = inputs[..5].to_vec();
            inputs.push(ready(req.import(HostTensor::from_f32_as(&guide, [1, kept.len(), 128], dtype)?))?);
            for table in tables.iter().flat_map(Tables::inputs) {
                inputs.push(ready(req.import(table.clone()))?);
            }
            let parts = [Part { tokens, noise: 1.0 }, Part { tokens: kept.len(), noise: 0.0 }];
            let step = ready(req.compute_many(&inputs, |ops, x| {
                let o = ops.slot("dit")?;
                let mut rest = x[6..].iter().copied();
                let (sound, time_turns) = (tables[0].on_card(&o, &mut rest, true)?, tables[1].on_card(&o, &mut rest, stripes < 2)?);
                let video = Side { latents: o.concat(&[x[0], x[5]], 1)?, text: x[3], parts: &parts, turns: tables[2].on_card(&o, &mut rest, stripes < 2)?, time_turns };
                let audio = Side { latents: x[1], text: x[4], parts: &[Part { tokens: sounds, noise: 1.0 }], turns: sound, time_turns: sound };
                let [video, audio] = transformer(&o, &t, [video, audio], x[2], first, &kernel, stripes)?;
                Ok(vec![o.slice(video, 1, 0, tokens)?, audio])
            }))?;
            for (side, ours) in ["video", "audio"].into_iter().zip(&step) {
                close(&format!("{name} {side}"), &ready(req.readback(ours))?.to_f32()?, &given(&format!("{name}_{side}")), share);
            }
        }
        Ok(())
    })
    .unwrap();
    }
}
