//! Tiny connectors and a tiny transformer with random weights, against what the makers' code computes from the same weights: Diffusers
//! for the connectors, Lightricks' `ltx_core` 1.6.3 for a transformer whose first frame is given. (Diffusers takes another time there.)

#![forbid(unsafe_code)]

use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use ltx_2_5::model::{Part, Side, TEXT_ROWS, connectors, transformer};
use ltx_2_5::positions::{VideoTurns, along_one_axis, audio_places, video_places};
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
        for stream in [c.video, c.audio] {
            for table in along_one_axis(&places, c.longest, c.rope_theta, stream)? {
                inputs.push(ready(req.import(table))?);
            }
        }
        let text = ready(req.compute_many(&inputs, |ops, x| {
            let o = ops.slot("connectors")?;
            Ok(connectors(&o, &c, x[0], [[x[1], x[2]], [x[3], x[4]]], &kernel)?.to_vec())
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

        let turns = VideoTurns::new(&video_places(frames, rows, columns, 24.0, 1), t.longest, t.rope_theta, t.video)?;
        let video_times: Vec<f32> = video_places(frames, rows, columns, 24.0, 1).iter().map(|place| place[0]).collect();
        let mut inputs = vec![
            ready(req.import(input("video", &[1, tokens, 128])))?,
            ready(req.import(input("audio", &[1, sounds, 128])))?,
            ready(req.import(HostTensor::from_f32(&[0.725], [1])?))?,
        ];
        inputs.extend(text);
        for table in along_one_axis(&audio_places(sounds), t.longest[0], t.rope_theta, t.audio)?.into_iter().chain(along_one_axis(&video_times, t.longest[0], t.rope_theta, t.audio)?) {
            inputs.push(ready(req.import(table))?);
        }
        for table in turns.inputs() {
            inputs.push(ready(req.import(table.clone()))?);
        }
        let first = rows * columns;
        let made = [Part { tokens, noise: 1.0 }];
        let continued = [Part { tokens: first, noise: 0.0 }, Part { tokens: tokens - first, noise: 1.0 }];
        for (name, parts) in [("plain", &made[..]), ("given", &continued[..])] {
            let step = ready(req.compute_many(&inputs, |ops, x| {
                let o = ops.slot("dit")?;
                let sound = [x[5], x[6]];
                let video = Side { latents: x[0], text: x[3], parts, turns: turns.on_card(&o, &x[9..])?, time_turns: [x[7], x[8]] };
                let audio = Side { latents: x[1], text: x[4], parts: &[Part { tokens: sounds, noise: 1.0 }], turns: sound, time_turns: sound };
                Ok(transformer(&o, &t, [video, audio], x[2], first, &kernel)?.to_vec())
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
