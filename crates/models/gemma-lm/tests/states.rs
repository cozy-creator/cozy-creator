//! A tiny Gemma 4 with random weights, local and global layers and wide global heads, against the states that `transformers`
//! 5.14 made of the same weights and words.

#![forbid(unsafe_code)]

use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use gemma_lm::{Gemma4Config, MODEL, all_hidden_states, hf_to_gguf_key};
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{AuthorSession, CheckpointWeightStore, OperationId, RequestSpec, SafetensorsMountOptions};
use strassen::exec::WeightEncoding;
use strassen::prelude::*;
use strassen::tokenizer::Tokenizer;
use strassen::{Engine, HardwareBudget, SmArch};

fn ready<F: Future>(work: F) -> F::Output {
    let mut work = pin!(work);
    loop {
        if let Poll::Ready(made) = work.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            return made;
        }
        std::thread::yield_now();
    }
}

#[test]
fn every_state_is_the_originals() {
    let data = |name| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/").to_owned() + name;
    let config = Gemma4Config::from_hf(&serde_json::from_slice(&std::fs::read(data("gemma4-tiny.json")).unwrap()).unwrap()).unwrap();
    assert_eq!((config.global_layers.as_slice(), config.global.rotated), (&[1, 3][..], 33));
    let store = Arc::new(CheckpointWeightStore::new());
    store.mount_safetensors_files("te", [data("gemma4-tiny.safetensors")], SafetensorsMountOptions::new().with_key_map(hf_to_gguf_key)).unwrap();
    // In F32: with random weights, transformers itself is 8 % off in BF16.
    store.mount_cast_slot("te", "te", WeightEncoding::F32, |_| true).unwrap();

    let words: Vec<String> = (0..config.vocab_size).map(|i| format!("w{i}")).collect();
    let tokenizer = Tokenizer::from_whitespace_vocab(&words.iter().map(String::as_str).collect::<Vec<_>>());
    let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
    let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), RequestSpec::new(1, OperationId::new("gemma-lm", "states"), budget));
    session.rebind_weights(Arc::clone(&store));
    let mut host = SessionRequestHost::new(&mut session)
        .with_resolver(store.as_ref())
        .with_slot_config("te", &config)
        .unwrap()
        .with_tokenizer("te", tokenizer);
    let spec = TextEncode::raw(&MODEL, "w2 w5 w9 w3 w17 w5 w11 w20 w4 w8").with_taps(all_hidden_states(config.layers, LayerPack::Stack));
    let made = with_request(&mut host, |req| {
        ready(async {
            let encoded = req.encode_text("te", &spec).await?;
            req.readback(&encoded.hidden).await?.to_f32()
        })
    })
    .unwrap();

    // Ours: batch, layer, word, width. Theirs: layer, word, width.
    let theirs = store.read_f32("te", "states").unwrap();
    assert_eq!(made.len(), theirs.len());
    for (state, (ours, theirs)) in made.chunks(160).zip(theirs.chunks(160)).enumerate() {
        let size = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let off: Vec<f32> = ours.iter().zip(theirs).map(|(a, b)| a - b).collect();
        assert!(size(&off) < 1e-4 * size(theirs), "state {state} is off by {} of {}", size(&off), size(theirs));
    }
}
