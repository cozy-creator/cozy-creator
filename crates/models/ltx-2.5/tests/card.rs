//! What a card is asked for: its kernels' checks need no card, and stop a step that the CPU computes without a word.

#![forbid(unsafe_code)]

use ltx_2_5::{Stream, TransformerConfig};
use ltx_2_5::model::{Part, Side, TEXT_ROWS, least_step_bytes, transformer};
use ltx_2_5::positions::{Tables, audio_places, video_places};
use strassen::author::{AuthorResult, MemoryWeightResolver, ProbeWeightResolver, WeightMeta, WeightResolver, derive_manifest_from_graph};
use strassen::exec::planner::{PlanSearchPolicy, compile_plan_ladder_prepared_with_policy};
use strassen::exec::{ExecTarget, HardwareBudget, OpGraph, WeightEncoding, bind_cuda_plan, compile_plan_ladder_prepared, recommend_ffn_row_stripes};
use strassen::prelude::*;

/// One step for `[frames, rows, columns]` of latents with a guide of `behind` tokens.
fn step(c: &TransformerConfig, weights: &dyn WeightResolver, [frames, rows, columns]: [usize; 3], behind: usize, stripes: usize) -> OpGraph {
    let (tokens, sounds) = (frames * rows * columns, 500);
    let mut places = video_places(frames, rows, columns, 24.0, 1);
    places.extend_from_within(..behind);
    let all = tokens + behind;
    let times: Vec<f32> = places.iter().map(|place| place[0]).collect();
    let tables = [
        Tables::along_one_axis(&audio_places(sounds), c.longest[0], c.rope_theta, c.audio).unwrap(),
        Tables::along_one_axis(&times, c.longest[0], c.rope_theta, c.audio).unwrap(),
        Tables::of_video(&places, c.longest, c.rope_theta, c.video).unwrap(),
    ];
    let half = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), DType::Bf16);
    let mut inputs = vec![half(&[1, all, 128]), half(&[1, sounds, 128]), TensorDesc::contiguous(vec![1], DType::F32)];
    inputs.extend([half(&[1, TEXT_ROWS, c.video.width()]), half(&[1, TEXT_ROWS, c.audio.width()])]);
    inputs.extend(tables.iter().flat_map(Tables::inputs).map(|table| table.desc().clone()));
    let names: Vec<String> = (0..inputs.len()).map(|at| format!("input_{at}")).collect();
    let inputs: Vec<(&str, TensorDesc)> = names.iter().map(String::as_str).zip(inputs).collect();
    let parts = [Part { tokens, noise: 1.0 }, Part { tokens: behind, noise: 0.0 }];
    let parts = if behind > 0 { &parts[..] } else { &parts[..1] };
    Ops::record_multi(&inputs, weights, |ops, x| {
        let mut rest = x[5..].iter().copied();
        let (sound, time_turns) = (tables[0].on_card(ops, &mut rest, true)?, tables[1].on_card(ops, &mut rest, stripes < 2)?);
        let video = Side { latents: x[0], text: x[3], parts, turns: tables[2].on_card(ops, &mut rest, stripes < 2)?, time_turns };
        let audio = Side { latents: x[1], text: x[4], parts: &[Part { tokens: sounds, noise: 1.0 }], turns: sound, time_turns: sound };
        Ok(transformer(ops, c, [video, audio], x[2], rows * columns, &DenseAttention::default(), stripes)?.to_vec())
    })
    .unwrap()
}

#[test]
fn a_card_takes_a_step_whole_and_in_parts_and_with_a_guide() {
    let (video, audio) = (Stream { heads: 8, head_dim: 128 }, Stream { heads: 8, head_dim: 64 });
    let c = TransformerConfig { video, audio, layers: 2, eps: 1e-6, rope_theta: 1e4, longest: [20.0, 2048.0, 2048.0] };
    let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, steps: 1 };
    for (behind, stripes) in [(0, 1), (0, 8), (96, 1), (96, 8)] {
        let shapes = derive_manifest_from_graph(&step(&c, &ProbeWeightResolver, [8, 8, 12], behind, stripes), |key| key.starts_with("transformer_blocks") && key.ends_with(".weight") && !key.contains("norm")).unwrap();
        let mut weights = MemoryWeightResolver::new();
        for weight in &shapes.weights {
            let shape: Vec<usize> = weight.shape.to_u64_vec().into_iter().map(|len| len as usize).collect();
            weights.insert_shaped("model", &weight.key, shape, if weight.quantizable { WeightEncoding::Int8 } else { WeightEncoding::Bf16 }).unwrap();
        }
        let graph = step(&c, &weights, [8, 8, 12], behind, stripes);
        for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
            let ladder = compile_plan_ladder_prepared(&graph, target, &budget, |_, _| Ok(1 << 20)).unwrap();
            for plan in ladder.plans().unwrap() {
                bind_cuda_plan(&graph, plan).unwrap_or_else(|e| panic!("{behind} behind, {stripes} parts, {target}: {e}"));
            }
        }
    }
}

/// Weights of any shape, the blocks' in 8 bits.
struct InEightBits;

impl WeightResolver for InEightBits {
    fn resolve(&self, _: &str, key: &str) -> AuthorResult<WeightMeta> {
        let of_block = key.contains("transformer_blocks") && key.ends_with(".weight") && !key.contains("norm");
        Ok(WeightMeta::new(2, if of_block { WeightEncoding::Int8 } else { WeightEncoding::Bf16 }))
    }

    fn contains(&self, _: &str, _: &str) -> bool {
        true
    }
}

#[test]
fn plans_at_cards() {
    let (video, audio) = (Stream { heads: 32, head_dim: 128 }, Stream { heads: 32, head_dim: 64 });
    let c = TransformerConfig { video, audio, layers: 2, eps: 1e-6, rope_theta: 1e4, longest: [20.0, 2048.0, 2048.0] };
    for (what, latents) in [("720p, 5 s", [16, 22, 40]), ("720p, 20 s", [61, 22, 40]), ("1080p, 12 s", [37, 34, 60])] {
        for stripes in [1, 8] {
            strassen::exec::finer::at_cards(&format!("LTX 2.5 {what}, feed-forward in {stripes}"), &step(&c, &InEightBits, latents, 0, stripes), ExecTarget::Sm120, |_, _| 1 << 20);
        }
    }
}

/// A run is let in by what [`least_step_bytes`] says, and then has to fit, on a card with more memory as well, where the tokens go in
/// fewer parts.
#[test]
fn a_step_fits_wherever_it_is_let_in() {
    const GIB: u64 = 1 << 30;
    let (video, audio) = (Stream { heads: 32, head_dim: 128 }, Stream { heads: 32, head_dim: 64 });
    let c = TransformerConfig { video, audio, layers: 2, eps: 1e-6, rope_theta: 1e4, longest: [20.0, 2048.0, 2048.0] };
    let block = 270 << 20;
    for (what, latents) in [("720p, 5 s", [16, 22, 40]), ("720p, 20 s", [61, 22, 40]), ("4:1 at 720p, 20 s", [61, 16, 64]), ("3.85:1 at 1080p, 12 s", [37, 24, 92])] {
        let counted = least_step_bytes(latents.iter().product());
        for usable in [counted + block, 6 * GIB, 9 * GIB, 12 * GIB, 16 * GIB] {
            let budget = HardwareBudget { usable_vram_bytes: usable, vram_cap_bytes: None, steps: 3 };
            let parts = recommend_ffn_row_stripes(&budget, latents.iter().product(), 4 * video.width());
            let policy = PlanSearchPolicy { tight: true, ..PlanSearchPolicy::default() };
            let graph = step(&c, &InEightBits, latents, 0, parts);
            let plans = compile_plan_ladder_prepared_with_policy(&graph, ExecTarget::Sm120, &budget, policy, |_, _| Ok(1 << 20)).unwrap();
            // What a step reads stays beside its plan, and so do the sampler's latents and noise in F32.
            let read: u64 = graph.inputs.iter().map(|&value| graph.value_desc(value).unwrap().byte_len().unwrap()).sum();
            let tokens: usize = latents.iter().product();
            let needs = plans.least_bytes().unwrap() + read + (3 * 4 * 128 * tokens) as u64;
            println!("{what}: {parts} parts need {} MiB of {}, counted {}", needs >> 20, usable >> 20, counted >> 20);
            assert!(needs + block <= usable, "{what} in {parts} parts needs {needs} of {usable}");
            assert!(parts < 8 || needs <= counted, "{what} needs {needs}, and only {counted} are counted");
        }
    }
}
