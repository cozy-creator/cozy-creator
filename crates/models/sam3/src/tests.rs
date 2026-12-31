//! The network against the names and shapes of the real checkpoint (`weights.txt`, a line for each kind of tensor: its name, shape
//! and how many there are), planned for cards of two kinds with 6 GB.

use std::collections::BTreeSet;

use strassen::author::{MemoryWeightResolver, derive_manifest_from_graph};
use strassen::exec::{ExecTarget, HardwareBudget, OpGraph, TensorDesc, WeightEncoding, bind_cuda_plan, compile_plan_ladder_prepared};
use strassen::prelude::*;

use crate::config::{GRID, QUERIES, SIDE, Sam3Config, WIDTH, WINDOW};
use crate::model::{self, Looks, Seen};

const CONFIG: Sam3Config = Sam3Config { picture: 32, text: 24, geometry: 3, encoder: 6, decoder: 6 };

fn checkpoint() -> (MemoryWeightResolver, BTreeSet<String>) {
    let (mut weights, mut names) = (MemoryWeightResolver::new(), BTreeSet::new());
    for line in include_str!("weights.txt").lines() {
        let mut parts = line.split(' ');
        let (name, shape) = (parts.next().unwrap(), parts.next().unwrap());
        let shape: Vec<usize> = shape.split('x').map(|n| n.parse().unwrap()).collect();
        for n in 0..parts.next().map_or(1, |n| n.parse().unwrap()) {
            let name = name.replace("{}", &n.to_string());
            let encoding = if Sam3Config::weight_dtype(&name) == DType::Bf16 { WeightEncoding::Bf16 } else { WeightEncoding::F32 };
            weights.insert_shaped("model", &name, shape.clone(), encoding).unwrap();
            names.insert(name);
        }
    }
    (weights, names)
}

fn numbers(shape: &[usize]) -> TensorDesc {
    TensorDesc::contiguous(shape.to_vec(), DType::F32)
}

#[test]
fn every_part_has_its_weights_and_fits_a_6_gb_card() {
    let (weights, names) = checkpoint();
    let mut used = BTreeSet::new();
    let mut check = |part: &str, graph: AuthorResult<OpGraph>| {
        let graph = graph.unwrap_or_else(|e| panic!("{part}: {e}"));
        used.extend(derive_manifest_from_graph(&graph, |_| false).unwrap().weights.iter().map(|weight| weight.key.clone()));
        let budget = HardwareBudget { usable_vram_bytes: 5 << 30, vram_cap_bytes: Some(5 << 30), pcie_h2d_gbps: 12.0, steps: 1, block_compute_ms_hint: 1.0 };
        for card in [ExecTarget::Sm89, ExecTarget::Sm120] {
            let ladder = compile_plan_ladder_prepared(&graph, card, &budget, |_, _| Ok(64 << 20)).unwrap_or_else(|e| panic!("{part} on {card}: {e}"));
            for plan in ladder.plans().unwrap() {
                bind_cuda_plan(&graph, plan).unwrap_or_else(|e| panic!("{part} on {card}: {e}"));
            }
        }
    };
    let (tokens, words) = (GRID * GRID, 5);
    let table = |side: usize| numbers(&[side * side, 32]);
    let rgb = TensorDesc::new(vec![1, 3, SIDE, SIDE], DType::F32, Layout::Nchw);
    check("picture", Ops::record_multi(&[("rgb", rgb), ("a", table(GRID)), ("b", table(GRID)), ("c", table(WINDOW)), ("d", table(WINDOW))], &weights, |ops, x| {
        let seen = model::picture(ops, &CONFIG, x[0], [x[1], x[2]], [x[3], x[4]])?;
        Ok(model::sizes(ops, seen)?.to_vec())
    }));
    check("name", Ops::record_multi(&[("words", TensorDesc::contiguous(vec![1, words], DType::I32))], &weights, |ops, x| Ok(vec![model::name(ops, &CONFIG, x[0])?])));
    let (seen, name) = (numbers(&[1, tokens, WIDTH]), numbers(&[1, words, WIDTH]));
    check("reading", Ops::record_multi(&[("tokens", seen.clone()), ("places", seen.clone()), ("name", name)], &weights, |ops, x| {
        let seen = Seen { tokens: x[0], places: x[1] };
        let asked = model::asked(ops, &CONFIG, x[2], seen)?;
        Ok(vec![asked, model::minded(ops, &CONFIG, seen, asked)?])
    }));
    check("beginning", Ops::record_multi(&[], &weights, |ops, _| Ok(vec![model::queries(ops)?, model::first_boxes(ops)?])));
    let (x, near, asked) = (numbers(&[1, 1 + QUERIES, WIDTH]), numbers(&[QUERIES, GRID, 2]), numbers(&[1, words + 1, WIDTH]));
    for layer in 0..CONFIG.decoder {
        let inputs = [("x", x.clone()), ("waves", numbers(&[QUERIES, 2 * WIDTH])), ("across", near.clone()), ("down", near.clone()), ("tokens", seen.clone()), ("places", seen.clone()), ("asked", asked.clone())];
        check("step", Ops::record_multi(&inputs, &weights, |ops, v| {
            Ok(model::step(ops, layer, v[0], Looks { waves: v[1], across: v[2], down: v[3] }, Seen { tokens: v[4], places: v[5] }, v[6])?.to_vec())
        }));
    }
    check("end", Ops::record_multi(&[("x", x), ("asked", asked.clone())], &weights, |ops, v| Ok(model::found(ops, v[0], v[1])?.to_vec())));
    let plane = |times: usize| TensorDesc::new(vec![1, WIDTH, times * GRID, times * GRID], DType::Bf16, Layout::Nchw);
    check("outlines", Ops::record_multi(&[("minded", seen), ("asked", asked), ("large", plane(4)), ("middle", plane(2)), ("some", numbers(&[1, 8, WIDTH]))], &weights, |ops, v| {
        Ok(vec![model::outlines(ops, v[0], v[1], [v[2], v[3]], v[4])?])
    }));
    // What the makers have for examples in the picture, and for a mask of all of them at once, which nothing asks for yet; and a third size's norm.
    let unread: Vec<&String> = names.difference(&used).filter(|name| {
        !["geometry_encoder.boxes_", "geometry_encoder.points_", "geometry_encoder.label_embed", "geometry_encoder.img_pre_norm", "segmentation_head.semantic_seg_head", "segmentation_head.pixel_decoder.conv_layers.2", "segmentation_head.pixel_decoder.norms.2"].iter().any(|part| name.starts_with(part))
    }).collect();
    assert!(unread.is_empty(), "{unread:?}");
}
