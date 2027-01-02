//! MAGI-2's transformer as `models/magi-2` reads it. The maker stores the weights of a layer's three kinds of row in one tensor, the gates of
//! an MLP as every second row, all heads' experts in one tensor with the input first, and the hyper-connections' matrices turned. Here each
//! kind and each head has tensors of its own, outputs first and gates before the other half.
//!
//! The Flagship's weights get the same names. Its experts may come in 4 bits, as ComfyUI's `asym_w4a8_int8` in the maker's tensors.
//!
//! The Preview's sound comes from Stable Audio Open, the Flagship's from EAR-VAE. Of both only the decoder is taken.

use std::sync::Arc;

use super::carriers::{Folded, FoldedPart};
use super::source::{Derive, SourceSet, Tensor};

/// The format an import that did it names (`SourceFormat`).
pub(crate) const FORMAT: &str = "sand-ai.magi-2";
/// This rule's identity in the tables' digest: changed whenever what it writes is.
pub(crate) const RULE: &str = "sand-ai.magi-2/3";

/// A weight that only its transformer has, as it's written here.
pub(crate) const MARK: &str = "block.layers.0.mhc_phi_fused_attn.weight";
/// The same of the Flagship.
pub(crate) const FLAGSHIP_MARK: &str = "block.layers.0.mhc_phi_fused_attn.video.weight";

/// A weight of each transformer as its maker names it.
const STREAMS: &str = "block.layers.0.mhc_phi_fused_attn";
const FLAGSHIP: &str = "block.layers.0.mhc_attn.proj.weight";

const KINDS: [&str; 3] = ["video", "audio", "text"];

/// Every group that is one. Whether there was any.
pub(crate) fn split(set: &mut SourceSet) -> bool {
    // Without the transformer it's Stable Audio Open by itself, and stays whole.
    let any = set.groups.iter().any(|group| group.tensors.contains_key(STREAMS) || group.tensors.contains_key(FLAGSHIP));
    if !any {
        return false;
    }
    for group in &mut set.groups {
        if group.tensors.contains_key("pretransform.model.decoder.layers.1.layers.0.alpha") {
            let all = std::mem::take(&mut group.tensors).into_iter();
            group.tensors = all.filter_map(|(key, tensor)| Some((key.strip_prefix("pretransform.model.").filter(|key| key.starts_with("decoder."))?.to_owned(), tensor))).collect();
            continue;
        }
        if group.tensors.contains_key("transformers.layers.0.pre_norm.gamma") {
            // Its decoder begins with a small transformer. The norms' `beta` is always 0.
            group.tensors = std::mem::take(&mut group.tensors).into_iter().filter(|(key, _)| !key.starts_with("encoder.") && !key.ends_with("_norm.beta") && !key.ends_with("inv_freq")).map(|(key, tensor)| (key.replace("_norm.gamma", "_norm.weight"), tensor)).collect();
            continue;
        }
        if group.tensors.contains_key(FLAGSHIP) {
            let outer: Vec<String> = group.tensors.keys().filter_map(|k| Some(k.strip_suffix("mlp.gate_up_proj.weight")?.to_owned())).collect();
            let of = |end: &str, axis: usize| group.tensors.iter().find(|(key, _)| key.ends_with(end)).and_then(|(_, t)| t.shape.get(axis).copied()).unwrap_or(1);
            let heads = (of(".mlp.split_linear.weight", 0) / of(".moe_mlp.router.weight", 1)).max(1);
            group.tensors = std::mem::take(&mut group.tensors).into_iter().flat_map(|(key, tensor)| flagship(&key, tensor, heads, &outer)).collect();
            continue;
        }
        let (Some(streams), Some(norm)) = (group.tensors.get(STREAMS), group.tensors.get("block.layers.0.attention.q_norm.weight")) else { continue };
        let [all, _] = streams.shape[..] else { continue };
        let head_dim = norm.shape[0] / 3;
        let heads = group.tensors.iter().find(|(key, _)| key.ends_with(".moe_mlp.W_gate")).map_or(1, |(_, w)| all / 4 / w.shape[1]);
        let outer: Vec<String> = group.tensors.iter().filter(|(k, t)| k.ends_with(".q_norm.weight") && t.shape[0] == 3 * head_dim).map(|(k, _)| k.replace("attention.q_norm.weight", "")).collect();
        group.tensors = std::mem::take(&mut group.tensors).into_iter().flat_map(|(key, tensor)| one(&key, tensor, heads, &outer)).collect();
    }
    any
}

fn one(key: &str, t: Tensor, heads: u64, outer: &[String]) -> Vec<(String, Tensor)> {
    if let Some((layer, of)) = key.split_once(".mlp.moe_mlp.") {
        // Inference takes the running mean of the experts' biases.
        let name = match of {
            "gate" => "gate.weight",
            "W_gate" => "gate_proj.weight",
            "W_up" => "up_proj.weight",
            "W_down" => "down_proj.weight",
            "router.expert_bias_ema" => "expert_bias",
            _ => return Vec::new(),
        };
        let Some(layer) = layer.rsplit('.').next().and_then(|n| n.parse::<u64>().ok()) else { return vec![(key.to_owned(), t)] };
        let own = |head| {
            let part = rows(&t, head, heads);
            (format!("block.heads.{}.{name}", layer * heads + head), if of.starts_with('W') { turned(part) } else { part })
        };
        return (0..heads).map(own).collect();
    }
    if key.contains(".mhc_phi_fused_") {
        return vec![(format!("{key}.weight"), turned(t))];
    }
    if let Some(layer) = key.strip_suffix(".mlp.merge_linear.weight") {
        return vec![(format!("{}.merge_linear.weight", layer.replace("block.layers", "block.merges")), t)];
    }
    if key == "pre_adapter.rope.bands" {
        return Vec::new();
    }
    let gated = ["up_gate_proj.weight", "shared_expert_fc1.weight"].iter().any(|name| key.ends_with(name));
    let halves = |t| if gated { gates_first(t) } else { t };
    let by_kind = key.contains(".modality_specific") || key.ends_with(".mlp.pre_norm.weight") || outer.iter().any(|layer| key.starts_with(layer.as_str()));
    match key.strip_suffix(".weight") {
        Some(stem) if by_kind => KINDS.iter().zip(0..).map(|(kind, i)| (format!("{stem}.{kind}.weight"), halves(rows(&t, i, 3)))).collect(),
        _ => vec![(key.to_owned(), halves(t))],
    }
}

fn flagship(key: &str, t: Tensor, heads: u64, outer: &[String]) -> Vec<(String, Tensor)> {
    if let Some((layer, of)) = key.split_once(".mlp.moe_mlp.") {
        let Some(layer) = layer.rsplit('.').next().and_then(|n| n.parse::<u64>().ok()) else { return vec![(key.to_owned(), t)] };
        let of = of.strip_suffix(".weight").unwrap_or(of);
        let own = |head| -> Vec<(String, Tensor)> {
            let (part, at) = (rows(&t, head, heads), format!("block.heads.{}", layer * heads + head));
            match of {
                "router" => vec![(format!("{at}.gate.weight"), part)],
                "router.expert_bias" => vec![(format!("{at}.expert_bias"), part)],
                "W_gate_up" => vec![(format!("{at}.gate_proj.weight"), half(&part, 0)), (format!("{at}.up_proj.weight"), half(&part, 1))],
                "W_down" => vec![(format!("{at}.down_proj.weight"), part)],
                _ => Vec::new(),
            }
        };
        return (0..heads).flat_map(own).collect();
    }
    for part in ["attn", "mlp"] {
        if let Some(layer) = key.strip_suffix(&format!(".mhc_{part}.proj.weight")) {
            let stem = format!("{layer}.mhc_phi_fused_{part}");
            return if outer.iter().any(|o| key.starts_with(o.as_str())) { by_kind(&stem, &t) } else { vec![(format!("{stem}.weight"), t)] };
        }
        if let Some(layer) = key.strip_suffix(&format!(".mhc_{part}.bias")) {
            // 4 for what a layer reads, 4 for where it goes, 4 x 4 for how the streams mix.
            let sixth = |from: u64, count: u64, shape: &[u64]| {
                let len = t.len / 6;
                Tensor { shape: shape.to_vec(), start: t.start + from * len, len: count * len, ..t.clone() }
            };
            return [("pre", sixth(0, 1, &[4])), ("post", sixth(1, 1, &[4])), ("res", sixth(2, 4, &[4, 4]))].map(|(what, t)| (format!("{layer}.mhc_bias_{what}_{part}"), t)).into();
        }
    }
    if key.ends_with(".attention.sinks") {
        return vec![(key.to_owned(), Tensor { shape: [&[1], &t.shape[..]].concat(), ..t })];
    }
    let Some(stem) = key.strip_suffix(".weight") else { return vec![(key.to_owned(), t)] };
    if let Some(layer) = stem.strip_suffix(".mlp.merge_linear") {
        return vec![(format!("{}.merge_linear.weight", layer.replace("block.layers", "block.merges")), t)];
    }
    let renamed = [
        (".mlp.gate_up_proj", ".mlp.up_gate_proj"),
        (".mlp.shared_gate_up_proj", ".mlp.shared_expert_fc1"),
        (".mlp.shared_down_proj", ".mlp.shared_expert_fc2"),
        (".mlp.modality_gate_up_proj", ".mlp.modality_specific_shared_expert_fc1"),
        (".mlp.modality_down_proj", ".mlp.modality_specific_shared_expert_fc2"),
    ];
    let stem = renamed.iter().find_map(|(from, to)| Some(format!("{}{to}", stem.strip_suffix(from)?))).unwrap_or_else(|| stem.to_owned());
    if stem.contains(".modality_specific") || stem.ends_with(".mlp.pre_norm") || outer.iter().any(|o| key.starts_with(o.as_str())) { by_kind(&stem, &t) } else { vec![(format!("{stem}.weight"), t)] }
}

fn by_kind(stem: &str, t: &Tensor) -> Vec<(String, Tensor)> {
    KINDS.iter().zip(0..).map(|(kind, i)| (format!("{stem}.{kind}.weight"), rows(t, i, 3))).collect()
}

/// The first or the second half of each expert's rows, `t` being `[experts, rows, columns]`.
fn half(t: &Tensor, second: u64) -> Tensor {
    let experts = t.shape[0];
    let cut = |t: &Tensor, shape: &[u64]| {
        let len = t.len / experts / 2;
        let of = |expert: u64| (t.start + (2 * expert + second) * len, len);
        let derive = Derive { with: (1..experts).map(of).collect(), len: len * experts, f: Arc::new(|parts: &[&[u8]]| parts.concat()) };
        Tensor { shape: [&[experts, shape[1] / 2], &shape[2..]].concat(), start: of(0).0, len, derive: Some(derive), encoded: None, ..t.clone() }
    };
    with_parts(t, cut(t, &t.shape), |part| cut(&part.at, &part.shape))
}

/// `made` of `t`, and if `t` is encoded, each part with its rows made by `of`. A codebook has none.
fn with_parts(t: &Tensor, made: Tensor, of: impl Fn(&FoldedPart) -> Tensor) -> Tensor {
    let encoded = t.encoded.as_ref().map(|folded| {
        let parts = folded.parts.iter().map(|part| {
            if part.shape.first() != t.shape.first() {
                return part.clone();
            }
            let at = of(part);
            FoldedPart { shape: at.shape.clone(), at, ..part.clone() }
        });
        Box::new(Folded { encoding: folded.encoding.clone(), shape: made.shape.clone(), parts: parts.collect() })
    });
    Tensor { encoded, ..made }
}

/// The `i`th of `parts` equal parts of its rows.
fn rows(t: &Tensor, i: u64, parts: u64) -> Tensor {
    let cut = |t: &Tensor, shape: &[u64]| {
        let len = t.len / parts;
        Tensor { shape: [&[shape[0] / parts], &shape[1..]].concat(), start: t.start + i * len, len, encoded: None, ..t.clone() }
    };
    with_parts(t, cut(t, &t.shape), |part| cut(&part.at, &part.shape))
}

fn derived(t: Tensor, shape: Vec<u64>, f: impl Fn(&[u8]) -> Vec<u8> + Send + Sync + 'static) -> Tensor {
    let derive = Derive { with: Vec::new(), len: t.len, f: Arc::new(move |parts: &[&[u8]]| f(parts[0])) };
    Tensor { shape, derive: Some(derive), ..t }
}

/// Its even rows, then its odd ones.
fn gates_first(t: Tensor) -> Tensor {
    let (shape, row) = (t.shape.clone(), (t.len / t.shape[0]) as usize);
    derived(t, shape, move |bytes| {
        let of = |odd: usize| bytes.chunks_exact(row).skip(odd).step_by(2);
        of(0).chain(of(1)).flatten().copied().collect()
    })
}

/// Its last two axes exchanged.
fn turned(t: Tensor) -> Tensor {
    let mut shape = t.shape.clone();
    let at = shape.len() - 2;
    let (r, c) = (shape[at] as usize, shape[at + 1] as usize);
    shape.swap(at, at + 1);
    let size = (t.len / t.shape.iter().product::<u64>()) as usize;
    derived(t, shape, move |bytes| {
        let mut out = vec![0; bytes.len()];
        for (from, to) in bytes.chunks_exact(r * c * size).zip(out.chunks_exact_mut(r * c * size)) {
            for (i, x) in from.chunks_exact(size).enumerate() {
                to[(i % c * r + i / c) * size..][..size].copy_from_slice(x);
            }
        }
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::Dtype;
    use crate::import::source::Group;

    fn group(folder: &str, tensors: &[(&str, &[u64])]) -> Group {
        let tensor = |shape: &[u64]| Tensor { dtype: Dtype::F32, shape: shape.to_vec(), file: 0, start: 0, len: 4 * shape.iter().product::<u64>(), encoded: None, derive: None };
        Group { folder: folder.into(), stem: "model".into(), tensors: tensors.iter().map(|(key, shape)| ((*key).to_owned(), tensor(shape))).collect(), metadata: Default::default() }
    }

    #[test]
    fn stable_audio_gives_up_all_but_its_decoder_only_beside_magi_2() {
        let sound = || group("audio_vae", &[("pretransform.model.decoder.layers.1.layers.0.alpha", &[1]), ("model.model.transformer.layers.0.weight", &[1])]);
        let keys = |group: &Group| group.tensors.keys().cloned().collect::<Vec<_>>();
        let set = |groups: Vec<Group>| {
            let mut set = SourceSet::default();
            set.groups = groups;
            set
        };
        let mut alone = set(vec![sound()]);
        assert!(!split(&mut alone));
        assert_eq!(keys(&alone.groups[0]), keys(&sound()));
        let transformer = group("transformer", &[(STREAMS, &[32, 24]), ("block.layers.0.attention.q_norm.weight", &[12])]);
        let mut beside = set(vec![sound(), transformer]);
        assert!(split(&mut beside));
        assert_eq!(keys(&beside.groups[0]), ["decoder.layers.1.layers.0.alpha"]);
        let ear = group("audio_vae", &["decoder.layers.1.layers.0.alpha", "encoder.layers.0.bias", "transformers.layers.0.pre_norm.beta", "transformers.layers.0.pre_norm.gamma", "transformers.rotary_pos_emb.inv_freq"].map(|key| (key, &[1][..])));
        let mut beside = set(vec![ear, group("transformer", &[(FLAGSHIP, &[72, 24])])]);
        assert!(split(&mut beside));
        assert_eq!(keys(&beside.groups[0]), ["decoder.layers.1.layers.0.alpha", "transformers.layers.0.pre_norm.weight"]);
        assert!(beside.groups[1].tensors.contains_key(MARK));
    }
}
