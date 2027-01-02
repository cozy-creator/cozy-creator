//! MAGI-2's transformer as `models/magi-2` reads it. The maker stores the weights of a layer's three kinds of row in one tensor, the gates of
//! an MLP as every second row, all heads' experts in one tensor with the input first, and the hyper-connections' matrices turned. Here each
//! kind and each head has tensors of its own, outputs first and gates before the other half.
//!
//! Its sound comes from Stable Audio Open, of which only the decoder is taken.

use std::sync::Arc;

use super::source::{Derive, SourceSet, Tensor};

/// The format an import that did it names (`SourceFormat`).
pub(crate) const FORMAT: &str = "sand-ai.magi-2-preview";
/// This rule's identity in the tables' digest: changed whenever what it writes is.
pub(crate) const RULE: &str = "sand-ai.magi-2-preview/1";

/// A weight that only its transformer has, as it's written here.
pub(crate) const MARK: &str = "block.layers.0.mhc_phi_fused_attn.weight";

/// The same weight as its maker names it.
const STREAMS: &str = "block.layers.0.mhc_phi_fused_attn";

const KINDS: [&str; 3] = ["video", "audio", "text"];

/// Every group that is one. Whether there was any.
pub(crate) fn split(set: &mut SourceSet) -> bool {
    // Without the transformer it's Stable Audio Open by itself, and stays whole.
    let any = set.groups.iter().any(|group| group.tensors.contains_key(STREAMS));
    if !any {
        return false;
    }
    for group in &mut set.groups {
        if group.tensors.contains_key("pretransform.model.decoder.layers.1.layers.0.alpha") {
            let all = std::mem::take(&mut group.tensors).into_iter();
            group.tensors = all.filter_map(|(key, tensor)| Some((key.strip_prefix("pretransform.model.").filter(|key| key.starts_with("decoder."))?.to_owned(), tensor))).collect();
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

/// The `i`th of `parts` equal parts of its rows.
fn rows(t: &Tensor, i: u64, parts: u64) -> Tensor {
    let (len, mut shape) = (t.len / parts, t.shape.clone());
    shape[0] /= parts;
    Tensor { shape, start: t.start + i * len, len, ..t.clone() }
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
        assert!(beside.groups[1].tensors.contains_key(MARK));
    }
}
