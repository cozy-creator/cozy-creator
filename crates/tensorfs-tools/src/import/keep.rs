//! An import decides each plain F32 tensor's width per component, from that component's own stored weights:
//! - A component whose weights are mostly BF16 stores its stray F32 tensors as BF16, unless the class it loads into
//!   keeps them at F32 by its own published rule.
//! - MAGI-2's transformer keeps its F32 as stored, as its maker's code loads each weight in the width that the file has (`magi_2`).
//! - Any other component keeps its F32 as stored: a component stored in F32 is one its authors load in F32, and
//!   narrowing F32 to F16 can overflow.
//!
//! The rules are upstream's, stored compactly in `keeps.json` (omitting empty `{}` classes and
//! unread `transformers.*.fp32` lists), and matched as upstream's loaders match them at BF16:
//! - Diffusers' `_keep_in_fp32_modules`: an entry equal to one of the key's dot-separated parts.
//! - Transformers' `_keep_in_fp32_modules_strict`: an entry found in the key, `*` standing for any run. Its
//!   `_keep_in_fp32_modules` applies at F16 only.
//!
//! For known upstream libraries (`diffusers`, `transformers`), classes absent from `keeps.json` have no
//! BF16 F32-keep exceptions (stray F32 tensors narrow to BF16). A class of any other library (or an
//! unnamed class) keeps every tensor as stored.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde::Deserialize;

use super::engine::Planned;
use super::Folder;
use crate::format::{ClassRef, Dtype};

pub(crate) const KEEPS: &str = include_str!("../../keeps.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTable {
    #[serde(rename = "versions")]
    _versions: BTreeMap<String, String>,
    libraries: BTreeMap<String, Vec<(Vec<String>, Vec<String>)>>,
}

struct LibraryRules {
    exact: BTreeMap<String, Vec<String>>,
    /// Sorted by prefix length descending so the longest matching `Prefix*` rule wins.
    prefixes: Vec<(String, Vec<String>)>,
}

impl LibraryRules {
    fn patterns(&self, class_name: &str) -> &[String] {
        if let Some(exact) = self.exact.get(class_name) {
            return exact;
        }
        for (prefix, patterns) in &self.prefixes {
            if class_name.starts_with(prefix.as_str()) {
                return patterns;
            }
        }
        &[]
    }
}

struct Table {
    libraries: BTreeMap<String, LibraryRules>,
}

static TABLE: LazyLock<Table> = LazyLock::new(|| {
    let raw: RawTable = serde_json::from_str(KEEPS).expect("keeps.json parses");
    let mut libraries = BTreeMap::new();
    for (lib, entries) in raw.libraries {
        let mut exact = BTreeMap::new();
        let mut prefixes = Vec::new();
        for (patterns, classes) in entries {
            for class in classes {
                if let Some(prefix) = class.strip_suffix('*') {
                    prefixes.push((prefix.to_owned(), patterns.clone()));
                } else {
                    exact.insert(class, patterns.clone());
                }
            }
        }
        prefixes.sort_by_key(|(prefix, _)| Reverse(prefix.len()));
        libraries.insert(lib, LibraryRules { exact, prefixes });
    }
    Table { libraries }
});

/// Whether `class` keeps `key` at F32 when loaded at BF16; none for an unknown library or unnamed class.
fn kept(class: &ClassRef, key: &str) -> Option<bool> {
    if class.name.is_empty() {
        return None;
    }
    let lib = TABLE.libraries.get(&class.library)?;
    let patterns = lib.patterns(&class.name);
    Some(match class.library.as_str() {
        "diffusers" => patterns.iter().any(|m| key.split('.').any(|part| part == m)),
        _ => patterns.iter().any(|m| found(m, key)),
    })
}

/// `pattern` somewhere in `key`, each `*` any run.
fn found(pattern: &str, key: &str) -> bool {
    let first = pattern.split('*').next().unwrap_or_default();
    (0..=key.len()).filter(|i| key.is_char_boundary(*i) && key[*i..].starts_with(first)).any(|i| {
        let mut rest = &key[i + first.len()..];
        pattern.split('*').skip(1).all(|piece| match rest.find(piece) {
            Some(at) => {
                rest = &rest[at + piece.len()..];
                true
            }
            None => false,
        })
    })
}

/// The float holding most of each component's planned elements (an encoded tensor by its logical dtype); of two
/// holding the same, the wider.
fn widths(planned: &[Planned]) -> BTreeMap<String, Dtype> {
    let mut held: BTreeMap<&str, BTreeMap<&Dtype, u64>> = BTreeMap::new();
    for p in planned.iter().filter(|p| matches!(p.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64)) {
        *held.entry(p.component.as_str()).or_default().entry(&p.dtype).or_default() += p.shape.iter().product::<u64>();
    }
    (held.into_iter())
        .filter_map(|(c, by)| Some((c.to_owned(), by.into_iter().max_by_key(|(_, n)| *n)?.0.clone())))
        .collect()
}

/// What became of one component's plain F32 tensors.
#[derive(Default)]
struct Done {
    narrowed: u64,
    /// The narrowed tensors' F32 bytes.
    bytes: u64,
    /// Kept by the class's rule.
    ruled: u64,
    /// Kept: the table holds no rule for the class.
    unknown: u64,
    /// Kept: not one range of the source's bytes (`Planned::narrow`).
    unread: u64,
    /// Kept: the component's own width isn't BF16.
    own: u64,
}

/// Narrows to BF16 every plain F32 tensor of a mostly-BF16 component that its class does not keep, and says in one
/// line what became of each component's F32 (none for a model with no BF16 component).
pub(crate) fn narrow(planned: &mut [Planned], components: &[Folder]) -> Option<String> {
    let widths = widths(planned);
    if !widths.values().any(|w| *w == Dtype::BF16) {
        return None;
    }
    let classes: BTreeMap<&str, &ClassRef> = components.iter().map(|c| (c.name.as_str(), &c.class)).collect();
    let magi_2: Vec<String> = planned.iter().filter(|p| [super::magi_2::MARK, super::magi_2::FLAGSHIP_MARK].contains(&p.key.as_str())).map(|p| p.component.clone()).collect();
    let mut done: BTreeMap<String, Done> = BTreeMap::new();
    for p in planned.iter_mut().filter(|p| p.dtype == Dtype::F32 && p.encoding.is_none()) {
        let entry = done.entry(p.component.clone()).or_default();
        if widths.get(&p.component) != Some(&Dtype::BF16) {
            entry.own += 1;
            continue;
        }
        let bytes = 4 * p.shape.iter().product::<u64>();
        match classes.get(p.component.as_str()).and_then(|c| if magi_2.contains(&p.component) { Some(true) } else { kept(c, &p.key) }) {
            None => entry.unknown += 1,
            Some(true) => entry.ruled += 1,
            Some(false) if p.narrow(&Dtype::BF16) => {
                entry.narrowed += 1;
                entry.bytes += bytes;
            }
            Some(false) => entry.unread += 1,
        }
    }
    let mb = |b: u64| b as f64 / 1e6;
    let said: Vec<String> = (done.into_iter())
        .map(|(c, d)| {
            let class = classes.get(c.as_str()).map_or("", |c| c.name.as_str());
            if d.own > 0 {
                let width = widths.get(&c).map_or("", Dtype::name);
                return format!("{c}: {} F32 tensors kept as stored, {width} being its component's own width", d.own);
            }
            if d.unknown > 0 {
                let n = d.unknown;
                return format!("{c}: {n} F32 tensors kept as stored: no published rule is known for its class ({class})");
            }
            let mut line = format!(
                "{c}: {} F32 tensors stored as BF16 ({:.1} MB to {:.1} MB), {} kept at F32 by {class}'s published rule",
                d.narrowed,
                mb(d.bytes),
                mb(d.bytes / 2),
                d.ruled
            );
            if d.unread > 0 {
                line += &format!(", {} kept as stored (not one range of the source's bytes)", d.unread);
            }
            line
        })
        .collect();
    (!said.is_empty()).then(|| format!("width: {}", said.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cls(library: &str, name: &str) -> ClassRef {
        ClassRef::new(library, "", name)
    }

    #[test]
    fn magi_2_keeps_the_width_its_maker_stored() {
        use super::super::engine::{PlannedPart, Reading, Runs};
        let plan = |key: &str, dtype: Dtype, numel: u64| Planned {
            component: "transformer".into(),
            key: key.into(),
            dtype: dtype.clone(),
            shape: vec![numel],
            encoding: None,
            parts: vec![PlannedPart {
                role: String::new(),
                dtype: dtype.clone(),
                shape: vec![numel],
                read: Reading { file: 0, start: 0, len: 4 * numel, unit: 4, runs: Runs::contiguous(numel), source: dtype, cast: None, inline: None, derive: None },
            }],
        };
        let folder = Folder { name: "transformer".into(), class: cls("diffusers", "Transformer"), ..Folder::default() };
        for (mark, width) in [(super::super::magi_2::MARK, Dtype::F32), ("something.else", Dtype::BF16)] {
            let mut planned = [plan("block.layers.0.attention.linear_qkv.video.weight", Dtype::BF16, 64), plan("pre_adapter.video_embedder.weight", Dtype::F32, 8), plan(mark, Dtype::F32, 8)];
            narrow(&mut planned, std::slice::from_ref(&folder));
            assert_eq!(planned[1].dtype, width, "{mark}");
        }
    }

    #[test]
    fn compact_keeps_table_matches_diffusers_transformers_and_missing_defaults() {
        // Diffusers: explicit F32 keep rules match exact dot-separated segments.
        let h3 = cls("diffusers", "MiniMaxH3Transformer3DModel");
        assert_eq!(kept(&h3, "time_embedder.linear.weight"), Some(true));
        assert_eq!(kept(&h3, "transformer_blocks.0.rope.freqs"), Some(true));
        assert_eq!(kept(&h3, "transformer_blocks.0.attn.to_q.weight"), Some(false));

        let flux3 = cls("diffusers", "Flux3Transformer2DModel");
        assert_eq!(kept(&flux3, "mode_blocks.image.0.attn.norm_q.weight"), Some(true));
        assert_eq!(kept(&flux3, "mode_blocks.image.0.attn.to_q.weight"), Some(false));

        // Diffusers classes with no keep exceptions default to Some(false) (narrow stray F32).
        let unet = cls("diffusers", "UNet2DConditionModel");
        assert_eq!(kept(&unet, "time_embedder.weight"), Some(false));
        let flux2 = cls("diffusers", "Flux2Transformer2DModel");
        assert_eq!(kept(&flux2, "norm_q.weight"), Some(false));

        // Transformers: prefix rules match subclasses and longest-prefix overrides win.
        let ds3 = cls("transformers", "DeepseekV3ForCausalLM");
        assert_eq!(kept(&ds3, "model.layers.0.mlp.gate.e_score_correction_bias"), Some(true));
        assert_eq!(kept(&ds3, "model.layers.0.self_attn.q_proj.weight"), Some(false));

        let ink1 = cls("transformers", "InklingModel");
        assert_eq!(kept(&ink1, "model.layers.0.attn_sconv.weight"), Some(true));
        assert_eq!(kept(&ink1, "model.layers.0.mlp.gate.weight"), Some(false));

        let ink2 = cls("transformers", "Inkling2Model");
        assert_eq!(kept(&ink2, "model.layers.0.mlp.gate.weight"), Some(true));
        assert_eq!(kept(&ink2, "model.layers.0.attn_sconv.weight"), Some(false));

        // Explicit empty overrides exclude non-inheriting sibling families.
        let vox = cls("transformers", "VoxtralModel");
        assert_eq!(kept(&vox, "encoder.embed_positions.weight"), Some(true));
        let vox_rt = cls("transformers", "VoxtralRealtimeModel");
        assert_eq!(kept(&vox_rt, "encoder.embed_positions.weight"), Some(false));

        let pocket = cls("transformers", "PocketTTSModel");
        assert_eq!(kept(&pocket, "latent_mean"), Some(true));
        let pocket_tok = cls("transformers", "PocketTTSAudioTokenizerModel");
        assert_eq!(kept(&pocket_tok, "latent_mean"), Some(false));

        let nemotron = cls("transformers", "NemotronHModel");
        assert_eq!(kept(&nemotron, "e_score_correction_bias"), Some(true));
        let nemotron_omni = cls("transformers", "NemotronH_Omni_Reasoning_V3");
        assert_eq!(kept(&nemotron_omni, "e_score_correction_bias"), Some(false));

        // Transformers classes that previously had `{}` or unread `fp32`-only rules narrow to BF16.
        let qwen3 = cls("transformers", "Qwen3ForCausalLM");
        assert_eq!(kept(&qwen3, "model.layers.0.input_layernorm.weight"), Some(false));

        // Unknown libraries or unnamed classes return None (keep F32 as stored).
        assert_eq!(kept(&cls("minimax_h3", "MiniMaxH3"), "time_embedder.weight"), None);
        assert_eq!(kept(&cls("", ""), "weight"), None);
        assert_eq!(kept(&cls("diffusers", ""), "time_embedder.weight"), None);

        // Compact file stays well under the 5 KiB budget.
        assert!(KEEPS.len() < 5 * 1024, "keeps.json grew to {} bytes", KEEPS.len());
    }
}
