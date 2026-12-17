//! What a header holds, as the lane rule's table reads it (`spec/selection.json`: kinds and their
//! families). The Hub vendors the table byte for byte and picks a release's lane for a machine's
//! hardware with it; here it names a commit's precision family and how GPUs are named.
use std::{collections::BTreeMap, sync::LazyLock};

use serde::{Deserialize, Serialize};

use crate::format::{Body, Dtype, Header};

/// `spec/selection.json`, the parts read here. Unknown fields are ignored.
#[derive(Deserialize)]
struct Table {
    kinds: Vec<Kind>,
    families: BTreeMap<String, Family>,
}

/// A kind (`kind` exactly, or any starting with `prefix`) and its family.
#[derive(Deserialize)]
struct Kind {
    #[serde(default)]
    kind: String,
    #[serde(default)]
    prefix: String,
    family: String,
}

#[derive(Deserialize)]
struct Family {
    bits: u32,
}

static TABLE: LazyLock<Table> =
    LazyLock::new(|| serde_json::from_str(include_str!("../spec/selection.json")).expect("spec/selection.json is the rule's table"));

/// GPUs by name: `sm90`, `sm86+sm89`, `apple9`, or `no GPU`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gpus {
    pub name: String,
    pub capabilities: Vec<String>,
}

impl Gpus {
    /// From each GPU's compute capability (`"9.0"`, `"apple9"`).
    pub fn of(ccs: &[&str]) -> Self {
        let named = |cc: &&str| match cc.starts_with("apple") {
            true => cc.to_string(),
            false => format!("sm{}", cc.replace('.', "")),
        };
        let mut names: Vec<String> = ccs.iter().filter(|cc| !cc.is_empty()).map(named).collect();
        names.sort();
        names.dedup();
        let name = if names.is_empty() { "no GPU".into() } else { names.join("+") };
        Self { name, capabilities: ccs.iter().map(|cc| cc.to_string()).collect() }
    }
}

/// Returns `true` when `key` names a CPU-resident Per-Layer N-gram Embedding (PLE / Engram)
/// table tensor (`per_layer_token_embd.*`, `engram_embd.*`, `embed_tokens_per_layer.*`) that stays
/// in host RAM / demand-paged mmap rather than GPU VRAM.
pub fn is_cpu_resident_tensor(key: &str) -> bool {
    key == "per_layer_token_embd"
        || key.starts_with("per_layer_token_embd.")
        || key == "engram_embd"
        || key.starts_with("engram_embd.")
        || key == "embed_tokens_per_layer"
        || key.starts_with("embed_tokens_per_layer.")
        || key.contains(".embed_tokens_per_layer.")
        || key.ends_with(".embed_tokens_per_layer")
}

/// A header as the rule reads it (spec §7): every kind it holds (an encoded tensor's scheme, a
/// plain one's dtype), its stored bytes, its GPU-resident bytes (excluding CPU-resident PLE /
/// Engram tables), and its family: that of the narrowest kind of the table it holds, with its
/// width (`""`, 0 when it holds none).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Profile {
    pub bits: u32,
    pub family: String,
    pub bytes: u64,
    #[serde(default)]
    pub gpu_bytes: u64,
    pub kinds: Vec<String>,
}

impl Profile {
    pub fn of(header: &Header) -> Self {
        let mut held: BTreeMap<String, u64> = BTreeMap::new();
        let mut gpu_bytes = 0u64;
        for (_, tensor) in header.tensors() {
            let kind = match &tensor.body {
                Body::Encoded { encoding, .. } => encoding.scheme.clone(),
                Body::Data(_) => tensor.dtype.name().to_owned(),
            };
            let stored: u64 = tensor.locations().iter().map(|(_, at)| at.length).sum();
            *held.entry(kind).or_default() += stored;
            if !is_cpu_resident_tensor(&tensor.key) {
                gpu_bytes = gpu_bytes.saturating_add(stored);
            }
        }
        // Its family is the narrowest of the table's widths it holds: an nvfp4 commit that keeps
        // its sensitive layers int8 is 4 bits, however many bytes those layers hold. Of that
        // width, the kind with the most bytes; of equal ones, the first name. An encoded kind the
        // table does not name leaves it none: its width is not this rule's to guess.
        let untabled = held.keys().any(|kind| matches!(Dtype::parse(kind), Dtype::Other(_)) && family(kind).1 == 0);
        let lane = held.iter().filter(|(kind, _)| !untabled && family(kind).1 > 0)
            .min_by_key(|(kind, n)| (family(kind).1, std::cmp::Reverse(**n), kind.as_str()));
        let (family, bits) = lane.map_or(("", 0), |(kind, _)| family(kind));
        Self { bits, family: family.into(), bytes: held.values().sum(), gpu_bytes, kinds: held.into_keys().collect() }
    }
}

/// A family's weight width (16, 8, 6, 5 or 4; the table's `families`), 0 for one it does not name.
pub fn bits(family: &str) -> u32 {
    TABLE.families.get(family).map_or(0, |f| f.bits)
}

/// A kind's family and width (the table's `kinds`); `("", 0)` outside it.
fn family(kind: &str) -> (&'static str, u32) {
    let found = TABLE.kinds.iter().find(|k| !k.kind.is_empty() && k.kind == kind || !k.prefix.is_empty() && kind.starts_with(&k.prefix));
    found.map_or(("", 0), |k| (k.family.as_str(), TABLE.families.get(&k.family).map_or(0, |f| f.bits)))
}

#[cfg(test)]
mod tests {
    use crate::format::{Body, Component, Dtype, Header, Location, ObjectRef, Part, Tensor};
    use crate::format::decode::ggml::Type as GgmlType;

    use super::{Profile, bits, family, is_cpu_resident_tensor};

    fn chunk() -> ObjectRef {
        ObjectRef { sha256: "0".repeat(64), length: 1 << 20 }
    }

    fn plain_tensor(key: &str, dtype: Dtype, elems: u64) -> Tensor {
        let length = dtype.byte_len(&[elems]).expect("plain byte length");
        Tensor {
            key: key.into(),
            dtype,
            shape: vec![elems],
            body: Body::Data(Location { chunk: 0, offset: 0, length }),
        }
    }

    fn ggml_tensor(key: &str, ggml_name: &str, rows: u64, cols: u64) -> Tensor {
        let ty = GgmlType::by_name(ggml_name).expect("known ggml type");
        let blocks = cols / ty.block;
        let length = rows * blocks * ty.size;
        Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape: vec![rows, cols],
            body: Body::Encoded {
                encoding: ty.encoding(),
                parts: vec![Part {
                    role: "blocks".into(),
                    dtype: Dtype::U8,
                    shape: vec![rows, blocks, ty.size],
                    chunk: 0,
                    offset: 0,
                    length,
                }],
            },
        }
    }

    fn header_of(tensors: Vec<Tensor>) -> Header {
        Header::new(
            vec![chunk()],
            None,
            vec![Component {
                name: "model".into(),
                tensors,
                ..Component::default()
            }],
            Default::default(),
        )
        .expect("valid test header")
    }

    #[test]
    fn selection_rule_1_maps_all_ggml_schemes_and_families() {
        let raw: serde_json::Value =
            serde_json::from_str(include_str!("../spec/selection.json")).expect("valid selection.json");
        assert_eq!(raw["rule"], 1);
        for kind in raw["kinds"].as_array().expect("kinds array") {
            assert!(
                kind.get("since").is_none(),
                "selection.json rule 1 must not carry stale `since` fields (xs-250): {kind}"
            );
        }

        assert_eq!(bits("q8_0"), 8);
        assert_eq!(bits("q6_k"), 6);
        assert_eq!(bits("q5_k"), 5);
        assert_eq!(bits("q4_k"), 4);
        assert_eq!(bits("ggml-fp4"), 4);

        let ggml_schemes: Vec<&str> = raw["schemes"]
            .as_array()
            .expect("schemes array")
            .iter()
            .filter_map(|v| v.as_str())
            .filter(|s| s.starts_with("ggml."))
            .collect();
        assert_eq!(ggml_schemes.len(), 14);
        for scheme in ggml_schemes {
            let (fam, width) = family(scheme);
            assert!(!fam.is_empty() && width > 0, "{scheme} must map to a family in selection.json");
        }
    }

    #[test]
    fn profile_of_ggml_q8_0_checkpoint() {
        let h = header_of(vec![
            ggml_tensor("layers.0.self_attn.q_proj.weight", "q8_0", 16, 256),
            plain_tensor("model.visual.patch_embed.weight", Dtype::BF16, 64),
            plain_tensor("layers.0.input_layernorm.weight", Dtype::F32, 64),
        ]);
        let profile = Profile::of(&h);
        assert_eq!(profile.family, "q8_0");
        assert_eq!(profile.bits, 8);
        assert_eq!(profile.kinds, vec!["BF16", "F32", "ggml.q8_0"]);
    }

    #[test]
    fn profile_of_mixed_q4_k_m_checkpoint() {
        let h = header_of(vec![
            ggml_tensor("layers.0.self_attn.q_proj.weight", "q4_k", 16, 256),
            ggml_tensor("layers.0.self_attn.v_proj.weight", "q5_0", 16, 256),
            ggml_tensor("lm_head.weight", "q6_k", 16, 256),
            plain_tensor("model.visual.patch_embed.weight", Dtype::BF16, 64),
            plain_tensor("layers.0.input_layernorm.weight", Dtype::F32, 64),
        ]);
        let profile = Profile::of(&h);
        assert_eq!(profile.family, "q4_k");
        assert_eq!(profile.bits, 4);
        assert_eq!(
            profile.kinds,
            vec!["BF16", "F32", "ggml.q4_k", "ggml.q5_0", "ggml.q6_k"]
        );
    }

    #[test]
    fn profile_of_ggml_fp4_q6_k_and_q5_k_checkpoints() {
        let fp4 = Profile::of(&header_of(vec![
            ggml_tensor("layers.0.mlp.down_proj.weight", "mxfp4", 16, 256),
            plain_tensor("layers.0.norm.weight", Dtype::BF16, 64),
        ]));
        assert_eq!((fp4.family.as_str(), fp4.bits), ("ggml-fp4", 4));

        let q6 = Profile::of(&header_of(vec![
            ggml_tensor("layers.0.mlp.down_proj.weight", "q6_k", 16, 256),
            plain_tensor("layers.0.norm.weight", Dtype::BF16, 64),
        ]));
        assert_eq!((q6.family.as_str(), q6.bits), ("q6_k", 6));

        let q5 = Profile::of(&header_of(vec![
            ggml_tensor("layers.0.mlp.down_proj.weight", "q5_k", 16, 256),
            plain_tensor("layers.0.norm.weight", Dtype::BF16, 64),
        ]));
        assert_eq!((q5.family.as_str(), q5.bits), ("q5_k", 5));
        assert_eq!(q5.gpu_bytes, q5.bytes);
    }

    #[test]
    fn profile_excludes_cpu_resident_ple_table_from_gpu_bytes() {
        assert!(is_cpu_resident_tensor("per_layer_token_embd.weight"));
        assert!(is_cpu_resident_tensor("per_layer_token_embd.scale"));
        assert!(is_cpu_resident_tensor("engram_embd.weight"));
        assert!(is_cpu_resident_tensor("model.language_model.embed_tokens_per_layer.weight"));
        assert!(!is_cpu_resident_tensor("token_embd.weight"));
        assert!(!is_cpu_resident_tensor("blk.0.attn_q.weight"));

        let decoder = ggml_tensor("blk.0.attn_q.weight", "q4_k", 16, 256);
        let norm = plain_tensor("blk.0.attn_norm.weight", Dtype::F32, 64);
        let ple = plain_tensor("per_layer_token_embd.weight", Dtype::BF16, 4096);
        let ple_scale = plain_tensor("per_layer_token_embd.scale", Dtype::F32, 1);

        let expected_gpu = decoder.locations()[0].1.length + norm.locations()[0].1.length;
        let expected_ple = ple.locations()[0].1.length + ple_scale.locations()[0].1.length;
        let profile = Profile::of(&header_of(vec![decoder, norm, ple, ple_scale]));

        assert_eq!(profile.family, "q4_k");
        assert_eq!(profile.bits, 4);
        assert_eq!(profile.gpu_bytes, expected_gpu);
        assert_eq!(profile.bytes, expected_gpu + expected_ple);
    }
}
