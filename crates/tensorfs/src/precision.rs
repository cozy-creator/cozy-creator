//! What a header holds (tensor kinds and precision families) and CUDA SM hardware predicates
//! derived directly from [`strassen_kernels::catalog::ARCH_SPECS`].
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen_kernels::catalog::{ARCH_SPECS, ArchSpec, SmArch};

use crate::format::{Body, Dtype, Header};

enum KindMatch {
    Exact(&'static str),
    Prefix(&'static str),
}

/// Canonical kind -> precision family mapping (rule 1).
const KINDS: &[(KindMatch, &str)] = &[
    (KindMatch::Exact("BF16"), "bf16"),
    (KindMatch::Exact("F16"), "fp16"),
    (KindMatch::Exact("F32"), "f32"),
    (KindMatch::Prefix("int8."), "int8"),
    (KindMatch::Prefix("fp8."), "fp8"),
    (KindMatch::Exact("nvfp4"), "nvfp4"),
    (KindMatch::Exact("mxfp4"), "mxfp4"),
    (KindMatch::Prefix("int4."), "int4"),
    (KindMatch::Exact("w4a8.convrot"), "w4a8"),
    (KindMatch::Exact("svdq.nvfp4"), "svdq-nvfp4"),
    (KindMatch::Exact("ggml.q8_0"), "q8_0"),
    (KindMatch::Exact("ggml.q6_k"), "q6_k"),
    (KindMatch::Exact("ggml.q5_k"), "q5_k"),
    (KindMatch::Exact("ggml.q5_1"), "q5_k"),
    (KindMatch::Exact("ggml.q5_0"), "q5_k"),
    (KindMatch::Exact("ggml.q4_k"), "q4_k"),
    (KindMatch::Exact("ggml.q4_1"), "q4_k"),
    (KindMatch::Exact("ggml.q4_0"), "q4_k"),
    (KindMatch::Exact("ggml.q3_k"), "q4_k"),
    (KindMatch::Exact("ggml.q2_k"), "q4_k"),
    (KindMatch::Exact("ggml.q2_0"), "q4_k"),
    (KindMatch::Exact("ggml.q1_0"), "q4_k"),
    (KindMatch::Exact("ggml.mxfp4"), "ggml-fp4"),
    (KindMatch::Exact("ggml.nvfp4"), "ggml-fp4"),
];

/// Canonical precision family -> weight bit-width table.
const FAMILIES: &[(&str, u32)] = &[
    ("bf16", 16),
    ("fp16", 16),
    ("f32", 16),
    ("int8", 8),
    ("fp8", 8),
    ("nvfp4", 4),
    ("mxfp4", 4),
    ("int4", 4),
    ("w4a8", 4),
    ("svdq-nvfp4", 4),
    ("q8_0", 8),
    ("q6_k", 6),
    ("q5_k", 5),
    ("q4_k", 4),
    ("ggml-fp4", 4),
];

/// Parses a CUDA compute capability string (`"8.0"`, `"8.9"`, `"10.3a"`, `"sm90"`, `"sm_120"`)
/// into its numeric SM code (`major * 10 + minor`), returning `None` for non-CUDA identifiers.
fn parse_cuda_sm_code(compute_cap: &str) -> Option<u32> {
    let trimmed = compute_cap.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed.starts_with("apple") {
        return None;
    }
    if let Some((maj_raw, min_raw)) = trimmed.split_once('.') {
        if maj_raw.is_empty() || !maj_raw.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let digit_len = min_raw.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digit_len == 0 {
            return None;
        }
        let suffix = &min_raw[digit_len..];
        if suffix.len() > 1
            || (!suffix.is_empty() && !suffix.bytes().all(|b| b.is_ascii_alphabetic()))
        {
            return None;
        }
        let major: u32 = maj_raw.parse().ok()?;
        let minor: u32 = min_raw[..digit_len].parse().ok()?;
        if major == 0 || minor > 9 {
            return None;
        }
        return major.checked_mul(10)?.checked_add(minor);
    }
    let rest = trimmed
        .strip_prefix("sm_")
        .or_else(|| trimmed.strip_prefix("sm"))
        .unwrap_or(&trimmed);
    let digit_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if !(2..=3).contains(&digit_len) {
        return None;
    }
    let suffix = &rest[digit_len..];
    if suffix.len() > 1 || (!suffix.is_empty() && !suffix.bytes().all(|b| b.is_ascii_alphabetic()))
    {
        return None;
    }
    rest[..digit_len].parse().ok()
}

/// Looks up the declarative [`ArchSpec`] in [`ARCH_SPECS`] for a CUDA compute capability string.
pub fn cuda_arch_spec(compute_cap: &str) -> Option<&'static ArchSpec> {
    let code = parse_cuda_sm_code(compute_cap)?;
    SmArch::from_sm_code(code).map(SmArch::spec)
}

/// Returns `true` if `compute_cap` is a supported CUDA SM80+ MMA target in [`ARCH_SPECS`].
pub fn cuda_supports_mma(compute_cap: &str) -> bool {
    cuda_arch_spec(compute_cap).is_some()
}

/// Returns `true` if `compute_cap` has hardware INT8 Tensor Cores in [`ARCH_SPECS`]
/// (`sm_80..sm_121`, excluding B300 `sm_103`).
pub fn cuda_supports_int8(compute_cap: &str) -> bool {
    cuda_arch_spec(compute_cap).is_some_and(|spec| spec.has_int8_tc)
}

/// Returns `true` if `compute_cap` has hardware FP8 Tensor Cores in [`ARCH_SPECS`] (`sm_89+`).
pub fn cuda_supports_fp8(compute_cap: &str) -> bool {
    cuda_arch_spec(compute_cap).is_some_and(|spec| spec.has_fp8_tc)
}

/// Returns `true` if `compute_cap` has hardware NVFP4 Tensor Cores in [`ARCH_SPECS`] (`sm_100+`).
pub fn cuda_supports_fp4(compute_cap: &str) -> bool {
    cuda_arch_spec(compute_cap).is_some_and(|spec| spec.has_nvfp4_tc)
}

/// Returns `true` if `compute_cap` supports native BF16 execution in [`ARCH_SPECS`] (`sm_80+`).
pub fn cuda_supports_bf16(compute_cap: &str) -> bool {
    cuda_arch_spec(compute_cap).is_some_and(|spec| spec.sm_code >= 80)
}

/// Returns `true` if a CUDA GPU with `compute_cap` can execute `family` according to [`ARCH_SPECS`].
pub fn cuda_supports_family(family: &str, compute_cap: &str) -> bool {
    match family {
        "int8" | "w4a8" => cuda_supports_int8(compute_cap),
        "fp8" | "nvfp4" | "mxfp4" | "int4" | "svdq-nvfp4" => cuda_supports_mma(compute_cap),
        "bf16" | "fp16" | "f32" | "q8_0" | "q6_k" | "q5_k" | "q4_k" | "ggml-fp4" => true,
        _ => false,
    }
}

/// All CUDA SM specs declared in [`ARCH_SPECS`].
pub const fn cuda_arch_specs() -> &'static [ArchSpec] {
    &ARCH_SPECS
}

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

/// A family's weight width (16, 8, 6, 5 or 4; the table's `FAMILIES`), 0 for one it does not name.
pub fn bits(family: &str) -> u32 {
    FAMILIES
        .iter()
        .find_map(|&(name, width)| (name == family).then_some(width))
        .unwrap_or(0)
}

/// A kind's family and width (the table's `KINDS`); `("", 0)` outside it.
fn family(kind: &str) -> (&'static str, u32) {
    let found = KINDS.iter().find_map(|(matcher, fam)| {
        let matched = match matcher {
            KindMatch::Exact(name) => *name == kind,
            KindMatch::Prefix(prefix) => kind.starts_with(prefix),
        };
        matched.then_some(*fam)
    });
    found.map_or(("", 0), |fam| (fam, bits(fam)))
}

#[cfg(test)]
mod tests {
    use crate::format::{Body, Component, Dtype, Header, Location, ObjectRef, Part, Tensor};
    use crate::format::decode::ggml::Type as GgmlType;

    use super::{
        Profile, bits, cuda_arch_specs, cuda_supports_bf16, cuda_supports_family,
        cuda_supports_fp4, cuda_supports_fp8, cuda_supports_int8, cuda_supports_mma, family,
        is_cpu_resident_tensor,
    };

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
        assert_eq!(bits("bf16"), 16);
        assert_eq!(bits("fp16"), 16);
        assert_eq!(bits("f32"), 16);
        assert_eq!(bits("int8"), 8);
        assert_eq!(bits("fp8"), 8);
        assert_eq!(bits("nvfp4"), 4);
        assert_eq!(bits("mxfp4"), 4);
        assert_eq!(bits("int4"), 4);
        assert_eq!(bits("w4a8"), 4);
        assert_eq!(bits("svdq-nvfp4"), 4);
        assert_eq!(bits("q8_0"), 8);
        assert_eq!(bits("q6_k"), 6);
        assert_eq!(bits("q5_k"), 5);
        assert_eq!(bits("q4_k"), 4);
        assert_eq!(bits("ggml-fp4"), 4);
        assert_eq!(bits("unknown"), 0);

        let ggml_schemes = [
            "ggml.mxfp4", "ggml.nvfp4", "ggml.q1_0", "ggml.q2_0", "ggml.q2_k", "ggml.q3_k",
            "ggml.q4_0", "ggml.q4_1", "ggml.q4_k", "ggml.q5_0", "ggml.q5_1", "ggml.q5_k",
            "ggml.q6_k", "ggml.q8_0",
        ];
        assert_eq!(ggml_schemes.len(), 14);
        for scheme in ggml_schemes {
            let (fam, width) = family(scheme);
            assert!(!fam.is_empty() && width > 0, "{scheme} must map to a precision family");
        }
    }

    #[test]
    fn cuda_sm_predicates_derive_from_arch_specs() {
        assert_eq!(cuda_arch_specs().len(), 8);

        // Ampere 8.0 / 8.6: MMA + INT8 + BF16, no FP8/FP4.
        for cap in ["8.0", "8.6", "sm80", "sm_86"] {
            assert!(cuda_supports_mma(cap), "{cap}");
            assert!(cuda_supports_int8(cap), "{cap}");
            assert!(cuda_supports_bf16(cap), "{cap}");
            assert!(!cuda_supports_fp8(cap), "{cap}");
            assert!(!cuda_supports_fp4(cap), "{cap}");
            assert!(cuda_supports_family("int8", cap), "{cap}");
            assert!(cuda_supports_family("w4a8", cap), "{cap}");
        }

        // Ada 8.9 & Hopper 9.0: MMA + INT8 + FP8, no FP4.
        for cap in ["8.9", "9.0", "9.0a"] {
            assert!(cuda_supports_mma(cap), "{cap}");
            assert!(cuda_supports_int8(cap), "{cap}");
            assert!(cuda_supports_fp8(cap), "{cap}");
            assert!(!cuda_supports_fp4(cap), "{cap}");
        }

        // Blackwell B200 10.0 & consumer 12.0/12.1: MMA + INT8 + FP8 + FP4.
        for cap in ["10.0", "10.0a", "12.0", "12.1"] {
            assert!(cuda_supports_mma(cap), "{cap}");
            assert!(cuda_supports_int8(cap), "{cap}");
            assert!(cuda_supports_fp8(cap), "{cap}");
            assert!(cuda_supports_fp4(cap), "{cap}");
        }

        // Blackwell B300 10.3: lacks INT8 Tensor Cores, has FP8 + FP4.
        for cap in ["10.3", "10.3a", "sm103"] {
            assert!(cuda_supports_mma(cap), "{cap}");
            assert!(!cuda_supports_int8(cap), "{cap}");
            assert!(cuda_supports_fp8(cap), "{cap}");
            assert!(cuda_supports_fp4(cap), "{cap}");
            assert!(!cuda_supports_family("int8", cap), "{cap}");
            assert!(!cuda_supports_family("w4a8", cap), "{cap}");
            assert!(cuda_supports_family("fp8", cap), "{cap}");
            assert!(cuda_supports_family("nvfp4", cap), "{cap}");
        }

        // Non-CUDA or pre-SM80 targets.
        for cap in ["apple9", "", "7.5"] {
            assert!(!cuda_supports_mma(cap), "{cap}");
            assert!(!cuda_supports_int8(cap), "{cap}");
            assert!(!cuda_supports_fp8(cap), "{cap}");
            assert!(!cuda_supports_fp4(cap), "{cap}");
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
