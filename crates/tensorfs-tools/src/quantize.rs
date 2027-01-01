//! Shared quantization planning: scheme specifications, default GGML exclusions, `fnmatch`-style
//! glob matching (with `[...]` character classes), and checkpoint tensor selection (`cr-378` RT-10).
//!
//! Both `gpu-worker` (`cozy model quantize`) and `tfs quantize` call into this module so there
//! is one single source of truth for scheme parsing, default excludes, glob matching, and tensor
//! selection.

use std::collections::BTreeSet;

use crate::failure::{fail, Kind, Result};
use crate::format::{
    encode, Body, Dtype, Encoding, GlobalScale, NibbleOrder, ScaleLayout, Tensor,
};
use crate::session::{Checkpoint, Component, QuantizeTensor};

mod report;
pub use report::write_report;

/// Default tensor key globs excluded whenever quantizing with any `ggml.*` scheme so vision/audio
/// encoders & projectors (synthesized separately into `mmproj`), MoE router/shared-expert gates,
/// GDN gate/beta projections, Qwen4 Hyper-Connections, QSA indexers, and PLE projections stay
/// plain BF16/F32. First by the names every import stores (`canonical::keys`), then by those of
/// models it doesn't rename.
pub const GGML_DEFAULT_EXCLUDES: &[&str] = &[
    "v.*",
    "mm.*",
    "*ssm_beta.weight",
    "*ssm_alpha.weight",
    "*ssm_ba.weight",
    "*ssm_beta_alpha.weight",
    "*linear_attn.in_proj_a.weight",
    "*linear_attn.in_proj_b.weight",
    "hc_*",
    "*.hc_*",
    "*output_hc_*",
    "*indexer.*",
    "ple_*",
    "*.ple_*",
    "*.ple.*",
    "*per_layer_token_embd*",
    "*embed_tokens_per_layer*",
    "*ffn_gate_inp.weight",
    "*ffn_gate_inp_shexp.weight",
    "*visual.*",
    "*vision_tower.*",
    "*vision_model.*",
    "*multi_modal_projector.*",
    "*mm_projector.*",
    "*embed_vision.*",
    "*embed_audio.*",
    "*mlp.gate.weight",
    "*shared_expert_gate.weight",
    "*block_sparse_moe.gate.weight",
];

/// Token embedding and LM head globs excluded by default for sub-8-bit super-block `ggml.*`
/// schemes (`ggml.q4_k`, `ggml.q5_k`, `ggml.q6_k`) and for unguided (`includes.is_empty()`)
/// `ggml.*` runs, while preserving explicit `ggml.q8_0` recipe includes (such as prompt-upsampler
/// `output.weight` in `_/flux.3-klein` and `_/p-h3-image`).
pub const GGML_EMBED_HEAD_EXCLUDES: &[&str] = &[
    "token_embd.weight",
    "*.token_embd.weight",
    "*embed_tokens.weight",
    "output.weight",
    "*.output.weight",
    "lm_head.weight",
    "*.lm_head.weight",
];

/// Additional default excludes for 256-element super-block `ggml.*` schemes (`ggml.q4_k`,
/// `ggml.q5_k`, `ggml.q6_k`), keeping Qwen3.5 linear-attention output projections plain by
/// default because their V-head column reorder (`head_dim = 128`) cannot permute half of a
/// 256-element block in place.
pub const GGML_BLOCK256_EXTRA_EXCLUDES: &[&str] = &[
    "*linear_attn.out_proj.weight",
    "*ssm_out.weight",
];

/// Resolved quantization scheme specification shared by CLI and recipe quantizers.
#[derive(Clone, Debug)]
pub struct SchemeSpec {
    pub name: &'static str,
    pub encoding: Encoding,
    pub strategy: &'static str,
    pub block: u64,
    pub default_lane: &'static str,
    pub default_excludes: &'static [&'static [&'static str]],
}

impl SchemeSpec {
    /// Whether a layer's experts `[E, out, cols]` can be written as one matrix, one expert behind the other. With ConvRot only those
    /// that are `named` by an include: other tensors have three axes too.
    fn takes_stacks(&self, named: bool) -> bool {
        self.is_ggml() || (named && self.name.ends_with(".convrot"))
    }

    /// Returns `true` when this scheme targets a `ggml.*` block-quantized encoding.
    pub fn is_ggml(&self) -> bool {
        self.encoding.scheme.starts_with("ggml.")
    }

    /// Parse a canonical quantization scheme identifier (`int8.convrot`, `fp8.rowwise`, `nvfp4`,
    /// `w4a8.convrot`, `ggml.q8_0`, `ggml.q4_k`, `ggml.q5_k`, `ggml.q6_k`, `ggml.q5_0`, `ggml.q5_1`).
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "int8.convrot" => Ok(Self {
                name: "int8.convrot",
                encoding: Encoding::int8_convrot(256),
                strategy: encode::CONVROT_STRATEGY,
                block: 256,
                default_lane: "int8",
                default_excludes: &[],
            }),
            "fp8.rowwise" => Ok(Self {
                name: "fp8.rowwise",
                encoding: Encoding::fp8_rowwise(),
                strategy: encode::FP8_ROWWISE_STRATEGY,
                block: 1,
                default_lane: "fp8",
                default_excludes: &[],
            }),
            "nvfp4" => Ok(Self {
                name: "nvfp4",
                encoding: Encoding::nvfp4(
                    GlobalScale::Multiply,
                    NibbleOrder::LowFirst,
                    ScaleLayout::RowMajor,
                ),
                strategy: encode::MIN_SSE_STRATEGY,
                block: 16,
                default_lane: "nvfp4",
                default_excludes: &[],
            }),
            "w4a8.convrot" => Ok(Self {
                name: "w4a8.convrot",
                encoding: Encoding::w4a8_convrot(256),
                strategy: encode::W4A8_STRATEGY,
                block: 256,
                default_lane: "w4a8",
                default_excludes: &[],
            }),
            "ggml.q8_0" => {
                let ty = encode::ggml_written("ggml.q8_0").expect("ggml.q8_0 is supported");
                Ok(Self {
                    name: "ggml.q8_0",
                    encoding: ty.encoding(),
                    strategy: encode::GGML_REF_STRATEGY,
                    block: ty.block,
                    default_lane: "q8_0",
                    default_excludes: &[GGML_DEFAULT_EXCLUDES],
                })
            }
            "ggml.q4_k" => {
                let ty = encode::ggml_written("ggml.q4_k").expect("ggml.q4_k is supported");
                Ok(Self {
                    name: "ggml.q4_k",
                    encoding: ty.encoding(),
                    strategy: encode::GGML_REF_STRATEGY,
                    block: ty.block,
                    default_lane: "q4_k",
                    default_excludes: &[
                        GGML_DEFAULT_EXCLUDES,
                        GGML_BLOCK256_EXTRA_EXCLUDES,
                        GGML_EMBED_HEAD_EXCLUDES,
                    ],
                })
            }
            "ggml.q5_k" => {
                let ty = encode::ggml_written("ggml.q5_k").expect("ggml.q5_k is supported");
                Ok(Self {
                    name: "ggml.q5_k",
                    encoding: ty.encoding(),
                    strategy: encode::GGML_REF_STRATEGY,
                    block: ty.block,
                    default_lane: "q5_k",
                    default_excludes: &[
                        GGML_DEFAULT_EXCLUDES,
                        GGML_BLOCK256_EXTRA_EXCLUDES,
                        GGML_EMBED_HEAD_EXCLUDES,
                    ],
                })
            }
            "ggml.q6_k" => {
                let ty = encode::ggml_written("ggml.q6_k").expect("ggml.q6_k is supported");
                Ok(Self {
                    name: "ggml.q6_k",
                    encoding: ty.encoding(),
                    strategy: encode::GGML_REF_STRATEGY,
                    block: ty.block,
                    default_lane: "q6_k",
                    default_excludes: &[
                        GGML_DEFAULT_EXCLUDES,
                        GGML_BLOCK256_EXTRA_EXCLUDES,
                        GGML_EMBED_HEAD_EXCLUDES,
                    ],
                })
            }
            "ggml.q5_0" => {
                let ty = encode::ggml_written("ggml.q5_0").expect("ggml.q5_0 is supported");
                Ok(Self {
                    name: "ggml.q5_0",
                    encoding: ty.encoding(),
                    strategy: encode::GGML_REF_STRATEGY,
                    block: ty.block,
                    default_lane: "q5_0",
                    default_excludes: &[GGML_DEFAULT_EXCLUDES],
                })
            }
            "ggml.q5_1" => {
                let ty = encode::ggml_written("ggml.q5_1").expect("ggml.q5_1 is supported");
                Ok(Self {
                    name: "ggml.q5_1",
                    encoding: ty.encoding(),
                    strategy: encode::GGML_REF_STRATEGY,
                    block: ty.block,
                    default_lane: "q5_1",
                    default_excludes: &[GGML_DEFAULT_EXCLUDES],
                })
            }
            other => fail(
                Kind::Invalid,
                format!(
                    "unknown quantization scheme {other:?}: expected int8.convrot, fp8.rowwise, nvfp4, w4a8.convrot, ggml.q8_0, ggml.q4_k, ggml.q5_k, ggml.q6_k, ggml.q5_0 or ggml.q5_1"
                ),
            ),
        }
    }

    /// Returns `true` if `(full_key, key)` matches any of this scheme's default exclude globs.
    pub fn matches_default_exclude(&self, full_key: &str, key: &str) -> bool {
        self.default_excludes
            .iter()
            .flat_map(|group| group.iter())
            .any(|g| matches_key(g, full_key, key))
    }
}

/// Effective exclude list combining `scheme.default_excludes` (when `includes` is empty) with
/// caller-supplied `excludes`.
pub fn effective_excludes<'a>(
    scheme: &SchemeSpec,
    includes: &[&'a str],
    excludes: &[&'a str],
) -> Vec<&'a str> {
    let add_embed_head = includes.is_empty()
        && scheme.is_ggml()
        && !scheme
            .default_excludes
            .iter()
            .any(|g| std::ptr::eq(*g, GGML_EMBED_HEAD_EXCLUDES));
    let default_count: usize = if includes.is_empty() {
        scheme.default_excludes.iter().map(|s| s.len()).sum::<usize>()
            + usize::from(add_embed_head) * GGML_EMBED_HEAD_EXCLUDES.len()
    } else {
        0
    };
    let mut out = Vec::with_capacity(excludes.len() + default_count);
    if includes.is_empty() {
        for group in scheme.default_excludes {
            out.extend_from_slice(group);
        }
        if add_embed_head {
            out.extend_from_slice(GGML_EMBED_HEAD_EXCLUDES);
        }
    }
    out.extend_from_slice(excludes);
    out
}

#[derive(Debug)]
enum GlobToken {
    Star,
    Any,
    Literal(char),
    Class {
        negated: bool,
        chars: Vec<char>,
        ranges: Vec<(char, char)>,
    },
}

impl GlobToken {
    fn matches(&self, ch: char) -> bool {
        match self {
            Self::Star | Self::Any => true,
            Self::Literal(expected) => *expected == ch,
            Self::Class {
                negated,
                chars,
                ranges,
            } => {
                let hit =
                    chars.contains(&ch) || ranges.iter().any(|&(lo, hi)| lo <= ch && ch <= hi);
                if *negated { !hit } else { hit }
            }
        }
    }
}

fn parse_char_class(chars: &[char], open: usize) -> Option<(GlobToken, usize)> {
    let mut i = open + 1;
    if i >= chars.len() {
        return None;
    }
    let negated = matches!(chars[i], '!' | '^');
    if negated {
        i += 1;
    }
    let mut singles = Vec::new();
    let mut ranges = Vec::new();
    let start = i;
    while i < chars.len() {
        let c = chars[i];
        if c == ']' && i > start {
            return Some((
                GlobToken::Class {
                    negated,
                    chars: singles,
                    ranges,
                },
                i + 1,
            ));
        }
        if i + 2 < chars.len() && chars[i + 1] == '-' && chars[i + 2] != ']' {
            let hi = chars[i + 2];
            if c <= hi {
                ranges.push((c, hi));
            }
            i += 3;
        } else {
            singles.push(c);
            i += 1;
        }
    }
    None
}

fn parse_glob(pattern: &str) -> Vec<GlobToken> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut tokens = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '*' => {
                if !matches!(tokens.last(), Some(GlobToken::Star)) {
                    tokens.push(GlobToken::Star);
                }
                i += 1;
            }
            '?' => {
                tokens.push(GlobToken::Any);
                i += 1;
            }
            '[' => {
                if let Some((token, next_i)) = parse_char_class(&chars, i) {
                    tokens.push(token);
                    i = next_i;
                } else {
                    tokens.push(GlobToken::Literal('['));
                    i += 1;
                }
            }
            ch => {
                tokens.push(GlobToken::Literal(ch));
                i += 1;
            }
        }
    }
    tokens
}

/// Match `text` against an `fnmatch`-style glob supporting `*`, `?`, and `[...]` character classes.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let tokens = parse_glob(pattern);
    let m = tokens.len();
    let mut dp = vec![false; m + 1];
    dp[0] = true;
    for j in 0..m {
        if matches!(tokens[j], GlobToken::Star) {
            dp[j + 1] = dp[j];
        }
    }
    for ch in text.chars() {
        let mut next = vec![false; m + 1];
        for j in 0..m {
            match &tokens[j] {
                GlobToken::Star => {
                    next[j + 1] = next[j] || dp[j + 1];
                }
                tok => {
                    if dp[j] && tok.matches(ch) {
                        next[j + 1] = true;
                    }
                }
            }
        }
        dp = next;
    }
    dp[m]
}

/// Match `glob` against either the component-prefixed `full_key` (`"<component>.<key>"`) or the
/// bare tensor `key`.
pub fn matches_key(glob: &str, full_key: &str, key: &str) -> bool {
    glob_match(glob, full_key) || glob_match(glob, key)
}

/// Resolve destination tensor dtype from `source_dtype` and declarative `output_precision`.
pub fn resolve_output_dtype(source_dtype: &Dtype, output_precision: &str) -> Result<Dtype> {
    match output_precision.trim() {
        "" | "preserve" => Ok(source_dtype.clone()),
        "bf16" | "BF16" => Ok(Dtype::BF16),
        "f16" | "F16" | "fp16" => Ok(Dtype::F16),
        "f32" | "F32" | "fp32" => Ok(Dtype::F32),
        other => fail(
            Kind::Invalid,
            format!("unsupported recipe output_precision {other:?}"),
        ),
    }
}

/// Options governing shared checkpoint tensor selection in [`select_tensors`] and
/// [`select_tensors_with_policy`].
pub struct SelectionOptions<'a> {
    pub default_scheme: &'a SchemeSpec,
    pub overrides: &'a [(&'a str, SchemeSpec)],
    pub components: &'a [&'a str],
    pub includes: &'a [&'a str],
    pub excludes: &'a [&'a str],
    pub output_precision: &'a str,
    /// When `true` (CLI `tfs quantize`), an explicit `--include` matching an already-encoded,
    /// non-float, non-rank-2, or block-indivisible tensor fails loudly; when `false` (declarative
    /// recipes), non-eligible tensors are skipped cleanly.
    pub strict_includes: bool,
    /// When `true` (declarative recipes), every scheme's `default_excludes` (e.g. vision encoders
    /// and MoE router gates for `ggml.*`) are always enforced even when `includes` is non-empty;
    /// when `false` (CLI `tfs quantize`), explicit `--include` globs can override default excludes.
    pub always_apply_scheme_default_excludes: bool,
    /// When `true`, unknown component names in `components` fail with [`Kind::NotFound`].
    pub require_all_components: bool,
}

/// Outcome of [`select_tensors`] / [`select_tensors_with_policy`].
pub struct SelectedTensors {
    pub tensors: Vec<QuantizeTensor>,
    pub covered_components: BTreeSet<String>,
    /// Those with a tensor the globs name, whether or not it can be quantized.
    pub named_components: BTreeSet<String>,
}

/// Select quantizable tensors from `source` according to `opts`.
pub fn select_tensors(source: &Checkpoint, opts: &SelectionOptions<'_>) -> Result<SelectedTensors> {
    select_tensors_with_policy(source, opts, |_, _, _| Ok(()))
}

/// Select quantizable tensors from `source` according to `opts`, invoking `validate(component,
/// tensor, resolved_scheme)` on every eligible tensor before adding it.
pub fn select_tensors_with_policy(
    source: &Checkpoint,
    opts: &SelectionOptions<'_>,
    validate: impl FnMut(&Component, &Tensor, &SchemeSpec) -> Result<()>,
) -> Result<SelectedTensors> {
    select_with_observer(source, opts, validate, |_, _, _| {})
}

/// Run production selection and report the first reason each key was skipped.
/// An explicit invalid include retains the same error as a real conversion.
pub fn select_with_observer(
    source: &Checkpoint,
    opts: &SelectionOptions<'_>,
    mut validate: impl FnMut(&Component, &Tensor, &SchemeSpec) -> Result<()>,
    mut skipped: impl FnMut(&Component, &Tensor, &'static str),
) -> Result<SelectedTensors> {
    let known_components: BTreeSet<&str> = source.components().iter().map(|c| c.name()).collect();
    if opts.require_all_components {
        for &name in opts.components {
            if !known_components.contains(name) {
                return fail(
                    Kind::NotFound,
                    format!("source checkpoint has no component {name:?}"),
                );
            }
        }
    }
    let component_filter: Option<BTreeSet<&str>> = (!opts.components.is_empty())
        .then(|| opts.components.iter().copied().collect());

    let mut tensors = Vec::new();
    let mut covered_components = BTreeSet::new();
    let mut named_components = BTreeSet::new();

    for comp in source.components() {
        if let Some(filter) = &component_filter {
            if !filter.contains(comp.name()) {
                for tensor in comp.tensors() {
                    skipped(comp, tensor, "component");
                }
                continue;
            }
        }
        for tensor in comp.tensors() {
            let full_key = format!("{}.{}", comp.name(), tensor.key);
            if opts
                .excludes
                .iter()
                .any(|g| matches_key(g, &full_key, &tensor.key))
            {
                skipped(comp, tensor, "exclude");
                continue;
            }
            let scheme = opts
                .overrides
                .iter()
                .find(|(pat, _)| matches_key(pat, &full_key, &tensor.key))
                .map_or(opts.default_scheme, |(_, s)| s);

            if !opts.includes.is_empty() {
                if !opts
                    .includes
                    .iter()
                    .any(|g| matches_key(g, &full_key, &tensor.key))
                {
                    skipped(comp, tensor, "include");
                    continue;
                }
            }

            let apply_default_excludes =
                opts.always_apply_scheme_default_excludes || opts.includes.is_empty();
            if apply_default_excludes && scheme.matches_default_exclude(&full_key, &tensor.key) {
                skipped(comp, tensor, "scheme_default");
                continue;
            }
            if opts.includes.is_empty()
                && scheme.is_ggml()
                && GGML_EMBED_HEAD_EXCLUDES
                    .iter()
                    .any(|g| matches_key(g, &full_key, &tensor.key))
            {
                skipped(comp, tensor, "scheme_default");
                continue;
            }

            named_components.insert(comp.name().to_owned());
            if !matches!(tensor.body, Body::Data(_)) {
                if opts.strict_includes && !opts.includes.is_empty() {
                    return fail(
                        Kind::Invalid,
                        format!(
                            "{full_key}: matched --include but tensor is already encoded (expected plain F32/F16/BF16)"
                        ),
                    );
                }
                skipped(comp, tensor, "encoded");
                continue;
            }
            if !matches!(tensor.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
                if opts.strict_includes && !opts.includes.is_empty() {
                    return fail(
                        Kind::Invalid,
                        format!(
                            "{full_key}: matched --include but dtype {} is not F32, F16 or BF16",
                            tensor.dtype
                        ),
                    );
                }
                skipped(comp, tensor, "dtype");
                continue;
            }
            let (rows, cols) = match tensor.shape.as_slice() {
                [rows, cols] => (*rows, *cols),
                [experts, out, cols] if scheme.takes_stacks(!opts.includes.is_empty()) && *experts > 1 && *out > 1 => {
                    let Some(total_rows) = experts.checked_mul(*out) else {
                        if opts.strict_includes && !opts.includes.is_empty() {
                            return fail(
                                Kind::Invalid,
                                format!(
                                    "{full_key}: matched --include but packed MoE shape {:?} overflows row count",
                                    tensor.shape
                                ),
                            );
                        }
                        skipped(comp, tensor, "rank");
                        continue;
                    };
                    (total_rows, *cols)
                }
                _ => {
                    if opts.strict_includes && !opts.includes.is_empty() {
                        return fail(
                            Kind::Invalid,
                            format!(
                                "{full_key}: matched --include but shape {:?} is not rank-2{}",
                                tensor.shape,
                                if scheme.takes_stacks(true) {
                                    " or rank-3 packed MoE ([E>1, out>1, cols])"
                                } else {
                                    ""
                                }
                            ),
                        );
                    }
                    skipped(comp, tensor, "rank");
                    continue;
                }
            };

            validate(comp, tensor, scheme)?;

            if rows == 0 || cols == 0 || cols % scheme.block != 0 {
                if opts.strict_includes && !opts.includes.is_empty() {
                    return fail(
                        Kind::Invalid,
                        format!(
                            "{full_key}: matched tensor shape {:?} has cols={cols} not divisible by block={} for scheme {}",
                            tensor.shape, scheme.block, scheme.name
                        ),
                    );
                }
                skipped(comp, tensor, "block_alignment");
                continue;
            }

            let out_dtype = resolve_output_dtype(&tensor.dtype, opts.output_precision)?;
            covered_components.insert(comp.name().to_owned());
            tensors.push(QuantizeTensor {
                component: comp.name().to_owned(),
                key: tensor.key.clone(),
                source_dtype: tensor.dtype.clone(),
                shape: tensor.shape.clone(),
                dtype: out_dtype,
                encoding: scheme.encoding.clone(),
                strategy: scheme.strategy.to_owned(),
                fit: None,
            });
        }
    }

    Ok(SelectedTensors {
        tensors,
        covered_components,
        named_components,
    })
}
