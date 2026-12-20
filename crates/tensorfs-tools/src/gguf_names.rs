//! Bidirectional GGUF ↔ HuggingFace Transformers tensor-name mappings (`import/gguf_names.json`).
//!
//! Shared between `tensorfs::import::gguf` (GGUF → `cozytensors` ingest) and `cozy-llm`
//! (in-memory `cozytensors` → `libllama` loading without writing any GGUF file to disk).
//! Compiled unconditionally (independent of the `net` feature) with zero `unsafe` code.

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use serde::Deserialize;

/// One architecture's GGUF ↔ HuggingFace tensor-name table from `import/gguf_names.json`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Arch {
    /// Primary HuggingFace Transformers class name (informational).
    #[serde(rename = "class")]
    pub class: String,
    /// Optional MoE Transformers class name when the file holds stacked experts.
    #[serde(default, rename = "class_experts")]
    pub class_experts: Option<String>,
    /// GGUF base or full name (`blk.{bid}.attn_q`, `v.blk.{bid}.attn_q`, `blk.{bid}.ssm_a`, ...)
    /// → upstream Transformers base or full name; `{xid}` splits an expert stack.
    pub tensors: BTreeMap<String, String>,
    /// Tensors only `llama.cpp` has, kept under their GGUF names.
    #[serde(default)]
    pub llama_cpp_only: Vec<String>,
    /// Rows `llama.cpp`'s converter permuted, and the KV suffix (under `<arch>.`) naming their
    /// head count.
    #[serde(default)]
    pub permute: BTreeMap<String, String>,
}

/// Result of mapping a GGUF tensor name into its upstream Transformers key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufToUpstream<'a> {
    /// Upstream Transformers tensor key (may contain `{xid}` for stacked expert tensors).
    pub upstream: String,
    /// Matched GGUF template key from `Arch::tensors`.
    pub gguf_template: String,
    /// Optional `<arch>.<kv>` head-count key when rows must be un-permuted.
    pub permute_kv: Option<&'a str>,
    /// Whether the upstream key contains `{xid}` (stacked experts to split).
    pub is_expert_stack: bool,
}

/// Result of mapping an upstream HuggingFace Transformers tensor key into its `llama.cpp` GGUF
/// tensor name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpstreamToGguf {
    /// Canonical `llama.cpp` GGUF tensor name (e.g. `blk.0.attn_q.weight`, `blk.0.ssm_a`).
    pub gguf_name: String,
    /// Optional `<arch>.<kv>` head-count key when rows must be re-permuted into llama.cpp's
    /// interleaved rotary order (`mistral3`, `llama`).
    pub permute_kv: Option<String>,
}

/// All GGUF architecture tables parsed once from `import/gguf_names.json`.
pub fn arches() -> &'static HashMap<String, Arch> {
    static ARCHES: OnceLock<HashMap<String, Arch>> = OnceLock::new();
    ARCHES.get_or_init(|| {
        serde_json::from_str(include_str!("import/gguf_names.json")).expect("the name maps parse")
    })
}

/// Look up one architecture table by its `general.architecture` string (e.g. `"mistral3"`,
/// `"qwen3vl"`, `"qwen35"`, `"gemma4"`).
pub fn arch(name: &str) -> Option<&'static Arch> {
    arches().get(name)
}

/// Replace a leading indexed block prefix with its `{bid}` template placeholder.
///
/// Recognizes:
/// - `blk.12.attn_q` → `("blk.{bid}.attn_q", Some("12"))`
/// - `v.blk.3.attn_q` → `("v.blk.{bid}.attn_q", Some("3"))`
/// - `v.deepstack.0.norm` → `("v.deepstack.{bid}.norm", Some("0"))`
pub fn template(name: &str) -> (String, Option<&str>) {
    for prefix in ["blk.", "v.blk.", "v.deepstack."] {
        if let Some((n, rest)) = name.strip_prefix(prefix).and_then(|r| r.split_once('.')) {
            if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) {
                return (format!("{prefix}{{bid}}.{rest}"), Some(n));
            }
        }
    }
    (name.to_owned(), None)
}

/// Map a GGUF tensor name (e.g. `blk.0.attn_q.weight`, `blk.0.ssm_a`,
/// `blk.0.layer_output_scale.weight`, `v.blk.2.attn_qkv.bias`) to its upstream Transformers key.
///
/// Tries an exact full-name template match first (handling bare names like `blk.0.ssm_a` and
/// suffix-changing entries like `blk.0.ssm_dt.bias` → `linear_attn.dt_bias` or
/// `blk.0.layer_output_scale.weight` → `layer_scalar`), then falls back to splitting `(base,
/// suffix)` on the last `.` and re-appending `.suffix`.
pub fn map_gguf_to_upstream(arch_name: &str, gguf_name: &str) -> Option<GgufToUpstream<'static>> {
    let m = arch(arch_name)?;

    // 1. Exact full-name template match (no suffix re-appended).
    let (full_tmpl, full_bid) = template(gguf_name);
    if let Some(up) = m.tensors.get(&full_tmpl) {
        let upstream = up.replace("{bid}", full_bid.unwrap_or(""));
        let is_expert_stack = upstream.contains("{xid}");
        let permute_kv = m.permute.get(&full_tmpl).map(String::as_str);
        return Some(GgufToUpstream {
            upstream,
            gguf_template: full_tmpl,
            permute_kv,
            is_expert_stack,
        });
    }

    // 2. Standard `<base>.<suffix>` match (`.weight`, `.bias`, etc.).
    let (base, suffix) = gguf_name.rsplit_once('.')?;
    let (tmpl, bid) = template(base);
    let up = m.tensors.get(&tmpl)?;
    let up_inst = up.replace("{bid}", bid.unwrap_or(""));
    let is_expert_stack = up_inst.contains("{xid}");
    let upstream = format!("{up_inst}.{suffix}");
    let permute_kv = m.permute.get(&tmpl).map(String::as_str);
    Some(GgufToUpstream {
        upstream,
        gguf_template: tmpl,
        permute_kv,
        is_expert_stack,
    })
}

/// Returns `true` if `gguf_name` is a `llama.cpp`-only auxiliary tensor (such as `rope_freqs`,
/// `blk.0.rope_freqs.weight`, or `v.token_embd.img_break`) for `arch_name`.
pub fn is_llama_cpp_only(arch_name: &str, gguf_name: &str) -> bool {
    let Some(m) = arch(arch_name) else {
        return false;
    };
    let (full_tmpl, _) = template(gguf_name);
    if m.llama_cpp_only.contains(&full_tmpl) {
        return true;
    }
    if let Some((base, _)) = gguf_name.rsplit_once('.') {
        let (base_tmpl, _) = template(base);
        if m.llama_cpp_only.contains(&base_tmpl) {
            return true;
        }
    }
    false
}

/// Replace the first indexed Transformers block segment (`layers.<N>.`, `blocks.<N>.`,
/// `deepstack_merger_list.<N>.`) with `{bid}`.
fn upstream_template(key: &str) -> (String, Option<&str>) {
    let bytes = key.as_bytes();
    let mut start = 0usize;
    while start < bytes.len() {
        let rest = &key[start..];
        let seg_end = rest.find('.').map_or(key.len(), |i| start + i);
        let seg = &key[start..seg_end];
        if matches!(seg, "layers" | "blocks" | "deepstack_merger_list")
            && seg_end < key.len()
        {
            let after_dot = &key[seg_end + 1..];
            if let Some((num, tail)) = after_dot.split_once('.') {
                if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
                    let mut out = String::with_capacity(key.len() + 4);
                    out.push_str(&key[..seg_end + 1]);
                    out.push_str("{bid}.");
                    out.push_str(tail);
                    return (out, Some(num));
                }
            }
        }
        start = seg_end.saturating_add(1);
    }
    (key.to_owned(), None)
}

fn gguf_entry_has_param_suffix(gguf_tmpl: &str) -> bool {
    gguf_tmpl.ends_with(".weight") || gguf_tmpl.ends_with(".bias")
}

/// Find the canonical GGUF template for an upstream template, skipping stacked `{xid}` entries
/// and preferring explicit parameter-suffixed keys (e.g. `blk.{bid}.layer_output_scale.weight`
/// over bare `blk.{bid}.layer_output_scale`) when two GGUF entries target the same bare HF key.
fn find_reverse_entry<'a>(m: &'a Arch, up_tmpl: &str) -> Option<(&'a str, Option<&'a str>)> {
    let mut best: Option<(&'a str, Option<&'a str>)> = None;
    for (gguf_tmpl, target) in &m.tensors {
        if target.contains("{xid}") || target != up_tmpl {
            continue;
        }
        let perm = m.permute.get(gguf_tmpl).map(String::as_str);
        match best {
            None => best = Some((gguf_tmpl.as_str(), perm)),
            Some((prev, _)) => {
                if gguf_entry_has_param_suffix(gguf_tmpl) && !gguf_entry_has_param_suffix(prev) {
                    best = Some((gguf_tmpl.as_str(), perm));
                }
            }
        }
    }
    best
}

fn map_upstream_candidate(m: &Arch, candidate: &str) -> Option<UpstreamToGguf> {
    // 1. Exact full-key match (handles bare HF tensors such as `layer_scalar`, `A_log`, `dt_bias`).
    let (full_tmpl, full_bid) = upstream_template(candidate);
    if let Some((gguf_tmpl, perm)) = find_reverse_entry(m, &full_tmpl) {
        return Some(UpstreamToGguf {
            gguf_name: gguf_tmpl.replace("{bid}", full_bid.unwrap_or("")),
            permute_kv: perm.map(str::to_owned),
        });
    }

    // 2. Standard `<base>.<suffix>` match (`.weight`, `.bias`, etc.).
    let (base, suffix) = candidate.rsplit_once('.')?;
    let (base_tmpl, bid) = upstream_template(base);
    let (gguf_tmpl, perm) = find_reverse_entry(m, &base_tmpl)?;
    // If the matched GGUF template already carries an explicit `.weight`/`.bias` suffix, don't
    // double-append.
    let instantiated = gguf_tmpl.replace("{bid}", bid.unwrap_or(""));
    let gguf_name = if gguf_entry_has_param_suffix(gguf_tmpl) {
        instantiated
    } else {
        format!("{instantiated}.{suffix}")
    };
    Some(UpstreamToGguf {
        gguf_name,
        permute_kv: perm.map(str::to_owned),
    })
}

/// Map an upstream HuggingFace Transformers tensor key into its canonical `llama.cpp` GGUF tensor
/// name (and optional Q/K row-permutation head-count KV suffix) for `arch_name`.
///
/// Also accepts `model.`-stripped component keys (such as `Qwen3VLModel` / `Qwen3_5Model`
/// `language_model.*` and `visual.*`) by falling back to `model.<hf_key>`.
pub fn map_upstream_to_gguf(arch_name: &str, hf_key: &str) -> Option<UpstreamToGguf> {
    let m = arch(arch_name)?;
    if let Some(mapped) = map_upstream_candidate(m, hf_key) {
        return Some(mapped);
    }
    if !hf_key.starts_with("model.") {
        let prefixed = format!("model.{hf_key}");
        return map_upstream_candidate(m, &prefixed);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_supported_architectures() {
        for name in [
            "llama",
            "qwen2",
            "qwen3",
            "qwen3moe",
            "mistral3",
            "qwen3vl",
            "qwen35",
            "qwen35moe",
            "gemma4",
        ] {
            assert!(arch(name).is_some(), "missing gguf_names entry for `{name}`");
        }
    }

    #[test]
    fn maps_mistral3_language_and_pixtral_vision_bidirectionally() {
        // Language backbone (with Q/K permutation on attn_q and attn_k).
        let q = map_gguf_to_upstream("mistral3", "blk.29.attn_q.weight").expect("q");
        assert_eq!(q.upstream, "language_model.model.layers.29.self_attn.q_proj.weight");
        assert_eq!(q.permute_kv, Some("attention.head_count"));

        let k = map_gguf_to_upstream("mistral3", "blk.29.attn_k.weight").expect("k");
        assert_eq!(k.upstream, "language_model.model.layers.29.self_attn.k_proj.weight");
        assert_eq!(k.permute_kv, Some("attention.head_count_kv"));

        let head = map_gguf_to_upstream("mistral3", "output.weight").expect("lm_head");
        assert_eq!(head.upstream, "language_model.lm_head.weight");
        assert_eq!(head.permute_kv, None);

        // Pixtral vision tower + multi-modal projector.
        let cases = [
            ("v.patch_embd.weight", "vision_tower.patch_conv.weight"),
            ("v.pre_ln.weight", "vision_tower.ln_pre.weight"),
            ("v.blk.0.ln1.weight", "vision_tower.transformer.layers.0.attention_norm.weight"),
            ("v.blk.23.attn_q.weight", "vision_tower.transformer.layers.23.attention.q_proj.weight"),
            ("v.blk.23.attn_out.weight", "vision_tower.transformer.layers.23.attention.o_proj.weight"),
            ("v.blk.23.ln2.weight", "vision_tower.transformer.layers.23.ffn_norm.weight"),
            ("v.blk.23.ffn_gate.weight", "vision_tower.transformer.layers.23.feed_forward.gate_proj.weight"),
            ("v.blk.23.ffn_up.weight", "vision_tower.transformer.layers.23.feed_forward.up_proj.weight"),
            ("v.blk.23.ffn_down.weight", "vision_tower.transformer.layers.23.feed_forward.down_proj.weight"),
            ("mm.input_norm.weight", "multi_modal_projector.norm.weight"),
            ("mm.patch_merger.weight", "multi_modal_projector.patch_merger.merging_layer.weight"),
            ("mm.1.weight", "multi_modal_projector.linear_1.weight"),
            ("mm.2.weight", "multi_modal_projector.linear_2.weight"),
        ];
        for (gguf, hf) in cases {
            let fwd = map_gguf_to_upstream("mistral3", gguf).expect(gguf);
            assert_eq!(fwd.upstream, hf);
            let rev = map_upstream_to_gguf("mistral3", hf).expect(hf);
            assert_eq!(rev.gguf_name, gguf);
        }

        let rev_q = map_upstream_to_gguf(
            "mistral3",
            "language_model.model.layers.10.self_attn.q_proj.weight",
        )
        .expect("rev q");
        assert_eq!(rev_q.gguf_name, "blk.10.attn_q.weight");
        assert_eq!(rev_q.permute_kv.as_deref(), Some("attention.head_count"));

        assert!(is_llama_cpp_only("mistral3", "rope_freqs.weight"));
        assert!(is_llama_cpp_only("mistral3", "v.token_embd.img_break"));
    }

    #[test]
    fn maps_qwen3vl_language_visual_and_deepstack_bidirectionally() {
        let cases = [
            ("token_embd.weight", "model.language_model.embed_tokens.weight"),
            ("output_norm.weight", "model.language_model.norm.weight"),
            ("output.weight", "lm_head.weight"),
            ("blk.35.attn_q_norm.weight", "model.language_model.layers.35.self_attn.q_norm.weight"),
            ("blk.35.attn_k_norm.weight", "model.language_model.layers.35.self_attn.k_norm.weight"),
            ("blk.35.ffn_norm.weight", "model.language_model.layers.35.post_attention_layernorm.weight"),
            ("v.patch_embd.weight", "model.visual.patch_embed.proj.weight"),
            ("v.patch_embd.bias", "model.visual.patch_embed.proj.bias"),
            ("v.position_embd.weight", "model.visual.pos_embed.weight"),
            ("v.blk.12.attn_qkv.bias", "model.visual.blocks.12.attn.qkv.bias"),
            ("v.blk.12.attn_out.weight", "model.visual.blocks.12.attn.proj.weight"),
            ("v.blk.12.ffn_up.weight", "model.visual.blocks.12.mlp.linear_fc1.weight"),
            ("v.blk.12.ffn_down.bias", "model.visual.blocks.12.mlp.linear_fc2.bias"),
            ("v.post_ln.weight", "model.visual.merger.norm.weight"),
            ("mm.0.weight", "model.visual.merger.linear_fc1.weight"),
            ("mm.2.bias", "model.visual.merger.linear_fc2.bias"),
            ("v.deepstack.2.norm.weight", "model.visual.deepstack_merger_list.2.norm.weight"),
            ("v.deepstack.2.fc1.bias", "model.visual.deepstack_merger_list.2.linear_fc1.bias"),
            ("v.deepstack.2.fc2.weight", "model.visual.deepstack_merger_list.2.linear_fc2.weight"),
        ];
        for (gguf, hf) in cases {
            let fwd = map_gguf_to_upstream("qwen3vl", gguf).expect(gguf);
            assert_eq!(fwd.upstream, hf);
            assert_eq!(fwd.permute_kv, None, "qwen3vl uses IMROPE (no Q/K row permute)");
            let rev = map_upstream_to_gguf("qwen3vl", hf).expect(hf);
            assert_eq!(rev.gguf_name, gguf);
        }

        // `Qwen3VLModel` keys without leading `model.` prefix (e.g. `krea-2`) also reverse-map.
        let unprefixed = map_upstream_to_gguf(
            "qwen3vl",
            "language_model.layers.4.self_attn.q_proj.weight",
        )
        .expect("unprefixed qwen3vl");
        assert_eq!(unprefixed.gguf_name, "blk.4.attn_q.weight");
    }

    #[test]
    fn maps_qwen35_hybrid_gated_deltanet_full_attn_and_vision() {
        let cases = [
            // Full attention layer
            ("blk.3.attn_norm.weight", "model.language_model.layers.3.input_layernorm.weight"),
            ("blk.3.post_attention_norm.weight", "model.language_model.layers.3.post_attention_layernorm.weight"),
            ("blk.3.attn_q.weight", "model.language_model.layers.3.self_attn.q_proj.weight"),
            ("blk.3.attn_q_norm.weight", "model.language_model.layers.3.self_attn.q_norm.weight"),
            ("blk.3.attn_k.weight", "model.language_model.layers.3.self_attn.k_proj.weight"),
            ("blk.3.attn_k_norm.weight", "model.language_model.layers.3.self_attn.k_norm.weight"),
            ("blk.3.attn_v.weight", "model.language_model.layers.3.self_attn.v_proj.weight"),
            ("blk.3.attn_output.weight", "model.language_model.layers.3.self_attn.o_proj.weight"),
            // Gated DeltaNet (linear_attn) layer
            ("blk.0.attn_qkv.weight", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
            ("blk.0.attn_gate.weight", "model.language_model.layers.0.linear_attn.in_proj_z.weight"),
            ("blk.0.ssm_conv1d.weight", "model.language_model.layers.0.linear_attn.conv1d.weight"),
            ("blk.0.ssm_dt.bias", "model.language_model.layers.0.linear_attn.dt_bias"),
            ("blk.0.ssm_a", "model.language_model.layers.0.linear_attn.A_log"),
            ("blk.0.ssm_beta.weight", "model.language_model.layers.0.linear_attn.in_proj_b.weight"),
            ("blk.0.ssm_alpha.weight", "model.language_model.layers.0.linear_attn.in_proj_a.weight"),
            ("blk.0.ssm_norm.weight", "model.language_model.layers.0.linear_attn.norm.weight"),
            ("blk.0.ssm_out.weight", "model.language_model.layers.0.linear_attn.out_proj.weight"),
            // FFN + vision
            ("blk.0.ffn_gate.weight", "model.language_model.layers.0.mlp.gate_proj.weight"),
            ("v.blk.1.attn_qkv.weight", "model.visual.blocks.1.attn.qkv.weight"),
            ("mm.0.weight", "model.visual.merger.linear_fc1.weight"),
            ("mm.2.weight", "model.visual.merger.linear_fc2.weight"),
        ];
        for (gguf, hf) in cases {
            let fwd = map_gguf_to_upstream("qwen35", gguf).expect(gguf);
            assert_eq!(fwd.upstream, hf);
            let rev = map_upstream_to_gguf("qwen35", hf).expect(hf);
            assert_eq!(rev.gguf_name, gguf);
        }

        // `Qwen3_5Model` keys without leading `model.` prefix (e.g. `moss`) also reverse-map.
        let bare = map_upstream_to_gguf("qwen35", "language_model.layers.2.linear_attn.A_log")
            .expect("unprefixed qwen35 A_log");
        assert_eq!(bare.gguf_name, "blk.2.ssm_a");
        let dt = map_upstream_to_gguf("qwen35", "language_model.layers.2.linear_attn.dt_bias")
            .expect("unprefixed qwen35 dt_bias");
        assert_eq!(dt.gguf_name, "blk.2.ssm_dt.bias");
    }

    #[test]
    fn maps_gemma4_48_layers_with_layer_scalar_and_norms() {
        let cases = [
            ("token_embd.weight", "model.language_model.embed_tokens.weight"),
            ("per_layer_token_embd.weight", "model.language_model.embed_tokens_per_layer.weight"),
            ("per_layer_model_proj.weight", "model.language_model.per_layer_model_projection.weight"),
            ("per_layer_proj_norm.weight", "model.language_model.per_layer_projection_norm.weight"),
            ("output_norm.weight", "model.language_model.norm.weight"),
            ("output.weight", "lm_head.weight"),
            ("blk.0.attn_norm.weight", "model.language_model.layers.0.input_layernorm.weight"),
            ("blk.47.attn_q.weight", "model.language_model.layers.47.self_attn.q_proj.weight"),
            ("blk.47.attn_q_norm.weight", "model.language_model.layers.47.self_attn.q_norm.weight"),
            ("blk.47.attn_k.weight", "model.language_model.layers.47.self_attn.k_proj.weight"),
            ("blk.47.attn_k_norm.weight", "model.language_model.layers.47.self_attn.k_norm.weight"),
            ("blk.47.attn_v.weight", "model.language_model.layers.47.self_attn.v_proj.weight"),
            ("blk.47.attn_output.weight", "model.language_model.layers.47.self_attn.o_proj.weight"),
            ("blk.47.post_attention_norm.weight", "model.language_model.layers.47.post_attention_layernorm.weight"),
            ("blk.47.ffn_norm.weight", "model.language_model.layers.47.pre_feedforward_layernorm.weight"),
            ("blk.47.ffn_gate.weight", "model.language_model.layers.47.mlp.gate_proj.weight"),
            ("blk.47.ffn_up.weight", "model.language_model.layers.47.mlp.up_proj.weight"),
            ("blk.47.ffn_down.weight", "model.language_model.layers.47.mlp.down_proj.weight"),
            ("blk.47.post_ffw_norm.weight", "model.language_model.layers.47.post_feedforward_layernorm.weight"),
            ("blk.34.inp_gate.weight", "model.language_model.layers.34.per_layer_input_gate.weight"),
            ("blk.34.proj.weight", "model.language_model.layers.34.per_layer_projection.weight"),
            ("blk.34.post_norm.weight", "model.language_model.layers.34.post_per_layer_input_norm.weight"),
            ("blk.47.layer_output_scale.weight", "model.language_model.layers.47.layer_scalar"),
        ];
        for (gguf, hf) in cases {
            let fwd = map_gguf_to_upstream("gemma4", gguf).expect(gguf);
            assert_eq!(fwd.upstream, hf);
            assert_eq!(fwd.permute_kv, None);
            let rev = map_upstream_to_gguf("gemma4", hf).expect(hf);
            assert_eq!(rev.gguf_name, gguf);
        }

        // Bare `blk.5.layer_output_scale` (without `.weight`) also maps to `layer_scalar`.
        let bare = map_gguf_to_upstream("gemma4", "blk.5.layer_output_scale").expect("bare scale");
        assert_eq!(bare.upstream, "model.language_model.layers.5.layer_scalar");
        assert!(is_llama_cpp_only("gemma4", "blk.0.rope_freqs.weight"));
    }

    #[test]
    fn maps_qwen35moe_hybrid_gated_deltanet_moe_and_vision() {
        let cases = [
            ("token_embd.weight", "model.language_model.embed_tokens.weight"),
            ("output_norm.weight", "model.language_model.norm.weight"),
            ("output.weight", "lm_head.weight"),
            // Full attention layer
            ("blk.3.attn_norm.weight", "model.language_model.layers.3.input_layernorm.weight"),
            ("blk.3.post_attention_norm.weight", "model.language_model.layers.3.post_attention_layernorm.weight"),
            ("blk.3.attn_q.weight", "model.language_model.layers.3.self_attn.q_proj.weight"),
            ("blk.3.attn_q_norm.weight", "model.language_model.layers.3.self_attn.q_norm.weight"),
            ("blk.3.attn_k.weight", "model.language_model.layers.3.self_attn.k_proj.weight"),
            ("blk.3.attn_k_norm.weight", "model.language_model.layers.3.self_attn.k_norm.weight"),
            ("blk.3.attn_v.weight", "model.language_model.layers.3.self_attn.v_proj.weight"),
            ("blk.3.attn_output.weight", "model.language_model.layers.3.self_attn.o_proj.weight"),
            // Gated DeltaNet (linear_attn) layer
            ("blk.0.attn_qkv.weight", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
            ("blk.0.attn_gate.weight", "model.language_model.layers.0.linear_attn.in_proj_z.weight"),
            ("blk.0.ssm_conv1d.weight", "model.language_model.layers.0.linear_attn.conv1d.weight"),
            ("blk.0.ssm_dt.bias", "model.language_model.layers.0.linear_attn.dt_bias"),
            ("blk.0.ssm_a", "model.language_model.layers.0.linear_attn.A_log"),
            ("blk.0.ssm_beta.weight", "model.language_model.layers.0.linear_attn.in_proj_b.weight"),
            ("blk.0.ssm_alpha.weight", "model.language_model.layers.0.linear_attn.in_proj_a.weight"),
            ("blk.0.ssm_norm.weight", "model.language_model.layers.0.linear_attn.norm.weight"),
            ("blk.0.ssm_out.weight", "model.language_model.layers.0.linear_attn.out_proj.weight"),
            // MoE routed experts + shared expert
            ("blk.0.ffn_gate_inp.weight", "model.language_model.layers.0.mlp.gate.weight"),
            ("blk.0.ffn_gate_up_exps.weight", "model.language_model.layers.0.mlp.experts.gate_up_proj"),
            ("blk.0.ffn_down_exps.weight", "model.language_model.layers.0.mlp.experts.down_proj"),
            ("blk.0.ffn_gate_exps.weight", "model.language_model.layers.0.mlp.experts.gate_proj"),
            ("blk.0.ffn_up_exps.weight", "model.language_model.layers.0.mlp.experts.up_proj"),
            ("blk.0.ffn_gate_inp_shexp.weight", "model.language_model.layers.0.mlp.shared_expert_gate.weight"),
            ("blk.0.ffn_gate_shexp.weight", "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"),
            ("blk.0.ffn_up_shexp.weight", "model.language_model.layers.0.mlp.shared_expert.up_proj.weight"),
            ("blk.0.ffn_down_shexp.weight", "model.language_model.layers.0.mlp.shared_expert.down_proj.weight"),
            // Vision
            ("v.blk.1.attn_qkv.weight", "model.visual.blocks.1.attn.qkv.weight"),
            ("mm.0.weight", "model.visual.merger.linear_fc1.weight"),
            ("mm.2.weight", "model.visual.merger.linear_fc2.weight"),
        ];
        for (gguf, hf) in cases {
            let fwd = map_gguf_to_upstream("qwen35moe", gguf).expect(gguf);
            assert_eq!(fwd.upstream, hf);
            assert_eq!(fwd.permute_kv, None);
            let rev = map_upstream_to_gguf("qwen35moe", hf).expect(hf);
            assert_eq!(rev.gguf_name, gguf);
        }

        // Suffixed `.weight` expert tensors also reverse-map cleanly without double-suffixing.
        let suffixed = map_upstream_to_gguf(
            "qwen35moe",
            "model.language_model.layers.4.mlp.experts.gate_up_proj.weight",
        )
        .expect("suffixed gate_up_proj.weight");
        assert_eq!(suffixed.gguf_name, "blk.4.ffn_gate_up_exps.weight");

        // Unprefixed `language_model.*` keys also reverse-map.
        let unprefixed = map_upstream_to_gguf(
            "qwen35moe",
            "language_model.layers.2.mlp.experts.down_proj",
        )
        .expect("unprefixed qwen35moe down_proj");
        assert_eq!(unprefixed.gguf_name, "blk.2.ffn_down_exps.weight");
    }
}
