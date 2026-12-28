use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use strassen::{Error, Result};

/// What local and global layers have of their own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Layers {
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    /// How many of the `head_dim / 2` pairs are rotated.
    pub rotated: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gemma4Config {
    pub layers: usize,
    pub hidden_size: usize,
    pub heads: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub sliding_window: usize,
    pub local: Layers,
    pub global: Layers,
    pub global_layers: Vec<usize>,
    pub global_values_are_keys: bool,
}

impl Gemma4Config {
    pub fn is_global(&self, layer: usize) -> bool {
        self.global_layers.contains(&layer)
    }

    /// From Hugging Face's `config.json`. Refuses what [`crate::MODEL`] doesn't compute: experts, embeddings for each layer,
    /// layers that share their keys.
    pub fn from_hf(root: &Json) -> Result<Self> {
        let bad = |what: String| Error::Config(format!("Gemma 4's config: {what}"));
        let text = root.get("text_config").unwrap_or(root);
        let count = |key: &str| text[key].as_u64().map(|n| n as usize).filter(|&n| n > 0).ok_or_else(|| bad(format!("{key} is {}", text[key])));
        for key in ["hidden_size_per_layer_input", "num_kv_shared_layers", "num_experts", "enable_moe_block", "attention_bias"] {
            if !matches!(&text[key], Json::Null | Json::Bool(false)) && text[key] != 0 {
                return Err(bad(format!("{key} is {}, which Cozy can't compute yet", text[key])));
            }
        }
        if text["use_bidirectional_attention"] == "all" || text["hidden_activation"] != "gelu_pytorch_tanh" {
            return Err(bad("another kind of attention or activation, which Cozy can't compute yet".into()));
        }
        let (hidden_size, heads, layers) = (count("hidden_size")?, count("num_attention_heads")?, count("num_hidden_layers")?);
        let kind = |name: &str, kv_heads: usize, head_dim: usize| {
            let rope = &text["rope_parameters"][name];
            let share = match rope["rope_type"].as_str() {
                Some("default") => 1.0,
                Some("proportional") if rope.get("factor").is_none_or(|f| f == 1.0) => rope["partial_rotary_factor"].as_f64().unwrap_or(1.0),
                other => return Err(bad(format!("positions of the kind {other:?} for {name}"))),
            };
            let theta = rope["rope_theta"].as_f64().filter(|t| *t > 0.0).ok_or_else(|| bad(format!("no rope_theta for {name}")))?;
            let rotated = (share * head_dim as f64 / 2.0) as usize;
            if rotated == 0 || 2 * rotated > head_dim || !heads.is_multiple_of(kv_heads) {
                return Err(bad(format!("{name} with {heads} heads, {kv_heads} for keys, {head_dim} wide, {rotated} pairs rotated")));
            }
            Ok(Layers { kv_heads, head_dim, rope_theta: theta as f32, rotated })
        };
        let kinds = text["layer_types"].as_array().filter(|kinds| kinds.len() == layers).ok_or_else(|| bad("layer_types doesn't name every layer".into()))?;
        if let Some(other) = kinds.iter().find(|kind| *kind != "full_attention" && *kind != "sliding_attention") {
            return Err(bad(format!("a layer of the kind {other}")));
        }
        // `transformers` computes the last layer as a global one, whatever is written here.
        if kinds[layers - 1] != "full_attention" {
            return Err(bad("the last layer isn't called full_attention".into()));
        }
        let (kv_heads, head_dim) = (count("num_key_value_heads")?, count("head_dim")?);
        Ok(Self {
            layers,
            hidden_size,
            heads,
            intermediate_size: count("intermediate_size")?,
            vocab_size: count("vocab_size")?,
            rms_norm_eps: text["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            sliding_window: count("sliding_window")?,
            local: kind("sliding_attention", kv_heads, head_dim)?,
            global: kind("full_attention", count("num_global_key_value_heads").unwrap_or(kv_heads), count("global_head_dim").unwrap_or(head_dim))?,
            global_layers: (0..layers).filter(|&i| kinds[i] == "full_attention").collect(),
            global_values_are_keys: text["attention_k_eq_v"] == true,
        })
    }
}
