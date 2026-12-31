//! What a checkpoint says about its transformer. What this crate doesn't compute is refused by name.

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;

/// A layer's experts: heads that each read a slice of the row and send it to `top_k` of `count` small MLPs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Experts {
    pub heads: usize,
    pub count: usize,
    pub top_k: usize,
    pub hidden: usize,
    /// Of the two MLPs beside them, the one for all rows and the one for each kind of row.
    pub shared_hidden: usize,
    pub scale: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub layers: usize,
    pub width: usize,
    pub head_dim: usize,
    pub kv_heads: usize,
    /// Numbers in a row of picture, sound and text.
    pub channels: [usize; 3],
    /// The first and last layers so many have weights of their own for each kind of row, and no experts.
    pub outer: usize,
    pub dense_hidden: usize,
    pub experts: Experts,
    /// The first numbers of each row's embedding say how noisy the row is.
    pub time_channels: usize,
}

/// Streams that run beside each other through all layers.
pub const STREAMS: usize = 4;

type Refused = String;

fn number(config: &Json, key: &str) -> Result<usize, Refused> {
    config[key].as_u64().map(|n| n as usize).filter(|&n| n > 0).ok_or_else(|| format!("{key} is {}", config[key]))
}

fn only(config: &Json, wanted: &[(&str, Json)]) -> Result<(), Refused> {
    match wanted.iter().find(|(key, value)| config[*key] != *value) {
        Some((key, value)) => Err(format!("{key} is {}, and Cozy computes only {value}", config[*key])),
        None => Ok(()),
    }
}

impl TransformerConfig {
    pub fn heads(&self) -> usize {
        self.width / self.head_dim
    }

    pub fn has_experts(&self, layer: usize) -> bool {
        (self.outer..self.layers - self.outer).contains(&layer)
    }

    /// From the maker's `configs/magi2_preview.json`.
    pub fn from_json(config: &Json) -> Result<Self, Refused> {
        let (arch, rows) = (&config["arch_config"], &config["evaluation_config"]["data_proxy_config"]);
        let (moe, on) = (&arch["moe_config"], Json::from(true));
        only(arch, &[("activation_type", "swiglu7".into()), ("attn_softcap", (-1.0).into()), ("intermediate_factor", 4.into())])?;
        only(&arch["attn_gating"], &[("enable", on.clone())])?;
        only(&arch["attn_sinks"], &[("enable", on.clone()), ("sink_token_num", 1.into())])?;
        only(&arch["mhc_config"], &[("enable", on.clone()), ("num_stream", STREAMS.into())])?;
        only(moe, &[("score_func", "sigmoid".into()), ("route_norm", on)])?;
        only(rows, &[("t_patch_size", 1.into()), ("patch_size", 1.into()), ("spatial_rope_interpolation", "extra".into()), ("add_time_token", false.into())])?;
        let (layers, width) = (number(arch, "num_layers")?, number(arch, "hidden_size")?);
        let list = |of: &Json| -> Vec<usize> { of.as_array().into_iter().flatten().filter_map(|n| n.as_u64().map(|n| n as usize)).collect() };
        let own: Vec<usize> = list(&arch["mm_layers"]);
        let outer = own.len() / 2;
        let edges = (0..outer).chain(layers.saturating_sub(outer)..layers);
        if layers <= 2 * outer || !own.iter().copied().eq(edges) || !list(&moe["moe_layers"]).into_iter().eq(outer..layers - outer) {
            return Err(format!("mm_layers {} and moe_layers {} aren't the ends and the middle of {layers} layers", arch["mm_layers"], moe["moe_layers"]));
        }
        let shared_hidden = number(moe, "shared_expert_intermediate_size")?;
        only(moe, &[("modality_specific_expert_intermediate_size", shared_hidden.into())])?;
        Ok(Self {
            layers,
            width,
            head_dim: number(arch, "head_dim")?,
            kv_heads: number(arch, "num_query_groups")?,
            channels: [number(arch, "video_in_channels")?, number(arch, "audio_in_channels")?, number(arch, "text_in_channels")?],
            outer,
            dense_hidden: width * 4 * 2 / 3 / 128 * 128,
            experts: Experts {
                heads: number(moe, "num_heads")?,
                count: number(moe, "num_experts")?,
                top_k: number(moe, "top_k")?,
                hidden: number(moe, "expert_intermediate_size")?,
                shared_hidden,
                scale: moe["route_scale"].as_f64().ok_or("route_scale is missing")? as f32,
            },
            time_channels: number(rows, "time_channel_dim")?,
        })
    }
}
