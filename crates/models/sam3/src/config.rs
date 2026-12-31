//! What the checkpoint says of its network. What this crate doesn't compute is refused by name.

use serde::{Deserialize, Serialize};
use strassen::prelude::DType;
use tensorfs::format::Component;

/// The side of the picture that the network reads, and of the square that one token stands for.
pub(crate) const SIDE: usize = 1008;
pub(crate) const PATCH: usize = 14;
/// Tokens along a side, and along a window's.
pub(crate) const GRID: usize = SIDE / PATCH;
pub(crate) const WINDOW: usize = 24;
/// Width and heads of everything behind the picture's own network.
pub(crate) const WIDTH: usize = 256;
pub(crate) const HEADS: usize = 8;
/// How many things it can find at once.
pub(crate) const QUERIES: usize = 200;
/// The most tokens of a name, with one at its beginning and one at its end.
pub(crate) const WORDS: usize = 32;

/// How many layers each part has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sam3Config {
    pub picture: usize,
    pub text: usize,
    pub geometry: usize,
    pub encoder: usize,
    pub decoder: usize,
}

const TRUNK: &str = "backbone.vision_backbone.trunk.";

impl Sam3Config {
    pub fn from_component(component: &Component) -> Result<Self, String> {
        let number = |key: &str| component.config.get(key).and_then(serde_json::Value::as_u64).map(|n| n as usize).filter(|n| *n > 0).ok_or_else(|| format!("SAM 3: {key} is missing"));
        for (key, wanted) in [("image_size", SIDE), ("patch_size", PATCH), ("window_size", WINDOW), ("hidden_size", WIDTH), ("num_attention_heads", HEADS), ("num_queries", QUERIES), ("max_position_embeddings", WORDS)] {
            if number(key)? != wanted {
                return Err(format!("SAM 3: {key} is {}, and Cozy computes only {wanted}", number(key)?));
            }
        }
        Ok(Self { picture: number("vision_layers")?, text: number("text_layers")?, geometry: number("geometry_layers")?, encoder: number("encoder_layers")?, decoder: number("decoder_layers")? })
    }

    /// Every fourth part of the picture's network ends with a layer that sees the whole picture; the others see windows.
    pub fn sees_all(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.picture / 4)
    }

    /// The two large networks compute in half precision, as the makers' do. What follows them is small and decides where things are.
    pub fn weight_dtype(key: &str) -> DType {
        let large = key.starts_with(TRUNK) || key.starts_with("backbone.language_backbone.encoder.");
        let norm = [".norm1.", ".norm2.", ".ln_1.", ".ln_2.", ".ln_pre.", ".ln_final."].iter().any(|part| key.contains(part));
        let convolution = [".conv_1x1.", ".conv_3x3.", ".conv_layers.", ".norms.", ".instance_seg_head."].iter().any(|part| key.contains(part));
        if (large && !norm) || convolution { DType::Bf16 } else { DType::F32 }
    }
}
