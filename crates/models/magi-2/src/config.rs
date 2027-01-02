//! What a checkpoint's config says about its transformer. An import writes it from the weights' shapes.

use serde::{Deserialize, Serialize};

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

impl TransformerConfig {
    pub fn heads(&self) -> usize {
        self.width / self.head_dim
    }

    pub fn has_experts(&self, layer: usize) -> bool {
        (self.outer..self.layers - self.outer).contains(&layer)
    }
}
