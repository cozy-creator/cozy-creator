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
    /// Numbers that all heads read together, if they aren't the row's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<usize>,
}

/// Whose layers they are. Both mix four streams and hang a gate on attention, but with norms and mixing weights of another kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Make {
    /// Norms multiply by 1 and their weight. What mixes the streams is told by one matrix for all kinds of row, in strengths of its own.
    #[default]
    Preview,
    /// Norms multiply by their weight. In the outer layers each kind of row has a matrix of its own, and no strengths.
    Flagship,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerConfig {
    #[serde(default)]
    pub make: Make,
    pub layers: usize,
    pub width: usize,
    pub head_dim: usize,
    /// Attention's heads, if together they don't have a row's width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_heads: Option<usize>,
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
        self.query_heads.unwrap_or(self.width / self.head_dim)
    }

    /// Numbers of a row that all experts' heads read together.
    pub fn experts_width(&self) -> usize {
        self.experts.width.unwrap_or(self.width)
    }

    pub fn has_experts(&self, layer: usize) -> bool {
        (self.outer..self.layers - self.outer).contains(&layer)
    }
}
