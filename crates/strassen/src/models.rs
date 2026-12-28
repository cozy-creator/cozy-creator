//! Shared denoising geometry and weight-group residency types for Cozy's zero-Python Rust
//! inference stack (`strassen::models`).
//!
//! `crates/strassen` stays 100% model-agnostic (like `libtorch`). All model checkpoints carry
//! explicit `cozytensors/2` `arch` tags, typed `config` JSON, and pack-time `GroupMeta` tables,
//! eliminating the legacy `DitArchitecture` trait (`tfs-324` Phase 3).

use serde::{Deserialize, Serialize};

/// Geometry of a denoising request used to size activations, schedules, and block graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DenoiseGeometry {
    pub width: u32,
    pub height: u32,
    /// `1` for image models (`flux-2`, `qwen-image-2`, `sdxl`); frame count for video DiTs.
    pub frames: u32,
    pub batch: u32,
    pub text_tokens: u32,
    /// Extra concatenated reference image tokens (multi-image edit).
    pub reference_tokens: u32,
    /// The fewest and the most tokens one step can have, where the model says so. Then nothing is worked out from the
    /// sizes above, and of the fewest it only reads `reference_tokens`.
    #[serde(default)]
    pub sequence_tokens: Option<(u32, u32)>,
    /// Whether some of its steps come late enough for Sol, if its attention has that.
    #[serde(default)]
    pub sol_steps: bool,
    /// Whether a step has fewer tokens if the video, or a clip it goes by, is shorter. The model says so.
    #[serde(default)]
    pub length_counts: bool,
    /// The bytes that the model knows it needs at once at least, in a step or beside its steps. It can only raise what is counted.
    #[serde(default)]
    pub beside_steps_bytes: u64,
    /// The bytes of what a step reads beside its tokens, such as a row of modulation for each stretch of them.
    #[serde(default)]
    pub tables_bytes: u64,
}

/// What a step of a model that states its tokens needs at least on one GPU beside its weights, the run's own tensors
/// included: `made` tokens of its own, and `read` ones of a clip or a picture. It's MiniMax H3's step in 8 groups of heads with
/// values that wait in RAM ([`crate::exec::waiting`]), by the planner and the sessions' logs. Its `tables` of modulation cost
/// their size twice, as smaller things no longer fit beside them. H3's `a_step_fits_wherever_admission_lets_it_in` compares it
/// with the planner.
pub const fn least_step_bytes(made: u64, read: u64, width: u64, tables: u64) -> u64 {
    let rows = made.saturating_mul(39).saturating_add(read.saturating_mul(22));
    (rows.saturating_mul(width) / 6).saturating_add((230 << 20) + 2 * tables)
}

/// The same with the attention whole, which it stays in a format that [`crate::exec::heads`] doesn't take apart, by the planner:
/// 54 bytes for each token and third of the width, the clip's rows, and two bytes and a bit for each pair of Sol's blocks of 64
/// and each head. H3's `a_step_whose_attention_stays_whole_fits_where_admission_lets_it_in` compares it.
pub const fn whole_step_bytes(made: u64, read: u64, width: u64, tables: u64) -> u64 {
    let rows = made.saturating_add(read);
    let thirds = rows.saturating_mul(54).saturating_add(read.saturating_mul(6));
    let pairs = rows.saturating_mul(rows) / 4096 * 119;
    (thirds.saturating_mul(width) / 3).saturating_add(pairs).saturating_add((520 << 20) + 2 * tables)
}

impl DenoiseGeometry {
    /// Construct an explicit denoising geometry.
    pub const fn new(
        width: u32,
        height: u32,
        frames: u32,
        batch: u32,
        text_tokens: u32,
        reference_tokens: u32,
    ) -> Self {
        Self {
            width,
            height,
            frames,
            batch,
            text_tokens,
            reference_tokens,
            sequence_tokens: None,
            sol_steps: false,
            length_counts: false,
            beside_steps_bytes: 0,
            tables_bytes: 0,
        }
    }

    /// Construct a single-frame image geometry (`frames = 1`, `batch = 1`, `text_tokens = 512`).
    pub const fn image(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            frames: 1,
            batch: 1,
            text_tokens: 512,
            reference_tokens: 0,
            sequence_tokens: None,
            sol_steps: false,
            length_counts: false,
            beside_steps_bytes: 0,
            tables_bytes: 0,
        }
    }

    /// Construct a video geometry (`batch = 1`, `text_tokens = 128`, `reference_tokens = 0`).
    pub const fn video(width: u32, height: u32, frames: u32) -> Self {
        Self {
            width,
            height,
            frames,
            batch: 1,
            text_tokens: 128,
            reference_tokens: 0,
            sequence_tokens: None,
            sol_steps: false,
            length_counts: false,
            beside_steps_bytes: 0,
            tables_bytes: 0,
        }
    }

    pub const fn image_1024() -> Self {
        Self::image(1024, 1024)
    }

    pub const fn with_width(mut self, width: u32) -> Self {
        self.width = width;
        self
    }

    pub const fn with_height(mut self, height: u32) -> Self {
        self.height = height;
        self
    }

    pub const fn with_frames(mut self, frames: u32) -> Self {
        self.frames = frames;
        self
    }

    pub const fn with_batch(mut self, batch: u32) -> Self {
        self.batch = batch;
        self
    }

    pub const fn with_text_tokens(mut self, text_tokens: u32) -> Self {
        self.text_tokens = text_tokens;
        self
    }

    pub const fn with_reference_tokens(mut self, reference_tokens: u32) -> Self {
        self.reference_tokens = reference_tokens;
        self
    }

    pub const fn with_sequence_tokens(mut self, fewest: u32, most: u32) -> Self {
        self.sequence_tokens = Some((fewest, most));
        self
    }

    pub const fn with_sol_steps(mut self, sol_steps: bool) -> Self {
        self.sol_steps = sol_steps;
        self
    }

    pub const fn with_beside_steps_bytes(mut self, bytes: u64) -> Self {
        self.beside_steps_bytes = bytes;
        self
    }

    pub const fn with_tables_bytes(mut self, bytes: u64) -> Self {
        self.tables_bytes = bytes;
        self
    }

    pub const fn with_length_counts(mut self, length_counts: bool) -> Self {
        self.length_counts = length_counts;
        self
    }

    /// Packed image/video latent token count for a given spatial patch stride (e.g. 16 for FLUX.2).
    pub fn latent_tokens(&self, patch_px: u32) -> usize {
        let rows = (self.height / patch_px.max(1)) as usize;
        let cols = (self.width / patch_px.max(1)) as usize;
        rows * cols * (self.frames.max(1) as usize)
    }

    pub fn total_sequence_tokens(&self, patch_px: u32) -> usize {
        self.latent_tokens(patch_px)
            + (self.reference_tokens as usize)
            + (self.text_tokens as usize)
    }
}

/// Whether a weight group stays permanently resident or streams per-block via `varena` VMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockGroupKind {
    /// Small shared heads (embedders, shared modulation, final norm/proj) pinned for the step.
    PinnedShared,
    /// One DiT / transformer / UNet block mapped into its own stable-VA `varena` `Region` and
    /// executed by its own `CUgraphExec` (`graph_block[i]`).
    StreamedBlock,
}
