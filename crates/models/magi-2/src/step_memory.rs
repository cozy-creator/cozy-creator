//! What one denoising step takes of a card beside the weights that stay on it. The plan keeps this much free.

use crate::config::{Magi2Config, MhcStyle};
use strassen::DitAttentionBackend;

const MIB: u64 = 1024 * 1024;

pub(crate) struct StepMemory<'a> {
    pub cfg: &'a Magi2Config,
    pub local_seq: usize,
    pub global_seq: usize,
    pub world_size: usize,
    /// Expert heads this card computes.
    pub owned_heads: usize,
    /// 2 while the prompted and the unprompted pass run together.
    pub batch: usize,
    /// Largest layer without its experts, and largest slab of experts.
    pub max_layer_slab: u64,
    pub max_routed_slab: u64,
    /// Attention's buffers are given back before the experts' are taken.
    pub scoped: bool,
    pub vram_cap: u64,
    pub attention: DitAttentionBackend,
}

impl StepMemory<'_> {
    pub fn f32_chunk(&self) -> usize {
        if self.scoped {
            1024
        } else {
            2048
        }
    }

    pub fn ffn_chunk(&self) -> usize {
        if self.scoped {
            2048
        } else {
            4096
        }
    }

    pub fn bytes(&self) -> u64 {
        let cfg = self.cfg;
        let hidden = cfg.hidden_size as u64;
        let width = cfg.residual_width() as u64;
        let rows = (self.local_seq * self.batch) as u64;
        let max_inter = cfg.moe.as_ref().map_or(cfg.intermediate_size, |m| {
            cfg.intermediate_size
                .max(m.shared_expert_intermediate_size)
                .max(m.modality_specific_expert_intermediate_size)
        }) as u64;
        let mhc = match cfg.mhc.style {
            MhcStyle::None => 0,
            _ => {
                let n = cfg.mhc.num_stream as u64;
                rows * (4 * n + 3 * n * n) * 4
            }
        };
        let slack = if self.vram_cap <= 8 * 1024 * MIB {
            512 * MIB
        } else {
            1536 * MIB
        };

        rows * width * 2
            + 3 * rows * hidden * 2
            + 2 * self.f32_chunk() as u64 * width * 4
            + self.ffn_chunk() as u64 * (3 * max_inter + hidden) * 2
            + mhc
            + self.attention_and_experts()
            + 2 * self.max_layer_slab
            + 3 * self.max_routed_slab
            + rows * hidden * 2
            + 256 * MIB
            + slack
    }

    fn attention_and_experts(&self) -> u64 {
        let cfg = self.cfg;
        let rows = (self.local_seq * self.batch) as u64;
        let (q, kv) = (
            (cfg.num_heads_q * cfg.head_dim) as u64,
            (cfg.num_heads_kv * cfg.head_dim) as u64,
        );
        let attention = rows * ((3 * q + 4 * kv) * 2 + 4 * cfg.num_heads_q as u64);
        let (experts, experts_scratch) = cfg.moe.as_ref().map_or((0, 0), |moe| {
            let all_rows = (self.global_seq * self.batch) as u64;
            let head = moe.head_dim(cfg.hidden_size) as u64;
            let heads_at_once = match self.owned_heads as u64 {
                0 => 0,
                n if self.world_size > 1 => n + 1,
                1 => 0,
                _ => 1,
            };
            let (top_k, experts) = (moe.top_k as u64, moe.num_experts as u64);
            (
                4 * rows * moe.moe_hidden_size(cfg.hidden_size) as u64
                    + 4 * all_rows * heads_at_once * head,
                all_rows * (4 * top_k * head + 4 * experts + 20 * top_k + 4 * head) + 384 * MIB,
            )
        });

        // The executor never gives its own scratch back, so it lies beside whichever buffers are in use.
        let branch_rows = self.local_seq as u64;
        let sage = self.attention != DitAttentionBackend::FlashBf16Lse;
        let mut kept = experts_scratch;
        if self.world_size > 1 {
            kept += 12 * branch_rows * q;
        }
        if kv < q && (sage || self.world_size > 1) {
            kept += 4 * branch_rows * q; // keys and values repeated to every query head
        }
        if sage {
            kept += 3 * branch_rows * q;
        }
        kept + if self.scoped {
            attention.max(experts)
        } else {
            attention + experts
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 10-second film of the Flagship at 25 frames on 32 GB: with the experts' scratch left out it
    /// ran out of memory in its first step.
    #[test]
    fn the_experts_scratch_lies_beside_attention() {
        let cfg = Magi2Config::flagship_482b();
        let step = |scoped, attention| StepMemory {
            cfg: &cfg,
            local_seq: 114_656,
            global_seq: 114_656,
            world_size: 1,
            owned_heads: 16,
            batch: 1,
            max_layer_slab: 0,
            max_routed_slab: 0,
            scoped,
            vram_cap: 29 * 1024 * MIB,
            attention,
        };
        let gib = |s: StepMemory| s.attention_and_experts() as f64 / (1024 * MIB) as f64;
        let near = |a: f64, b: f64| assert!((a - b).abs() < 0.05, "{a} GiB, not {b}");
        near(gib(step(true, DitAttentionBackend::FlashBf16Lse)), 8.62);
        near(gib(step(false, DitAttentionBackend::FlashBf16Lse)), 12.34);
        near(gib(step(true, DitAttentionBackend::SageInt8Dense)), 14.74);

        let whole = |attention| step(true, attention).bytes() as f64 / (1024 * MIB) as f64;
        near(
            whole(DitAttentionBackend::SageInt8Dense) - whole(DitAttentionBackend::FlashBf16Lse),
            6.12,
        );
    }
}
