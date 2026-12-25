//! Where the writer puts each part: a pure planner from parts in header (construction) order to chunk lengths and
//! locations ([`plan`]), and the group a tensor has by its key ([`default_group_for_key`]). Readers follow the offsets.

use std::collections::BTreeMap;

use super::{GroupKind, Location, GROUP_PINNED_SHARED, GROUP_STAGE_ONLY_BASE};

/// A chunk never grows past this size.
pub(crate) const PACK: u64 = 64 << 20;
/// Every group starts at a multiple of 4 KiB.
pub const ALIGN: u64 = 4096;
/// Intra-slab part alignment inside a contiguous `cozytensors/2` group slab (256 bytes).
pub const SLAB_ALIGN: u64 = super::SLAB_ALIGN;

/// Stage-only group_id slots (`>= GROUP_STAGE_ONLY_BASE`).
pub const GROUP_STAGE_ADALN: u32 = GROUP_STAGE_ONLY_BASE;
pub const GROUP_STAGE_LM_HEAD: u32 = GROUP_STAGE_ONLY_BASE + 1;
pub const GROUP_STAGE_VISION: u32 = GROUP_STAGE_ONLY_BASE + 2;
pub const GROUP_STAGE_MTP: u32 = GROUP_STAGE_ONLY_BASE + 3;
pub const GROUP_STAGE_ENCODER: u32 = GROUP_STAGE_ONLY_BASE + 4;
pub const GROUP_STAGE_DECODER: u32 = GROUP_STAGE_ONLY_BASE + 5;
pub const GROUP_STAGE_AUDIO: u32 = GROUP_STAGE_ONLY_BASE + 6;
pub const GROUP_STAGE_REFINER: u32 = GROUP_STAGE_ONLY_BASE + 7;

/// Infer canonical [`GroupKind`] directly from a `cozytensors/2` `group_id`.
pub const fn group_kind_for_id(group_id: u32) -> GroupKind {
    if group_id == GROUP_PINNED_SHARED {
        GroupKind::PinnedShared
    } else if group_id >= GROUP_STAGE_ONLY_BASE {
        GroupKind::StageOnly
    } else {
        GroupKind::StreamedBlock {
            index: group_id - 1,
        }
    }
}

/// Assign a deterministic `cozytensors/2` `(group_id, GroupKind)` for a canonical tensor key.
///
/// - Stage-only / selectively-skippable tensors (`adaln`, `lm_head`, `vision`, `mtp`, `audio`,
///   `refiner`, non-block `encoder.*` / `decoder.*`) -> `GROUP_STAGE_ONLY_BASE + slot`, `StageOnly`.
/// - Numbered execution blocks (`blk.{i}.*`, `transformer_blocks.{i}.*`, `blocks.{i}.*`,
///   `layers.{i}.*`, `mode_blocks.*.{i}.*`, `txt_mode_blocks.{i}.*`,
///   `single_transformer_blocks.{i}.*`, `decoder.transformer_blocks.{i}.*`,
///   `bb.layers.{s}.blocks.{b}.*`) -> `index + 1`, `StreamedBlock { index }`.
/// - Everything else (embeddings, global projections, final norms) -> `0`, `PinnedShared`.
pub fn default_group_for_key(key: &str) -> (u32, GroupKind) {
    if key.starts_with("token_refiner.") {
        return (GROUP_STAGE_REFINER, GroupKind::StageOnly);
    }
    if key.starts_with("mtp.") {
        return (GROUP_STAGE_MTP, GroupKind::StageOnly);
    }
    if key == "output.weight"
        || key == "output.bias"
        || key.starts_with("output.")
        || key.contains("lm_head")
    {
        return (GROUP_STAGE_LM_HEAD, GroupKind::StageOnly);
    }
    if key.starts_with("v.") || key.starts_with("mm.") {
        return (GROUP_STAGE_VISION, GroupKind::StageOnly);
    }
    match isolation_group(key) {
        Some("adaln") => return (GROUP_STAGE_ADALN, GroupKind::StageOnly),
        Some("lm_head") => return (GROUP_STAGE_LM_HEAD, GroupKind::StageOnly),
        Some("vision") => return (GROUP_STAGE_VISION, GroupKind::StageOnly),
        Some("audio") => return (GROUP_STAGE_AUDIO, GroupKind::StageOnly),
        _ => {}
    }

    // BiRefNet Swin stages: `bb.layers.{stage}.blocks.{blk}.*`
    if let Some(rest) = key.strip_prefix("bb.layers.") {
        if let Some((stage_s, after_stage)) = rest.split_once(".blocks.") {
            if let Some((blk_s, _)) = after_stage.split_once('.') {
                if let (Ok(stage), Ok(blk)) = (stage_s.parse::<u32>(), blk_s.parse::<u32>()) {
                    let index = stage.saturating_mul(32).saturating_add(blk);
                    if index < GROUP_STAGE_ONLY_BASE - 1 {
                        return (index + 1, GroupKind::StreamedBlock { index });
                    }
                }
            }
        }
    }

    // H3 Video VAE ViT decoder blocks (`decoder.transformer_blocks.{i}.*`) stream per block.
    if let Some(rest) = key.strip_prefix("decoder.transformer_blocks.") {
        if let Some((idx_s, _)) = rest.split_once('.') {
            if let Ok(index) = idx_s.parse::<u32>() {
                if index < GROUP_STAGE_ONLY_BASE - 1 {
                    return (index + 1, GroupKind::StreamedBlock { index });
                }
            }
        }
    }

    // Monolithic encoder / non-block decoder tensors stay stage-only.
    if let Some("encoder") = isolation_group(key) {
        return (GROUP_STAGE_ENCODER, GroupKind::StageOnly);
    }
    if let Some("decoder") = isolation_group(key) {
        return (GROUP_STAGE_DECODER, GroupKind::StageOnly);
    }

    // Generic outermost numbered block index (`blk.0.*`, `transformer_blocks.3.*`,
    // `single_transformer_blocks.5.*`, `mode_blocks.image.2.*`, `layers.12.*`, `blocks.0.*`).
    let prefix = block_of(key);
    if !prefix.is_empty() {
        if let Some(last_seg) = prefix.rsplit('.').next() {
            if let Ok(index) = last_seg.parse::<u32>() {
                if index < GROUP_STAGE_ONLY_BASE - 1 {
                    return (index + 1, GroupKind::StreamedBlock { index });
                }
            }
        }
    }

    (GROUP_PINNED_SHARED, GroupKind::PinnedShared)
}

/// One stored part planned under the `cozytensors/2` contiguous 256B-slab / 4KiB-group rule.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Item<'a> {
    pub component: &'a str,
    pub group_id: u32,
    pub length: u64,
    /// Zero-filled trailing byte reservation immediately after this part (e.g. GGML 512-element
    /// row tail so streaming loaders need zero runtime `ZeroPad` allocations).
    pub zeroed_tail_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Chunk lengths, in `Header::chunks` order.
    pub chunks: Vec<u64>,
    /// Where each input item lives, in input order. Empty items get `{0, 0, 0}`.
    pub places: Vec<Location>,
    /// Exact contiguous slab byte length per `(component, group_id)`, aligned to `SLAB_ALIGN`.
    pub group_aligned_bytes: BTreeMap<(String, u32), u64>,
}

/// Lay out `items` under the `cozytensors/2` execution contract:
/// - Components appear in first-seen order; within each component, groups are laid out in
///   ascending `group_id` order (`0` PinnedShared, `1..=N` StreamedBlock, `0x8000_0000+` StageOnly).
/// - Every group starts at offset `0` of a fresh 4 KiB-aligned chunk (zero cross-group sharing).
/// - Within a group, parts pack contiguously in declaration order on `SLAB_ALIGN` (256-byte)
///   boundaries, reserving `zeroed_tail_bytes` immediately after each GGML `blocks` part and
///   spilling cleanly to offset `0` of consecutive `<= PACK` (`64 MiB`) chunks when larger than
///   `64 MiB`.
/// - Each group's final chunk length is rounded up to `SLAB_ALIGN` so `aligned_bytes` equals the
///   exact sum of the group's contiguous chunk lengths.
pub(crate) fn plan(items: &[Item]) -> Plan {
    let mut chunks: Vec<u64> = Vec::new();
    let mut places = vec![Location::default(); items.len()];
    let mut group_aligned_bytes: BTreeMap<(String, u32), u64> = BTreeMap::new();

    let mut comp_order: Vec<&str> = Vec::new();
    let mut by_comp: BTreeMap<&str, BTreeMap<u32, Vec<usize>>> = BTreeMap::new();
    for (idx, it) in items.iter().enumerate() {
        if !by_comp.contains_key(it.component) {
            comp_order.push(it.component);
        }
        by_comp
            .entry(it.component)
            .or_default()
            .entry(it.group_id)
            .or_default()
            .push(idx);
    }

    for comp in comp_order {
        let Some(groups) = by_comp.get(comp) else {
            continue;
        };
        for (&gid, indices) in groups {
            let mut first_chunk: Option<usize> = None;
            let mut cur_chunk: usize = 0;
            let mut cur_offset: u64 = 0;

            for &idx in indices {
                let it = items[idx];
                if it.length == 0 {
                    continue;
                }
                if first_chunk.is_none() {
                    let c = chunks.len();
                    chunks.push(0);
                    first_chunk = Some(c);
                    cur_chunk = c;
                    cur_offset = 0;
                } else {
                    let aligned = cur_offset.next_multiple_of(SLAB_ALIGN);
                    if aligned >= PACK {
                        chunks[cur_chunk] = PACK;
                        let c = chunks.len();
                        chunks.push(0);
                        cur_chunk = c;
                        cur_offset = 0;
                    } else {
                        cur_offset = aligned;
                    }
                }

                places[idx] = Location {
                    chunk: cur_chunk as u64,
                    offset: cur_offset,
                    length: it.length,
                };

                let mut left = it.length;
                while left > 0 {
                    let room = PACK - cur_offset;
                    let take = left.min(room);
                    cur_offset += take;
                    chunks[cur_chunk] = cur_offset;
                    left -= take;
                    if left > 0 {
                        let c = chunks.len();
                        chunks.push(0);
                        cur_chunk = c;
                        cur_offset = 0;
                    }
                }

                let mut tail_left = it.zeroed_tail_bytes;
                while tail_left > 0 {
                    if cur_offset == PACK {
                        let c = chunks.len();
                        chunks.push(0);
                        cur_chunk = c;
                        cur_offset = 0;
                    }
                    let room = PACK - cur_offset;
                    let take = tail_left.min(room);
                    cur_offset += take;
                    chunks[cur_chunk] = cur_offset;
                    tail_left -= take;
                }
            }

            let aligned_bytes = match first_chunk {
                Some(start_c) => {
                    chunks[cur_chunk] = chunks[cur_chunk].next_multiple_of(SLAB_ALIGN);
                    chunks[start_c..=cur_chunk].iter().copied().sum()
                }
                None => 0,
            };
            group_aligned_bytes.insert((comp.to_owned(), gid), aligned_bytes);
        }
    }

    Plan {
        chunks,
        places,
        group_aligned_bytes,
    }
}

/// Optional / independently-skippable tensor family sub-group for chunk isolation.
///
/// Families a caller can leave out of a download (`Selection::ComponentFilter`).
pub fn isolation_group(key: &str) -> Option<&'static str> {
    if key.contains(".adaln_proj.")
        || key.starts_with("adaln_proj.")
        || key.contains(".adaln_modulation.")
        || key.starts_with("adaln_modulation.")
        || key.contains(".adaLN_modulation.")
        || key.starts_with("adaLN_modulation.")
        || key.starts_with("time_embedder.")
        || key.contains(".time_embedder.")
        || key.starts_with("norm_out.linear.")
        || key.contains(".norm_out.linear.")
    {
        return Some("adaln");
    }
    if key.contains("lm_head") {
        return Some("lm_head");
    }
    if key.contains("visual")
        || key.contains("vision_tower")
        || key.contains("vision_model")
        || key.contains("multi_modal_projector")
    {
        return Some("vision");
    }
    if key.starts_with("encoder.") {
        return Some("encoder");
    }
    if key.starts_with("decoder.") {
        return Some("decoder");
    }
    if key.starts_with("audio_")
        || key.contains(".audio_")
        || key.contains("_to_audio_")
        || key.contains("_va_modulation.")
        || key.contains("_av_modulation.")
    {
        return Some("audio");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolation_group_classifies_skippable_families() {
        assert_eq!(isolation_group("transformer_blocks.0.adaln_proj.linear.weight"), Some("adaln"));
        assert_eq!(isolation_group("blocks.3.adaln_modulation.1.weight"), Some("adaln"));
        assert_eq!(isolation_group("blocks.3.adaLN_modulation.1.bias"), Some("adaln"));
        assert_eq!(isolation_group("time_embedder.linear_1.weight"), Some("adaln"));
        assert_eq!(isolation_group("norm_out.linear.weight"), Some("adaln"));
        assert_eq!(isolation_group("norm_out.norm.weight"), None);
        assert_eq!(isolation_group("norm_out.weight"), None);
        assert_eq!(isolation_group("lm_head.weight"), Some("lm_head"));
        assert_eq!(isolation_group("model.lm_head.weight"), Some("lm_head"));
        assert_eq!(isolation_group("visual.blocks.0.attn.weight"), Some("vision"));
        assert_eq!(isolation_group("vision_tower.layers.0.weight"), Some("vision"));
        assert_eq!(isolation_group("vision_model.embeddings.weight"), Some("vision"));
        assert_eq!(isolation_group("multi_modal_projector.linear.weight"), Some("vision"));
        assert_eq!(isolation_group("encoder.conv_in.weight"), Some("encoder"));
        assert_eq!(isolation_group("decoder.conv_out.weight"), Some("decoder"));
        assert_eq!(isolation_group("transformer_blocks.0.audio_attn.q.weight"), Some("audio"));
        assert_eq!(isolation_group("audio_proj_in.weight"), Some("audio"));
        assert_eq!(isolation_group("transformer_blocks.0.video_to_audio_attn.weight"), Some("audio"));
        assert_eq!(isolation_group("transformer_blocks.0.audio_va_modulation.weight"), Some("audio"));
        assert_eq!(isolation_group("transformer_blocks.0.video_av_modulation.weight"), Some("audio"));
        assert_eq!(isolation_group("transformer_blocks.0.attn.to_q.weight"), None);
        assert_eq!(isolation_group("transformer_blocks.0.ff.net.0.proj.weight"), None);
    }
}
