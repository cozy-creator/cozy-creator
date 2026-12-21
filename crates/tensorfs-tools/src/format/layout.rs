//! The writer's chunk rule (spec "Chunks", informative): a pure planner from parts in header
//! (construction) order to chunk lengths and locations. It never reorders: block boundaries come
//! from the given order. Readers never need it; they follow offsets.
//!
//! Block-scoped 64 MiB aligned slabs:
//! - Every numbered transformer block (identified by [`block_of`], e.g. `blocks.0`,
//!   `transformer_blocks.3`, `layers.12`, `single_transformer_blocks.5`) packs all of its tensors
//!   sequentially in header order across `1..N` contiguous `<= 64 MiB` chunks, with each part
//!   starting on a 4 KiB (`ALIGN`) boundary and spilling cleanly onto offset `0` of the next
//!   chunk whenever a part crosses `PACK` (`64 MiB`).
//! - Every chunk closes at every component boundary and every block boundary (two different
//!   numbered blocks never share a chunk, and a numbered block never shares a chunk with
//!   shared/non-block tensors).
//! - Shared/non-block tensors (`block_of(key) == ""`, e.g. norms, embedders, biases) pack
//!   together into shared chunk(s) up to `64 MiB`.
//! - `>= 16 MiB` block tensors are no longer broken out into standalone chunks. Only explicit
//!   `standalone` items (such as `Source::Reuse` pre-existing grid objects) occupy dedicated
//!   `GRID`-sized chunks.

use super::Location;

/// Standalone parts (e.g. `Source::Reuse`) split every `GRID` bytes from their first byte.
pub(crate) const GRID: u64 = 64 << 20;
/// A block-scoped or shared pack never grows past this chunk size.
pub(crate) const PACK: u64 = 64 << 20;
/// Every packed part starts at a multiple of this.
pub const ALIGN: u64 = 4096;

/// One stored part: a plain tensor's data or one part of an encoded tensor.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Item<'a> {
    pub component: &'a str,
    pub key: &'a str,
    pub length: u64,
    /// True only when the part already lives in dedicated grid objects (`Source::Reuse` or a
    /// resumed legacy `At::Grid` journal entry) that cannot be repacked with neighbors.
    pub standalone: bool,
    /// Optional pack-time logical block/group identifier (`spec/cozytensors.md` §10).
    /// When present, logical group boundaries are driven by `group_id` independently of the
    /// `<= 64 MiB` physical chunk transfer window cap.
    pub group_id: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Chunk lengths, in `Header::chunks` order.
    pub chunks: Vec<u64>,
    /// Where each input item lives, in input order. Empty items get `{0, 0, 0}`.
    pub places: Vec<Location>,
}

/// Lays out `items`, which are in header order: components, their tensors, each tensor's parts.
pub(crate) fn plan(items: &[Item]) -> Plan {
    let mut chunks: Vec<u64> = Vec::new();
    let mut places = vec![Location::default(); items.len()];
    // The open pack: its chunk index, component name, block scope, explicit logical group id,
    // and optional isolation group.
    let mut pack: Option<(usize, &str, &str, Option<u32>, Option<&'static str>)> = None;

    for (i, it) in items.iter().enumerate() {
        if it.length == 0 {
            continue;
        }
        if it.standalone {
            // Reused grid objects occupy dedicated chunks on the 64 MiB grid; close any open pack.
            pack = None;
            places[i] = Location {
                chunk: chunks.len() as u64,
                offset: 0,
                length: it.length,
            };
            let mut left = it.length;
            while left > 0 {
                let take = left.min(GRID);
                chunks.push(take);
                left -= take;
            }
            continue;
        }

        // Only sources without placement metadata need name-based fallback.
        let (block, group) = if it.group_id.is_some() {
            ("", None)
        } else {
            (block_of(it.key), isolation_group(it.key))
        };
        let start_in_open = pack.and_then(|(c, component, last_block, last_gid, last_group)| {
            if component != it.component || last_gid != it.group_id {
                return None;
            }
            // When an explicit pack-time `group_id` is declared, it defines logical block
            // identity directly; otherwise fall back to dotted block prefix + isolation group.
            if it.group_id.is_none() && (last_block != block || last_group != group) {
                return None;
            }
            let start = chunks[c].next_multiple_of(ALIGN);
            (start < PACK).then_some((c, start))
        });

        let (first_chunk, offset) = start_in_open.unwrap_or_else(|| {
            chunks.push(0);
            (chunks.len() - 1, 0)
        });

        places[i] = Location {
            chunk: first_chunk as u64,
            offset,
            length: it.length,
        };

        // Fill `first_chunk` starting at `offset`, continuing onto offset 0 of consecutive
        // `<= PACK` chunks whenever this part extends past `PACK`.
        let mut cur_chunk = first_chunk;
        let mut cur_offset = offset;
        let mut left = it.length;
        loop {
            let room = PACK - cur_offset;
            let take = left.min(room);
            chunks[cur_chunk] = cur_offset + take;
            left -= take;
            if left == 0 {
                break;
            }
            chunks.push(0);
            cur_chunk = chunks.len() - 1;
            cur_offset = 0;
        }

        pack = Some((cur_chunk, it.component, block, it.group_id, group));
    }

    Plan { chunks, places }
}

/// Optional / independently-skippable tensor family sub-group for chunk isolation.
///
/// Tensors returning distinct `isolation_group` values (or `Some(...)` vs `None`) NEVER share a
/// 64 MiB chunk even inside the same numbered block or shared scope, so caller-declared selective
/// downloads (`wanted_filtered` / `Selection::ComponentFilter`) skip 100% of excluded tensor bytes.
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

/// The outermost numbered block prefix of a dotted key, or `""` when no segment is numeric.
///
/// Examples:
/// - `blocks.0.attn.to_q.weight` → `blocks.0`
/// - `transformer_blocks.3.ff.net.0.proj.weight` → `transformer_blocks.3`
/// - `single_transformer_blocks.5.proj_mlp.weight` → `single_transformer_blocks.5`
/// - `model.layers.12.self_attn.q_proj.weight` → `model.layers.12`
/// - `norm_out.weight` → `""`
pub(crate) fn block_of(key: &str) -> &str {
    let mut pos = 0;
    for seg in key.split('.') {
        pos += seg.len();
        if !seg.is_empty() && seg.bytes().all(|c| c.is_ascii_digit()) {
            return &key[..pos];
        }
        pos += 1;
    }
    ""
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use crate::format::{Body, ClassRef, Component, Dtype, Header, ObjectRef, Tensor};

    fn item<'a>(component: &'a str, key: &'a str, length: u64) -> Item<'a> {
        Item {
            component,
            key,
            length,
            standalone: false,
            group_id: None,
        }
    }

    #[test]
    fn block_of_extracts_outermost_numbered_prefix() {
        assert_eq!(block_of("blocks.0.attn.to_q.weight"), "blocks.0");
        assert_eq!(block_of("blocks.0.ff.net.0.proj.weight"), "blocks.0");
        assert_eq!(block_of("blocks.0.ff.net.2.weight"), "blocks.0");
        assert_eq!(
            block_of("transformer_blocks.3.attn1.to_out.0.weight"),
            "transformer_blocks.3"
        );
        assert_eq!(
            block_of("single_transformer_blocks.5.proj_mlp.weight"),
            "single_transformer_blocks.5"
        );
        assert_eq!(
            block_of("model.layers.12.self_attn.q_proj.weight"),
            "model.layers.12"
        );
        assert_eq!(block_of("down_blocks.1.resnets.0.conv1.weight"), "down_blocks.1");
        assert_eq!(block_of("norm_out.weight"), "");
        assert_eq!(block_of("img_in.weight"), "");
        assert_eq!(block_of("proj_out.bias"), "");
        assert_eq!(block_of(""), "");
    }

    #[test]
    fn large_block_tensors_pack_together_without_16mib_standalone_split() {
        let mib = 1u64 << 20;
        let items = [
            item("dit", "blocks.0.attn.qkv.weight", 20 * mib),
            item("dit", "blocks.0.attn.out.weight", 18 * mib),
            item("dit", "blocks.0.ff.net.0.proj.weight", 20 * mib),
            item("dit", "blocks.0.norm1.weight", 8192),
        ];
        let p = plan(&items);
        // 20 + 18 + 20 MiB + 8 KiB = 58 MiB + 8 KiB <= 64 MiB -> ONE single block slab!
        assert_eq!(p.chunks.len(), 1);
        assert_eq!(p.chunks[0], 58 * mib + 8192);
        assert_eq!(p.places[0], Location { chunk: 0, offset: 0, length: 20 * mib });
        assert_eq!(p.places[1], Location { chunk: 0, offset: 20 * mib, length: 18 * mib });
        assert_eq!(p.places[2], Location { chunk: 0, offset: 38 * mib, length: 20 * mib });
        assert_eq!(p.places[3], Location { chunk: 0, offset: 58 * mib, length: 8192 });
    }

    #[test]
    fn chunk_always_closes_at_block_and_component_boundaries() {
        // Even tiny (< 16 MiB) blocks must NEVER share a chunk across block boundaries.
        let items = [
            item("dit", "img_in.weight", 16_384),
            item("dit", "txt_in.weight", 16_384),
            item("dit", "transformer_blocks.0.attn.to_q.weight", 65_536),
            item("dit", "transformer_blocks.0.ff.net.0.proj.weight", 65_536),
            item("dit", "transformer_blocks.0.ff.net.2.weight", 65_536),
            item("dit", "transformer_blocks.1.attn.to_q.weight", 65_536),
            item("dit", "transformer_blocks.1.ff.net.2.weight", 65_536),
            item("dit", "norm_out.weight", 4096),
            item("dit", "proj_out.weight", 8192),
            item("vae", "norm_out.weight", 4096),
        ];
        let p = plan(&items);
        // Chunk 0: shared prefix (img_in + txt_in)
        // Chunk 1: transformer_blocks.0 (all 3 tensors including nested ff.net.0/ff.net.2)
        // Chunk 2: transformer_blocks.1 (both tensors)
        // Chunk 3: shared suffix (norm_out + proj_out)
        // Chunk 4: vae component (separate component boundary)
        assert_eq!(p.chunks.len(), 5);
        assert_eq!(p.places[0].chunk, 0);
        assert_eq!(p.places[1].chunk, 0);
        assert_eq!(p.places[2].chunk, 1);
        assert_eq!(p.places[3].chunk, 1);
        assert_eq!(p.places[4].chunk, 1);
        assert_eq!(p.places[5].chunk, 2);
        assert_eq!(p.places[6].chunk, 2);
        assert_eq!(p.places[7].chunk, 3);
        assert_eq!(p.places[8].chunk, 3);
        assert_eq!(p.places[9].chunk, 4);

        // Verify zero cross-block chunks across all numbered blocks.
        let mut chunk_blocks: BTreeMap<u64, BTreeSet<(&str, &str)>> = BTreeMap::new();
        for (it, loc) in items.iter().zip(&p.places) {
            chunk_blocks
                .entry(loc.chunk)
                .or_default()
                .insert((it.component, block_of(it.key)));
        }
        for (chunk, owners) in chunk_blocks {
            assert_eq!(
                owners.len(),
                1,
                "chunk {chunk} mixes multiple component/block scopes: {owners:?}"
            );
        }
    }

    #[test]
    fn block_overflowing_64mib_spills_contiguously_and_validates_header() {
        let mib = 1u64 << 20;
        let items = [
            // Block 0: 36 + 18 + 36 + 18 = 108 MiB -> chunk 0 (64 MiB) + chunk 1 (44 MiB)
            item("dit", "blocks.0.qkv.weight", 36 * mib),
            item("dit", "blocks.0.out.weight", 18 * mib),
            item("dit", "blocks.0.fc1.weight", 36 * mib),
            item("dit", "blocks.0.fc2.weight", 18 * mib),
            // Block 1: starts cleanly at chunk 2 offset 0, with a single 80 MiB tensor
            item("dit", "blocks.1.huge.weight", 80 * mib),
            item("dit", "blocks.1.norm.weight", 4096),
        ];
        let p = plan(&items);
        assert_eq!(p.chunks, vec![64 * mib, 44 * mib, 64 * mib, 16 * mib + 4096]);
        assert_eq!(p.places[0], Location { chunk: 0, offset: 0, length: 36 * mib });
        assert_eq!(p.places[1], Location { chunk: 0, offset: 36 * mib, length: 18 * mib });
        // fc1 starts at 54 MiB in chunk 0 (10 MiB there) and continues at offset 0 of chunk 1 (26 MiB).
        assert_eq!(p.places[2], Location { chunk: 0, offset: 54 * mib, length: 36 * mib });
        assert_eq!(p.places[3], Location { chunk: 1, offset: 26 * mib, length: 18 * mib });
        // Block 1 starts at chunk 2 offset 0 (64 MiB in chunk 2 + 16 MiB in chunk 3).
        assert_eq!(p.places[4], Location { chunk: 2, offset: 0, length: 80 * mib });
        assert_eq!(p.places[5], Location { chunk: 3, offset: 16 * mib, length: 4096 });

        // Confirm `Header::new` accepts this exact plan and `Header::spans` splits spanning parts cleanly.
        let chunks: Vec<ObjectRef> = p
            .chunks
            .iter()
            .enumerate()
            .map(|(i, &length)| ObjectRef {
                sha256: format!("{i:064x}"),
                length,
            })
            .collect();
        let tensors: Vec<Tensor> = items
            .iter()
            .zip(&p.places)
            .map(|(it, &loc)| Tensor {
                key: it.key.to_owned(),
                dtype: Dtype::U8,
                shape: vec![it.length],
                body: Body::Data(loc),
            })
            .collect();
        let header = Header::new(
            chunks,
            None,
            vec![Component {
                name: "dit".into(),
                class: ClassRef::default(),
                tensors,
                ..Default::default()
            }],
            BTreeMap::new(),
        )
        .expect("block-scoped spanning plan must be a valid Header");

        let fc1_spans = header.spans(&p.places[2]);
        assert_eq!(fc1_spans.len(), 2);
        assert_eq!((fc1_spans[0].chunk, fc1_spans[0].start, fc1_spans[0].length), (0, 54 * mib, 10 * mib));
        assert_eq!((fc1_spans[1].chunk, fc1_spans[1].start, fc1_spans[1].length), (1, 0, 26 * mib));

        let huge_spans = header.spans(&p.places[4]);
        assert_eq!(huge_spans.len(), 2);
        assert_eq!((huge_spans[0].chunk, huge_spans[0].start, huge_spans[0].length), (2, 0, 64 * mib));
        assert_eq!((huge_spans[1].chunk, huge_spans[1].start, huge_spans[1].length), (3, 0, 16 * mib));
    }

    #[test]
    fn near_64mib_tail_does_not_emit_oob_aligned_offset() {
        // Chunk ends at `PACK - 100`: `next_multiple_of(4096)` == `PACK`, so next item must open a new chunk!
        let items = [
            item("dit", "blocks.0.a", PACK - 100),
            item("dit", "blocks.0.b", 8192),
        ];
        let p = plan(&items);
        assert_eq!(p.chunks, vec![PACK - 100, 8192]);
        assert_eq!(p.places[0], Location { chunk: 0, offset: 0, length: PACK - 100 });
        assert_eq!(p.places[1], Location { chunk: 1, offset: 0, length: 8192 });
    }

    #[test]
    fn exact_64mib_fill_opens_fresh_chunk_for_next_tensor() {
        let items = [
            item("dit", "blocks.0.a", PACK),
            item("dit", "blocks.0.b", 4096),
        ];
        let p = plan(&items);
        assert_eq!(p.chunks, vec![PACK, 4096]);
        assert_eq!(p.places[0], Location { chunk: 0, offset: 0, length: PACK });
        assert_eq!(p.places[1], Location { chunk: 1, offset: 0, length: 4096 });
    }

    #[test]
    fn empty_items_and_standalone_reuse_behave_cleanly() {
        let mib = 1u64 << 20;
        let items = [
            item("dit", "blocks.0.empty", 0),
            item("dit", "blocks.0.a", 4096),
            Item {
                component: "dit",
                key: "blocks.0.reused",
                length: 70 * mib,
                standalone: true,
                group_id: None,
            },
            item("dit", "blocks.0.b", 4096),
        ];
        let p = plan(&items);
        assert_eq!(p.places[0], Location::default());
        assert_eq!(p.chunks, vec![4096, 64 * mib, 6 * mib, 4096]);
        assert_eq!(p.places[1], Location { chunk: 0, offset: 0, length: 4096 });
        assert_eq!(p.places[2], Location { chunk: 1, offset: 0, length: 70 * mib });
        assert_eq!(p.places[3], Location { chunk: 3, offset: 0, length: 4096 });
    }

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

    #[test]
    fn adaln_proj_chunks_never_overlap_core_attn_ffn_and_wanted_filtered_skips_100_percent() {
        use crate::store::checkpoint::{wanted_filtered, Selection};

        let mib = 1u64 << 20;
        let items = [
            item("transformer", "norm_out.linear.weight", 4 * mib),
            item("transformer", "norm_out.norm.weight", 8192),
            item("transformer", "proj_in.weight", 65_536),
            item("transformer", "time_embedder.linear_1.weight", 2 * mib),
            item("transformer", "time_embedder.linear_2.weight", 2 * mib),
            item("transformer", "transformer_blocks.0.adaln_proj.linear.weight", 8 * mib),
            item("transformer", "transformer_blocks.0.adaln_proj.linear.bias", 193_536),
            item("transformer", "transformer_blocks.0.attn.to_q.weight", 6 * mib),
            item("transformer", "transformer_blocks.0.ff.net.0.proj.weight", 6 * mib),
            item("transformer", "transformer_blocks.1.attn.to_q.weight", 6 * mib),
            item("transformer", "transformer_blocks.1.adaln_proj.linear.weight", 8 * mib),
            item("transformer", "transformer_blocks.1.ff.net.0.proj.weight", 6 * mib),
        ];
        let p = plan(&items);

        let chunks: Vec<ObjectRef> = p
            .chunks
            .iter()
            .enumerate()
            .map(|(i, &length)| ObjectRef {
                sha256: format!("{i:064x}"),
                length,
            })
            .collect();
        let tensors: Vec<Tensor> = items
            .iter()
            .zip(&p.places)
            .map(|(it, &loc)| Tensor {
                key: it.key.to_owned(),
                dtype: Dtype::U8,
                shape: vec![it.length],
                body: Body::Data(loc),
            })
            .collect();
        let header = Header::new(
            chunks.clone(),
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0", "MiniMaxH3"),
                tensors,
                ..Default::default()
            }],
            BTreeMap::new(),
        )
        .unwrap();

        // Confirm zero chunk overlap between adaln tensors and non-adaln tensors.
        let mut adaln_chunks = BTreeSet::new();
        let mut core_chunks = BTreeSet::new();
        for (it, loc) in items.iter().zip(&p.places) {
            for span in header.spans(loc) {
                if isolation_group(it.key) == Some("adaln") {
                    adaln_chunks.insert(span.chunk);
                } else {
                    core_chunks.insert(span.chunk);
                }
            }
        }
        assert!(!adaln_chunks.is_empty());
        assert!(!core_chunks.is_empty());
        assert!(
            adaln_chunks.is_disjoint(&core_chunks),
            "adaln chunks {adaln_chunks:?} must NEVER overlap core compute chunks {core_chunks:?}"
        );

        // Confirm `wanted_filtered` excluding adaln patterns skips 100% of adaln bytes!
        let selected = wanted_filtered(
            &header,
            None,
            &[Selection::ComponentFilter {
                component: "transformer".into(),
                include: None,
                exclude: vec![
                    "transformer_blocks.*.adaln_proj.*".into(),
                    "time_embedder.*".into(),
                    "norm_out.linear.*".into(),
                ],
                include_assets: true,
            }],
        )
        .unwrap();
        let selected_shas: BTreeSet<&str> = selected.iter().map(|o| o.sha256.as_str()).collect();
        for &c in &adaln_chunks {
            assert!(
                !selected_shas.contains(chunks[c].sha256.as_str()),
                "adaln chunk {c} should be 100% skipped by wanted_filtered"
            );
        }
        for &c in &core_chunks {
            assert!(
                selected_shas.contains(chunks[c].sha256.as_str()),
                "core chunk {c} must be included by wanted_filtered"
            );
        }
        let skipped_bytes: u64 = adaln_chunks.iter().map(|&c| chunks[c].length).sum();
        let total_bytes: u64 = chunks.iter().map(|c| c.length).sum();
        let selected_bytes: u64 = selected.iter().map(|c| c.length).sum();
        assert_eq!(selected_bytes + skipped_bytes, total_bytes);
    }
}
