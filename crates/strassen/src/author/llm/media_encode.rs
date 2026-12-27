use std::collections::BTreeMap;
use std::sync::Arc;

use cozytensors::sha256::Sha256;

use crate::author::facade::{HandleRecord, RequestHost};
use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult, Value};
use crate::author::ops::{Ops, SegKind, SeqLayout};
use crate::author::pipeline::encode_f32_slice;
use crate::author::text::{Tap, TextEncode, TokenKind};
use crate::exec::graph::{DType, Layout, TensorDesc, WeightEncoding};
use crate::tokenizer::Tokenizer;

use super::contract::pack_mrope_planes;
use super::step_exec::{LONGEST_CHAT, PROMPT_PIECE};
use super::template::media_to_info;
#[cfg(test)]
use super::Keep;
use super::{
    Lm, LlmStatEvent, Media, MediaLayout, MediaPiece, MediaSpan, PatchGrid, Patches, SlotFacts,
    Tokens,
};

// ============================================================================
// Shared Helpers (config digest, bucket rounding, bound tensor upload)
// ============================================================================

pub(crate) fn config_json_digest(val: &serde_json::Value) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"strassen.llm.config/1:");
    let canonical = serde_json::to_string(val).unwrap_or_default();
    h.update(canonical.as_bytes());
    h.finish()
}

#[inline]
pub(crate) fn kv_bucket_capacity(needed: usize) -> usize {
    // Every room is a plan of its own, and growing copies all rows: a long text grows in larger steps.
    let step = if needed <= PROMPT_PIECE { 256 } else { 2048 };
    needed.max(1).next_multiple_of(step)
}

/// The room a short step is planned for while a state has `cap`: one plan and one captured graph
/// serve a chat that grows.
pub(super) fn planned_room(cap: usize) -> usize {
    // More makes the arena larger for every chat (`QsaIndexBlocks` scores all live pools).
    const SHORT_CHAT: usize = 32_768;
    cap.next_power_of_two().max(SHORT_CHAT)
}

/// The room that the rows of a state with `cap` have addresses for, which take no memory. A chat grows where it is up to
/// [`LONGEST_CHAT`]. A longer one is copied at each power of two: then its rows are on the card twice, for as long as a saved
/// prompt has the old ones.
pub(super) fn reserved_room(cap: usize) -> usize {
    planned_room(cap).max(LONGEST_CHAT)
}

/// From 32,768 tokens on a chat's rows didn't fit in the addresses reserved for them, and were copied (`qwen4-35b-a3b`, 865 MB). The
/// weights that left for it were loaded again before the first word.
#[test]
fn a_chat_grows_past_32768_tokens_in_its_buffers() {
    let rows = Keep::Rows { axis: 0, tokens: 1 };
    let bytes = |room| rows.with_room(&TensorDesc::contiguous([1, 512], DType::Bf16), room).byte_len().unwrap();
    let reserved = bytes(reserved_room(kv_bucket_capacity(6_800)));
    for tokens in [13_927, 28_515, 35_852, 65_537, LONGEST_CHAT] {
        assert!(bytes(kv_bucket_capacity(tokens)) <= reserved, "{tokens} tokens");
    }
}

pub(super) fn import_i32_vec(
    host: &mut (dyn RequestHost + '_),
    shape: Vec<usize>,
    data: &[i32],
) -> AuthorResult<HandleRecord> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let ht = HostTensor::from_raw(TensorDesc::contiguous(shape, DType::I32), bytes)?;
    host.import_host_tensor(ht)
}

pub(super) fn resolve_tap_value<'g>(
    tap: &Tap,
    recorded: &[(&'static str, Option<usize>, Value<'g>)],
) -> AuthorResult<Value<'g>> {
    let find_exact = |name: &str, layer: Option<usize>| -> Option<Value<'g>> {
        recorded
            .iter()
            .rev()
            .find(|&&(n, l, _)| n == name && l == layer)
            .map(|&(_, _, v)| v)
    };
    match tap {
        Tap::Embedding => find_exact("embedding", None),
        Tap::BlockOut(i) => find_exact("l_out", Some(*i as usize)),
        Tap::AfterMedia(i) => find_exact("deepstack_out", Some(*i as usize)),
        Tap::PreFinalNorm => find_exact("result_pre_norm", None).or_else(|| {
            recorded
                .iter()
                .filter(|&&(n, l, _)| n == "l_out" && l.is_some())
                .max_by_key(|&&(_, l, _)| l.unwrap_or(0))
                .map(|&(_, _, v)| v)
        }),
        Tap::FinalNorm => find_exact("result_norm", None),
        Tap::Named(name, layer) => find_exact(name, layer.map(|l| l as usize)),
    }
    .ok_or_else(|| AuthorError::InvalidOp {
        op: "Request::encode_text".into(),
        detail: format!("model did not emit requested tap {tap:?}"),
    })
}

pub(super) fn probe_slot_activation_dtype(host: &dyn RequestHost, role: &str) -> DType {
    let resolver = host.weight_resolver();
    for key in [
        "token_embd.weight",
        "v.patch_embd.weight",
        "v.patch_embd.0.weight",
    ] {
        if let Ok(meta) = resolver.resolve(role, key) {
            return match meta.encoding {
                WeightEncoding::F32 => DType::F32,
                WeightEncoding::F16 => DType::Fp16,
                WeightEncoding::Bf16 => DType::Bf16,
                _ => DType::Bf16,
            };
        }
    }
    DType::Bf16
}

/// Device-resident vision tower outputs ready to be spliced into a text backbone graph with 0 D2H!
pub(super) struct EncodedMediaDevice {
    pub(super) primary_handle: u64,
    pub(super) primary_desc: TensorDesc,
    pub(super) deepstack: BTreeMap<usize, (u64, TensorDesc)>,
    pub(super) vis_gather_idx: Vec<i32>,
    pub(super) text_mask_bytes: Vec<u8>,
    pub(super) act_dtype: DType,
}

impl EncodedMediaDevice {
    pub(super) fn release_all(self, host: &mut (dyn RequestHost + '_)) {
        host.release_handle(self.primary_handle);
        for (_, (hid, _)) in self.deepstack {
            host.release_handle(hid);
        }
    }
}

/// Concatenate a non-empty list of device-resident `[rows_i, hidden]` handles along axis 0 on device
/// (ZERO host round-trips!). Releases input handles when concatenating > 1 handle.
pub(super) fn concat_device_rows_axis0(
    host: &mut (dyn RequestHost + '_),
    role: &str,
    items: Vec<(u64, TensorDesc)>,
) -> AuthorResult<(u64, TensorDesc)> {
    if items.is_empty() {
        return Err(AuthorError::InvalidOp {
            op: "llm::concat_device_rows_axis0".into(),
            detail: "cannot concatenate 0 media tensors".into(),
        });
    }
    if items.len() == 1 {
        return Ok(items.into_iter().next().expect("len == 1"));
    }
    let names: Vec<String> = (0..items.len()).map(|i| format!("vis_{i}")).collect();
    let descs: Vec<(&str, TensorDesc)> = names
        .iter()
        .zip(items.iter())
        .map(|(n, (_, d))| (n.as_str(), d.clone()))
        .collect();
    let slot_configs_owned = host.slot_configs_map().map(std::borrow::Cow::into_owned);
    let graph = Ops::record_multi_with_context(
        role,
        host.ulysses_rank(),
        &descs,
        host.weight_resolver(),
        slot_configs_owned.as_ref(),
        |ops, vals| Ok(vec![ops.concat(vals, 0)?]),
    )?;
    let in_handles: Vec<u64> = items.iter().map(|&(h, _)| h).collect();
    let outs_res = host.run_graph_handles(&graph, &in_handles);
    for h in in_handles {
        host.release_handle(h);
    }
    let outs = outs_res?;
    let rec = outs.into_iter().next().ok_or_else(|| AuthorError::InvalidOp {
        op: "llm::concat_device_rows_axis0".into(),
        detail: "concat graph produced 0 outputs".into(),
    })?;
    let out_desc = graph
        .value_desc(graph.outputs[0])
        .cloned()
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "llm::concat_device_rows_axis0".into(),
            detail: "missing concat output descriptor".into(),
        })?;
    Ok((rec.0, out_desc))
}

pub(super) fn video_frame_to_rgb8(ht: &HostTensor) -> AuthorResult<(Vec<u8>, usize, usize)> {
    let shape = &ht.desc().shape;
    let (h, w, is_chw) = match shape.as_slice() {
        &[3, h, w] => (h, w, true),
        &[h, w, 3] => (h, w, false),
        &[1, 3, h, w] => (h, w, true),
        other => {
            return Err(AuthorError::InvalidShape {
                op: "llm::video_frame_to_rgb8".into(),
                detail: format!("unexpected video frame shape {other:?}"),
            });
        }
    };
    let mut rgb8 = vec![0u8; h * w * 3];
    if ht.desc().dtype == DType::U8 {
        let raw = ht.bytes();
        if is_chw {
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        rgb8[(y * w + x) * 3 + c] = raw[c * h * w + y * w + x];
                    }
                }
            }
        } else {
            rgb8.copy_from_slice(&raw[..h * w * 3]);
        }
        return Ok((rgb8, w, h));
    }
    let vals = ht.to_f32()?;
    let max_v = vals.iter().copied().fold(0.0_f32, f32::max);
    let min_v = vals.iter().copied().fold(0.0_f32, f32::min);
    let to_u8 = |v: f32| -> u8 {
        let scaled = if min_v < -0.01 {
            (v * 0.5 + 0.5) * 255.0
        } else if max_v <= 1.5 {
            v * 255.0
        } else {
            v
        };
        scaled.clamp(0.0, 255.0).round() as u8
    };
    if is_chw {
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    rgb8[(y * w + x) * 3 + c] = to_u8(vals[c * h * w + y * w + x]);
                }
            }
        }
    } else {
        for i in 0..h * w * 3 {
            rgb8[i] = to_u8(vals[i]);
        }
    }
    Ok((rgb8, w, h))
}

/// Encode all multimodal spans in `tokens[start_tok..end_tok]` through `model.media` on device
/// with ZERO D2H transfers, returning device-resident `primary` & `deepstack` handles plus
/// row-scatter indices and text mask aligned to `start_tok..end_tok`.
pub(super) fn encode_media_spans_on_device(
    host: &mut (dyn RequestHost + '_),
    role: &str,
    model: &'static Lm,
    tokens: &Tokens,
    start_tok: usize,
    end_tok: usize,
) -> AuthorResult<Option<EncodedMediaDevice>> {
    let slice_kinds = &tokens.kinds()[start_tok..end_tok];
    let total_vis_rows = slice_kinds
        .iter()
        .filter(|&&k| k == TokenKind::Vision)
        .count();
    if total_vis_rows == 0 {
        return Ok(None);
    }
    let Some(mm) = model.media else {
        return Err(AuthorError::Unsupported {
            op: "llm::encode_media_spans_on_device".into(),
            detail: format!("role '{role}' has vision tokens but model.media is None"),
        });
    };
    let act_dtype = probe_slot_activation_dtype(host, role);
    let store_arc = host.artifact_store()?;
    let slot_configs_owned = host.slot_configs_map().map(std::borrow::Cow::into_owned);

    let mut primary_parts: Vec<(u64, TensorDesc)> = Vec::new();
    let mut ds_parts: BTreeMap<usize, Vec<(u64, TensorDesc)>> = BTreeMap::new();

    let release_parts = |host: &mut (dyn RequestHost + '_),
                         prim: &[(u64, TensorDesc)],
                         ds: &BTreeMap<usize, Vec<(u64, TensorDesc)>>| {
        for &(h, _) in prim {
            host.release_handle(h);
        }
        for list in ds.values() {
            for &(h, _) in list {
                host.release_handle(h);
            }
        }
    };

    for (span_idx, span) in tokens.media_spans().iter().enumerate() {
        if span.start + span.len <= start_tok || span.start >= end_tok {
            continue;
        }
        let layout = tokens.media_layouts().get(span_idx).ok_or_else(|| {
            AuthorError::InvalidOp {
                op: "llm::encode_media_spans_on_device".into(),
                detail: format!("missing resolved MediaLayout for media span {span_idx}"),
            }
        })?;

        // Collect all `MediaPiece::Span` descriptors in this media item.
        let mut piece_spans = Vec::new();
        for piece in &layout.pieces {
            if let MediaPiece::Span {
                source, transform, ..
            } = piece
            {
                piece_spans.push((source, transform));
            }
        }
        if piece_spans.is_empty() {
            continue;
        }
        let first_tf = piece_spans[0].1;
        let out_w = first_tf.width as usize;
        let out_h = first_tf.height as usize;
        let patch_sz = first_tf.patch_size as usize;
        let merge_sz = first_tf.merge_size;
        // Encode each temporal frame pair independently (`temporal = 1`) so vision self-attention
        // NEVER crosses between separate video frame pairs (exact Hugging Face Qwen3-VL parity).
        let grid = PatchGrid {
            temporal: 1,
            height: (out_h / patch_sz) as u32,
            width: (out_w / patch_sz) as u32,
        };
        let n_patches = (grid.height * grid.width) as usize;

        // Prepare lightweight frame source without retaining all expanded F32 pair buffers
        // simultaneously (`LLM-REVIEW.md` layout sizing) and report progress per pair so long
        // Ref2VA clips never trip the worker's 240s watchdog (`#5415` review).
        enum VisionPairSource {
            Still {
                shape: Vec<usize>,
                nchw: Option<Vec<f32>>,
            },
            Video {
                spool: Arc<crate::author::media::VideoSpool>,
                pairs: Vec<(usize, usize, [f32; 3], [f32; 3])>,
            },
        }
        let mut pair_source = match &span.media {
            Media::Image(img) => {
                let rgb8 = {
                    let store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
                    store.resolve_image(img)?.to_rgb8()?
                };
                let nchw = strassen_media::resize::resize_rgb8_bicubic_pillow_nchw_f32(
                    &rgb8,
                    img.width() as usize,
                    img.height() as usize,
                    out_w,
                    out_h,
                    first_tf.mean,
                    first_tf.std,
                )
                .map_err(|e| AuthorError::InvalidShape {
                    op: "llm::resize_rgb8_bicubic".into(),
                    detail: e.to_string(),
                })?;
                VisionPairSource::Still {
                    shape: vec![1, 3, out_h, out_w],
                    nchw: Some(nchw),
                }
            }
            Media::Video { video, .. } => {
                let spool = {
                    let store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
                    store.resolve_video(video)?
                };
                let pairs = piece_spans
                    .iter()
                    .map(|(src, tf)| {
                        (
                            src.start as usize,
                            src.end.saturating_sub(1) as usize,
                            tf.mean,
                            tf.std,
                        )
                    })
                    .collect();
                VisionPairSource::Video { spool, pairs }
            }
            Media::Audio(_) => {
                release_parts(host, &primary_parts, &ds_parts);
                return Err(AuthorError::Unsupported {
                    op: "llm::encode_media_spans_on_device".into(),
                    detail: "Audio media encoding is not supported by this vision tower".into(),
                });
            }
        };

        let tower_pos = match mm.positions {
            Some(build_pos) => {
                let pos = build_pos(grid, merge_sz)?;
                if pos.len() != 4 * n_patches {
                    release_parts(host, &primary_parts, &ds_parts);
                    return Err(AuthorError::InvalidShape {
                        op: "MediaModel::positions".into(),
                        detail: format!(
                            "expected {} position entries for {grid:?}, got {}",
                            4 * n_patches,
                            pos.len()
                        ),
                    });
                }
                pos
            }
            None => vec![0i32; 4 * n_patches],
        };
        let (batch_frame_shape, total_pairs) = match &pair_source {
            VisionPairSource::Still { shape, .. } => (shape.clone(), 1usize),
            VisionPairSource::Video { pairs, .. } => (vec![2, 3, out_h, out_w], pairs.len()),
        };

        let mut ds_targets: Vec<usize> = Vec::new();
        let vis_descs = [
            (
                "vis_pixels",
                TensorDesc::new(batch_frame_shape.clone(), act_dtype, Layout::Nchw),
            ),
            (
                "vis_pos",
                TensorDesc::contiguous(vec![4, n_patches], DType::I32),
            ),
        ];
        let n_pairs = grid.temporal as usize;
        let vis_seq_layout = if n_pairs <= 1 {
            SeqLayout::new().seg("vision", n_patches, SegKind::Dense)
        } else {
            // Video temporal pairs attend strictly within each pair (block-diagonal cu_seqlens
            // isolation matching HF Qwen3-VL / Qwen3.5 `cu_seqlens = repeat_interleave(H*W, T)`).
            let patches_per_pair = (grid.height * grid.width) as usize;
            let mut layout = SeqLayout::new();
            for _ in 0..n_pairs {
                layout = layout.seg("vision_pair", patches_per_pair, SegKind::Isolated);
            }
            layout
        };
        let vis_graph = match Ops::record_multi_with_context(
            role,
            host.ulysses_rank(),
            &vis_descs,
            host.weight_resolver(),
            slot_configs_owned.as_ref(),
            |ops, vals| {
                let valid_seq = ops.seq(&vis_seq_layout);
                let patches = Patches {
                    data: vals[0],
                    positions: vals[1],
                    grid,
                    valid: valid_seq,
                };
                let rows = (mm.encode)(ops, &patches)?;
                let mut outs = Vec::with_capacity(1 + rows.deepstack.len());
                outs.push(rows.primary);
                for (dst_layer, ds_val) in rows.deepstack {
                    ds_targets.push(dst_layer);
                    outs.push(ds_val);
                }
                Ok(outs)
            },
        ) {
            Ok(g) => g,
            Err(e) => {
                release_parts(host, &primary_parts, &ds_parts);
                return Err(e);
            }
        };
        host.record_llm_stat(LlmStatEvent::GraphRecorded);

        let pos_rec = match import_i32_vec(host, vec![4, n_patches], &tower_pos) {
            Ok(r) => r,
            Err(e) => {
                release_parts(host, &primary_parts, &ds_parts);
                return Err(e);
            }
        };

        for pair_idx in 0..total_pairs {
            if host.is_cancelled() {
                host.release_handle(pos_rec.0);
                release_parts(host, &primary_parts, &ds_parts);
                return Err(AuthorError::Cancelled);
            }
            if total_pairs > 1 {
                let stage_msg = format!(
                    "encoding reference video ({}/{})",
                    pair_idx + 1,
                    total_pairs
                );
                host.on_stage(&stage_msg);
                host.on_progress(pair_idx + 1, total_pairs, "encoding reference video");
            }
            let (frame_shape, frame_f32) = match &mut pair_source {
                VisionPairSource::Still { shape, nchw } => (
                    shape.clone(),
                    nchw.take().unwrap_or_default(),
                ),
                VisionPairSource::Video { spool, pairs } => {
                    let (f0, f1, mean, std) = pairs[pair_idx];
                    let mut pair_frames = Vec::with_capacity(2 * 3 * out_h * out_w);
                    for fi in [f0, f1] {
                        let ht = match spool.read_frame(fi) {
                            Ok(h) => h,
                            Err(e) => {
                                host.release_handle(pos_rec.0);
                                release_parts(host, &primary_parts, &ds_parts);
                                return Err(e);
                            }
                        };
                        let (rgb8, fw, fh) = match video_frame_to_rgb8(&ht) {
                            Ok(v) => v,
                            Err(e) => {
                                host.release_handle(pos_rec.0);
                                release_parts(host, &primary_parts, &ds_parts);
                                return Err(e);
                            }
                        };
                        let nchw = match strassen_media::resize::resize_rgb8_bicubic_pillow_nchw_f32(
                            &rgb8, fw, fh, out_w, out_h, mean, std,
                        )
                        .map_err(|e| AuthorError::InvalidShape {
                            op: "llm::resize_rgb8_bicubic".into(),
                            detail: e.to_string(),
                        }) {
                            Ok(v) => v,
                            Err(e) => {
                                host.release_handle(pos_rec.0);
                                release_parts(host, &primary_parts, &ds_parts);
                                return Err(e);
                            }
                        };
                        pair_frames.extend_from_slice(&nchw);
                    }
                    (vec![2, 3, out_h, out_w], pair_frames)
                }
            };
            let frame_bytes = match encode_f32_slice(&frame_f32, act_dtype) {
                Ok(b) => b,
                Err(e) => {
                    host.release_handle(pos_rec.0);
                    release_parts(host, &primary_parts, &ds_parts);
                    return Err(e);
                }
            };
            drop(frame_f32);
            let pix_ht = match HostTensor::from_raw(
                TensorDesc::new(frame_shape, act_dtype, Layout::Nchw),
                frame_bytes,
            ) {
                Ok(h) => h,
                Err(e) => {
                    host.release_handle(pos_rec.0);
                    release_parts(host, &primary_parts, &ds_parts);
                    return Err(e);
                }
            };
            let pix_rec = match host.import_host_tensor(pix_ht) {
                Ok(r) => r,
                Err(e) => {
                    host.release_handle(pos_rec.0);
                    release_parts(host, &primary_parts, &ds_parts);
                    return Err(e);
                }
            };
            let vis_outs_res = host.run_graph_handles(&vis_graph, &[pix_rec.0, pos_rec.0]);
            host.release_handle(pix_rec.0);
            let mut vis_outs = match vis_outs_res {
                Ok(o) => o,
                Err(e) => {
                    host.release_handle(pos_rec.0);
                    release_parts(host, &primary_parts, &ds_parts);
                    return Err(e);
                }
            };
            if vis_outs.is_empty() {
                host.release_handle(pos_rec.0);
                release_parts(host, &primary_parts, &ds_parts);
                return Err(AuthorError::InvalidOp {
                    op: "llm::encode_media_spans_on_device".into(),
                    detail: "vision tower produced 0 outputs".into(),
                });
            }
            let p_rec = vis_outs.remove(0);
            let p_desc = match vis_graph.value_desc(vis_graph.outputs[0]).cloned() {
                Some(d) => d,
                None => {
                    host.release_handle(p_rec.0);
                    for r in vis_outs {
                        host.release_handle(r.0);
                    }
                    host.release_handle(pos_rec.0);
                    release_parts(host, &primary_parts, &ds_parts);
                    return Err(AuthorError::InvalidOp {
                        op: "llm::encode_media_spans_on_device".into(),
                        detail: "missing primary vision output descriptor".into(),
                    });
                }
            };
            primary_parts.push((p_rec.0, p_desc));
            for (idx, (&dst_layer, ds_rec)) in ds_targets.iter().zip(vis_outs.into_iter()).enumerate() {
                let ds_desc = match vis_graph.value_desc(vis_graph.outputs[1 + idx]).cloned() {
                    Some(d) => d,
                    None => {
                        host.release_handle(ds_rec.0);
                        host.release_handle(pos_rec.0);
                        release_parts(host, &primary_parts, &ds_parts);
                        return Err(AuthorError::InvalidOp {
                            op: "llm::encode_media_spans_on_device".into(),
                            detail: "missing deepstack vision output descriptor".into(),
                        });
                    }
                };
                ds_parts
                    .entry(dst_layer)
                    .or_default()
                    .push((ds_rec.0, ds_desc));
            }
        }
        host.release_handle(pos_rec.0);
    }

    let (primary_handle, primary_desc) = concat_device_rows_axis0(host, role, primary_parts)?;
    let mut deepstack = BTreeMap::new();
    for (dst_layer, parts) in ds_parts {
        match concat_device_rows_axis0(host, role, parts) {
            Ok(pair) => {
                deepstack.insert(dst_layer, pair);
            }
            Err(e) => {
                host.release_handle(primary_handle);
                for (_, (h, _)) in deepstack {
                    host.release_handle(h);
                }
                return Err(e);
            }
        }
    }

    // Build scatter indices (`0` for non-vision -> prepended zero row; `1 + vis_idx` for vision)
    // and `text_mask` (`1.0` for non-vision, `0.0` for vision).
    let seq_len = end_tok - start_tok;
    let mut vis_gather_idx = Vec::with_capacity(seq_len);
    let mut text_mask_f32 = Vec::with_capacity(seq_len);
    let mut vis_cursor = 0i32;
    for &k in slice_kinds {
        if k == TokenKind::Vision {
            vis_cursor += 1;
            vis_gather_idx.push(vis_cursor);
            text_mask_f32.push(0.0_f32);
        } else {
            vis_gather_idx.push(0);
            text_mask_f32.push(1.0_f32);
        }
    }
    let text_mask_bytes = encode_f32_slice(&text_mask_f32, act_dtype)?;

    Ok(Some(EncodedMediaDevice {
        primary_handle,
        primary_desc,
        deepstack,
        vis_gather_idx,
        text_mask_bytes,
        act_dtype,
    }))
}

pub(super) fn build_raw_tokens_with_media(
    role: &str,
    model: &'static Lm,
    tok: &Tokenizer,
    slot_config: Option<&serde_json::Value>,
    spec: &TextEncode<'_>,
) -> AuthorResult<Tokens> {
    let Some(mm) = model.media else {
        return Err(AuthorError::Unsupported {
            op: "Request::encode_text".into(),
            detail: format!("role '{role}' model has no MediaModel tower to accept media"),
        });
    };
    let facts = SlotFacts::new(
        role,
        slot_config.cloned().unwrap_or(serde_json::Value::Null),
    );
    let image_pad_id = tok
        .token_to_id("<|image_pad|>")
        .or_else(|| tok.token_to_id("<|video_pad|>"))
        .unwrap_or(0);
    let video_pad_id = tok
        .token_to_id("<|video_pad|>")
        .unwrap_or(image_pad_id);

    let mut ids = Vec::new();
    let mut kinds = Vec::new();
    let mut positions = Vec::new();
    let mut mrope_t = Vec::new();
    let mut mrope_h = Vec::new();
    let mut mrope_w = Vec::new();
    let mut media_spans = Vec::new();
    let mut media_layouts = Vec::new();
    let mut next_pos = 0i32;

    let push_text_seg = |seg: &str,
                         ids: &mut Vec<u32>,
                         kinds: &mut Vec<TokenKind>,
                         positions: &mut Vec<i32>,
                         mt: &mut Vec<i32>,
                         mh: &mut Vec<i32>,
                         mw: &mut Vec<i32>,
                         next_pos: &mut i32| {
        if seg.is_empty() {
            return;
        }
        for id in tok.encode_with_special_parsing(seg, spec.special.parse_special) {
            ids.push(id);
            kinds.push(TokenKind::Text);
            positions.push(*next_pos);
            mt.push(*next_pos);
            mh.push(*next_pos);
            mw.push(*next_pos);
            *next_pos += 1;
        }
    };

    let push_media_item = |media: &Media,
                           media_index: usize,
                           ids: &mut Vec<u32>,
                           kinds: &mut Vec<TokenKind>,
                           positions: &mut Vec<i32>,
                           mt: &mut Vec<i32>,
                           mh: &mut Vec<i32>,
                           mw: &mut Vec<i32>,
                           media_spans: &mut Vec<MediaSpan>,
                           media_layouts: &mut Vec<MediaLayout>,
                           next_pos: &mut i32|
     -> AuthorResult<()> {
        let is_video = matches!(media, Media::Video { .. });
        let pad_id = if is_video { video_pad_id } else { image_pad_id };
        let info = media_to_info(media);
        let layout = (mm.layout)(&facts, &info)?;
        let span_start = ids.len();
        for (piece_idx, piece) in layout.pieces.iter().enumerate() {
            if is_video
                && matches!(piece, MediaPiece::Delimiter(_))
                && let Some(MediaPiece::Span { source, .. }) = layout.pieces.get(piece_idx + 1)
                && source.times.len() >= 2
            {
                let mid = (source.times[0] + source.times[1]) * 0.5;
                let norm_mid = if mid == 0.0 { 0.0 } else { mid };
                let ts_label = format!("<{norm_mid:.1} seconds>");
                push_text_seg(&ts_label, ids, kinds, positions, mt, mh, mw, next_pos);
            }
            match piece {
                MediaPiece::Delimiter(delims) => {
                    for &d in delims {
                        ids.push(d);
                        kinds.push(TokenKind::Special);
                        positions.push(*next_pos);
                        mt.push(*next_pos);
                        mh.push(*next_pos);
                        mw.push(*next_pos);
                        *next_pos += 1;
                    }
                }
                MediaPiece::Span {
                    positions: mp,
                    rows,
                    ..
                } => {
                    let r_count = *rows as usize;
                    for r in 0..r_count {
                        let dt = mp.temporal.get(r).copied().unwrap_or(0);
                        let dh = mp.height.get(r).copied().unwrap_or(0);
                        let dw = mp.width.get(r).copied().unwrap_or(0);
                        ids.push(pad_id);
                        kinds.push(TokenKind::Vision);
                        positions.push(*next_pos + dt);
                        mt.push(*next_pos + dt);
                        mh.push(*next_pos + dh);
                        mw.push(*next_pos + dw);
                    }
                    let adv = mp.dims[0].max(mp.dims[1]).max(mp.dims[2]).max(1) as i32;
                    *next_pos += adv;
                }
            }
        }
        media_spans.push(MediaSpan {
            media_index,
            media: media.clone(),
            start: span_start,
            len: ids.len() - span_start,
            digest: media.content_digest(),
        });
        media_layouts.push(layout);
        Ok(())
    };

    // If the raw prompt explicitly embeds `<__media__>`, `<|vision_start|><|image_pad|><|vision_end|>`,
    // or `<|image_pad|>` placeholders, replace them in order; otherwise prepend all media in order.
    let marker = if spec.text.contains("<__media__>") {
        Some("<__media__>")
    } else if spec.text.contains("<|vision_start|><|image_pad|><|vision_end|>") {
        Some("<|vision_start|><|image_pad|><|vision_end|>")
    } else if spec.text.contains("<|image_pad|>") {
        Some("<|image_pad|>")
    } else {
        None
    };

    if let Some(m) = marker {
        let mut rest = spec.text;
        let mut m_idx = 0usize;
        while let Some(pos) = rest.find(m) {
            push_text_seg(
                &rest[..pos],
                &mut ids,
                &mut kinds,
                &mut positions,
                &mut mrope_t,
                &mut mrope_h,
                &mut mrope_w,
                &mut next_pos,
            );
            if let Some(media) = spec.media.get(m_idx) {
                push_media_item(
                    media,
                    m_idx,
                    &mut ids,
                    &mut kinds,
                    &mut positions,
                    &mut mrope_t,
                    &mut mrope_h,
                    &mut mrope_w,
                    &mut media_spans,
                    &mut media_layouts,
                    &mut next_pos,
                )?;
                m_idx += 1;
            }
            rest = &rest[pos + m.len()..];
        }
        push_text_seg(
            rest,
            &mut ids,
            &mut kinds,
            &mut positions,
            &mut mrope_t,
            &mut mrope_h,
            &mut mrope_w,
            &mut next_pos,
        );
        while let Some(media) = spec.media.get(m_idx) {
            push_media_item(
                media,
                m_idx,
                &mut ids,
                &mut kinds,
                &mut positions,
                &mut mrope_t,
                &mut mrope_h,
                &mut mrope_w,
                &mut media_spans,
                &mut media_layouts,
                &mut next_pos,
            )?;
            m_idx += 1;
        }
    } else {
        for (idx, media) in spec.media.iter().enumerate() {
            push_media_item(
                media,
                idx,
                &mut ids,
                &mut kinds,
                &mut positions,
                &mut mrope_t,
                &mut mrope_h,
                &mut mrope_w,
                &mut media_spans,
                &mut media_layouts,
                &mut next_pos,
            )?;
        }
        push_text_seg(
            spec.text,
            &mut ids,
            &mut kinds,
            &mut positions,
            &mut mrope_t,
            &mut mrope_h,
            &mut mrope_w,
            &mut next_pos,
        );
    }

    if ids.is_empty() {
        ids.push(0);
        kinds.push(TokenKind::Text);
        positions.push(0);
        mrope_t.push(0);
        mrope_h.push(0);
        mrope_w.push(0);
        next_pos = 1;
    }
    let mrope_flat = pack_mrope_planes(&mrope_t, &mrope_h, &mrope_w);

    Ok(Tokens::from_parts(
        ids,
        media_spans,
        kinds,
        positions,
        Vec::new(),
        Some(role.to_owned()),
        Some(tok.vocab_size()),
        None,
        String::new(),
        spec.text.to_owned(),
        0,
    )
    .with_media_mrope(media_layouts, Some(mrope_flat), next_pos))
}
