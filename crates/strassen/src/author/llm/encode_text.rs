use std::collections::BTreeMap;

use cozytensors::sha256::Sha256;

use crate::author::facade::{
    HandleRecord, RequestHost, Tensor, lineage_for_host_tensor, lineage_for_llm_encoded,
};
use crate::author::host_tensor::HostTensor;
use crate::author::net::{AuthorError, AuthorResult, Value};
use crate::author::ops::{Ops, SegKind, SeqLayout};
use crate::author::session::ReusableResultKey;
use crate::author::text::{
    Encoded, ImageSpan, LayerPack, Overflow, Template, TextEncode, TextMeta, TokenKind,
};
use crate::exec::graph::{DType, GraphFingerprint, TensorDesc};

use super::contract::STATE_INPUT;
use super::media_encode::{
    build_raw_tokens_with_media, encode_media_spans_on_device, import_i32_vec, resolve_tap_value,
};
use super::sampling::Rules;
use super::{
    Chat, GenerateOptions, HostTableCtx, HostTableSpec, Kv, LlmStatEvent, Pos, Reasoning,
    RecordedHostTableSpec, Sampling, Tokens, Toks, Turn, UserPart, render_chat_template,
};

// ============================================================================
// Headless On-Device `execute_encode_text` (`f0fb08ccc` §4)
// ============================================================================

/// Pack selected hidden-state taps according to [`LayerPack`]:
/// - `Concat`: concatenate along the last (feature) axis -> `[B?, S, L * D]`.
/// - `Stack`: insert a layer axis at dim 1 -> `[B?, L, S, D]` (or `[S, L, D]` for rank-2).
/// - `Interleaved`: feature-interleave `(B?, S, D, L) -> (B?, S, D * L)` so `out[.., c * L + l] == layer[l][.., c]`.
pub(super) fn pack_tapped_layers<'g>(
    ops: &Ops<'g>,
    selected_layers: &[Value<'g>],
    pack: LayerPack,
) -> AuthorResult<Value<'g>> {
    if selected_layers.len() == 1 {
        return Ok(selected_layers[0]);
    }
    let first_desc = ops.desc(selected_layers[0])?;
    let rank = first_desc.shape.len();
    match pack {
        LayerPack::Concat => ops.concat(selected_layers, rank - 1),
        LayerPack::Stack => {
            let mut unsqueezed = Vec::with_capacity(selected_layers.len());
            for &lv in selected_layers {
                let mut s = first_desc.shape.clone();
                s.insert(1, 1);
                unsqueezed.push(ops.reshape(lv, s)?);
            }
            ops.concat(&unsqueezed, 1)
        }
        LayerPack::Interleaved => {
            let num_layers = selected_layers.len();
            let cat = ops.concat(selected_layers, rank - 1)?;
            let d = first_desc.shape[rank - 1];
            if rank == 2 {
                let s = first_desc.shape[0];
                let r3 = ops.reshape(cat, [s, num_layers, d])?;
                let p3 = ops.permute(r3, &[0, 2, 1])?;
                ops.reshape(p3, [s, d * num_layers])
            } else if rank == 3 {
                let (b, s) = (first_desc.shape[0], first_desc.shape[1]);
                let r4 = ops.reshape(cat, [b, s, num_layers, d])?;
                let p4 = ops.permute(r4, &[0, 1, 3, 2])?;
                ops.reshape(p4, [b, s, d * num_layers])
            } else {
                Err(AuthorError::InvalidShape {
                    op: "Request::encode_text(LayerPack::Interleaved)".into(),
                    detail: format!(
                        "LayerPack::Interleaved expects rank 2 or 3 hidden states, got shape {:?}",
                        first_desc.shape
                    ),
                })
            }
        }
    }
}

fn encode_text_cache_fingerprint(cond_digest: &[u8; 32]) -> GraphFingerprint {
    let mut h = Sha256::new();
    h.update(b"strassen.encode_text.cache/1:");
    h.update(cond_digest);
    let d = h.finish();
    GraphFingerprint([
        u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]),
        u64::from_le_bytes([d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]]),
        u64::from_le_bytes([d[16], d[17], d[18], d[19], d[20], d[21], d[22], d[23]]),
        u64::from_le_bytes([d[24], d[25], d[26], d[27], d[28], d[29], d[30], d[31]]),
    ])
}

/// Execute `spec.model.forward` headlessly (`Pos::needs_logits() == false`) under the active
/// request's `RequestHost`, returning device-resident `Tensor<'r>` handles for `Encoded.hidden`,
/// `Encoded.layers`, and `Encoded.mask` with ZERO host round-trips!
pub(crate) fn execute_encode_text<'r, FWrap>(
    host: &mut (dyn RequestHost + '_),
    role: &str,
    spec: &TextEncode<'_>,
    reusable: bool,
    wrap_tensor: FWrap,
) -> AuthorResult<(Encoded<'r>, Option<(ReusableResultKey, Vec<u64>)>)>
where
    FWrap: Fn(HandleRecord, Option<[u8; 32]>) -> Tensor<'r>,
{
    if spec.taps.ordered.is_empty() {
        return Err(AuthorError::InvalidOp {
            op: "Request::encode_text".into(),
            detail: "TextEncode.taps.ordered must be non-empty".into(),
        });
    }
    if !spec.before.is_empty() && !(matches!(spec.template, Template::Raw) && spec.media.is_empty()) {
        return Err(AuthorError::InvalidOp { op: "Request::encode_text".into(), detail: "only a raw text without media has something before it".into() });
    }
    let tok = host.slot_tokenizer(role)?;
    let cfg_json = host.slot_config_json(role).ok();

    // 1. Build checked `Tokens` via template or raw tokenization (with ordered multimodal layout).
    let mut tokens = match spec.template {
        Template::Raw if !spec.media.is_empty() => {
            build_raw_tokens_with_media(role, spec.model, &tok, cfg_json.as_ref(), spec)?
        }
        Template::Raw => {
            let read = |piece: &str| tok.encode_with_special_parsing(piece, spec.special.parse_special);
            let mut raw_ids: Vec<u32> = spec.before.iter().flat_map(|piece| read(piece)).collect();
            let before = raw_ids.len();
            raw_ids.extend(spec.pieces().flat_map(read));
            if spec.special.add_special {
                let sp = tok.special_tokens();
                if sp.add_bos_default
                    && let Some((_, bos)) = sp.bos
                    && raw_ids.first().copied() != Some(bos)
                {
                    raw_ids.insert(0, bos);
                }
                if sp.add_eos_default
                    && let Some((_, eos)) = sp.eos
                    && raw_ids.last().copied() != Some(eos)
                {
                    raw_ids.push(eos);
                }
            }
            if raw_ids.is_empty() {
                raw_ids.push(0);
            }
            let n = raw_ids.len();
            Tokens::from_parts(
                raw_ids,
                Vec::new(),
                vec![TokenKind::Text; n],
                (0..n as i32).collect(),
                Vec::new(),
                Some(role.to_owned()),
                Some(tok.vocab_size()),
                None,
                String::new(),
                spec.text.to_owned(),
                before,
            )
        }
        Template::Chat {
            system,
            drop_system,
        } => {
            let mut user_parts = Vec::with_capacity(1 + spec.media.len());
            for m in spec.media {
                user_parts.push(UserPart::Media(m));
            }
            user_parts.push(UserPart::Text(spec.text));
            let mut turns = Vec::with_capacity(2);
            if let Some(sys) = system {
                turns.push(Turn::System(sys));
            }
            turns.push(Turn::User(&user_parts));
            let chat = Chat {
                turns: &turns,
                generation_prompt: false,
                reasoning: Reasoning::Default,
                tools: None,
            };
            let mut t = render_chat_template(role, spec.model, &tok, cfg_json.as_ref(), &chat)?;
            if !drop_system {
                t.system_prefix_len = 0;
            }
            t
        }
    };
    tokens.validate_vocab(tok.vocab_size())?;

    // 2. Enforce `max_tokens` and `overflow` without splitting protected media spans.
    if let Some(max_tok) = spec.max_tokens {
        let max_len = max_tok as usize;
        if tokens.len() > max_len {
            match spec.overflow {
                Overflow::Fail => {
                    return Err(AuthorError::InvalidOp {
                        op: "Request::encode_text".into(),
                        detail: format!(
                            "token count {} exceeds max_tokens {max_len} (Overflow::Fail)",
                            tokens.len()
                        ),
                    });
                }
                Overflow::Truncate => {
                    tokens.truncate_preserving_media(max_len)?;
                }
            }
        }
    }

    let valid_len = tokens.len();
    if valid_len == 0 {
        return Err(AuthorError::InvalidOp {
            op: "Request::encode_text".into(),
            detail: "encoded token sequence is empty".into(),
        });
    }
    let effective_drop = (spec.drop_prefix as usize).saturating_add(tokens.system_prefix_len());
    if effective_drop >= valid_len {
        return Err(AuthorError::InvalidOp {
            op: "Request::encode_text".into(),
            detail: format!(
                "effective drop_prefix {effective_drop} >= valid token count {valid_len}"
            ),
        });
    }
    let kept_len = valid_len - effective_drop;
    let out_len = spec.pad_to.map_or(kept_len, |p| (p as usize).max(kept_len));

    let cond_digest = spec.conditioning_digest(role, "strassen-llm");
    let weight_ctx = host.reusable_weight_context();
    let cache_fp = encode_text_cache_fingerprint(&cond_digest);
    let cache_key = ReusableResultKey {
        authority_scope: host.authority_scope().map(str::to_owned),
        graph_fingerprint: cache_fp,
        input_lineage_digests: vec![cond_digest],
        weight_source_id: weight_ctx.0,
        weight_revision: weight_ctx.1,
        adapter_digest: weight_ctx.2,
    };
    let expected_outs = 1 + spec.taps.ordered.len();
    let cached = if reusable {
        host.lookup_reusable_handles(&cache_key)?
    } else {
        None
    };
    let hit_outs = match cached {
        Some(outs) if outs.len() == expected_outs => Some(outs),
        Some(stale) => {
            for rec in stale {
                host.release_handle(rec.0);
            }
            None
        }
        None => None,
    };
    let (mut outs, reusable_commit) = if let Some(hit_outs) = hit_outs {
        (hit_outs, None)
    } else {
        // 2b. Run multimodal vision tower on device when media spans are present (0 D2H!).
        let encoded_media =
            encode_media_spans_on_device(host, role, spec.model, &tokens, 0, valid_len)?;
        let use_mrope_4d = tokens.mrope_positions().is_some();

        // When `pad_to` is requested for a text-only causal encode (`effective_drop == 0`), run the
        // causal LM at fixed `graph_len = out_len` and zero padded rows (`valid_len..out_len`) via a
        // device mask input. Causal attention guarantees rows `0..valid_len` are bit-identical while
        // every prompt with `valid_len <= out_len` reuses ONE compiled plan and captured CUDA Graph!
        let pad_in_graph = spec.pad_to.is_some()
            && encoded_media.is_none()
            && effective_drop == 0
            && !use_mrope_4d
            && valid_len <= out_len;
        let graph_len = if pad_in_graph { out_len } else { valid_len };

    // 3. Record `spec.model.forward` with `needs_logits == false` (ZERO LM head weight lookup!).
    let pos_shape = if use_mrope_4d {
        vec![4, graph_len]
    } else {
        vec![graph_len]
    };
    let mut base_names: Vec<String> = vec![
        "tok_ids".into(),
        "pos_ids".into(),
        "out_rows".into(),
        "ordinal".into(),
        "valid_q_len".into(),
    ];
    let mut base_descs_owned: Vec<TensorDesc> = vec![
        TensorDesc::contiguous(vec![graph_len], DType::I32),
        TensorDesc::contiguous(pos_shape.clone(), DType::I32),
        TensorDesc::contiguous(vec![1], DType::I32),
        TensorDesc::contiguous(vec![graph_len], DType::I32),
        TensorDesc::contiguous(Vec::new(), DType::I64),
    ];
    if pad_in_graph {
        base_names.push("valid_row_mask".into());
        base_descs_owned.push(TensorDesc::contiguous(vec![graph_len, 1], DType::F32));
    }
    let mut ds_layers_order: Vec<usize> = Vec::new();
    if let Some(ref em) = encoded_media {
        base_names.push("media_primary".into());
        base_descs_owned.push(em.primary_desc.clone());
        base_names.push("vis_gather_idx".into());
        base_descs_owned.push(TensorDesc::contiguous(vec![graph_len], DType::I32));
        base_names.push("text_mask".into());
        base_descs_owned.push(TensorDesc::contiguous(vec![graph_len, 1], em.act_dtype));
        for (&dst_layer, (_, desc)) in &em.deepstack {
            base_names.push(format!("media_ds_{dst_layer}"));
            base_descs_owned.push(desc.clone());
            ds_layers_order.push(dst_layer);
        }
    }
    let base_descs: Vec<(&str, TensorDesc)> = base_names
        .iter()
        .zip(base_descs_owned.iter())
        .map(|(n, d)| (n.as_str(), d.clone()))
        .collect();

    let mut window_reqs: Vec<(usize, u32)> = Vec::new();
    let mut host_table_reqs: Vec<RecordedHostTableSpec> = Vec::new();
    let seq_layout = SeqLayout::new().seg("text", graph_len, SegKind::Causal);
    let slot_configs_owned = host.slot_configs_map().map(std::borrow::Cow::into_owned);
    let graph_res = Ops::record_multi_with_context(
        role,
        host.ulysses_rank(),
        &base_descs,
        host.weight_resolver(),
        slot_configs_owned.as_ref(),
        |ops, vals| {
            let toks = if encoded_media.is_some() {
                let media_primary = vals[5];
                let vis_idx = vals[6];
                let text_mask = vals[7];
                let mut ds_map = BTreeMap::new();
                for (k, &dst_layer) in ds_layers_order.iter().enumerate() {
                    let raw_ds = vals[8 + k];
                    let padded_ds = ops.pad(raw_ds, &[(1, 0), (0, 0)])?;
                    let scattered_ds = ops.gather_rows(padded_ds, vis_idx, 0)?;
                    ds_map.insert(dst_layer, scattered_ds);
                }
                Toks::new_with_media(
                    vals[0],
                    graph_len,
                    Some(media_primary),
                    Some(vis_idx),
                    Some(text_mask),
                    ds_map,
                    ops.input_recorder(),
                )
            } else {
                Toks::new(
                    vals[0],
                    graph_len,
                    None,
                    BTreeMap::new(),
                    ops.input_recorder(),
                )
            };
            let causal_seq = ops.seq(&seq_layout);
            let pos = Pos::new(
                vals[1], vals[2], vals[3],
                false, // headless: NEVER request logits or touch LM head weights!
                true,  // all rows needed for selected taps!
                causal_seq, causal_seq,
            );
            let mut kv = Kv::new(true, 0, None, vals[4], ops.input_recorder());
            let lm_out = (spec.model.forward)(ops, &toks, &pos, &mut kv)?;
            if lm_out.logits.is_some() {
                return Err(AuthorError::InvalidOp {
                    op: "Request::encode_text".into(),
                    detail: "Lm::forward returned logits when Pos::needs_logits() == false".into(),
                });
            }
            window_reqs = toks.window_requests();
            host_table_reqs = toks.host_table_requests();
            let recorded = ops.recorded_taps();
            let mut selected_layers = Vec::with_capacity(spec.taps.ordered.len());
            let mut cached_row_mask: Option<(Vec<usize>, DType, Value<'_>)> = None;
            for tap in &spec.taps.ordered {
                let mut v = resolve_tap_value(tap, &recorded)?;
                let desc = ops.desc(v)?;
                let seq_axis = if desc.shape.len() >= 3 { 1 } else { 0 };
                if pad_in_graph {
                    let mask_val = match cached_row_mask.as_ref() {
                        Some((s, dt, mv)) if *s == desc.shape && *dt == desc.dtype => *mv,
                        _ => {
                            let cast_m = if desc.dtype == DType::F32 {
                                vals[5]
                            } else {
                                ops.cast(vals[5], desc.dtype)?
                            };
                            let reshaped_m = if desc.shape.len() >= 3 {
                                let mut m_shape = vec![1usize; desc.shape.len()];
                                m_shape[seq_axis] = graph_len;
                                ops.reshape(cast_m, m_shape)?
                            } else {
                                cast_m
                            };
                            let exp_m = ops.expand(reshaped_m, &desc.shape)?;
                            cached_row_mask = Some((desc.shape.clone(), desc.dtype, exp_m));
                            exp_m
                        }
                    };
                    v = ops.mul(v, mask_val)?;
                } else {
                    if effective_drop > 0 {
                        v = ops.slice(v, seq_axis, effective_drop, kept_len)?;
                    }
                    if out_len > kept_len {
                        let mut pads = vec![(0usize, 0usize); desc.shape.len()];
                        pads[seq_axis] = (0, out_len - kept_len);
                        v = ops.pad(v, &pads)?;
                    }
                }
                selected_layers.push(v);
            }
            let packed_hidden = pack_tapped_layers(ops, &selected_layers, spec.taps.pack)?;
            let mut outs = Vec::with_capacity(1 + selected_layers.len());
            outs.push(packed_hidden);
            outs.extend(selected_layers);
            Ok(outs)
        },
    );
    let graph = match graph_res {
        Ok(mut g) => {
            if spec.inputs_whole {
                g.keep_inputs_whole();
            }
            g
        }
        Err(e) => {
            if let Some(em) = encoded_media {
                em.release_all(host);
            }
            return Err(e);
        }
    };
    host.record_llm_stat(LlmStatEvent::GraphRecorded);

    // 4. Bind small input arrays + device-resident vision handles and execute ONCE on device (0 D2H!).
    let mut ids_i32: Vec<i32> = tokens.ids().iter().map(|&id| id as i32).collect();
    let mut pos_i32: Vec<i32> = match tokens.mrope_positions() {
        Some(mr) => mr.to_vec(),
        None => tokens.positions().to_vec(),
    };
    if pad_in_graph && graph_len > valid_len {
        let pad_tok = ids_i32.last().copied().unwrap_or(0);
        ids_i32.resize(graph_len, pad_tok);
        let next_pos_start = pos_i32.last().copied().map_or(0, |p| p + 1);
        for k in 0..(graph_len - valid_len) {
            pos_i32.push(next_pos_start + k as i32);
        }
    }
    let out_rows_i32 = vec![(valid_len - 1) as i32];
    let ord_i32: Vec<i32> = (0..graph_len as i32).collect();

    let mut ephemeral = Vec::new();
    let mut in_handles =
        Vec::with_capacity(base_descs.len() + window_reqs.len() + host_table_reqs.len());
    let prep_res: AuthorResult<()> = (|| {
        for (shape, data) in [
            (vec![graph_len], ids_i32.as_slice()),
            (pos_shape, pos_i32.as_slice()),
            (vec![1], out_rows_i32.as_slice()),
            (vec![graph_len], ord_i32.as_slice()),
        ] {
            let (hid, _, _) = import_i32_vec(host, shape, data)?;
            ephemeral.push(hid);
            in_handles.push(hid);
        }
        let (vql_hid, _, _) = host.create_scalar_i64(graph_len as i64)?;
        ephemeral.push(vql_hid);
        in_handles.push(vql_hid);
        if pad_in_graph {
            let mut mask_bytes = Vec::with_capacity(graph_len * 4);
            for r in 0..graph_len {
                let v: f32 = if r < valid_len { 1.0 } else { 0.0 };
                mask_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let m_ht = HostTensor::from_raw(
                TensorDesc::contiguous(vec![graph_len, 1], DType::F32),
                mask_bytes,
            )?;
            let (m_hid, _, _) = host.import_host_tensor(m_ht)?;
            ephemeral.push(m_hid);
            in_handles.push(m_hid);
        }
        if let Some(ref em) = encoded_media {
            in_handles.push(em.primary_handle);
            let (vg_hid, _, _) = import_i32_vec(host, vec![graph_len], &em.vis_gather_idx)?;
            ephemeral.push(vg_hid);
            in_handles.push(vg_hid);
            let tm_ht = HostTensor::from_raw(
                TensorDesc::contiguous(vec![graph_len, 1], em.act_dtype),
                em.text_mask_bytes.clone(),
            )?;
            let (tm_hid, _, _) = host.import_host_tensor(tm_ht)?;
            ephemeral.push(tm_hid);
            in_handles.push(tm_hid);
            for &dst_layer in &ds_layers_order {
                in_handles.push(em.deepstack[&dst_layer].0);
            }
        }
        for &vid in &graph.inputs[base_descs.len()..] {
            let name = graph
                .values
                .get(vid.index())
                .map(|v| v.name.as_str())
                .unwrap_or("");
            if let Some(rest) = name.strip_prefix("tok_window_") {
                let k: usize = rest
                    .split('_')
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(1);
                let mut win = vec![-1i32; graph_len * k];
                for r in 0..graph_len {
                    for j in 0..k {
                        if r >= j {
                            win[r * k + j] = ids_i32[r - j];
                        }
                    }
                }
                let (whid, _, _) = import_i32_vec(host, vec![graph_len, k], &win)?;
                ephemeral.push(whid);
                in_handles.push(whid);
            } else if let Some(hs) = host_table_reqs.iter().find(|p| p.name == name) {
                let tok_u32: Vec<u32> = ids_i32.iter().map(|&x| x.max(0) as u32).collect();
                let raw = gather_host_table_bytes(
                    host.weight_resolver(),
                    role,
                    &hs.spec,
                    &[],
                    0,
                    &tok_u32,
                    valid_len,
                )?;
                let ht = HostTensor::from_raw(
                    TensorDesc::contiguous(vec![graph_len, hs.spec.cols], hs.spec.dtype),
                    raw,
                )?;
                let (phid, _, _) = host.import_host_tensor(ht)?;
                ephemeral.push(phid);
                in_handles.push(phid);
            } else if let Some(desc) =
                graph.value_desc(vid).filter(|_| name.starts_with(STATE_INPUT))
            {
                // It reads all of its text at once, so no token came before.
                let (zeros, _, _) = host.create_zeros(desc.clone())?;
                ephemeral.push(zeros);
                in_handles.push(zeros);
            } else {
                return Err(AuthorError::InvalidOp {
                    op: "Request::encode_text".into(),
                    detail: format!("unexpected dynamic encode_text input '{name}'"),
                });
            }
        }
        Ok(())
    })();
    if let Err(err) = prep_res {
        for eh in ephemeral {
            host.release_handle(eh);
        }
        if let Some(em) = encoded_media {
            em.release_all(host);
        }
        return Err(err);
    }

    let outs_res = host.run_graph_handles(&graph, &in_handles);
    for eh in ephemeral {
        host.release_handle(eh);
    }
    if let Some(em) = encoded_media {
        em.release_all(host);
    }
        let outs = outs_res?;
        if outs.is_empty() {
            return Err(AuthorError::InvalidOp {
                op: "Request::encode_text".into(),
                detail: "encoder graph produced zero outputs".into(),
            });
        }
        let hids: Vec<u64> = outs.iter().map(|r| r.0).collect();
        (outs, Some((cache_key, hids)))
    };
    let hidden_lin = lineage_for_llm_encoded(&cond_digest, cache_fp.0, weight_ctx, "hidden");
    let hidden = wrap_tensor(outs.remove(0), Some(hidden_lin));
    let layers: Vec<Tensor<'r>> = outs
        .into_iter()
        .enumerate()
        .map(|(idx, rec)| {
            let tag = format!("layer.{idx}");
            let lin = lineage_for_llm_encoded(&cond_digest, cache_fp.0, weight_ctx, &tag);
            wrap_tensor(rec, Some(lin))
        })
        .collect();

    // Build attention mask (`1` for valid kept rows, `0` for padded tail).
    let mut mask_bytes = vec![1u8; kept_len];
    mask_bytes.resize(out_len, 0u8);
    let mask_ht = HostTensor::from_raw(
        TensorDesc::contiguous(vec![1, out_len], DType::U8),
        mask_bytes,
    )?;
    let mask_lin = lineage_for_host_tensor("encoded.mask", &mask_ht, Some(cond_digest.as_slice()));
    let mask_rec = host.import_host_tensor(mask_ht)?;
    let mask = Some(wrap_tensor(mask_rec, Some(mask_lin)));

    // Align metadata (`kinds`, `image_spans`, `image_pad_mask`) to `effective_drop` & `out_len`.
    let mut out_kinds: Vec<TokenKind> = tokens.kinds()[effective_drop..].to_vec();
    out_kinds.resize(out_len, TokenKind::Pad);
    let image_pad_mask: Vec<bool> = out_kinds.iter().map(|&k| k == TokenKind::Vision).collect();
    let has_vision = image_pad_mask.iter().any(|&b| b);
    let image_spans: Vec<ImageSpan> = if has_vision {
        TextMeta::spans_from_image_pad_mask(&image_pad_mask)
    } else {
        Vec::new()
    };

    let meta = TextMeta {
        token_count: out_len,
        effective_prompt: tokens.effective_prompt().to_owned(),
        image_spans,
        kinds: out_kinds,
        image_pad_mask: has_vision.then_some(image_pad_mask),
        reference_digests: spec.reference_digests(),
        conditioning_digest: spec.conditioning_digest(role, "strassen-llm"),
        backend_id: "strassen-llm".to_owned(),
    };

    Ok((
        Encoded {
            hidden,
            layers,
            mask,
            pooled: None,
            meta,
        },
        reusable_commit,
    ))
}

/// Invoke a model-supplied [`HostTableSpec::gather`] function and validate its output byte length
/// (`[token_ids.len(), spec.cols]` of `spec.dtype`).
pub(super) fn gather_host_table_bytes(
    resolver: &dyn crate::author::net::WeightResolver,
    role: &str,
    spec: &HostTableSpec,
    history_ids: &[u32],
    cursor: usize,
    token_ids: &[u32],
    valid_rows: usize,
) -> AuthorResult<Vec<u8>> {
    let raw = (spec.gather)(&HostTableCtx {
        resolver,
        role,
        payload: spec.payload.as_deref(),
        tag: &spec.tag,
        cols: spec.cols,
        dtype: spec.dtype,
        history_ids,
        cursor,
        token_ids,
        valid_rows,
    })?;
    let expected = token_ids
        .len()
        .saturating_mul(spec.cols)
        .saturating_mul(spec.dtype.byte_size());
    if raw.len() != expected {
        return Err(AuthorError::InvalidShape {
            op: "Toks::host_table".into(),
            detail: format!(
                "host table '{}' returned {} bytes, expected {} ({}x{} {:?})",
                spec.tag,
                raw.len(),
                expected,
                token_ids.len(),
                spec.cols,
                spec.dtype
            ),
        });
    }
    Ok(raw)
}

#[inline]
pub(super) fn can_use_device_argmax(opts: &GenerateOptions, rules: Option<Rules<'_>>, host: &dyn RequestHost) -> bool {
    let greedy = match opts.sampling {
        Sampling::Greedy => true,
        Sampling::Sample { temperature, .. } => temperature == 0.0,
    };
    greedy
        && host.supports_device_argmax()
        && rules.is_none()
        && !host.has_logit_filter()
        && (opts.penalties.last_n == 0
            || (opts.penalties.presence == 0.0
                && opts.penalties.frequency == 0.0
                && (opts.penalties.repeat - 1.0).abs() <= f32::EPSILON))
}

pub(super) fn decode_fast_argmax_vec(
    bytes: &[u8],
    expected_rows: usize,
    vocab_len: usize,
) -> AuthorResult<Vec<u32>> {
    let expected_bytes = expected_rows.saturating_mul(4);
    if bytes.len() != expected_bytes {
        return Err(AuthorError::InvalidOp {
            op: "decode_fast_argmax_vec".into(),
            detail: format!(
                "device argmax expected {expected_bytes} bytes ({expected_rows} rows), got {}",
                bytes.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(expected_rows);
    for chunk in bytes.chunks_exact(4) {
        let id = i32::from_le_bytes(chunk.try_into().unwrap());
        if id == -2 {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: "NaN detected in unmasked logits".into(),
            });
        }
        if id == -1 {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: "no finite legal token remains after masking".into(),
            });
        }
        if id < 0 || (id as usize) >= vocab_len {
            return Err(AuthorError::InvalidOp {
                op: "Request::generate".into(),
                detail: format!(
                    "device argmax returned invalid token id {id} for vocab={vocab_len}"
                ),
            });
        }
        out.push(id as u32);
    }
    Ok(out)
}

pub(super) fn pack_i32_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
