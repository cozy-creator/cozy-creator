//! Stateless text-encoder hidden-state extraction (`PrefillOnlyCtx`, `cr-418` / `9abaac008` Q3).
//!
//! Strictly isolated from [`crate::ChatSessionState`]:
//! - Holds ZERO mutable KV cache, GDN recurrence, conv halo, QSA indexer, PLE window, MTP KV, or
//!   chat prefix cache state.
//! - Takes `&QwenLmModel` (read-only shared weights) and a scratch `&StepCtx`.
//! - Uses a dedicated [`TePrefixKey`] namespace structurally distinct from [`crate::ChatPrefixKey`]
//!   so partial-depth / padded text-encoder passes can NEVER publish into or reuse chat state.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{add_in_place, cat, contiguous, copy_into, scatter_rows_in_place, to_dtype};
use strassen::tensor::{DType, Tensor};
use strassen::{Error, Result};

use crate::model::{
    QwenLmModel, hc_head_mix_plain, hc_init_streams, hc_stream_mean, inject_deepstack_hc_in_place,
};
use crate::vision::VisionPrefillInjection;

/// Packing layout for multi-layer extracted hidden states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HiddenStatePacking {
    /// Keep each extracted layer separate in `per_layer_states`; `hidden_states` holds the last.
    Separate,
    /// Concatenate extracted layers along the feature axis `[1, S, num_layers * D]`.
    ConcatLastDim,
    /// Interleave extracted layers per token `[1, S, num_layers * D]` (LTX-2.5 Gemma4 & Ideogram 4.6).
    GemmaInterleaved,
}

/// Text-encoder prefix namespace key (`cr-418` / `9abaac008` Q3 Finding 8).
///
/// Structurally distinct from [`crate::ChatPrefixKey`] so a text-encoder pass can never publish
/// partial-depth or padded state into the chat prefix cache.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TePrefixKey {
    pub model_fingerprint: String,
    pub max_layer: usize,
    pub pad_policy: String,
    pub quant_lane: String,
    pub adapter_id: Option<String>,
    pub extract_spec_tag: String,
}

/// Specification for stateless text-encoder hidden-state extraction via [`PrefillOnlyCtx`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillExtractSpec {
    /// Target layer indices: 0-based `l_out-{idx}` when `hf_hidden_state_index == false`, or
    /// HuggingFace `outputs.hidden_states[idx]` (`0` = embedding, `i + 1` = layer `i`) when `true`.
    pub extract_layers: Vec<usize>,
    /// Interpret `extract_layers` using HuggingFace `hidden_states` indexing (`0 = embed`).
    pub hf_hidden_state_index: bool,
    /// Capture the raw embedding layer output (`hidden_states[0]`) ahead of transformer layers
    /// (used by LTX-2.5 Gemma4 49-layer extraction).
    pub extract_embedding: bool,
    /// Append post-final-RMSNorm (`result_norm`) after `extract_layers` (P-H3-Image, Kandinsky-6, MOSS-Image).
    pub include_final_norm: bool,
    /// Capture the final executed decoder block's raw pre-final-RMSNorm output (Qwen-Image 2.1).
    pub pre_final_norm: bool,
    /// Optional early-exit layer count (`max_layer`); stops execution right after the highest
    /// required layer and skips unneeded upper blocks + `lm_head`.
    pub early_exit_layer: Option<usize>,
    /// Output packing mode across extracted layers.
    pub packing: HiddenStatePacking,
    /// Number of leading system/header tokens to drop after prefill (`drop_idx`).
    pub drop_prefix_tokens: usize,
    /// Desired output tensor dtype (`DType::Bf16` default, `DType::F32` for Fibo-2 unit-RMSNorm).
    pub output_dtype: DType,
}

impl Default for PrefillExtractSpec {
    fn default() -> Self {
        Self {
            extract_layers: Vec::new(),
            hf_hidden_state_index: false,
            extract_embedding: false,
            include_final_norm: true,
            pre_final_norm: false,
            early_exit_layer: None,
            packing: HiddenStatePacking::ConcatLastDim,
            drop_prefix_tokens: 0,
            output_dtype: DType::Bf16,
        }
    }
}

impl PrefillExtractSpec {
    /// Extract specific 0-based decoder layer outputs `l_out-{i}` concatenated along last dim
    /// with automatic early exit after `max(layers) + 1`.
    pub fn layers_concat(layers: Vec<usize>) -> Self {
        let early_exit = layers.iter().copied().max().map(|m| m + 1);
        Self {
            extract_layers: layers,
            hf_hidden_state_index: false,
            extract_embedding: false,
            include_final_norm: false,
            pre_final_norm: false,
            early_exit_layer: early_exit,
            packing: HiddenStatePacking::ConcatLastDim,
            drop_prefix_tokens: 0,
            output_dtype: DType::Bf16,
        }
    }

    /// LTX-2.5 Gemma4 all-layer (`embedding + 0..num_layers`) interleaved extraction (`[1, S, (N+1)*D]`).
    pub fn gemma_all_layers(num_layers: usize) -> Self {
        Self {
            extract_layers: (0..num_layers).collect(),
            hf_hidden_state_index: false,
            extract_embedding: true,
            include_final_norm: false,
            pre_final_norm: false,
            early_exit_layer: Some(num_layers),
            packing: HiddenStatePacking::GemmaInterleaved,
            drop_prefix_tokens: 0,
            output_dtype: DType::Bf16,
        }
    }

    /// Penultimate-layer raw output (`l_out-{num_layers - 2}`).
    pub fn penultimate(num_layers: usize) -> Self {
        let target = num_layers.saturating_sub(2);
        Self::layers_concat(vec![target])
    }

    /// Pre-final-norm last layer output (`l_out-{num_layers - 1}`, Qwen-Image 2.1).
    pub fn last_pre_norm() -> Self {
        Self {
            extract_layers: Vec::new(),
            hf_hidden_state_index: false,
            extract_embedding: false,
            include_final_norm: false,
            pre_final_norm: true,
            early_exit_layer: None,
            packing: HiddenStatePacking::Separate,
            drop_prefix_tokens: 0,
            output_dtype: DType::Bf16,
        }
    }
}

/// Output of [`PrefillOnlyCtx::encode_hidden_states`].
#[derive(Debug, Clone)]
pub struct PrefillOutput {
    /// Primary packed hidden states `[1, S_out, out_dim]`.
    pub hidden_states: Tensor,
    /// Individual extracted `(label, [1, S_out, D])` tensors in requested order.
    pub per_layer_states: Vec<(String, Tensor)>,
    /// Output sequence length after `drop_prefix_tokens`.
    pub seq_len: usize,
    /// Number of transformer layers actually executed (reflects `early_exit_layer`).
    pub effective_layers_executed: usize,
    /// Per-token visual pad mask (`1` for `<|image_pad|>` tokens, `0` for text) after `drop_prefix_tokens`.
    pub image_pad_mask: Vec<u8>,
}

/// Strictly stateless text-encoder prefill executor (`cr-418`).
///
/// By construction holds NO [`crate::ChatSessionState`], NO KV cache, NO GDN recurrent state, and
/// NO chat prefix cache handles — guaranteeing zero cross-contamination between diffusion text
/// encoders and interactive chat sessions.
#[derive(Debug, Default, Clone)]
pub struct PrefillOnlyCtx {
    _sealed: (),
}

impl PrefillOnlyCtx {
    /// Create a stateless [`PrefillOnlyCtx`].
    pub const fn new() -> Self {
        Self { _sealed: () }
    }

    /// Run stateless prefill on read-only `model` weights, returning requested hidden states.
    pub fn encode_hidden_states(
        &self,
        ctx: &StepCtx,
        model: &QwenLmModel,
        token_ids: &[u32],
        vision: Option<&VisionPrefillInjection>,
        spec: &PrefillExtractSpec,
    ) -> Result<PrefillOutput> {
        if token_ids.is_empty() {
            return Err(Error::Config(
                "PrefillOnlyCtx::encode_hidden_states requires at least 1 token".into(),
            ));
        }
        let seq_len = token_ids.len();
        if spec.drop_prefix_tokens >= seq_len {
            return Err(Error::Config(format!(
                "PrefillOnlyCtx drop_prefix_tokens={} >= seq_len={seq_len}",
                spec.drop_prefix_tokens
            )));
        }

        let total_layers = model.layers.len();
        let mut capture = LayerCapture::new(spec, total_layers)?;

        // 1. Embed token IDs into `[1, seq_len, hidden_size]`.
        let mut h = model.embed_tokens_forward(ctx, token_ids)?;
        let hidden_size = model.config.hidden_size;

        // 2. Optional multimodal vision token scatter at `image_pad_indices`.
        let mut full_image_pad_mask = vec![0u8; seq_len];
        if let Some(vis) = vision {
            if vis.image_pad_indices.len() != vis.visual_embeds.dim(0)? {
                return Err(Error::Config(format!(
                    "VisionPrefillInjection: image_pad_indices len {} != visual_embeds rows {}",
                    vis.image_pad_indices.len(),
                    vis.visual_embeds.dim(0)?
                )));
            }
            let vis_cast = if vis.visual_embeds.dtype() == h.dtype() {
                vis.visual_embeds.clone()
            } else {
                to_dtype(ctx, &vis.visual_embeds, h.dtype())?
            };
            let mut h_2d = h.view([seq_len, hidden_size])?;
            scatter_rows_in_place(ctx, &mut h_2d, &vis.image_pad_indices, &vis_cast)?;
            for &pos in &vis.image_pad_indices {
                full_image_pad_mask[pos] = 1;
            }
        }

        capture.record(ctx, 0, &h)?;

        // 3. Run transformer layers `0..needed_layers` strictly on scratch arena (no chat KV!).
        let mut shared_kv_cache: Vec<Option<(Tensor, Tensor)>> = vec![None; total_layers];
        let positions_3d = vision.and_then(|v| v.mrope_positions.as_ref());

        if model.config.has_hyper_connections() {
            let mut res_hc = hc_init_streams(ctx, &h, model.config.hyper_connection_count)?;
            for layer_idx in 0..capture.depth {
                let layer = &model.layers[layer_idx];
                model.forward_layer_prefill_hc_with_lora(
                    ctx,
                    layer,
                    &mut res_hc,
                    token_ids,
                    positions_3d,
                    &mut shared_kv_cache,
                    model.lora.as_deref().filter(|l| !l.is_empty()),
                )?;
                if let Some(vis) = vision
                    && let Some(ds_feat) = vis.deepstack_features.get(layer_idx)
                {
                    inject_deepstack_hc_in_place(ctx, &mut res_hc, &vis.image_pad_indices, ds_feat)?;
                }
                if capture.wants(layer_idx + 1) {
                    let mean = hc_stream_mean(ctx, &res_hc)?;
                    capture.record(ctx, layer_idx + 1, &mean)?;
                }
            }
            return capture.finish(ctx, model, &res_hc, spec, &full_image_pad_mask);
        }

        for layer_idx in 0..capture.depth {
            let layer = &model.layers[layer_idx];
            model.forward_layer_prefill(
                ctx,
                layer,
                &mut h,
                token_ids,
                positions_3d,
                &mut shared_kv_cache,
            )?;

            // Optional Qwen3-VL DeepStack visual residual injection after layers `0..D`.
            if let Some(vis) = vision
                && let Some(ds_feat) = vis.deepstack_features.get(layer_idx)
            {
                let ds_cast = if ds_feat.dtype() == h.dtype() {
                    ds_feat.clone()
                } else {
                    to_dtype(ctx, ds_feat, h.dtype())?
                };
                let zero_buf = ctx.from_host_f32(
                    &vec![0.0_f32; seq_len * hidden_size],
                    [seq_len, hidden_size],
                )?;
                let mut delta = if h.dtype() == DType::F32 {
                    zero_buf
                } else {
                    to_dtype(ctx, &zero_buf, h.dtype())?
                };
                scatter_rows_in_place(ctx, &mut delta, &vis.image_pad_indices, &ds_cast)?;
                let delta_3d = delta.view([1, seq_len, hidden_size])?;
                add_in_place(ctx, &mut h, &delta_3d)?;
            }

            capture.record(ctx, layer_idx + 1, &h)?;
        }

        capture.finish(ctx, model, &h, spec, &full_image_pad_mask)
    }
}

/// State indices use HF numbering internally. Zero denotes the embedding and the
/// output of block i is stored at i + 1. Only requested snapshots occupy scratch.
pub(crate) struct LayerCapture {
    pub(crate) depth: usize,
    indices: Vec<usize>,
    states: BTreeMap<usize, Tensor>,
}

impl LayerCapture {
    pub(crate) fn new(spec: &PrefillExtractSpec, total: usize) -> Result<Self> {
        let mut indices = Vec::with_capacity(spec.extract_layers.len() + 2);
        if spec.extract_embedding
            && !(spec.hf_hidden_state_index && spec.extract_layers.contains(&0))
        {
            indices.push(0);
        }
        for &idx in &spec.extract_layers {
            let hf = if spec.hf_hidden_state_index {
                idx
            } else {
                idx.checked_add(1)
                    .ok_or_else(|| Error::Config("layer index overflow".into()))?
            };
            if hf > total || indices.contains(&hf) {
                return Err(Error::Config(format!(
                    "invalid or duplicate layer index {idx}"
                )));
            }
            if spec.early_exit_layer.is_some_and(|cap| hf > cap) {
                return Err(Error::Config(format!(
                    "requested layer {idx} exceeds early_exit_layer={:?}",
                    spec.early_exit_layer
                )));
            }
            indices.push(hf);
        }
        // LastPreNorm and FinalNorm always refer to the actual model depth.
        if spec.pre_final_norm && !indices.contains(&total) {
            indices.push(total);
        }
        if indices.is_empty() && !spec.include_final_norm {
            indices.push(spec.early_exit_layer.unwrap_or(total).min(total));
        }
        let depth = if spec.include_final_norm {
            total
        } else {
            indices.iter().copied().max().unwrap_or(0)
        };
        Ok(Self {
            depth,
            indices,
            states: BTreeMap::new(),
        })
    }

    pub(crate) fn output_count(&self, spec: &PrefillExtractSpec) -> usize {
        self.indices.len() + usize::from(spec.include_final_norm)
    }

    pub(crate) fn wants(&self, depth: usize) -> bool {
        self.indices.contains(&depth)
    }

    pub(crate) fn record(&mut self, ctx: &StepCtx, depth: usize, h: &Tensor) -> Result<()> {
        if self.indices.contains(&depth) {
            // Residual adds mutate h. contiguous(h) can be a zero-copy view.
            let mut snapshot = ctx.alloc_like(h)?;
            copy_into(ctx, h, &mut snapshot)?;
            self.states.insert(depth, snapshot);
        }
        Ok(())
    }

    /// All-layer compatibility API returns snapshots in ascending block order.
    pub(crate) fn into_layers(self) -> Vec<Tensor> {
        self.states.into_values().collect()
    }

    pub(crate) fn finish(
        self,
        ctx: &StepCtx,
        model: &QwenLmModel,
        h: &Tensor,
        spec: &PrefillExtractSpec,
        full_image_pad_mask: &[u8],
    ) -> Result<PrefillOutput> {
        let seq_len = full_image_pad_mask.len();
        let needed_layers = self.depth;
        let mut captured = Vec::with_capacity(self.indices.len() + 1);
        for i in self.indices {
            let label = if i == 0 {
                "embedding".into()
            } else {
                format!("l_out-{}", i - 1)
            };
            let state = self
                .states
                .get(&i)
                .ok_or_else(|| Error::Config(format!("missing {label}")))?;
            captured.push((label, state.clone()));
        }
        if spec.include_final_norm {
            let normed = if model.config.has_hyper_connections() {
                if let Some(ref ohc) = model.output_hc
                    && h.ndim() == 3
                    && h.dim(0)? == seq_len
                    && h.dim(1)? == model.config.hyper_connection_count
                {
                    hc_head_mix_plain(
                        ctx,
                        h,
                        ohc,
                        model.config.rms_norm_eps,
                        model.config.zero_centered_rmsnorm,
                    )?
                } else {
                    h.clone()
                }
            } else {
                crate::model::rms_norm_match_weight_dtype(ctx, &model.final_norm, h)?
            };
            captured.push(("result_norm".into(), normed));
        }

        // 5. Slice off `drop_prefix_tokens` and convert to requested `output_dtype`.
        let out_seq_len = seq_len - spec.drop_prefix_tokens;
        let mut per_layer_states = Vec::with_capacity(captured.len());
        for (label, tensor) in captured {
            let sliced = if spec.drop_prefix_tokens > 0 {
                contiguous(
                    ctx,
                    &tensor.narrow(1, spec.drop_prefix_tokens, out_seq_len)?,
                )?
            } else {
                tensor
            };
            let cast = if sliced.dtype() == spec.output_dtype {
                sliced
            } else {
                to_dtype(ctx, &sliced, spec.output_dtype)?
            };
            per_layer_states.push((label, cast));
        }

        // 6. Pack extracted layers into `hidden_states`.
        let hidden_states = pack_hidden_states(ctx, &per_layer_states, spec.packing)?;

        let image_pad_mask = full_image_pad_mask[spec.drop_prefix_tokens..].to_vec();
        Ok(PrefillOutput {
            hidden_states,
            per_layer_states,
            seq_len: out_seq_len,
            effective_layers_executed: needed_layers,
            image_pad_mask,
        })
    }
}

/// Pack extracted per-layer hidden states `[1, S, D]` according to [`HiddenStatePacking`]:
/// - [`HiddenStatePacking::Separate`]: returns the last layer `[1, S, D]`.
/// - [`HiddenStatePacking::ConcatLastDim`]: `[1, S, L * D]` with layout `(t, l, d)`
///   (`out[t * (L * D) + l * D + d] = layer[l][t * D + d]`).
/// - [`HiddenStatePacking::GemmaInterleaved`]: `[1, S, D * L]` with layout `(t, d, l)`
///   (`out[t * (D * L) + d * L + l] = layer[l][t * D + d]`), matching `cozy-llama`'s
///   `pack_gemma_hidden_states_raw` and Diffusers LTX-2.5 / Ideogram 4.6 bit-for-bit!
pub(crate) fn pack_hidden_states(
    ctx: &StepCtx,
    per_layer_states: &[(String, Tensor)],
    packing: HiddenStatePacking,
) -> Result<Tensor> {
    if per_layer_states.is_empty() {
        return Err(Error::Config("no hidden states captured".into()));
    }
    match packing {
        HiddenStatePacking::Separate => Ok(per_layer_states
            .last()
            .expect("non-empty captured states")
            .1
            .clone()),
        HiddenStatePacking::ConcatLastDim => {
            if per_layer_states.len() == 1 {
                Ok(per_layer_states[0].1.clone())
            } else {
                let refs: Vec<&Tensor> = per_layer_states.iter().map(|(_, t)| t).collect();
                cat(ctx, &refs, 2)
            }
        }
        HiddenStatePacking::GemmaInterleaved => {
            let num_layers = per_layer_states.len();
            if num_layers == 1 {
                return Ok(per_layer_states[0].1.clone());
            }
            let seq_len = per_layer_states[0].1.dim(1)?;
            let hidden_dim = per_layer_states[0].1.dim(2)?;
            let refs: Vec<&Tensor> = per_layer_states.iter().map(|(_, t)| t).collect();
            // `[1, S, L * D]` -> `[1, S, L, D]` -> transpose(2, 3) -> `[1, S, D, L]` -> `[1, S, D * L]`
            let stacked = cat(ctx, &refs, 2)?;
            let as_4d = stacked.view([1, seq_len, num_layers, hidden_dim])?;
            let interleaved_4d = contiguous(ctx, &as_4d.transpose(2, 3)?)?;
            interleaved_4d.view([1, seq_len, hidden_dim * num_layers])
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::engine::Engine;
    use strassen::weights::WeightLoader;
    use strassen::{QuantLane, SmArch};

    use super::*;
    use crate::config::{QwenArch, QwenLmConfig};

    fn tiny_qwen3() -> (Arc<Engine>, QwenLmModel) {
        let engine = Engine::cpu(SmArch::Sm120);
        let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen3);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17);
        let model = loader
            .pinned_group("qwen3_prefill_test", |g| QwenLmModel::load(cfg, g))
            .unwrap()
            .into_inner();
        (engine, model)
    }

    #[test]
    fn c2_sparse_capture_retains_only_requested_blocks() {
        let (engine, model) = tiny_qwen3();
        let ctx = StepCtx::with_engine(engine, 4 * 1024 * 1024).unwrap();
        let spec = PrefillExtractSpec::layers_concat(vec![2, 0]);
        let mut capture = LayerCapture::new(&spec, model.layers.len()).unwrap();
        crate::cuda_decode::prefill_selected_cuda(
            &ctx,
            &model,
            &crate::GgmlWeightBank::new(),
            &[2, 5, 1],
            &mut capture,
        )
        .unwrap();
        assert_eq!(capture.states.keys().copied().collect::<Vec<_>>(), [1, 3]);
    }

    #[test]
    fn prefill_preserves_exact_requested_layer_ordering() {
        let (engine, model) = tiny_qwen3();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let te = PrefillOnlyCtx::new();
        let tokens = [3u32, 8, 11, 4];
        let d = model.config.hidden_size;

        let asc = te
            .encode_hidden_states(&ctx, &model, &tokens, None, &PrefillExtractSpec::layers_concat(vec![0, 2]))
            .unwrap();
        let desc = te
            .encode_hidden_states(&ctx, &model, &tokens, None, &PrefillExtractSpec::layers_concat(vec![2, 0]))
            .unwrap();

        assert_eq!(asc.per_layer_states[0].0, "l_out-0");
        assert_eq!(asc.per_layer_states[1].0, "l_out-2");
        assert_eq!(desc.per_layer_states[0].0, "l_out-2");
        assert_eq!(desc.per_layer_states[1].0, "l_out-0");

        let asc_v = ctx.to_host_f32(&asc.hidden_states).unwrap();
        let desc_v = ctx.to_host_f32(&desc.hidden_states).unwrap();
        for tok in 0..tokens.len() {
            let a0 = &asc_v[tok * 2 * d..tok * 2 * d + d];
            let a1 = &asc_v[tok * 2 * d + d..(tok + 1) * 2 * d];
            let d0 = &desc_v[tok * 2 * d..tok * 2 * d + d];
            let d1 = &desc_v[tok * 2 * d + d..(tok + 1) * 2 * d];
            assert_eq!(a0, d1, "token {tok}: asc[0] (l_out-0) must equal desc[1]");
            assert_eq!(a1, d0, "token {tok}: asc[1] (l_out-2) must equal desc[0]");
        }
    }

    #[test]
    fn gemma_interleaved_packing_matches_upstream_element_for_element() {
        let engine = Engine::cpu(SmArch::Sm120);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 1024 * 1024).unwrap();
        let s = 2usize;
        let d = 3usize;
        // 3 distinct layers of shape [1, S=2, D=3] with unmistakable values `100*l + 10*t + dim`.
        let mut layers = Vec::new();
        let mut raw_layers: Vec<Vec<f32>> = Vec::new();
        for l in 0..3usize {
            let mut vals = Vec::with_capacity(s * d);
            for t in 0..s {
                for dim in 0..d {
                    vals.push((l * 100 + t * 10 + dim) as f32);
                }
            }
            let tensor = ctx.from_host_f32(&vals, [1, s, d]).unwrap();
            layers.push((format!("l_out-{l}"), tensor));
            raw_layers.push(vals);
        }

        let concat = pack_hidden_states(&ctx, &layers, HiddenStatePacking::ConcatLastDim).unwrap();
        let inter = pack_hidden_states(&ctx, &layers, HiddenStatePacking::GemmaInterleaved).unwrap();
        assert_eq!(concat.shape(), &[1, s, 3 * d]);
        assert_eq!(inter.shape(), &[1, s, 3 * d]);

        let concat_v = ctx.to_host_f32(&concat).unwrap();
        let inter_v = ctx.to_host_f32(&inter).unwrap();
        assert_ne!(concat_v, inter_v, "GemmaInterleaved must interleave by (d, l), not concat (l, d)");

        // Reference formula matching `crates/llm/src/engine.rs::pack_gemma_hidden_states_raw`:
        // `out[t * (D * L) + d * L + l] = layer[l][t * D + d]`.
        let l_cnt = 3usize;
        for t in 0..s {
            for dim in 0..d {
                for l in 0..l_cnt {
                    let expected = raw_layers[l][t * d + dim];
                    let got = inter_v[t * (d * l_cnt) + dim * l_cnt + l];
                    assert_eq!(
                        got, expected,
                        "mismatch at (t={t}, d={dim}, l={l}): got {got}, expected {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn mixed_layers_plus_final_norm_appends_result_norm_last() {
        let (engine, model) = tiny_qwen3();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let te = PrefillOnlyCtx::new();
        let tokens = [1u32, 2, 3];
        let spec = PrefillExtractSpec {
            extract_layers: vec![0, 1],
            include_final_norm: true,
            output_dtype: DType::F32,
            ..PrefillExtractSpec::default()
        };
        let out = te.encode_hidden_states(&ctx, &model, &tokens, None, &spec).unwrap();
        let labels: Vec<&str> = out.per_layer_states.iter().map(|(l, _)| l.as_str()).collect();
        assert_eq!(labels, vec!["l_out-0", "l_out-1", "result_norm"]);
        assert_eq!(out.hidden_states.shape(), &[1, 3, 3 * model.config.hidden_size]);
        assert_eq!(out.hidden_states.dtype(), DType::F32);
    }
}
