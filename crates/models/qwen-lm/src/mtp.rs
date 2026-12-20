//! Multi-Token Prediction (MTP) Speculative Decoding Runtime (`cr-401`, `cr-417`, `cr-421`).
//!
//! Strictly `#![forbid(unsafe_code)]`:
//! - [`MtpWeights`]: Detects and loads real `mtp.*` / `nextn.*` checkpoint weights (`mtp.fc.weight`,
//!   `mtp.pre_fc_norm_embedding.weight`, `mtp.pre_fc_norm_hidden.weight`, `mtp.norm.weight`, and
//!   optional `mtp.layers.0.*` refinement MLP) from a [`GgmlWeightBank`] (gracefully returning
//!   `Ok(None)` when a checkpoint has no MTP head).
//! - [`MtpSpeculativeDecoder`]: Drives single-pass `M = k + 1` speculative verification (`k = 1..=3`)
//!   against [`QwenDecodeSession::step_mtp_single_pass_verify`], backed by `cr-417` atomic
//!   [`crate::DecodeStateMachine`] rollback (`GdnRecurrentSnapshot` + KV + QSA + PLE + grammar +
//!   EOS safety) and automatically disabled under [`MemoryRegime::StreamedExperts`] per `cr-421`
//!   second-pass review ("without forcing MTP on where streamed-expert union routing loses").

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{
    GgmlType, bmm_nt_f32, cat, ggml_get_rows, ggml_mmvq_into, ggml_quantize_q8_1,
    ggml_rms_norm_q8_1_into, has_ggml_ops, scale_in_place, swiglu_split, to_dtype,
};
use strassen::tensor::{DType, Tensor};
use strassen::{Error, Result};

use crate::cuda_decode::{
    DecodeGraphStats, GgmlWeightBank, MtpSinglePassStep, Prediction, QwenDecodeSession,
};
use crate::kv_cache::KvDType;
use crate::model::{QwenLmModel, linear_forward_match_weight_dtype, rms_norm_match_weight_dtype};
use crate::moe_stream::MemoryRegime;
use crate::state_machine::{DecodeStepMode, GrammarState, SamplingParams, sample_canonical};

/// Maximum supported MTP speculative draft horizon (`k in 1..=3`, verify batch `M = k + 1 <= 4`).
pub const MAX_MTP_DRAFT_STEPS: usize = 3;

/// Explicit reason why MTP speculative decoding is inactive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MtpDisableReason {
    /// Caller requested `draft_steps == 0` (undrafted baseline).
    RequestedZeroSteps,
    /// Automatically disabled under [`MemoryRegime::StreamedExperts`] (`cr-421`: union routing
    /// over speculative drafts loses under PCIe expert streaming bandwidth).
    DisabledForStreamedExperts,
    /// Checkpoint contains no `mtp.*` / `nextn.*` projection tensors.
    NoMtpWeightsInCheckpoint,
}

/// Optional single-layer MLP refinement inside checkpoints carrying `mtp.layers.0.mlp.*`.
#[derive(Debug, Clone)]
pub struct MtpRefinementBlock {
    pub norm_weight: Option<Tensor>,
    pub gate_key: String,
    pub up_key: String,
    pub down_key: String,
    pub gate_plain: Option<Tensor>,
    pub up_plain: Option<Tensor>,
    pub down_plain: Option<Tensor>,
    pub inter_dim: usize,
}

/// Loaded real MTP projection head weights (`mtp.fc`, `enorm`, `hnorm`, optional `norm` & MLP).
#[derive(Debug, Clone)]
pub struct MtpWeights {
    pub hidden_size: usize,
    pub rms_norm_eps: f32,
    pub zero_centered_rmsnorm: bool,
    /// Canonical key in [`GgmlWeightBank`] for the `[d, 2*d]` projection matrix (`mtp.fc.weight`).
    pub fc_key: String,
    /// Plain fallback weight `[d, 2*d]` when `mtp.fc.weight` is stored as `F32`/`Fp16`/`Bf16`.
    pub fc_plain: Option<Tensor>,
    /// True when `mtp.fc.weight` is GGML-quantized in `GgmlWeightBank` (executes via `ggml_mmvq`).
    pub fc_is_ggml: bool,
    pub pre_fc_norm_embedding: Option<Tensor>,
    pub pre_fc_norm_hidden: Option<Tensor>,
    pub post_norm: Option<Tensor>,
    pub refinement_block: Option<MtpRefinementBlock>,
    pub loaded_keys: Vec<String>,
}

impl MtpWeights {
    /// Inspect `bank` for canonical `mtp.*` / `nextn.*` tensors and load them into [`MtpWeights`].
    ///
    /// Gracefully returns `Ok(None)` when the checkpoint does not contain an MTP head.
    pub fn try_load_from_bank(
        model: &QwenLmModel,
        bank: &GgmlWeightBank,
    ) -> Result<Option<Self>> {
        Self::try_load_from_banks(model, bank, None)
    }

    /// Inspect `target_bank` (and optional separate `--mtp-only` `draft_bank`) for canonical
    /// `mtp.*` / `nextn.*` tensors and load them into [`MtpWeights`].
    pub fn try_load_from_banks(
        model: &QwenLmModel,
        target_bank: &GgmlWeightBank,
        draft_bank: Option<&GgmlWeightBank>,
    ) -> Result<Option<Self>> {
        let d = model.config.hidden_size;
        let carry_dim = model.config.mtp_carry_dim();
        let eps = model.config.rms_norm_eps;
        let zero_center = model.config.zero_centered_rmsnorm;

        let source_bank = draft_bank.unwrap_or(target_bank);
        let has_any_mtp_key = source_bank
            .keys()
            .any(|k| k.split('.').any(|seg| matches!(seg, "mtp" | "nextn")));
        if !has_any_mtp_key {
            return Ok(None);
        }

        let trained = crate::cuda_decode::nextn::supported(&model.config);
        let suffix = format!("model.layers.{}.nextn", model.config.num_hidden_layers);
        let loaded_nextn = if trained {
            Some(crate::cuda_decode::nextn::NextnBlock::load_from_banks(
                model,
                target_bank,
                draft_bank,
            )?)
        } else {
            None
        };
        let lookup_bank = loaded_nextn
            .as_ref()
            .map(|h| &h.bank)
            .or(draft_bank)
            .unwrap_or(target_bank);
        let fc = format!("{suffix}.eh_proj.weight");
        let fc_candidates = [
            "nextn.eh_proj.weight",
            fc.as_str(),
            "mtp.fc.weight",
            "mtp.layers.0.fc.weight",
            "mtp.eh_proj.weight",
        ];
        let mut found_fc: Option<(String, Option<Tensor>, bool)> = None;
        let mut loaded_keys = Vec::new();

        for cand in fc_candidates {
            if lookup_bank.get_ggml_matrix(cand, d, 2 * d)?.is_some() {
                found_fc = Some((cand.to_string(), None, true));
                loaded_keys.push(cand.to_string());
                break;
            }
            if let Some(t) = lookup_bank.get_plain_matrix(cand, d, 2 * d)? {
                found_fc = Some((cand.to_string(), Some(t.clone()), false));
                loaded_keys.push(cand.to_string());
                break;
            }
        }

        let Some((fc_key, fc_plain, fc_is_ggml)) = found_fc else {
            return Ok(None);
        };

        let load_norm = |keys: &[&str], expected_len: usize, loaded: &mut Vec<String>| -> Option<Tensor> {
            for &k in keys {
                if let Some(entry) = lookup_bank.get(k)
                    && entry.tensor.numel() == expected_len
                {
                    loaded.push(k.to_string());
                    return Some(entry.tensor.clone());
                }
            }
            None
        };

        let pre_fc_norm_embedding = load_norm(
            &[
                "nextn.enorm.weight",
                &format!("{suffix}.enorm.weight"),
                "mtp.pre_fc_norm_embedding.weight",
                "mtp.enorm.weight",
                "mtp.layers.0.enorm.weight",
            ],
            d,
            &mut loaded_keys,
        );
        let pre_fc_norm_hidden = load_norm(
            &[
                "nextn.hnorm.weight",
                &format!("{suffix}.hnorm.weight"),
                "mtp.pre_fc_norm_hidden.weight",
                "mtp.hnorm.weight",
                "mtp.layers.0.hnorm.weight",
            ],
            carry_dim,
            &mut loaded_keys,
        );
        let post_norm = load_norm(
            &[
                "nextn.hc_head_norm.weight",
                "nextn.shared_head_norm.weight",
                "mtp.norm.weight",
                "mtp.shared_head.norm.weight",
                "mtp.layers.0.shared_head.norm.weight",
            ],
            carry_dim,
            &mut loaded_keys,
        );

        let refinement_block = Self::try_load_refinement_block(lookup_bank, d, &mut loaded_keys)?;

        Ok(Some(Self {
            hidden_size: d,
            rms_norm_eps: eps,
            zero_centered_rmsnorm: zero_center,
            fc_key,
            fc_plain,
            fc_is_ggml,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            post_norm,
            refinement_block,
            loaded_keys,
        }))
    }

    fn try_load_refinement_block(
        bank: &GgmlWeightBank,
        d: usize,
        loaded_keys: &mut Vec<String>,
    ) -> Result<Option<MtpRefinementBlock>> {
        let gate_key = "mtp.layers.0.mlp.gate_proj.weight";
        let up_key = "mtp.layers.0.mlp.up_proj.weight";
        let down_key = "mtp.layers.0.mlp.down_proj.weight";
        let (Some(g_ent), Some(u_ent), Some(d_ent)) =
            (bank.get(gate_key), bank.get(up_key), bank.get(down_key))
        else {
            return Ok(None);
        };
        if g_ent.logical_shape.len() != 2
            || u_ent.logical_shape != g_ent.logical_shape
            || g_ent.logical_shape[1] != d
            || d_ent.logical_shape != [d, g_ent.logical_shape[0]]
        {
            return Ok(None);
        }
        let inter_dim = g_ent.logical_shape[0];
        let gate_plain = bank.get_plain_matrix(gate_key, inter_dim, d)?.cloned();
        let up_plain = bank.get_plain_matrix(up_key, inter_dim, d)?.cloned();
        let down_plain = bank.get_plain_matrix(down_key, d, inter_dim)?.cloned();

        let norm_weight = if let Some(n_ent) = bank
            .get("mtp.layers.0.post_attention_layernorm.weight")
            .or_else(|| bank.get("mtp.layers.0.input_layernorm.weight"))
            && n_ent.tensor.numel() == d
        {
            loaded_keys.push(n_ent.key.clone());
            Some(n_ent.tensor.clone())
        } else {
            None
        };

        loaded_keys.push(gate_key.to_string());
        loaded_keys.push(up_key.to_string());
        loaded_keys.push(down_key.to_string());
        Ok(Some(MtpRefinementBlock {
            norm_weight,
            gate_key: gate_key.to_string(),
            up_key: up_key.to_string(),
            down_key: down_key.to_string(),
            gate_plain,
            up_plain,
            down_plain,
            inter_dim,
        }))
    }

    /// Construct plain-tensor [`MtpWeights`] directly (convenient for unit tests & `.safetensors`).
    pub fn from_plain_tensors(
        fc_weight: Tensor,
        pre_fc_norm_embedding: Option<Tensor>,
        pre_fc_norm_hidden: Option<Tensor>,
        post_norm: Option<Tensor>,
        eps: f32,
        zero_center: bool,
    ) -> Result<Self> {
        let d = fc_weight.dim(0)?;
        let in_f = fc_weight.dim(1)?;
        if in_f != 2 * d {
            return Err(Error::Config(format!(
                "MtpWeights::from_plain_tensors expects fc shape [d, 2*d], got [{d}, {in_f}]"
            )));
        }
        let mut loaded_keys = vec!["mtp.fc.weight".to_string()];
        if pre_fc_norm_embedding.is_some() {
            loaded_keys.push("mtp.pre_fc_norm_embedding.weight".to_string());
        }
        if pre_fc_norm_hidden.is_some() {
            loaded_keys.push("mtp.pre_fc_norm_hidden.weight".to_string());
        }
        if post_norm.is_some() {
            loaded_keys.push("mtp.norm.weight".to_string());
        }
        Ok(Self {
            hidden_size: d,
            rms_norm_eps: eps,
            zero_centered_rmsnorm: zero_center,
            fc_key: "mtp.fc.weight".to_string(),
            fc_plain: Some(fc_weight),
            fc_is_ggml: false,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            post_norm,
            refinement_block: None,
            loaded_keys,
        })
    }

    /// Auto-regressively draft `k` speculative tokens `[d_1, ..., d_k]` conditioned on
    /// `(pending_h, anchor_token)` using the loaded `mtp.*` projection head and `model`'s
    /// embeddings & `lm_head` (executing quantized GGML `mmvq`/`get_rows` on CUDA when available!).
    pub fn predict_drafts(
        &self,
        ctx: &StepCtx,
        model: &QwenLmModel,
        bank: Option<&GgmlWeightBank>,
        pending_h: &[f32],
        anchor_token: u32,
        k: usize,
    ) -> Result<Vec<u32>> {
        if k == 0 || model.config.vocab_size == 0 {
            return Ok(Vec::new());
        }
        if crate::cuda_decode::nextn::supported(&model.config) {
            return Err(Error::Unsupported("NextN requires session draft KV/indexer state".into()));
        }
        let d = self.hidden_size;
        let vocab = model.config.vocab_size;
        let use_cuda_ggml = ctx.engine().is_cuda() && has_ggml_ops(ctx);

        ctx.scope(|s| {
            if pending_h.len() != d {
                return Err(Error::Config(format!("draft carry width {} != {d}", pending_h.len())));
            }
            let mut carry_t = s.from_host_f32(pending_h, [1, d])?;

            let mut cur_tok = anchor_token;
            let mut drafts = Vec::with_capacity(k);

            for _ in 0..k {
                // 1. Gather embedding `[1, d]` in F32 (GGML quantized on CUDA or plain fallback).
                let emb_f32 = if use_cuda_ggml
                    && let Some(b) = bank
                    && let Some((emb_u8, emb_type, _)) =
                        b.get_ggml_matrix("model.embed_tokens.weight", vocab, d)?
                {
                    let ids = s.from_host_i32(&[cur_tok as i32], [1])?;
                    let mut out = s.alloc([1, d], DType::F32)?;
                    ggml_get_rows(s, emb_u8, emb_type, &ids, &mut out, d)?;
                    if model.config.scale_embeddings {
                        scale_in_place(s, &mut out, (d as f32).sqrt())?;
                    }
                    out
                } else {
                    let e = model.embed_tokens_forward(s, &[cur_tok])?;
                    to_dtype(s, &e, DType::F32)?.view([1, d])?
                };

                // 2. Apply `enorm` & `hnorm`, concatenate `[enorm(emb), hnorm(carry)]` -> `[1, 2*d]`.
                let e_norm = if let Some(ref w) = self.pre_fc_norm_embedding {
                    rms_norm_tensor_f32(
                        s,
                        &emb_f32,
                        Some(w),
                        self.rms_norm_eps,
                        self.zero_centered_rmsnorm,
                    )?
                } else {
                    emb_f32
                };
                let h_norm = if let Some(ref w) = self.pre_fc_norm_hidden {
                    rms_norm_tensor_f32(
                        s,
                        &carry_t,
                        Some(w),
                        self.rms_norm_eps,
                        self.zero_centered_rmsnorm,
                    )?
                } else {
                    carry_t.clone()
                };
                let concat = cat(s, &[&e_norm, &h_norm], 1)?;

                // 3. Project `mtp.fc` (`[1, 2*d] -> [1, d]`).
                let mut proj = self.project_linear_f32(
                    s,
                    bank,
                    &self.fc_key,
                    self.fc_plain.as_ref(),
                    &concat,
                    d,
                    2 * d,
                )?;

                // 4. Optional `mtp.layers.0.mlp` refinement residual.
                if let Some(ref blk) = self.refinement_block {
                    let x_in = if let Some(ref w) = blk.norm_weight {
                        rms_norm_tensor_f32(
                            s,
                            &proj,
                            Some(w),
                            self.rms_norm_eps,
                            self.zero_centered_rmsnorm,
                        )?
                    } else {
                        proj.clone()
                    };
                    let g = self.project_linear_f32(
                        s,
                        bank,
                        &blk.gate_key,
                        blk.gate_plain.as_ref(),
                        &x_in,
                        blk.inter_dim,
                        d,
                    )?;
                    let u = self.project_linear_f32(
                        s,
                        bank,
                        &blk.up_key,
                        blk.up_plain.as_ref(),
                        &x_in,
                        blk.inter_dim,
                        d,
                    )?;
                    let act = swiglu_split(s, &g, &u)?;
                    let down = self.project_linear_f32(
                        s,
                        bank,
                        &blk.down_key,
                        blk.down_plain.as_ref(),
                        &act,
                        d,
                        blk.inter_dim,
                    )?;
                    strassen::nn::add_in_place(s, &mut proj, &down)?;
                }

                // 5. Final MTP norm -> `lm_head` -> greedy draft token!
                let out_norm = if let Some(ref pw) = self.post_norm {
                    rms_norm_tensor_f32(
                        s,
                        &proj,
                        Some(pw),
                        self.rms_norm_eps,
                        self.zero_centered_rmsnorm,
                    )?
                } else {
                    to_dtype(
                        s,
                        &rms_norm_match_weight_dtype(s, &model.final_norm, &proj)?,
                        DType::F32,
                    )?
                };
                let logits_t = Self::project_lm_head_f32(s, model, bank, &out_norm)?;
                let logits = s.to_host_f32(&logits_t)?;
                let next_tok = argmax_slice(&logits, vocab);
                drafts.push(next_tok);
                carry_t = proj;
                cur_tok = next_tok;
            }
            Ok(drafts)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn project_linear_f32(
        &self,
        ctx: &StepCtx,
        bank: Option<&GgmlWeightBank>,
        key: &str,
        plain: Option<&Tensor>,
        x_f32: &Tensor,
        out_features: usize,
        in_features: usize,
    ) -> Result<Tensor> {
        if ctx.engine().is_cuda()
            && has_ggml_ops(ctx)
            && let Some(b) = bank
            && let Some((w_u8, w_type, _)) = b.get_ggml_matrix(key, out_features, in_features)?
        {
            let x_q8 = ggml_quantize_q8_1(ctx, x_f32)?;
            let mut dst = ctx.alloc([1, out_features], DType::F32)?;
            ggml_mmvq_into(
                ctx,
                w_u8,
                w_type,
                &x_q8,
                &mut dst,
                out_features,
                in_features,
                1,
                None,
            )?;
            return Ok(dst);
        }
        if let Some(w_t) = plain {
            let w_f32 = if w_t.dtype() == DType::F32 {
                w_t.clone()
            } else {
                to_dtype(ctx, w_t, DType::F32)?
            };
            return bmm_nt_f32(ctx, x_f32, &w_f32);
        }
        if let Some(b) = bank
            && let Some(w_plain) = b.get_plain_matrix(key, out_features, in_features)?
        {
            let w_f32 = if w_plain.dtype() == DType::F32 {
                w_plain.clone()
            } else {
                to_dtype(ctx, w_plain, DType::F32)?
            };
            return bmm_nt_f32(ctx, x_f32, &w_f32);
        }
        Err(Error::Weights(format!(
            "MtpWeights: unable to execute projection {key:?} [{out_features}, {in_features}]"
        )))
    }

    fn project_lm_head_f32(
        ctx: &StepCtx,
        model: &QwenLmModel,
        bank: Option<&GgmlWeightBank>,
        h_norm_f32: &Tensor,
    ) -> Result<Tensor> {
        let d = model.config.hidden_size;
        let vocab = model.config.vocab_size;
        let use_cuda_ggml = ctx.engine().is_cuda() && has_ggml_ops(ctx);
        if use_cuda_ggml && let Some(b) = bank {
            let ggml_lm = b
                .get_ggml_matrix("lm_head.weight", vocab, d)?
                .or(b.get_ggml_matrix("model.embed_tokens.weight", vocab, d)?);
            if let Some((w_u8, w_type, _)) = ggml_lm {
                let x_q8 = ggml_quantize_q8_1(ctx, h_norm_f32)?;
                let mut dst = ctx.alloc([1, vocab], DType::F32)?;
                ggml_mmvq_into(ctx, w_u8, w_type, &x_q8, &mut dst, vocab, d, 1, None)?;
                return Ok(dst);
            }
        }
        if let Some(ref lm_head) = model.lm_head {
            let y = linear_forward_match_weight_dtype(ctx, lm_head, h_norm_f32)?;
            return if y.dtype() == DType::F32 {
                Ok(y)
            } else {
                to_dtype(ctx, &y, DType::F32)
            };
        }
        let emb_f32 = if model.embed_tokens.dtype == DType::F32 {
            model.embed_tokens.as_tensor().clone()
        } else {
            to_dtype(ctx, model.embed_tokens.as_tensor(), DType::F32)?
        };
        bmm_nt_f32(ctx, h_norm_f32, &emb_f32)
    }
}

/// Cumulative telemetry for [`MtpSpeculativeDecoder`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpStats {
    pub total_steps: usize,
    pub total_drafts_proposed: usize,
    pub total_drafts_accepted: usize,
    pub total_drafts_rejected: usize,
    pub total_committed_tokens: usize,
    pub rollbacks: usize,
}

impl MtpStats {
    /// Speculative draft acceptance ratio in `[0.0, 1.0]` (`0.0` if no drafts proposed).
    pub fn accept_rate(&self) -> f64 {
        if self.total_drafts_proposed == 0 {
            0.0
        } else {
            (self.total_drafts_accepted as f64) / (self.total_drafts_proposed as f64)
        }
    }

    /// Mean committed tokens per target forward verification step (`>= 1.0` when active).
    pub fn mean_tokens_per_step(&self) -> f64 {
        if self.total_steps == 0 {
            0.0
        } else {
            (self.total_committed_tokens as f64) / (self.total_steps as f64)
        }
    }
}

/// Options for [`MtpSpeculativeDecoder::generate`].
#[derive(Debug, Clone)]
pub struct MtpGenerateRequest {
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub eos_token_id: Option<u32>,
    pub stop_sequence: Option<Vec<u32>>,
    /// Optional forced draft overrides per step (deterministic test hook).
    pub draft_override: Option<Vec<Vec<u32>>>,
}

impl Default for MtpGenerateRequest {
    fn default() -> Self {
        Self {
            max_new_tokens: 32,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
            stop_sequence: None,
            draft_override: None,
        }
    }
}

/// Complete generation report returned by [`MtpSpeculativeDecoder::generate`].
#[derive(Debug, Clone)]
pub struct MtpGenerationReport {
    pub generated_tokens: Vec<u32>,
    pub mtp_enabled: bool,
    pub active_draft_steps: usize,
    pub disabled_reason: Option<MtpDisableReason>,
    pub stats: MtpStats,
    pub stopped_on_eos: bool,
    pub stopped_on_overrun: bool,
    pub graph_stats: DecodeGraphStats,
    pub elapsed_secs: f64,
}

impl MtpGenerationReport {
    /// Effective decode throughput in committed tokens per second.
    pub fn effective_tok_s(&self) -> f64 {
        if self.elapsed_secs <= 0.0 {
            0.0
        } else {
            (self.generated_tokens.len() as f64) / self.elapsed_secs
        }
    }
}

/// Side-by-side baseline (`M = 1`) vs MTP (`M = k + 1`) greedy verification comparison.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpParityComparison {
    pub requested_steps: usize,
    pub active_steps: usize,
    pub mtp_enabled: bool,
    pub disabled_reason: Option<MtpDisableReason>,
    pub baseline_tokens: Vec<u32>,
    pub mtp_tokens: Vec<u32>,
    pub mtp_greedy_matches_baseline: bool,
    pub baseline_tok_s: f64,
    pub mtp_effective_tok_s: f64,
    pub mtp_accept_rate: f64,
    pub mtp_mean_tokens_per_step: f64,
    pub stats: MtpStats,
}

/// Production Multi-Token Prediction speculative decoder (`cr-401`, `cr-417`, `cr-421`).
#[derive(Debug, Clone)]
pub struct MtpSpeculativeDecoder {
    requested_steps: usize,
    active_steps: usize,
    memory_regime: MemoryRegime,
    weights: Option<MtpWeights>,
    draft_bank: Option<Arc<GgmlWeightBank>>,
    disabled_reason: Option<MtpDisableReason>,
    allow_synthetic_carry_fallback: bool,
    stats: MtpStats,
}

impl MtpSpeculativeDecoder {
    /// Create a decoder by inspecting `bank` for real `mtp.*` / `nextn.*` weights and enforcing
    /// `cr-421` memory-regime rules (auto-disables under [`MemoryRegime::StreamedExperts`] and
    /// when MTP weights are absent).
    pub fn new(
        model: &QwenLmModel,
        bank: Option<&GgmlWeightBank>,
        requested_steps: usize,
        memory_regime: MemoryRegime,
    ) -> Result<Self> {
        Self::new_with_draft(model, bank, None, requested_steps, memory_regime)
    }

    /// Create a decoder inspecting `target_bank` and an optional separate `--mtp-only` `draft_bank`
    /// (e.g. a standalone Q4_K_M draft GGUF for Qwen4Exp).
    pub fn new_with_draft(
        model: &QwenLmModel,
        target_bank: Option<&GgmlWeightBank>,
        draft_bank: Option<Arc<GgmlWeightBank>>,
        requested_steps: usize,
        memory_regime: MemoryRegime,
    ) -> Result<Self> {
        if requested_steps > MAX_MTP_DRAFT_STEPS {
            return Err(Error::Config(format!(
                "MtpSpeculativeDecoder requested_steps={requested_steps} exceeds MAX_MTP_DRAFT_STEPS={MAX_MTP_DRAFT_STEPS}"
            )));
        }
        if requested_steps == 0 {
            return Ok(Self {
                requested_steps: 0,
                active_steps: 0,
                memory_regime,
                weights: None,
                draft_bank: None,
                disabled_reason: Some(MtpDisableReason::RequestedZeroSteps),
                allow_synthetic_carry_fallback: false,
                stats: MtpStats::default(),
            });
        }
        if !memory_regime.allows_mtp() {
            return Ok(Self {
                requested_steps,
                active_steps: 0,
                memory_regime,
                weights: None,
                draft_bank: None,
                disabled_reason: Some(MtpDisableReason::DisabledForStreamedExperts),
                allow_synthetic_carry_fallback: false,
                stats: MtpStats::default(),
            });
        }
        let weights = match (target_bank, draft_bank.as_deref()) {
            (Some(b), db) => MtpWeights::try_load_from_banks(model, b, db)?,
            (None, Some(db)) => MtpWeights::try_load_from_banks(model, db, Some(db))?,
            (None, None) => None,
        };
        if draft_bank.is_some() && weights.is_none() {
            return Err(Error::Weights(
                "explicit external draft checkpoint contains no usable MTP/NextN weights".into(),
            ));
        }
        let (active_steps, disabled_reason) = if weights.is_some() {
            (requested_steps, None)
        } else {
            (0, Some(MtpDisableReason::NoMtpWeightsInCheckpoint))
        };
        Ok(Self {
            requested_steps,
            active_steps,
            memory_regime,
            weights,
            draft_bank,
            disabled_reason,
            allow_synthetic_carry_fallback: false,
            stats: MtpStats::default(),
        })
    }

    /// Borrow the optional separate `--mtp-only` draft bank attached to this decoder.
    #[inline]
    pub fn draft_bank(&self) -> Option<&GgmlWeightBank> {
        self.draft_bank.as_deref()
    }

    /// Create a decoder with explicitly constructed [`MtpWeights`] (still enforces `cr-421`
    /// automatic disable under [`MemoryRegime::StreamedExperts`]).
    pub fn with_weights(
        weights: MtpWeights,
        requested_steps: usize,
        memory_regime: MemoryRegime,
    ) -> Result<Self> {
        if requested_steps > MAX_MTP_DRAFT_STEPS {
            return Err(Error::Config(format!(
                "MtpSpeculativeDecoder requested_steps={requested_steps} exceeds MAX_MTP_DRAFT_STEPS={MAX_MTP_DRAFT_STEPS}"
            )));
        }
        if requested_steps == 0 {
            return Ok(Self {
                requested_steps: 0,
                active_steps: 0,
                memory_regime,
                weights: Some(weights),
                draft_bank: None,
                disabled_reason: Some(MtpDisableReason::RequestedZeroSteps),
                allow_synthetic_carry_fallback: false,
                stats: MtpStats::default(),
            });
        }
        if !memory_regime.allows_mtp() {
            return Ok(Self {
                requested_steps,
                active_steps: 0,
                memory_regime,
                weights: Some(weights),
                draft_bank: None,
                disabled_reason: Some(MtpDisableReason::DisabledForStreamedExperts),
                allow_synthetic_carry_fallback: false,
                stats: MtpStats::default(),
            });
        }
        Ok(Self {
            requested_steps,
            active_steps: requested_steps,
            memory_regime,
            weights: Some(weights),
            draft_bank: None,
            disabled_reason: None,
            allow_synthetic_carry_fallback: false,
            stats: MtpStats::default(),
        })
    }

    /// Explicit synthetic fixture that repeats the anchor to exercise rollback.
    /// Never used to qualify a checkpoint.
    /// Still automatically disables under [`MemoryRegime::StreamedExperts`].
    pub fn with_synthetic_carry_fallback(
        requested_steps: usize,
        memory_regime: MemoryRegime,
    ) -> Result<Self> {
        if requested_steps > MAX_MTP_DRAFT_STEPS {
            return Err(Error::Config(format!(
                "MtpSpeculativeDecoder requested_steps={requested_steps} exceeds MAX_MTP_DRAFT_STEPS={MAX_MTP_DRAFT_STEPS}"
            )));
        }
        if requested_steps == 0 {
            return Ok(Self {
                requested_steps: 0,
                active_steps: 0,
                memory_regime,
                weights: None,
                draft_bank: None,
                disabled_reason: Some(MtpDisableReason::RequestedZeroSteps),
                allow_synthetic_carry_fallback: true,
                stats: MtpStats::default(),
            });
        }
        if !memory_regime.allows_mtp() {
            return Ok(Self {
                requested_steps,
                active_steps: 0,
                memory_regime,
                weights: None,
                draft_bank: None,
                disabled_reason: Some(MtpDisableReason::DisabledForStreamedExperts),
                allow_synthetic_carry_fallback: true,
                stats: MtpStats::default(),
            });
        }
        Ok(Self {
            requested_steps,
            active_steps: requested_steps,
            memory_regime,
            weights: None,
            draft_bank: None,
            disabled_reason: None,
            allow_synthetic_carry_fallback: true,
            stats: MtpStats::default(),
        })
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.active_steps > 0 && self.disabled_reason.is_none()
    }

    #[inline]
    pub fn requested_steps(&self) -> usize {
        self.requested_steps
    }

    #[inline]
    pub fn active_steps(&self) -> usize {
        self.active_steps
    }

    #[inline]
    pub fn memory_regime(&self) -> MemoryRegime {
        self.memory_regime
    }

    #[inline]
    pub fn disabled_reason(&self) -> Option<MtpDisableReason> {
        self.disabled_reason
    }

    #[inline]
    pub fn weights(&self) -> Option<&MtpWeights> {
        self.weights.as_ref()
    }

    #[inline]
    pub fn stats(&self) -> MtpStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = MtpStats::default();
    }

    /// Canonical [`DecodeStepMode`] to configure on [`QwenDecodeSession`] for this decoder.
    #[inline]
    pub fn recommended_step_mode(&self) -> DecodeStepMode {
        if self.is_enabled() {
            DecodeStepMode::HostSyncMtp {
                draft_len: self.active_steps,
            }
        } else {
            DecodeStepMode::SingleStepOverlap
        }
    }

    /// Generate up to `self.active_steps` speculative draft tokens `[d_1..d_k]` after `anchor_token`.
    pub fn draft_tokens(
        &self,
        ctx: &StepCtx,
        model: &QwenLmModel,
        bank: Option<&GgmlWeightBank>,
        pending_h: &[f32],
        anchor_token: u32,
        max_k: usize,
    ) -> Result<Vec<u32>> {
        if !self.is_enabled() {
            return Ok(Vec::new());
        }
        let k = self.active_steps.min(max_k);
        if k == 0 {
            return Ok(Vec::new());
        }
        if let Some(ref w) = self.weights {
            return w.predict_drafts(ctx, model, bank, pending_h, anchor_token, k);
        }
        if self.allow_synthetic_carry_fallback {
            if bank.is_some() {
                return Err(Error::Unsupported("synthetic proposals cannot use a weight bank".into()));
            }
            return Ok(vec![anchor_token; k]);
        }
        Ok(Vec::new())
    }

    /// Execute one speculative MTP step (`M = k + 1` single-pass verify) on `session` and update
    /// [`MtpStats`].
    #[allow(clippy::too_many_arguments)]
    pub fn step_from_logits(
        &mut self,
        ctx: &mut StepCtx,
        session: &mut QwenDecodeSession,
        model: &QwenLmModel,
        bank: Option<&GgmlWeightBank>,
        prev_logits: &[f32],
        params: SamplingParams,
        eos_token_id: Option<u32>,
        draft_override: Option<&[u32]>,
    ) -> Result<(MtpSinglePassStep, Vec<f32>)> {
        let (step, result) = self.step_prediction(ctx, session, model, bank,
            Prediction::Scores(prev_logits), params, eos_token_id, draft_override)?;
        let Prediction::Scores(scores) = result else {
            return Err(Error::Runtime("MTP did not return scores".into()));
        };
        Ok((step, scores))
    }

    /// Unconstrained CUDA greedy decode from an already sampled anchor. The
    /// returned ID belongs to the first position after the committed prefix.
    pub fn step_greedy(
        &mut self,
        ctx: &mut StepCtx,
        session: &mut QwenDecodeSession,
        model: &QwenLmModel,
        bank: &GgmlWeightBank,
        anchor: u32,
        eos_token_id: Option<u32>,
    ) -> Result<(MtpSinglePassStep, u32)> {
        let (step, result) = self.step_prediction(ctx, session, model, Some(bank),
            Prediction::Greedy(anchor), SamplingParams::greedy(), eos_token_id, None)?;
        let Prediction::Greedy(id) = result else {
            return Err(Error::Runtime("MTP did not return a device winner".into()));
        };
        Ok((step, id))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_prediction(
        &mut self,
        ctx: &mut StepCtx,
        session: &mut QwenDecodeSession,
        model: &QwenLmModel,
        bank: Option<&GgmlWeightBank>,
        input: Prediction<&[f32]>,
        params: SamplingParams,
        eos_token_id: Option<u32>,
        draft_override: Option<&[u32]>,
    ) -> Result<(MtpSinglePassStep, Prediction<Vec<f32>>)> {
        let enabled = self.is_enabled();
        let active_k = self.active_steps;
        let mut proposer = if enabled && self.weights.is_some()
            && crate::cuda_decode::nextn::supported(&model.config)
        {
            Some(session.proposer_with_draft(
                model,
                bank.ok_or_else(|| Error::Weights("NextN weight bank missing".into()))?,
                self.draft_bank.as_deref(),
            )?)
        } else {
            None
        };
        let (step, next_logits) = session.verify_prediction(
            ctx,
            model,
            bank,
            input,
            params,
            eos_token_id,
            |s, pending_h, tok0, max_k| {
                if !enabled {
                    return Ok(Vec::new());
                }
                let k = active_k.min(max_k);
                if let Some(ov) = draft_override {
                    return Ok(ov.iter().copied().take(k).collect());
                }
                if let Some(head) = &mut proposer {
                    return head.propose(s, pending_h, tok0, k);
                }
                self.draft_tokens(s, model, bank, pending_h, tok0, k)
            },
        )?;

        self.stats.total_steps += 1;
        self.stats.total_drafts_proposed += step.drafts_proposed;
        self.stats.total_drafts_accepted += step.drafts_accepted;
        self.stats.total_drafts_rejected += step.drafts_rejected;
        self.stats.total_committed_tokens += step.committed_tokens.len();
        if step.rolled_back {
            self.stats.rollbacks += 1;
        }
        Ok((step, next_logits))
    }

    /// Complete end-to-end prompt prefill + single-pass `M = k + 1` MTP generation loop.
    pub fn generate(
        &mut self,
        ctx: &mut StepCtx,
        session: &mut QwenDecodeSession,
        model: &QwenLmModel,
        bank: Option<&GgmlWeightBank>,
        prompt_tokens: &[u32],
        req: &MtpGenerateRequest,
    ) -> Result<MtpGenerationReport> {
        self.reset_stats();
        if self.is_enabled() && crate::cuda_decode::nextn::supported(&model.config) {
            session.warm_nextn_with_draft(model, bank, self.draft_bank.as_deref())?;
        }
        let mut cur_logits = session.prefill_prompt(ctx, model, bank, prompt_tokens)?;
        let mut anchor = if self.is_enabled() && req.sampling.is_unconstrained_greedy()
            && req.draft_override.is_none() && session.session.decode.grammar.is_none()
            && ctx.engine().is_cuda() && strassen::nn::has_ggml_ops(ctx) && bank.is_some()
        {
            Some(sample_canonical(&cur_logits, None, &session.session.decode.penalty_histogram,
                &[], req.sampling, session.session.decode.pos_c))
        } else {
            None
        };
        let mut generated = Vec::new();
        let mut stopped_on_eos = false;
        let mut stopped_on_overrun = false;
        let mut step_idx = 0usize;

        let t0 = Instant::now();
        while generated.len() < req.max_new_tokens {
            let ov = req
                .draft_override
                .as_ref()
                .and_then(|list| list.get(step_idx))
                .map(Vec::as_slice);
            let step = if let (Some(id), Some(weights)) = (anchor, bank) {
                let (step, next) = self.step_greedy(ctx, session, model, weights, id, req.eos_token_id)?;
                anchor = Some(next);
                step
            } else {
                let (step, next) = self.step_from_logits(
                    ctx, session, model, bank, &cur_logits, req.sampling, req.eos_token_id, ov,
                )?;
                cur_logits = next;
                step
            };
            step_idx += 1;

            let mut matched_stop = false;
            for (tok_idx, &tok) in step.committed_tokens.iter().enumerate() {
                if generated.len() >= req.max_new_tokens {
                    session
                        .session
                        .decode
                        .mark_overrun(prompt_tokens.len() + generated.len());
                    stopped_on_overrun = true;
                    break;
                }
                generated.push(tok);
                if let Some(ref stop_seq) = req.stop_sequence
                    && !stop_seq.is_empty()
                    && generated.ends_with(stop_seq)
                {
                    matched_stop = true;
                    if tok_idx + 1 < step.committed_tokens.len() {
                        session
                            .session
                            .decode
                            .mark_overrun(prompt_tokens.len() + generated.len());
                        stopped_on_overrun = true;
                    }
                    break;
                }
                if req.eos_token_id == Some(tok) {
                    stopped_on_eos = true;
                    break;
                }
            }
            if matched_stop || stopped_on_eos || stopped_on_overrun || step.hit_eos {
                if step.hit_eos {
                    stopped_on_eos = true;
                }
                break;
            }
        }
        let elapsed_secs = t0.elapsed().as_secs_f64();

        if !session.session.decode.is_overrun() {
            session
                .session
                .decode
                .flush_recurrent()
                .map_err(|e| Error::Runtime(format!("MTP final flush_recurrent failed: {e}")))?;
        }

        Ok(MtpGenerationReport {
            generated_tokens: generated,
            mtp_enabled: self.is_enabled(),
            active_draft_steps: self.active_steps,
            disabled_reason: self.disabled_reason,
            stats: self.stats,
            stopped_on_eos,
            stopped_on_overrun,
            graph_stats: session.graph_cache.stats(),
            elapsed_secs,
        })
    }

    /// Run a direct side-by-side greedy baseline (`M = 1`) vs MTP (`M = k + 1`) comparison and
    /// prove bit-exact token parity (`mtp_greedy_matches_baseline`).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_greedy_parity_against_baseline(
        &mut self,
        ctx: &mut StepCtx,
        model: &QwenLmModel,
        bank: Option<&GgmlWeightBank>,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        grammar: Option<GrammarState>,
        kv_dtype: KvDType,
        max_seq_len: usize,
        cuda_graphs_enabled: bool,
    ) -> Result<MtpParityComparison> {
        // 1. Undrafted baseline (`M = 1`).
        let mut base_session = QwenDecodeSession::new(
            ctx,
            model,
            "mtp-baseline",
            1,
            DecodeStepMode::SingleStepOverlap,
            kv_dtype,
            max_seq_len,
            grammar.clone(),
            cuda_graphs_enabled,
        )?;
        let mut base_logits = base_session.prefill_prompt(ctx, model, bank, prompt_tokens)?;
        let mut baseline_tokens = Vec::with_capacity(max_new_tokens);
        let t_base = Instant::now();
        if base_session.can_use_device_greedy_argmax(SamplingParams::greedy()) {
            let mut cur_tok = sample_canonical(
                &base_logits,
                None,
                &base_session.session.decode.penalty_histogram,
                &[],
                SamplingParams::greedy(),
                base_session.session.decode.pos_c,
            );
            while baseline_tokens.len() < max_new_tokens {
                let (sum, next_tok) =
                    base_session.step_greedy_token(ctx, model, bank, cur_tok, eos_token_id)?;
                baseline_tokens.push(sum.committed_tokens[0]);
                cur_tok = next_tok;
                if sum.hit_eos {
                    break;
                }
            }
        } else {
            while baseline_tokens.len() < max_new_tokens {
                let (sum, next_logits) = base_session.step_from_logits(
                    ctx,
                    model,
                    bank,
                    &base_logits,
                    SamplingParams::greedy(),
                    eos_token_id,
                    None,
                )?;
                baseline_tokens.extend_from_slice(&sum.committed_tokens);
                base_logits = next_logits;
                if sum.hit_eos {
                    break;
                }
            }
            baseline_tokens.truncate(max_new_tokens);
        }
        let base_secs = t_base.elapsed().as_secs_f64();
        let baseline_tok_s = if base_secs > 0.0 {
            (baseline_tokens.len() as f64) / base_secs
        } else {
            0.0
        };

        // 2. Speculative MTP run (`M = k + 1` single-pass verify).
        let mut mtp_session = QwenDecodeSession::new(
            ctx,
            model,
            "mtp-speculative",
            2,
            self.recommended_step_mode(),
            kv_dtype,
            max_seq_len,
            grammar,
            cuda_graphs_enabled,
        )?;
        let report = self.generate(
            ctx,
            &mut mtp_session,
            model,
            bank,
            prompt_tokens,
            &MtpGenerateRequest {
                max_new_tokens,
                sampling: SamplingParams::greedy(),
                eos_token_id,
                stop_sequence: None,
                draft_override: None,
            },
        )?;

        let matches = report.generated_tokens == baseline_tokens;
        Ok(MtpParityComparison {
            requested_steps: self.requested_steps,
            active_steps: report.active_draft_steps,
            mtp_enabled: report.mtp_enabled,
            disabled_reason: report.disabled_reason,
            baseline_tokens,
            mtp_tokens: report.generated_tokens.clone(),
            mtp_greedy_matches_baseline: matches,
            baseline_tok_s,
            mtp_effective_tok_s: report.effective_tok_s(),
            mtp_accept_rate: report.stats.accept_rate(),
            mtp_mean_tokens_per_step: report.stats.mean_tokens_per_step(),
            stats: report.stats,
        })
    }
}

pub(crate) fn rms_norm_tensor_f32(
    ctx: &StepCtx,
    x_f32: &Tensor,
    weight: Option<&Tensor>,
    eps: f32,
    zero_center: bool,
) -> Result<Tensor> {
    let ncols = x_f32.dim(-1)?;
    let nrows = x_f32.numel() / ncols.max(1);
    let mut dst_q8 = ctx.alloc([nrows * GgmlType::q8_1_row_bytes(ncols)], DType::U8)?;
    let mut out = ctx.alloc_like(x_f32)?;
    ggml_rms_norm_q8_1_into(ctx, x_f32, weight, eps, zero_center, &mut dst_q8, Some(&mut out))?;
    Ok(out)
}

#[inline]
fn argmax_slice(logits: &[f32], vocab: usize) -> u32 {
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (id, &v) in logits.iter().enumerate().take(vocab) {
        if v > best_val {
            best_val = v;
            best_id = id as u32;
        }
    }
    best_id
}

/// Helper checking whether a GGML type supports direct `ggml_mmvq` execution in MTP heads.
#[inline]
pub const fn mtp_ggml_type_supported(gt: GgmlType) -> bool {
    gt.is_mmvq_mmq_weight()
}

#[cfg(test)]
mod nextn_tests;
