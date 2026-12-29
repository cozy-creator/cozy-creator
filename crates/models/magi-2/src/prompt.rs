//! Qwen3.5-27B joint prompt and reference conditioning builder for MAGI-2.
//!
//! Reuses `crates/models/qwen-lm` (`qwen_lm::qwen3_5::MODEL`) and `strassen-model`'s shared
//! text-encoder infrastructure with zero duplicated LLM loader.
//!
//! Verified verbatim against:
//! - `SandAI-org/MAGI-2/inference/model/text_encoder.py` (`RULES`, `USER_PROMPT_LABEL`,
//!   `USER_PROMPT_MARKER`, `AUDIO_PLACEHOLDER`, `FEATURE_LAYER = 61`, `FEATURE_DIM = 5120`,
//!   split `"\n"` BPE suffix reconstruction)
//! - `mesmerlord/ComfyUI-MAGI2Wrapper/backend/text.py` (`_tokens`, `_rebuild_prompt_suffix`)

use qwen_lm::qwen3_5::{self, Qwen35Config};
use serde::{Deserialize, Serialize};
use strassen::prelude::{LayerPack, Media, Overflow, Tap, Taps, TextEncode, Tokenizer};
use strassen_model::TextEncodeRequest;

use crate::config::{Magi2Error, Result};

/// Verbatim Chinese reference-slot conditioning header from `SandAI-org/MAGI-2/inference/model/text_encoder.py`.
///
/// **Do not translate or edit whitespace:** changing even one character shifts Qwen3.5's
/// layer-61 hidden states across the prompt suffix.
pub const MAGI2_PROMPT_RULES: &str = concat!(
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n",
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n",
    "请结合参考素材理解后面的 User Prompt。\n\n",
);

/// Verbatim prompt boundary label before the split newline delimiter.
pub const USER_PROMPT_LABEL: &str = "User Prompt:";

/// Verbatim newline delimiter that MUST be tokenized separately from the prompt body.
pub const USER_PROMPT_DELIMITER: &str = "\n";

/// Verbatim full marker (`"User Prompt:\n"`).
pub const USER_PROMPT_MARKER: &str = "User Prompt:\n";

/// Verbatim audio reference placeholder seen by Qwen3.5 (audio waveform enters via EAR_VAE).
pub const AUDIO_PLACEHOLDER: &str = "[音频素材]";

/// Qwen3.5-27B decoder layer tapped for MAGI-2 conditioning (`hidden_states[-3]` of 64 layers =
/// 0-based transformer block index `61`, skipping layers 62-63 and final RMSNorm).
pub const FEATURE_LAYER: usize = 61;

/// Qwen3.5-27B total decoder layers.
pub const QWEN35_27B_NUM_LAYERS: usize = 64;

/// Qwen3.5-27B hidden width fed into `PreAdapter::text_embedder`.
pub const FEATURE_DIM: usize = 5120;

/// Maximum prompt-body tokens accepted by upstream `text_encoder.py`.
pub const MAX_PROMPT_TOKENS: usize = 16_384;

/// Qwen3.5 R2V reference video sampling rate (frames/sec) and cap.
pub const QWEN_VIDEO_FPS: f64 = 2.0;
pub const QWEN_MAX_VIDEO_FRAMES: usize = 768;

/// ChatML delimiters used by Qwen3.5's chat template.
pub const QWEN_IM_START: &str = "<|im_start|>";
pub const QWEN_IM_END: &str = "<|im_end|>";

/// Media placeholder sentinel used by Strassen's native multimodal VLM encoder (`qwen-lm`).
pub const STRASSEN_MEDIA_PLACEHOLDER: &str = "<__media__>";

/// Ordered reference-slot kind seen by Qwen3.5 in the joint conditioning message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceSlotKind {
    Image,
    Video,
    Audio,
}

impl ReferenceSlotKind {
    #[inline]
    pub const fn slot_label(self) -> &'static str {
        match self {
            Self::Image => "figure",
            Self::Video => "video",
            Self::Audio => "audio",
        }
    }
}

/// Ordered user message pieces before the split `"\n"` + `prompt` suffix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Magi2ChatMessage {
    /// Complete user content prefix ending strictly with `"User Prompt:"` (before `"\n"`).
    pub user_prefix_until_label: String,
    /// Full ChatML-formatted user turn:
    /// `<|im_start|>user\n{user_prefix_until_label}\n{prompt}<|im_end|>\n`
    pub full_chat_text: String,
    /// Exact prompt body preserved verbatim (including leading/trailing whitespace).
    pub prompt: String,
}

/// Build the verbatim MAGI-2 Qwen3.5 joint user message for T2V, I2V, or R2V references.
///
/// Format verbatim from `text_encoder.py`:
/// ```text
/// <RULES>ref_1 / figure_1: <__media__>\nref_2 / audio_1: [音频素材]\nUser Prompt:
/// ```
pub fn format_magi2_chat_message(prompt: &str, references: &[ReferenceSlotKind]) -> Magi2ChatMessage {
    let mut prefix = String::from(MAGI2_PROMPT_RULES);
    let mut img_count = 0usize;
    let mut vid_count = 0usize;
    let mut aud_count = 0usize;

    for (idx, &kind) in references.iter().enumerate() {
        let ordinal = idx + 1;
        let kind_ordinal = match kind {
            ReferenceSlotKind::Image => {
                img_count += 1;
                img_count
            }
            ReferenceSlotKind::Video => {
                vid_count += 1;
                vid_count
            }
            ReferenceSlotKind::Audio => {
                aud_count += 1;
                aud_count
            }
        };
        prefix.push_str(&format!(
            "ref_{ordinal} / {}_{kind_ordinal}: ",
            kind.slot_label()
        ));
        match kind {
            ReferenceSlotKind::Image | ReferenceSlotKind::Video => {
                prefix.push_str(STRASSEN_MEDIA_PLACEHOLDER);
            }
            ReferenceSlotKind::Audio => {
                prefix.push_str(AUDIO_PLACEHOLDER);
            }
        }
        prefix.push('\n');
    }
    prefix.push_str(USER_PROMPT_LABEL);

    let full_chat_text = format!(
        "{QWEN_IM_START}user\n{prefix}{USER_PROMPT_DELIMITER}{prompt}{QWEN_IM_END}\n"
    );
    Magi2ChatMessage {
        user_prefix_until_label: prefix,
        full_chat_text,
        prompt: prompt.to_owned(),
    }
}

/// Minimal tokenizer abstraction so split-BPE suffix reconstruction can be driven by Strassen's
/// native [`Tokenizer`] AND tested deterministically with adversarial merging BPE mocks.
pub trait SplitBpeTokenizer {
    /// Encode `text` without automatic BOS/EOS special tokens.
    fn encode_no_special(&self, text: &str, parse_special: bool) -> Result<Vec<u32>>;

    /// Look up the token ID of a special token such as `"<|im_end|>"`.
    fn special_token_id(&self, token: &str) -> Option<u32>;
}

impl SplitBpeTokenizer for Tokenizer {
    fn encode_no_special(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        Ok(self.encode_with_special_parsing(text, parse_special))
    }

    fn special_token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id(token)
    }
}

/// Result of split-BPE tokenization enforcing MAGI-2's `"\n"` / `prompt` separation contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitBpeTokenization {
    /// Full token sequence fed into Qwen3.5-27B (`prefix + delimiter + prompt + closing`).
    pub input_ids: Vec<u32>,
    /// Index of the first prompt token (`prefix_until_label.len() + delimiter.len()`).
    /// Slicing layer-61 hidden states at `prompt_start..` produces the exact MAGI-2 text rows.
    pub prompt_start: usize,
    /// Number of tokens in `prompt` alone (excluding the chat template's closing tokens).
    pub prompt_token_count: usize,
    /// Total tokens in the extracted MAGI-2 suffix (`input_ids.len() - prompt_start`),
    /// preserving the chat template closing tokens verbatim (`<|im_end|>\n`).
    pub suffix_len: usize,
}

fn find_subslice(haystack: &[u32], needle: &[u32], after: usize) -> Result<usize> {
    if needle.is_empty() || after + needle.len() > haystack.len() {
        return Err(Magi2Error::Prompt(format!(
            "missing Qwen marker {needle:?} in token sequence (len={}, after={after})",
            haystack.len()
        )));
    }
    for i in after..=(haystack.len() - needle.len()) {
        if &haystack[i..i + needle.len()] == needle {
            return Ok(i);
        }
    }
    Err(Magi2Error::Prompt(format!(
        "missing Qwen marker {needle:?} in token sequence"
    )))
}

/// Rebuild a chat-templated token sequence verbatim from `text_encoder.py::_inputs` and
/// `comfy/text.py::_rebuild_prompt_suffix` so `"\n"` and `prompt` are ALWAYS tokenized separately
/// and BPE can NEVER merge `"\n"` with the first token of `prompt`.
pub fn rebuild_prompt_suffix_ids(
    chat_input_ids: &[u32],
    prompt: &str,
    tokenizer: &dyn SplitBpeTokenizer,
) -> Result<SplitBpeTokenization> {
    let prompt_ids = tokenizer.encode_no_special(prompt, false)?;
    if prompt_ids.len() > MAX_PROMPT_TOKENS {
        return Err(Magi2Error::Prompt(format!(
            "MAGI-2 supports at most {MAX_PROMPT_TOKENS} prompt tokens, got {}",
            prompt_ids.len()
        )));
    }

    let label_ids = tokenizer.encode_no_special(USER_PROMPT_LABEL, false)?;
    let separator = find_subslice(chat_input_ids, &label_ids, 0)? + label_ids.len();

    let end_marker = tokenizer.special_token_id(QWEN_IM_END);
    let prompt_end = match end_marker {
        Some(im_end) => chat_input_ids[separator..]
            .iter()
            .rposition(|&id| id == im_end)
            .map_or(chat_input_ids.len(), |rel| separator + rel),
        None => chat_input_ids.len(),
    };

    let delimiter_ids = tokenizer.encode_no_special(USER_PROMPT_DELIMITER, false)?;
    let mut rebuilt = Vec::with_capacity(
        separator + delimiter_ids.len() + prompt_ids.len() + (chat_input_ids.len() - prompt_end),
    );
    rebuilt.extend_from_slice(&chat_input_ids[..separator]);
    rebuilt.extend_from_slice(&delimiter_ids);
    let prompt_start = rebuilt.len();
    rebuilt.extend_from_slice(&prompt_ids);
    rebuilt.extend_from_slice(&chat_input_ids[prompt_end..]);
    let suffix_len = rebuilt.len() - prompt_start;

    Ok(SplitBpeTokenization {
        input_ids: rebuilt,
        prompt_start,
        prompt_token_count: prompt_ids.len(),
        suffix_len,
    })
}

/// Tokenize a MAGI-2 prompt directly using the split-BPE invariant:
/// 1. Tokenize `<|im_start|>user\n{RULES}{refs}User Prompt:` (with special tokens parsed).
/// 2. Tokenize `"\n"` alone (never concatenated with `prompt`!).
/// 3. Tokenize `prompt` alone (preserving exact leading/trailing whitespace).
/// 4. Tokenize `<|im_end|>\n` (with special tokens parsed).
pub fn build_split_bpe_token_ids(
    prompt: &str,
    references: &[ReferenceSlotKind],
    tokenizer: &dyn SplitBpeTokenizer,
) -> Result<SplitBpeTokenization> {
    let msg = format_magi2_chat_message(prompt, references);
    let prompt_ids = tokenizer.encode_no_special(prompt, false)?;
    if prompt_ids.len() > MAX_PROMPT_TOKENS {
        return Err(Magi2Error::Prompt(format!(
            "MAGI-2 supports at most {MAX_PROMPT_TOKENS} prompt tokens, got {}",
            prompt_ids.len()
        )));
    }
    let header_text = format!("{QWEN_IM_START}user\n{}", msg.user_prefix_until_label);
    let prefix_ids = tokenizer.encode_no_special(&header_text, true)?;
    let delimiter_ids = tokenizer.encode_no_special(USER_PROMPT_DELIMITER, false)?;
    let closing_ids = tokenizer.encode_no_special(&format!("{QWEN_IM_END}\n"), true)?;

    let mut input_ids =
        Vec::with_capacity(prefix_ids.len() + delimiter_ids.len() + prompt_ids.len() + closing_ids.len());
    input_ids.extend_from_slice(&prefix_ids);
    input_ids.extend_from_slice(&delimiter_ids);
    let prompt_start = input_ids.len();
    input_ids.extend_from_slice(&prompt_ids);
    input_ids.extend_from_slice(&closing_ids);
    let suffix_len = input_ids.len() - prompt_start;

    Ok(SplitBpeTokenization {
        input_ids,
        prompt_start,
        prompt_token_count: prompt_ids.len(),
        suffix_len,
    })
}

/// Slice `[total_tokens, hidden_dim]` layer-61 hidden states strictly to `prompt_start..total_tokens`,
/// validating `hidden_dim == FEATURE_DIM` and verifying every output element is finite
/// (`text_encoder.py:244-250`).
pub fn slice_prompt_suffix_hidden(
    hidden: &[f32],
    total_tokens: usize,
    hidden_dim: usize,
    prompt_start: usize,
) -> Result<Vec<f32>> {
    if hidden_dim != FEATURE_DIM {
        return Err(Magi2Error::Shape(format!(
            "MAGI-2 text features expect hidden_dim={FEATURE_DIM}, got {hidden_dim}"
        )));
    }
    if hidden.len() != total_tokens * hidden_dim {
        return Err(Magi2Error::Shape(format!(
            "hidden len {} != total_tokens({total_tokens}) * hidden_dim({hidden_dim})",
            hidden.len()
        )));
    }
    if prompt_start >= total_tokens {
        return Err(Magi2Error::Prompt(format!(
            "prompt_start ({prompt_start}) must be < total_tokens ({total_tokens})"
        )));
    }
    let slice = &hidden[prompt_start * hidden_dim..];
    if !slice.iter().all(|v| v.is_finite()) {
        return Err(Magi2Error::Prompt(
            "Qwen3.5-27B text encoder returned non-finite hidden features".into(),
        ));
    }
    Ok(slice.to_vec())
}

/// Validate that a loaded `qwen-lm` [`Qwen35Config`] matches Qwen3.5-27B (64 layers, width 5120).
pub fn validate_qwen35_27b_config(cfg: &Qwen35Config) -> Result<()> {
    if cfg.trunk_layers != QWEN35_27B_NUM_LAYERS || cfg.hidden_size != FEATURE_DIM {
        return Err(Magi2Error::Config(format!(
            "MAGI-2 requires Qwen3.5-27B ({QWEN35_27B_NUM_LAYERS} layers, width {FEATURE_DIM}), got ({} layers, width {})",
            cfg.trunk_layers, cfg.hidden_size
        )));
    }
    Ok(())
}

/// Build a native Strassen [`TextEncode`] specification backed by `crates/models/qwen-lm`
/// (`qwen3_5::MODEL`), tapping exclusively `FEATURE_LAYER = 61` (`hidden_states[-3]`) and
/// dropping the prefix before `prompt_start`.
pub fn qwen35_text_encode_spec<'a>(
    chat_text: &'a str,
    media: &'a [Media],
    prompt_start: usize,
) -> TextEncode<'a> {
    TextEncode::raw(&qwen3_5::MODEL, chat_text)
        .with_media(media)
        .with_taps(Taps::new(
            vec![Tap::BlockOut(FEATURE_LAYER as u32)],
            LayerPack::Concat,
        ))
        .with_special(false, true)
        .with_drop_prefix(prompt_start as u32)
        .with_overflow(Overflow::Fail)
}

/// Build a `strassen-model` [`TextEncodeRequest`] for host text-encoder services, stopping early
/// right after layer `61` (`max_layer = 62`), omitting final norm, and slicing at `drop_idx`.
pub fn qwen35_text_encode_request(chat_text: &str, prompt_start: usize) -> TextEncodeRequest {
    TextEncodeRequest::new(chat_text, MAX_PROMPT_TOKENS + prompt_start + 32)
        .with_layer_indices(vec![FEATURE_LAYER as i32])
        .with_max_layer(FEATURE_LAYER + 1)
        .with_hf_hidden_state_index(false)
        .with_include_final_norm(false)
        .with_chat_template_tokens(false, true)
        .with_drop_idx(prompt_start)
        .with_expected_hidden_dim(FEATURE_DIM)
        .with_fail_on_overflow(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adversarial mock BPE tokenizer that merges `"\nThe"` into a single merged token `999`
    /// whenever `"\n"` and `"The"` are tokenized together, proving the split-BPE invariant!
    struct MergingNewlineMockTokenizer;

    const TOK_IM_START: u32 = 151_644;
    const TOK_IM_END: u32 = 151_645;
    const TOK_NL: u32 = 198;
    const TOK_USER_PROMPT_A: u32 = 100;
    const TOK_USER_PROMPT_B: u32 = 101;
    const TOK_MERGED_NL_THE: u32 = 999;
    const TOK_THE: u32 = 200;
    const TOK_CAT: u32 = 201;
    const TOK_OTHER: u32 = 300;

    impl SplitBpeTokenizer for MergingNewlineMockTokenizer {
        fn encode_no_special(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
            let mut out = Vec::new();
            let mut rest = text;
            while !rest.is_empty() {
                if parse_special && let Some(tail) = rest.strip_prefix(QWEN_IM_START) {
                    out.push(TOK_IM_START);
                    rest = tail;
                } else if parse_special && let Some(tail) = rest.strip_prefix(QWEN_IM_END) {
                    out.push(TOK_IM_END);
                    rest = tail;
                } else if let Some(tail) = rest.strip_prefix(USER_PROMPT_LABEL) {
                    out.push(TOK_USER_PROMPT_A);
                    out.push(TOK_USER_PROMPT_B);
                    rest = tail;
                } else if let Some(tail) = rest.strip_prefix("\nThe") {
                    // Simulate real BPE merging `\n` with the first prompt word!
                    out.push(TOK_MERGED_NL_THE);
                    rest = tail;
                } else if let Some(tail) = rest.strip_prefix("The") {
                    out.push(TOK_THE);
                    rest = tail;
                } else if let Some(tail) = rest.strip_prefix(" cat") {
                    out.push(TOK_CAT);
                    rest = tail;
                } else if let Some(tail) = rest.strip_prefix('\n') {
                    out.push(TOK_NL);
                    rest = tail;
                } else {
                    let ch = rest.chars().next().unwrap();
                    out.push(TOK_OTHER);
                    rest = &rest[ch.len_utf8()..];
                }
            }
            Ok(out)
        }

        fn special_token_id(&self, token: &str) -> Option<u32> {
            match token {
                QWEN_IM_START => Some(TOK_IM_START),
                QWEN_IM_END => Some(TOK_IM_END),
                _ => None,
            }
        }
    }

    #[test]
    fn split_bpe_prevents_newline_merge_with_first_prompt_token() {
        let tok = MergingNewlineMockTokenizer;
        let msg = format_magi2_chat_message(
            "The cat",
            &[ReferenceSlotKind::Image, ReferenceSlotKind::Audio],
        );
        assert!(msg.user_prefix_until_label.starts_with(MAGI2_PROMPT_RULES));
        assert!(msg.user_prefix_until_label.contains("ref_1 / figure_1: <__media__>\n"));
        assert!(msg.user_prefix_until_label.contains("ref_2 / audio_1: [音频素材]\n"));
        assert!(msg.user_prefix_until_label.ends_with(USER_PROMPT_LABEL));

        // Naive full-message tokenization merges `\nThe` into `TOK_MERGED_NL_THE` (999)!
        let naive = tok.encode_no_special(&msg.full_chat_text, true).unwrap();
        assert!(
            naive.contains(&TOK_MERGED_NL_THE),
            "mock must exhibit newline-prompt BPE merge on naive input"
        );

        // Rebuild path eliminates the merged token and splits `[..., NL, THE, CAT, IM_END, NL]`.
        let rebuilt = rebuild_prompt_suffix_ids(&naive, "The cat", &tok).unwrap();
        assert!(!rebuilt.input_ids.contains(&TOK_MERGED_NL_THE));
        assert_eq!(rebuilt.input_ids[rebuilt.prompt_start - 1], TOK_NL);
        assert_eq!(
            &rebuilt.input_ids[rebuilt.prompt_start..],
            &[TOK_THE, TOK_CAT, TOK_IM_END, TOK_NL]
        );
        assert_eq!(rebuilt.prompt_token_count, 2);
        assert_eq!(rebuilt.suffix_len, 4);

        // Direct split builder produces the exact same token IDs and prompt_start!
        let direct = build_split_bpe_token_ids(
            "The cat",
            &[ReferenceSlotKind::Image, ReferenceSlotKind::Audio],
            &tok,
        )
        .unwrap();
        assert_eq!(direct, rebuilt);
    }

    #[test]
    fn prompt_suffix_slicing_and_qwen35_encode_wiring() {
        let total_tokens = 6;
        let prompt_start = 4;
        let mut hidden = vec![0.0_f32; total_tokens * FEATURE_DIM];
        for tok in 0..total_tokens {
            for c in 0..FEATURE_DIM {
                hidden[tok * FEATURE_DIM + c] = (tok as f32) * 10.0 + (c as f32) * 0.001;
            }
        }
        let suffix = slice_prompt_suffix_hidden(&hidden, total_tokens, FEATURE_DIM, prompt_start).unwrap();
        assert_eq!(suffix.len(), 2 * FEATURE_DIM);
        assert_eq!(suffix[0], 40.0);
        assert_eq!(suffix[FEATURE_DIM], 50.0);

        // Reject NaN/Inf in suffix loudly.
        hidden[5 * FEATURE_DIM] = f32::NAN;
        assert!(slice_prompt_suffix_hidden(&hidden, total_tokens, FEATURE_DIM, prompt_start).is_err());

        // Verify TextEncode spec points at qwen3_5::MODEL layer 61 and exact drop_prefix.
        let spec = qwen35_text_encode_spec("hello", &[], prompt_start);
        assert_eq!(spec.taps.ordered, vec![Tap::BlockOut(61)]);
        assert_eq!(spec.drop_prefix, 4);
        assert_eq!(spec.overflow, Overflow::Fail);

        let req = qwen35_text_encode_request("hello", prompt_start);
        assert_eq!(req.layer_indices, vec![61]);
        assert_eq!(req.max_layer, Some(62));
        assert_eq!(req.expected_hidden_dim, Some(5120));
        assert_eq!(req.drop_idx, 4);
        assert!(!req.include_final_norm);
    }
}
