//! CLIP BPE tokenizer and the text encoder configuration shared by [`crate::clip_net`].

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen::internal::tokenizer::Tokenizer;

use crate::{Error, Result};

/// Standard CLIP `<|startoftext|>` token ID (`49406`).
pub const CLIP_BOS_TOKEN_ID: u32 = 49406;

/// Standard CLIP `<|endoftext|>` token ID (`49407`).
pub const CLIP_EOS_TOKEN_ID: u32 = 49407;

/// CLIP ViT-L pad token ID (`<|endoftext|>` = `49407`).
pub const CLIP_1_PAD_TOKEN_ID: u32 = 49407;

/// OpenCLIP ViT-bigG pad token ID (`"!"` = `0`).
pub const CLIP_2_PAD_TOKEN_ID: u32 = 0;

/// Standard CLIP sequence length (`77` tokens including BOS & EOS).
pub const CLIP_MAX_SEQUENCE_LENGTH: usize = 77;

/// Build a single HuggingFace CLIP ByteLevel `</w>` BPE [`Tokenizer`] directly from
/// `vocab.json` + `merges.txt` bytes with `unk_token` and `TemplateProcessing` post-processor
/// intact, returning `(tokenizer, bos_id, eos_id, pad_id)`.
pub fn build_clip_bpe_tokenizer(
    vocab_bytes: &[u8],
    merges_bytes: &[u8],
    pad_token: &str,
    default_pad_id: u32,
) -> Result<(Tokenizer, u32, u32, u32)> {
    let vocab_val: Value = serde_json::from_slice(vocab_bytes)
        .map_err(|e| Error::Config(format!("failed to parse CLIP vocab.json: {e}")))?;
    let vocab_obj = vocab_val
        .as_object()
        .ok_or_else(|| Error::Config("CLIP vocab.json root must be a JSON object".into()))?;

    let lookup_id = |tok: &str| -> Option<u32> {
        vocab_obj
            .get(tok)
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
    };
    let bos_id = lookup_id("<|startoftext|>").unwrap_or(CLIP_BOS_TOKEN_ID);
    let eos_id = lookup_id("<|endoftext|>").unwrap_or(CLIP_EOS_TOKEN_ID);
    let pad_id = lookup_id(pad_token).unwrap_or(default_pad_id);

    let merges_str = std::str::from_utf8(merges_bytes)
        .map_err(|e| Error::Config(format!("CLIP merges.txt is not valid UTF-8: {e}")))?;
    let mut merges_json = Vec::new();
    for raw_line in merges_str.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with("#version") {
            continue;
        }
        if let Some((a, b)) = line.split_once(' ') {
            merges_json.push(json!([a, b]));
        }
    }

    let mut vocab_clone: Map<String, Value> = vocab_obj.clone();
    vocab_clone
        .entry("<|startoftext|>".to_owned())
        .or_insert_with(|| json!(bos_id));
    vocab_clone
        .entry("<|endoftext|>".to_owned())
        .or_insert_with(|| json!(eos_id));

    let doc = json!({
        "version": "1.0",
        "truncation": { "max_length": CLIP_MAX_SEQUENCE_LENGTH },
        "padding": {
            "length": CLIP_MAX_SEQUENCE_LENGTH,
            "pad_id": pad_id,
            "pad_token": pad_token,
        },
        "added_tokens": [
            { "id": bos_id, "content": "<|startoftext|>", "special": true },
            { "id": eos_id, "content": "<|endoftext|>", "special": true },
        ],
        "normalizer": { "type": "Lowercase" },
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "use_regex": true,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                { "SpecialToken": { "id": "<|startoftext|>", "type_id": 0 } },
                { "Sequence": { "id": "A", "type_id": 0 } },
                { "SpecialToken": { "id": "<|endoftext|>", "type_id": 0 } },
            ],
            "special_tokens": {
                "<|startoftext|>": { "id": "<|startoftext|>", "ids": [bos_id], "tokens": ["<|startoftext|>"] },
                "<|endoftext|>": { "id": "<|endoftext|>", "ids": [eos_id], "tokens": ["<|endoftext|>"] },
            }
        },
        "model": {
            "type": "BPE",
            "end_of_word_suffix": "</w>",
            "unk_token": "<|endoftext|>",
            "vocab": Value::Object(vocab_clone),
            "merges": Value::Array(merges_json),
        }
    });

    let tok = Tokenizer::from_json_value(&doc)
        .map_err(|e| Error::Config(format!("failed to build CLIP BPE tokenizer: {e}")))?;
    Ok((tok, bos_id, eos_id, pad_id))
}

/// Build a single HuggingFace CLIP ByteLevel `</w>` BPE [`Tokenizer`] directly from
/// `vocab.json` + `merges.txt` bytes.
pub fn load_clip_bpe_tokenizer(
    vocab_bytes: &[u8],
    merges_bytes: &[u8],
    pad_token: &str,
    default_pad_id: u32,
) -> Result<Tokenizer> {
    let (tok, _, _, _) =
        build_clip_bpe_tokenizer(vocab_bytes, merges_bytes, pad_token, default_pad_id)?;
    Ok(tok)
}

/// Pack raw body token IDs into `[BOS, body[..max_len-2], EOS, PAD...]` of exact length `max_len`.
///
/// Returns `(input_ids, eos_pos, truncated)`.
pub fn pack_clip_sequence(
    body: &[u32],
    bos: u32,
    eos: u32,
    pad: u32,
    max_len: usize,
) -> (Vec<u32>, usize, bool) {
    let body_cap = max_len.saturating_sub(2);
    let truncated = body.len() > body_cap;
    let kept = &body[..body.len().min(body_cap)];
    let mut ids = Vec::with_capacity(max_len);
    ids.push(bos);
    ids.extend_from_slice(kept);
    let eos_pos = ids.len();
    ids.push(eos);
    ids.resize(max_len, pad);
    (ids, eos_pos, truncated)
}

/// Unified single-tower CLIP BPE tokenizer producing exact length-77 padded token IDs and EOS
/// positions (`<|startoftext|>` BOS, `<|endoftext|>` EOS, configurable pad token).
#[derive(Debug, Clone)]
pub struct ClipTokenizer {
    inner: Tokenizer,
    bos_id: u32,
    eos_id: u32,
    pad_id: u32,
    max_len: usize,
}

impl ClipTokenizer {
    /// Parse from a HuggingFace `tokenizer.json` buffer (defaults `pad_id = eos_id`).
    pub fn from_tokenizer_json(raw: &[u8]) -> Result<Self> {
        let tok = Tokenizer::from_json_bytes(raw)
            .map_err(|e| Error::Config(format!("failed to parse CLIP tokenizer.json: {e}")))?;
        Ok(Self::from_tokenizer(tok))
    }

    /// Wrap an already-parsed [`Tokenizer`] using its special BOS/EOS tokens (`pad_id = eos_id`).
    pub fn from_tokenizer(tok: Tokenizer) -> Self {
        let bos_id = tok
            .special_tokens()
            .bos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tok.token_to_id("<|startoftext|>"))
            .unwrap_or(CLIP_BOS_TOKEN_ID);
        let eos_id = tok
            .special_tokens()
            .eos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tok.token_to_id("<|endoftext|>"))
            .unwrap_or(CLIP_EOS_TOKEN_ID);
        Self {
            inner: tok,
            bos_id,
            eos_id,
            pad_id: eos_id,
            max_len: CLIP_MAX_SEQUENCE_LENGTH,
        }
    }

    /// Build from CLIP `vocab.json` + `merges.txt` bytes with `<|endoftext|>` padding
    /// (standard OpenAI CLIP ViT-L/14, used by SDXL `tokenizer` and Kandinsky 6).
    pub fn from_vocab_and_merges(vocab_bytes: &[u8], merges_bytes: &[u8]) -> Result<Self> {
        Self::from_vocab_and_merges_with_pad(
            vocab_bytes,
            merges_bytes,
            "<|endoftext|>",
            CLIP_1_PAD_TOKEN_ID,
        )
    }

    /// Build from CLIP `vocab.json` + `merges.txt` bytes with an explicit pad token
    /// (e.g. `"!"` / `0` for OpenCLIP ViT-bigG).
    pub fn from_vocab_and_merges_with_pad(
        vocab_bytes: &[u8],
        merges_bytes: &[u8],
        pad_token: &str,
        default_pad_id: u32,
    ) -> Result<Self> {
        let (inner, bos_id, eos_id, pad_id) =
            build_clip_bpe_tokenizer(vocab_bytes, merges_bytes, pad_token, default_pad_id)?;
        Ok(Self {
            inner,
            bos_id,
            eos_id,
            pad_id,
            max_len: CLIP_MAX_SEQUENCE_LENGTH,
        })
    }

    /// Override `max_len` (default `77`; must be `>= 2` to fit BOS and EOS).
    pub fn with_max_len(mut self, max_len: usize) -> Result<Self> {
        if max_len < 2 {
            return Err(Error::Config(format!(
                "CLIP max_len must be >= 2 (BOS + EOS), got {max_len}"
            )));
        }
        self.max_len = max_len;
        Ok(self)
    }

    #[inline]
    pub fn inner(&self) -> &Tokenizer {
        &self.inner
    }

    #[inline]
    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }

    #[inline]
    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    #[inline]
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    #[inline]
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Encode `prompt` into `(input_ids [max_len], eos_pos)`.
    pub fn encode(&self, prompt: &str) -> (Vec<u32>, usize) {
        let (ids, eos_pos, _) = self.encode_with_truncation(prompt);
        (ids, eos_pos)
    }

    /// Encode `prompt` into `(input_ids [max_len], eos_pos, truncated)`.
    pub fn encode_with_truncation(&self, prompt: &str) -> (Vec<u32>, usize, bool) {
        let body = self.inner.encode(prompt);
        pack_clip_sequence(&body, self.bos_id, self.eos_id, self.pad_id, self.max_len)
    }
}

/// Standard CLIP LayerNorm epsilon (`1e-5`).
pub const CLIP_LAYER_NORM_EPS: f32 = 1e-5;

/// MLP hidden activation used by CLIP / SigLIP2 transformer encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipActivation {
    /// OpenAI CLIP `QuickGELU`: `x * sigmoid(1.702 * x)`.
    QuickGelu,
    /// OpenCLIP exact `GELU(erf)`: `0.5 * x * (1 + erf(x / sqrt(2)))`.
    GeluErf,
    /// Approximate `GELU(tanh)` (used by SigLIP2).
    GeluTanh,
}

/// Configuration of a CLIP text encoder (CLIP-L/14, OpenCLIP-G/14, Kandinsky CLIP-L).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipTextConfig {
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub layer_norm_eps: f32,
    pub activation: ClipActivation,
    pub with_projection: bool,
    pub projection_dim: usize,
    pub key_prefix: String,
}

impl ClipTextConfig {
    pub fn clip_l_14() -> Self {
        Self {
            vocab_size: 49_408, max_position_embeddings: CLIP_MAX_SEQUENCE_LENGTH, hidden_size: 768,
            intermediate_size: 3072, num_hidden_layers: 12, num_attention_heads: 12,
            layer_norm_eps: CLIP_LAYER_NORM_EPS, activation: ClipActivation::QuickGelu,
            with_projection: false, projection_dim: 768, key_prefix: "text_model.".to_owned(),
        }
    }
    pub fn openclip_g_14() -> Self {
        Self {
            hidden_size: 1280, intermediate_size: 5120, num_hidden_layers: 32, num_attention_heads: 20,
            activation: ClipActivation::GeluErf, with_projection: true, projection_dim: 1280, ..Self::clip_l_14()
        }
    }
    pub fn kandinsky_clip_l() -> Self { Self { key_prefix: String::new(), ..Self::clip_l_14() } }
    #[inline] pub fn head_dim(&self) -> usize { self.hidden_size / self.num_attention_heads }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.max_position_embeddings == 0 || self.hidden_size == 0
            || self.intermediate_size == 0 || self.num_hidden_layers == 0 || self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads) || (self.with_projection && self.projection_dim == 0)
        {
            return Err(Error::Config(format!("invalid ClipTextConfig: {self:?}")));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_vocab_and_merges() -> (Vec<u8>, Vec<u8>) {
        let vocab = json!({
            "!": 0,
            "c": 1,
            "a": 2,
            "t": 3,
            "t</w>": 4,
            "ca": 5,
            "cat</w>": 6,
            "d": 7,
            "o": 8,
            "g</w>": 9,
            "do": 10,
            "dog</w>": 11,
            "<|startoftext|>": CLIP_BOS_TOKEN_ID,
            "<|endoftext|>": CLIP_EOS_TOKEN_ID,
        });
        let merges = "#version: 0.2\nc a\nca t</w>\nd o\ndo g</w>\n";
        (serde_json::to_vec(&vocab).unwrap(), merges.as_bytes().to_vec())
    }

    #[test]
    fn shared_clip_tokenizer_sets_special_tokens_unk_and_exact_ids_for_vit_l_and_bigg() {
        let (vocab, merges) = fixture_vocab_and_merges();

        // ViT-L (SDXL tokenizer_1 & Kandinsky 6): pad = <|endoftext|> (49407)
        let vit_l = ClipTokenizer::from_vocab_and_merges(&vocab, &merges).unwrap();
        assert_eq!(vit_l.bos_id(), CLIP_BOS_TOKEN_ID);
        assert_eq!(vit_l.eos_id(), CLIP_EOS_TOKEN_ID);
        assert_eq!(vit_l.pad_id(), CLIP_1_PAD_TOKEN_ID);
        // TemplateProcessing post-processor populates BOS/EOS on the underlying Tokenizer.
        assert_eq!(
            vit_l.inner().special_tokens().bos.as_ref().map(|(_, id)| *id),
            Some(CLIP_BOS_TOKEN_ID)
        );
        assert_eq!(
            vit_l.inner().special_tokens().eos.as_ref().map(|(_, id)| *id),
            Some(CLIP_EOS_TOKEN_ID)
        );

        let (ids_l, eos_pos_l) = vit_l.encode("CAT dog");
        assert_eq!(ids_l.len(), CLIP_MAX_SEQUENCE_LENGTH);
        assert_eq!(ids_l[0], CLIP_BOS_TOKEN_ID);
        assert_eq!(ids_l[1], 6); // "cat</w>" (lowercased)
        assert_eq!(ids_l[2], 11); // "dog</w>"
        assert_eq!(eos_pos_l, 3);
        assert_eq!(ids_l[3], CLIP_EOS_TOKEN_ID);
        assert!(ids_l[4..].iter().all(|&id| id == CLIP_1_PAD_TOKEN_ID));

        // OpenCLIP ViT-bigG (SDXL tokenizer_2): pad = "!" (0)
        let bigg = ClipTokenizer::from_vocab_and_merges_with_pad(
            &vocab,
            &merges,
            "!",
            CLIP_2_PAD_TOKEN_ID,
        )
        .unwrap();
        assert_eq!(bigg.pad_id(), 0);
        let (ids_g, eos_pos_g) = bigg.encode("CAT dog");
        assert_eq!(ids_g[..4], ids_l[..4]);
        assert_eq!(eos_pos_g, 3);
        assert!(ids_g[4..].iter().all(|&id| id == 0));

        // Unseen characters fall back cleanly to `unk_token` (`<|endoftext|>` = 49407) instead of
        // silently dropping the token.
        let (unk_ids, unk_eos) = vit_l.encode("zzz");
        assert_eq!(unk_ids[0], CLIP_BOS_TOKEN_ID);
        assert!(
            unk_eos > 1 && unk_ids[1..unk_eos].contains(&CLIP_EOS_TOKEN_ID),
            "expected unk_token (<|endoftext|>) to be emitted for OOV input, got {:?}",
            &unk_ids[..=unk_eos]
        );
    }

    #[test]
    fn shared_clip_tokenizer_truncates_at_max_len_minus_two() {
        let (vocab, merges) = fixture_vocab_and_merges();
        let tok = ClipTokenizer::from_vocab_and_merges(&vocab, &merges)
            .unwrap()
            .with_max_len(4)
            .unwrap();
        let (ids, eos_pos, truncated) = tok.encode_with_truncation("cat dog cat dog");
        assert!(truncated);
        assert_eq!(ids, vec![CLIP_BOS_TOKEN_ID, 6, 11, CLIP_EOS_TOKEN_ID]);
        assert_eq!(eos_pos, 3);
    }
}
