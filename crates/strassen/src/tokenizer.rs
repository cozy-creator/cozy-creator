//! Pure-safe, zero-dependency HuggingFace `tokenizer.json` reader & encoder (`xs-235`).
//!
//! Supports:
//! - Byte-level BPE (`GPT-2`, `CLIP`, `Qwen3`, `Mistral` `tokenizer.json` with `model.vocab`,
//!   `model.merges` in both legacy `"a b"` and modern `["a", "b"]` pair-array formats,
//!   `added_tokens`, special BOS/EOS/PAD/UNK tokens, CLIP `</w>` suffix, Metaspace `▁`, and
//!   `<0xNN>` byte fallback).
//! - WordPiece (`##` continuing-subword greedy longest-match).
//! - Whitespace fallback tokenization.
//! - Clean truncation and padding to `max_length` (e.g. `77` for SDXL CLIP, `512` for FLUX.2
//!   Qwen3/Mistral), preserving BOS/EOS boundaries and producing an exact `attention_mask`.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Error, Result};

/// Tokenization algorithm selected from `tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerKind {
    ByteLevelBpe,
    WordPiece,
    Whitespace,
}

/// Pre-tokenization behavior inferred from `tokenizer.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PreTokenizerMode {
    ByteLevel { add_prefix_space: bool },
    Metaspace { replacement: char, add_prefix_space: bool },
    Whitespace,
}

/// Discovered special token bindings from `tokenizer.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecialTokens {
    pub bos: Option<(String, u32)>,
    pub eos: Option<(String, u32)>,
    pub pad: Option<(String, u32)>,
    pub unk: Option<(String, u32)>,
}

/// Options controlling special tokens, truncation, and padding during [`Tokenizer::encode_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOptions {
    pub max_length: Option<usize>,
    pub add_bos: bool,
    pub add_eos: bool,
    pub pad_to_max_length: bool,
    pub truncate: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self::raw()
    }
}

impl EncodeOptions {
    /// Encode raw text without adding BOS/EOS, truncating, or padding.
    pub const fn raw() -> Self {
        Self {
            max_length: None,
            add_bos: false,
            add_eos: false,
            pad_to_max_length: false,
            truncate: false,
        }
    }

    /// Standard SDXL CLIP-L / OpenCLIP-G encoding: BOS + tokens + EOS, truncated & padded to 77.
    pub const fn clip_77() -> Self {
        Self {
            max_length: Some(77),
            add_bos: true,
            add_eos: true,
            pad_to_max_length: true,
            truncate: true,
        }
    }

    /// Standard FLUX.2 Qwen3 / Mistral conditioning encoding: truncated & padded to 512 tokens.
    pub const fn flux2_512() -> Self {
        Self {
            max_length: Some(512),
            add_bos: true,
            add_eos: true,
            pad_to_max_length: true,
            truncate: true,
        }
    }
}

/// Output of encoding a prompt with [`Tokenizer::encode_with_options`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodedSequence {
    pub input_ids: Vec<u32>,
    pub attention_mask: Vec<u8>,
    pub truncated: bool,
}

/// Pure-safe HuggingFace `tokenizer.json` tokenizer.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    kind: TokenizerKind,
    pre_tokenizer: PreTokenizerMode,
    lowercase: bool,
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    merges: HashMap<(String, String), usize>,
    added_tokens: Vec<(String, u32, bool)>,
    special_token_ids: HashSet<u32>,
    special: SpecialTokens,
    continuing_subword_prefix: String,
    end_of_word_suffix: Option<String>,
    byte_fallback: bool,
    default_max_length: Option<usize>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
}

impl Tokenizer {
    /// Load and parse a HuggingFace `tokenizer.json` file from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    /// Parse a HuggingFace `tokenizer.json` document from UTF-8 bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let s = std::str::from_utf8(bytes)
            .map_err(|e| Error::Config(format!("tokenizer.json is not valid UTF-8: {e}")))?;
        Self::from_json_str(s)
    }

    /// Parse a HuggingFace `tokenizer.json` document from a JSON string.
    pub fn from_json_str(json_str: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(json_str)?;
        Self::from_json_value(&root)
    }

    /// Parse a HuggingFace `tokenizer.json` document from a [`serde_json::Value`].
    pub fn from_json_value(root: &Value) -> Result<Self> {
        let model = root
            .get("model")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::Config("tokenizer.json missing `model` object".into()))?;

        let model_type = model
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();

        let mut vocab = HashMap::new();
        let mut id_to_token = HashMap::new();

        match model.get("vocab") {
            Some(Value::Object(map)) => {
                for (tok, id_val) in map {
                    let id = id_val.as_u64().ok_or_else(|| {
                        Error::Config(format!("non-integer vocab id for token {tok:?}"))
                    })?;
                    let id = u32::try_from(id).map_err(|_| {
                        Error::Config(format!("vocab id {id} overflows u32 for token {tok:?}"))
                    })?;
                    vocab.insert(tok.clone(), id);
                    id_to_token.insert(id, tok.clone());
                }
            }
            Some(Value::Array(items)) => {
                // Unigram-style `[[token, score], ...]` fallback.
                for (idx, item) in items.iter().enumerate() {
                    if let Some(tok) = item
                        .as_array()
                        .and_then(|pair| pair.first())
                        .and_then(Value::as_str)
                    {
                        let id = idx as u32;
                        vocab.insert(tok.to_owned(), id);
                        id_to_token.insert(id, tok.to_owned());
                    }
                }
            }
            _ => {
                return Err(Error::Config(
                    "tokenizer.json `model.vocab` must be a map or array".into(),
                ));
            }
        }

        let mut merges = HashMap::new();
        if let Some(merge_arr) = model.get("merges").and_then(Value::as_array) {
            for (rank, entry) in merge_arr.iter().enumerate() {
                if let Some(line) = entry.as_str() {
                    if let Some((a, b)) = line.split_once(' ') {
                        merges.insert((a.to_owned(), b.to_owned()), rank);
                    }
                } else if let Some(pair) = entry.as_array()
                    && pair.len() == 2
                    && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
                {
                    merges.insert((a.to_owned(), b.to_owned()), rank);
                }
            }
        }

        let kind = match model_type.as_str() {
            "bpe" => TokenizerKind::ByteLevelBpe,
            "wordpiece" => TokenizerKind::WordPiece,
            "whitespace" => TokenizerKind::Whitespace,
            _ if !merges.is_empty() => TokenizerKind::ByteLevelBpe,
            _ => TokenizerKind::Whitespace,
        };

        let mut added_tokens: Vec<(String, u32, bool)> = Vec::new();
        let mut special_token_ids = HashSet::new();
        if let Some(arr) = root.get("added_tokens").and_then(Value::as_array) {
            for item in arr {
                let Some(obj) = item.as_object() else {
                    continue;
                };
                let Some(content) = obj.get("content").and_then(Value::as_str) else {
                    continue;
                };
                let Some(id_u64) = obj.get("id").and_then(Value::as_u64) else {
                    continue;
                };
                let Ok(id) = u32::try_from(id_u64) else {
                    continue;
                };
                let is_special = obj
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                vocab.insert(content.to_owned(), id);
                id_to_token.insert(id, content.to_owned());
                if is_special {
                    special_token_ids.insert(id);
                }
                added_tokens.push((content.to_owned(), id, is_special));
            }
        }
        // Sort longest-first so multi-character added tokens match greedily before shorter prefixes.
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let lowercase = has_lowercase_normalizer(root.get("normalizer"));
        let pre_tokenizer = parse_pre_tokenizer(root.get("pre_tokenizer"), kind);

        let continuing_subword_prefix = model
            .get("continuing_subword_prefix")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| {
                if kind == TokenizerKind::WordPiece {
                    "##".to_owned()
                } else {
                    String::new()
                }
            });

        let end_of_word_suffix = model
            .get("end_of_word_suffix")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);

        let byte_fallback = model
            .get("byte_fallback")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || vocab.contains_key("<0x00>");

        let default_max_length = root
            .get("truncation")
            .and_then(|v| v.get("max_length"))
            .and_then(Value::as_u64)
            .or_else(|| {
                root.get("padding")
                    .and_then(|v| v.get("length"))
                    .and_then(Value::as_u64)
            })
            .map(|n| n as usize);

        let special = discover_special_tokens(root, model, &vocab, &id_to_token);
        for tok in [&special.bos, &special.eos, &special.pad, &special.unk]
            .into_iter()
            .flatten()
        {
            special_token_ids.insert(tok.1);
        }

        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();

        Ok(Self {
            kind,
            pre_tokenizer,
            lowercase,
            vocab,
            id_to_token,
            merges,
            added_tokens,
            special_token_ids,
            special,
            continuing_subword_prefix,
            end_of_word_suffix,
            byte_fallback,
            default_max_length,
            byte_encoder,
            byte_decoder,
        })
    }

    /// Construct a lightweight fallback whitespace tokenizer directly from a token list.
    pub fn from_whitespace_vocab(tokens: &[&str]) -> Self {
        let mut vocab = HashMap::new();
        let mut id_to_token = HashMap::new();
        for (idx, &tok) in tokens.iter().enumerate() {
            let id = idx as u32;
            vocab.insert(tok.to_owned(), id);
            id_to_token.insert(id, tok.to_owned());
        }
        let special = SpecialTokens {
            bos: lookup_any(&vocab, &["<s>", "<|startoftext|>", "[CLS]"]),
            eos: lookup_any(&vocab, &["</s>", "<|endoftext|>", "[SEP]"]),
            pad: lookup_any(&vocab, &["<pad>", "[PAD]"]),
            unk: lookup_any(&vocab, &["<unk>", "[UNK]"]),
        };
        let mut special_token_ids = HashSet::new();
        for tok in [&special.bos, &special.eos, &special.pad, &special.unk]
            .into_iter()
            .flatten()
        {
            special_token_ids.insert(tok.1);
        }
        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();
        Self {
            kind: TokenizerKind::Whitespace,
            pre_tokenizer: PreTokenizerMode::Whitespace,
            lowercase: false,
            vocab,
            id_to_token,
            merges: HashMap::new(),
            added_tokens: Vec::new(),
            special_token_ids,
            special,
            continuing_subword_prefix: String::new(),
            end_of_word_suffix: None,
            byte_fallback: false,
            default_max_length: None,
            byte_encoder,
            byte_decoder,
        }
    }

    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn special_tokens(&self) -> &SpecialTokens {
        &self.special
    }

    pub fn default_max_length(&self) -> Option<usize> {
        self.default_max_length
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(&id).map(String::as_str)
    }

    /// Encode text into raw token IDs without BOS/EOS, truncation, or padding.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_options(text, EncodeOptions::raw()).input_ids
    }

    /// Encode text with explicit BOS/EOS, truncation, and padding options.
    pub fn encode_with_options(&self, text: &str, opts: EncodeOptions) -> EncodedSequence {
        let mut body = Vec::new();
        for segment in split_added_tokens(text, &self.added_tokens) {
            match segment {
                Segment::Added(id) => body.push(id),
                Segment::Text(raw) => {
                    let normalized = if self.lowercase {
                        raw.to_lowercase()
                    } else {
                        raw.to_owned()
                    };
                    self.encode_text_segment(&normalized, &mut body);
                }
            }
        }

        let bos_id = if opts.add_bos {
            self.special.bos.as_ref().map(|(_, id)| *id)
        } else {
            None
        };
        let eos_id = if opts.add_eos {
            self.special.eos.as_ref().map(|(_, id)| *id)
        } else {
            None
        };

        let mut ids = Vec::with_capacity(
            body.len() + usize::from(bos_id.is_some()) + usize::from(eos_id.is_some()),
        );
        let mut truncated = false;

        if let Some(max_len) = opts.max_length.filter(|_| opts.truncate) {
            if max_len == 0 {
                return EncodedSequence {
                    input_ids: Vec::new(),
                    attention_mask: Vec::new(),
                    truncated: !body.is_empty() || bos_id.is_some() || eos_id.is_some(),
                };
            }
            let reserved = usize::from(bos_id.is_some()) + usize::from(eos_id.is_some());
            let body_cap = max_len.saturating_sub(reserved);
            if let Some(bos) = bos_id {
                ids.push(bos);
            }
            if body.len() > body_cap {
                truncated = true;
                ids.extend_from_slice(&body[..body_cap]);
            } else {
                ids.extend_from_slice(&body);
            }
            if let Some(eos) = eos_id
                && ids.len() < max_len
            {
                ids.push(eos);
            }
            if ids.len() > max_len {
                ids.truncate(max_len);
                truncated = true;
            }
        } else {
            if let Some(bos) = bos_id {
                ids.push(bos);
            }
            ids.extend_from_slice(&body);
            if let Some(eos) = eos_id {
                ids.push(eos);
            }
        }

        let real_len = ids.len();
        let mut mask = vec![1u8; real_len];

        if opts.pad_to_max_length
            && let Some(max_len) = opts.max_length
            && ids.len() < max_len
        {
            let pad_id = self
                .special
                .pad
                .as_ref()
                .map(|(_, id)| *id)
                .or_else(|| self.special.eos.as_ref().map(|(_, id)| *id))
                .unwrap_or(0);
            let pad_count = max_len - ids.len();
            ids.resize(max_len, pad_id);
            mask.resize(real_len + pad_count, 0);
        }

        EncodedSequence {
            input_ids: ids,
            attention_mask: mask,
            truncated,
        }
    }

    /// Decode token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut raw_pieces = Vec::new();
        for &id in ids {
            if skip_special_tokens && self.special_token_ids.contains(&id) {
                continue;
            }
            if let Some(tok) = self.id_to_token.get(&id) {
                raw_pieces.push(tok.as_str());
            }
        }

        match self.kind {
            TokenizerKind::ByteLevelBpe => match &self.pre_tokenizer {
                PreTokenizerMode::ByteLevel { .. } => {
                    let mut bytes = Vec::new();
                    for piece in raw_pieces {
                        if let Some(b) = parse_hex_byte_token(piece) {
                            bytes.push(b);
                            continue;
                        }
                        for ch in piece.chars() {
                            if let Some(&b) = self.byte_decoder.get(&ch) {
                                bytes.push(b);
                            } else {
                                let mut buf = [0u8; 4];
                                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                        }
                    }
                    String::from_utf8_lossy(&bytes).into_owned()
                }
                PreTokenizerMode::Metaspace { replacement, .. } => {
                    let mut bytes = Vec::new();
                    for piece in raw_pieces {
                        if let Some(b) = parse_hex_byte_token(piece) {
                            bytes.push(b);
                        } else {
                            let replaced = piece.replace(*replacement, " ");
                            bytes.extend_from_slice(replaced.as_bytes());
                        }
                    }
                    String::from_utf8_lossy(&bytes)
                        .trim_start_matches(' ')
                        .to_owned()
                }
                PreTokenizerMode::Whitespace => {
                    let joined = raw_pieces.concat();
                    if let Some(ref suffix) = self.end_of_word_suffix {
                        joined.replace(suffix, " ").trim_end().to_owned()
                    } else {
                        raw_pieces.join(" ")
                    }
                }
            },
            TokenizerKind::WordPiece => {
                let mut out = String::new();
                for piece in raw_pieces {
                    if !self.continuing_subword_prefix.is_empty()
                        && let Some(rest) = piece.strip_prefix(&self.continuing_subword_prefix)
                    {
                        out.push_str(rest);
                    } else {
                        if !out.is_empty() {
                            out.push(' ');
                        }
                        out.push_str(piece);
                    }
                }
                out
            }
            TokenizerKind::Whitespace => raw_pieces.join(" "),
        }
    }

    fn encode_text_segment(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        match self.kind {
            TokenizerKind::ByteLevelBpe => self.encode_bpe_segment(text, out),
            TokenizerKind::WordPiece => self.encode_wordpiece_segment(text, out),
            TokenizerKind::Whitespace => self.encode_whitespace_segment(text, out),
        }
    }

    fn encode_bpe_segment(&self, text: &str, out: &mut Vec<u32>) {
        match &self.pre_tokenizer {
            PreTokenizerMode::ByteLevel { add_prefix_space } => {
                let owned;
                let slice = if *add_prefix_space && !text.starts_with(' ') {
                    owned = format!(" {text}");
                    owned.as_str()
                } else {
                    text
                };
                for chunk in pretokenize_gpt2(slice) {
                    let encoded: String = chunk
                        .as_bytes()
                        .iter()
                        .map(|&b| self.byte_encoder[b as usize])
                        .collect();
                    let symbols: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
                    let merged = self.apply_bpe(symbols);
                    for tok in merged {
                        self.push_token_or_fallback(&tok, out);
                    }
                }
            }
            PreTokenizerMode::Metaspace {
                replacement,
                add_prefix_space,
            } => {
                let mut normalized = String::with_capacity(text.len() + 4);
                if *add_prefix_space && !text.starts_with(' ') {
                    normalized.push(*replacement);
                }
                for ch in text.chars() {
                    if ch == ' ' {
                        normalized.push(*replacement);
                    } else {
                        normalized.push(ch);
                    }
                }
                let symbols: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();
                let merged = self.apply_bpe(symbols);
                for tok in merged {
                    self.push_token_or_fallback(&tok, out);
                }
            }
            PreTokenizerMode::Whitespace => {
                for word in text.split_whitespace() {
                    let mut symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();
                    if let Some(ref suffix) = self.end_of_word_suffix
                        && let Some(last) = symbols.last_mut()
                    {
                        last.push_str(suffix);
                    }
                    let merged = self.apply_bpe(symbols);
                    for tok in merged {
                        self.push_token_or_fallback(&tok, out);
                    }
                }
            }
        }
    }

    fn apply_bpe(&self, mut symbols: Vec<String>) -> Vec<String> {
        if symbols.len() <= 1 || self.merges.is_empty() {
            return symbols;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..symbols.len().saturating_sub(1) {
                // Avoid cloning when probing merges by searching with a small lookup key.
                if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone()))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = Some(i);
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let first = symbols[idx].clone();
            let second = symbols[idx + 1].clone();
            let mut merged_tok = String::with_capacity(first.len() + second.len());
            merged_tok.push_str(&first);
            merged_tok.push_str(&second);

            let mut next = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == first && symbols[i + 1] == second {
                    next.push(merged_tok.clone());
                    i += 2;
                } else {
                    next.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = next;
            if symbols.len() <= 1 {
                break;
            }
        }
        symbols
    }

    fn encode_wordpiece_segment(&self, text: &str, out: &mut Vec<u32>) {
        for word in split_whitespace_and_punct(text) {
            if let Some(&id) = self.vocab.get(word) {
                out.push(id);
                continue;
            }
            let chars: Vec<char> = word.chars().collect();
            let mut start = 0;
            let mut sub_ids = Vec::new();
            let mut failed = false;
            while start < chars.len() {
                let mut end = chars.len();
                let mut matched = None;
                while start < end {
                    let piece: String = chars[start..end].iter().collect();
                    let candidate = if start > 0 && !self.continuing_subword_prefix.is_empty() {
                        format!("{}{piece}", self.continuing_subword_prefix)
                    } else {
                        piece
                    };
                    if let Some(&id) = self.vocab.get(&candidate) {
                        matched = Some((id, end));
                        break;
                    }
                    end -= 1;
                }
                if let Some((id, next_start)) = matched {
                    sub_ids.push(id);
                    start = next_start;
                } else {
                    failed = true;
                    break;
                }
            }
            if failed {
                if let Some((_, unk_id)) = self.special.unk {
                    out.push(unk_id);
                }
            } else {
                out.extend(sub_ids);
            }
        }
    }

    fn encode_whitespace_segment(&self, text: &str, out: &mut Vec<u32>) {
        for word in text.split_whitespace() {
            if let Some(&id) = self.vocab.get(word) {
                out.push(id);
            } else if let Some(&id) = self.vocab.get(&word.to_lowercase()) {
                out.push(id);
            } else {
                self.push_token_or_fallback(word, out);
            }
        }
    }

    fn push_token_or_fallback(&self, token: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.vocab.get(token) {
            out.push(id);
            return;
        }
        if self.byte_fallback {
            let mut all_found = true;
            let mut byte_ids = Vec::with_capacity(token.len());
            for &b in token.as_bytes() {
                let hex_tok = format!("<0x{b:02X}>");
                if let Some(&id) = self.vocab.get(&hex_tok) {
                    byte_ids.push(id);
                } else {
                    all_found = false;
                    break;
                }
            }
            if all_found && !byte_ids.is_empty() {
                out.extend(byte_ids);
                return;
            }
        }
        if let Some((_, unk_id)) = self.special.unk {
            out.push(unk_id);
        }
    }
}

enum Segment<'a> {
    Added(u32),
    Text(&'a str),
}

fn split_added_tokens<'a>(text: &'a str, added: &[(String, u32, bool)]) -> Vec<Segment<'a>> {
    if added.is_empty() || text.is_empty() {
        return if text.is_empty() {
            Vec::new()
        } else {
            vec![Segment::Text(text)]
        };
    }
    let mut out = Vec::new();
    let mut cursor = 0usize;
    let mut text_start = 0usize;
    while cursor < text.len() {
        let rest = &text[cursor..];
        let mut found = None;
        for (tok, id, _) in added {
            if !tok.is_empty() && rest.starts_with(tok.as_str()) {
                found = Some((tok.len(), *id));
                break;
            }
        }
        if let Some((len, id)) = found {
            if cursor > text_start {
                out.push(Segment::Text(&text[text_start..cursor]));
            }
            out.push(Segment::Added(id));
            cursor += len;
            text_start = cursor;
        } else {
            let ch_len = rest.chars().next().map_or(1, char::len_utf8);
            cursor += ch_len;
        }
    }
    if text_start < text.len() {
        out.push(Segment::Text(&text[text_start..]));
    }
    out
}

/// Canonical GPT-2 / CLIP / Qwen 256-byte bijective unicode table.
fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    bs.extend(u32::from(b'!')..=u32::from(b'~'));
    bs.extend(0xA1u32..=0xACu32);
    bs.extend(0xAEu32..=0xFFu32);

    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).expect("valid GPT-2 byte-level unicode scalar");
        enc[b as usize] = ch;
        dec.insert(ch, b as u8);
    }
    (enc, dec)
}

/// Zero-regex GPT-2 / Qwen pre-tokenizer chunking:
/// - English contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`)
/// - Optional leading single space + run of letters
/// - Optional leading single space + run of digits
/// - Optional leading single space + run of punctuation/symbols
/// - Whitespace runs (preserving trailing space to attach to the next word when possible)
fn pretokenize_gpt2(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let len = text.len();

    while i < len {
        let rest = &text[i..];

        // 1. Common contractions ('s, 't, 're, 've, 'm, 'll, 'd).
        if let Some(clen) = match_contraction(rest) {
            out.push(&text[i..i + clen]);
            i += clen;
            continue;
        }

        let mut chars = rest.char_indices();
        let Some((_, first)) = chars.next() else {
            break;
        };

        // 2. Optional single leading space attached to letters / numbers / punctuation.
        if first == ' '
            && let Some((next_off, second)) = chars.next()
            && !second.is_whitespace()
        {
            let mut end = next_off + second.len_utf8();
            if second.is_alphabetic() {
                for (off, ch) in chars {
                    if ch.is_alphabetic() {
                        end = off + ch.len_utf8();
                    } else {
                        break;
                    }
                }
            } else if second.is_numeric() {
                for (off, ch) in chars {
                    if ch.is_numeric() {
                        end = off + ch.len_utf8();
                    } else {
                        break;
                    }
                }
            } else {
                for (off, ch) in chars {
                    if !ch.is_whitespace() && !ch.is_alphanumeric() {
                        end = off + ch.len_utf8();
                    } else {
                        break;
                    }
                }
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 3. Letters / digits / punctuation without leading space.
        if first.is_alphabetic() {
            let mut end = first.len_utf8();
            for (off, ch) in chars {
                if ch.is_alphabetic() {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
        } else if first.is_numeric() {
            let mut end = first.len_utf8();
            for (off, ch) in chars {
                if ch.is_numeric() {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
        } else if !first.is_whitespace() {
            let mut end = first.len_utf8();
            for (off, ch) in chars {
                if !ch.is_whitespace() && !ch.is_alphanumeric() {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
        } else {
            // 4. Whitespace run (keep final single space separate if followed by non-whitespace).
            let mut end = first.len_utf8();
            let mut last_space_start = None;
            for (off, ch) in chars {
                if ch.is_whitespace() {
                    if ch == ' ' {
                        last_space_start = Some(off);
                    } else {
                        last_space_start = None;
                    }
                    end = off + ch.len_utf8();
                } else {
                    if let Some(sp) = last_space_start
                        && sp > 0
                        && bytes[i + sp] == b' '
                    {
                        end = sp;
                    }
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
        }
    }
    out
}

fn match_contraction(s: &str) -> Option<usize> {
    const CONTRACTIONS: &[&str] = &[
        "'re", "'ve", "'ll", "'RE", "'VE", "'LL", "'s", "'t", "'m", "'d", "'S", "'T", "'M", "'D",
    ];
    for &c in CONTRACTIONS {
        if s.starts_with(c) {
            return Some(c.len());
        }
    }
    None
}

fn split_whitespace_and_punct(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = None;
    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if let Some(s) = start.take() {
                out.push(&text[s..idx]);
            }
        } else if is_wordpiece_punct(ch) {
            if let Some(s) = start.take() {
                out.push(&text[s..idx]);
            }
            out.push(&text[idx..idx + ch.len_utf8()]);
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        out.push(&text[s..]);
    }
    out
}

fn is_wordpiece_punct(ch: char) -> bool {
    ch.is_ascii_punctuation() || (!ch.is_alphanumeric() && !ch.is_whitespace())
}

fn parse_hex_byte_token(tok: &str) -> Option<u8> {
    let hex = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

fn has_lowercase_normalizer(val: Option<&Value>) -> bool {
    let Some(v) = val else {
        return false;
    };
    let Some(obj) = v.as_object() else {
        return false;
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("Lowercase") => true,
        Some("BertNormalizer") => obj
            .get("lowercase")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        Some("Sequence") => obj
            .get("normalizers")
            .and_then(Value::as_array)
            .is_some_and(|arr| arr.iter().any(|child| has_lowercase_normalizer(Some(child)))),
        _ => false,
    }
}

fn parse_pre_tokenizer(val: Option<&Value>, kind: TokenizerKind) -> PreTokenizerMode {
    if let Some(found) = inspect_pre_tokenizer(val) {
        return found;
    }
    match kind {
        TokenizerKind::ByteLevelBpe => PreTokenizerMode::ByteLevel {
            add_prefix_space: false,
        },
        TokenizerKind::WordPiece | TokenizerKind::Whitespace => PreTokenizerMode::Whitespace,
    }
}

fn inspect_pre_tokenizer(val: Option<&Value>) -> Option<PreTokenizerMode> {
    let obj = val?.as_object()?;
    match obj.get("type").and_then(Value::as_str)? {
        "ByteLevel" => Some(PreTokenizerMode::ByteLevel {
            add_prefix_space: obj
                .get("add_prefix_space")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }),
        "Metaspace" => {
            let replacement = obj
                .get("replacement")
                .and_then(Value::as_str)
                .and_then(|s| s.chars().next())
                .unwrap_or('▁');
            let add_prefix_space = obj
                .get("add_prefix_space")
                .and_then(Value::as_bool)
                .or_else(|| {
                    obj.get("prepend_scheme")
                        .and_then(Value::as_str)
                        .map(|s| s != "never")
                })
                .unwrap_or(true);
            Some(PreTokenizerMode::Metaspace {
                replacement,
                add_prefix_space,
            })
        }
        "Whitespace" | "WhitespaceSplit" | "BertPreTokenizer" => Some(PreTokenizerMode::Whitespace),
        "Sequence" => {
            let arr = obj.get("pretokenizers").and_then(Value::as_array)?;
            // Prefer ByteLevel / Metaspace if present anywhere in the pre-tokenizer sequence.
            for child in arr {
                if let Some(mode @ (PreTokenizerMode::ByteLevel { .. } | PreTokenizerMode::Metaspace { .. })) =
                    inspect_pre_tokenizer(Some(child))
                {
                    return Some(mode);
                }
            }
            for child in arr {
                if let Some(mode) = inspect_pre_tokenizer(Some(child)) {
                    return Some(mode);
                }
            }
            None
        }
        _ => None,
    }
}

fn discover_special_tokens(
    root: &Value,
    model: &serde_json::Map<String, Value>,
    vocab: &HashMap<String, u32>,
    id_to_token: &HashMap<u32, String>,
) -> SpecialTokens {
    let mut special = SpecialTokens::default();

    // 1. Post-processor explicit BOS/EOS declarations (`TemplateProcessing` / `RobertaProcessing`).
    extract_post_processor_specials(root.get("post_processor"), &mut special);

    // 2. Padding section (`padding.pad_id` / `padding.pad_token`).
    if let Some(pad) = root.get("padding").and_then(Value::as_object) {
        if let Some(tok) = pad.get("pad_token").and_then(Value::as_str)
            && let Some(id) = pad
                .get("pad_id")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .or_else(|| vocab.get(tok).copied())
        {
            special.pad = Some((tok.to_owned(), id));
        } else if let Some(id) = pad
            .get("pad_id")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            && let Some(tok) = id_to_token.get(&id)
        {
            special.pad = Some((tok.clone(), id));
        }
    }

    // 3. Model `unk_token`.
    if let Some(unk_tok) = model.get("unk_token").and_then(Value::as_str)
        && let Some(&id) = vocab.get(unk_tok)
    {
        special.unk = Some((unk_tok.to_owned(), id));
    }

    // 4. Fallback well-known special token names across CLIP, GPT-2, Qwen, Mistral, BERT.
    if special.bos.is_none() {
        special.bos = lookup_any(
            vocab,
            &["<|startoftext|>", "<s>", "<|bos|>", "<bos>", "[CLS]"],
        );
    }
    if special.eos.is_none() {
        special.eos = lookup_any(
            vocab,
            &[
                "<|endoftext|>",
                "</s>",
                "<|eos|>",
                "<eos>",
                "<|im_end|>",
                "[SEP]",
            ],
        );
    }
    if special.pad.is_none() {
        special.pad = lookup_any(vocab, &["<pad>", "[PAD]", "<|pad|>", "<|endoftext|>"]);
    }
    if special.unk.is_none() {
        special.unk = lookup_any(vocab, &["<unk>", "[UNK]", "<|unk|>"]);
    }

    special
}

fn extract_post_processor_specials(val: Option<&Value>, special: &mut SpecialTokens) {
    let Some(obj) = val.and_then(Value::as_object) else {
        return;
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("TemplateProcessing") => {
            let st_map = obj.get("special_tokens").and_then(Value::as_object);
            let single = obj.get("single").and_then(Value::as_array);
            if let (Some(st_map), Some(single)) = (st_map, single) {
                let mut first_special: Option<String> = None;
                let mut last_special: Option<String> = None;
                let mut seen_seq = false;
                for item in single {
                    if item.get("Sequence").is_some() {
                        seen_seq = true;
                    } else if let Some(sp) = item.get("SpecialToken").and_then(Value::as_object)
                        && let Some(id_name) = sp.get("id").and_then(Value::as_str)
                    {
                        if !seen_seq && first_special.is_none() {
                            first_special = Some(id_name.to_owned());
                        } else if seen_seq {
                            last_special = Some(id_name.to_owned());
                        }
                    }
                }
                if special.bos.is_none()
                    && let Some(name) = first_special
                    && let Some(pair) = lookup_template_special(st_map, &name)
                {
                    special.bos = Some(pair);
                }
                if special.eos.is_none()
                    && let Some(name) = last_special
                    && let Some(pair) = lookup_template_special(st_map, &name)
                {
                    special.eos = Some(pair);
                }
            }
        }
        Some("RobertaProcessing") => {
            if special.bos.is_none()
                && let Some(cls) = obj.get("cls").and_then(Value::as_array)
                && cls.len() == 2
                && let (Some(tok), Some(id)) = (cls[0].as_str(), cls[1].as_u64())
                && let Ok(id) = u32::try_from(id)
            {
                special.bos = Some((tok.to_owned(), id));
            }
            if special.eos.is_none()
                && let Some(sep) = obj.get("sep").and_then(Value::as_array)
                && sep.len() == 2
                && let (Some(tok), Some(id)) = (sep[0].as_str(), sep[1].as_u64())
                && let Ok(id) = u32::try_from(id)
            {
                special.eos = Some((tok.to_owned(), id));
            }
        }
        Some("Sequence") => {
            if let Some(arr) = obj.get("processors").and_then(Value::as_array) {
                for child in arr {
                    extract_post_processor_specials(Some(child), special);
                }
            }
        }
        _ => {}
    }
}

fn lookup_template_special(
    map: &serde_json::Map<String, Value>,
    name: &str,
) -> Option<(String, u32)> {
    let entry = map.get(name)?.as_object()?;
    let id = entry
        .get("ids")?
        .as_array()?
        .first()?
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())?;
    let tok = entry
        .get("tokens")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(Value::as_str)
        .unwrap_or(name);
    Some((tok.to_owned(), id))
}

fn lookup_any(vocab: &HashMap<String, u32>, candidates: &[&str]) -> Option<(String, u32)> {
    for &name in candidates {
        if let Some(&id) = vocab.get(name) {
            return Some((name.to_owned(), id));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn synthetic_byte_level_bpe_json(pair_array_merges: bool) -> String {
        let merges = if pair_array_merges {
            json!([
                ["h", "e"],
                ["he", "l"],
                ["hel", "l"],
                ["hell", "o"],
                ["Ġ", "w"],
                ["Ġw", "o"],
                ["Ġwo", "r"],
                ["Ġwor", "l"],
                ["Ġworl", "d"]
            ])
        } else {
            json!([
                "h e",
                "he l",
                "hel l",
                "hell o",
                "Ġ w",
                "Ġw o",
                "Ġwo r",
                "Ġwor l",
                "Ġworl d"
            ])
        };

        let doc = json!({
            "version": "1.0",
            "truncation": { "max_length": 512 },
            "padding": { "pad_id": 0, "pad_token": "<pad>" },
            "added_tokens": [
                { "id": 0, "content": "<pad>", "special": true },
                { "id": 1, "content": "<|im_start|>", "special": true },
                { "id": 2, "content": "<|im_end|>", "special": true },
                { "id": 3, "content": "<|endoftext|>", "special": true }
            ],
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "use_regex": true
            },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    { "SpecialToken": { "id": "<|im_start|>", "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "SpecialToken": { "id": "<|endoftext|>", "type_id": 0 } }
                ],
                "special_tokens": {
                    "<|im_start|>": { "id": "<|im_start|>", "ids": [1], "tokens": ["<|im_start|>"] },
                    "<|endoftext|>": { "id": "<|endoftext|>", "ids": [3], "tokens": ["<|endoftext|>"] }
                }
            },
            "model": {
                "type": "BPE",
                "unk_token": "<|endoftext|>",
                "vocab": {
                    "<pad>": 0,
                    "<|im_start|>": 1,
                    "<|im_end|>": 2,
                    "<|endoftext|>": 3,
                    "h": 10, "e": 11, "l": 12, "o": 13,
                    "w": 14, "r": 15, "d": 16, "Ġ": 17, "!": 18,
                    "he": 20, "hel": 21, "hell": 22, "hello": 23,
                    "Ġw": 24, "Ġwo": 25, "Ġwor": 26, "Ġworl": 27, "Ġworld": 28
                },
                "merges": merges
            }
        });
        doc.to_string()
    }

    #[test]
    fn byte_level_bpe_supports_legacy_and_pair_array_merges_and_special_tokens() {
        for pair_array in [false, true] {
            let tok = Tokenizer::from_json_str(&synthetic_byte_level_bpe_json(pair_array)).unwrap();
            assert_eq!(tok.kind(), TokenizerKind::ByteLevelBpe);
            assert_eq!(tok.default_max_length(), Some(512));
            assert_eq!(tok.special_tokens().bos, Some(("<|im_start|>".into(), 1)));
            assert_eq!(tok.special_tokens().eos, Some(("<|endoftext|>".into(), 3)));
            assert_eq!(tok.special_tokens().pad, Some(("<pad>".into(), 0)));

            // Raw BPE merges: "hello world!" -> ["hello", "Ġworld", "!"] -> [23, 28, 18]
            let ids = tok.encode("hello world!");
            assert_eq!(ids, vec![23, 28, 18]);
            assert_eq!(tok.decode(&ids, true), "hello world!");

            // Embedded added special tokens stay atomic mid-prompt.
            let with_special = tok.encode("<|im_start|>hello world<|im_end|>");
            assert_eq!(with_special, vec![1, 23, 28, 2]);
            assert_eq!(tok.decode(&with_special, true), "hello world");
            assert_eq!(
                tok.decode(&with_special, false),
                "<|im_start|>hello world<|im_end|>"
            );
        }
    }

    #[test]
    fn clip_bpe_with_eow_suffix_lowercasing_truncation_and_padding_to_77() {
        let clip_json = json!({
            "version": "1.0",
            "added_tokens": [
                { "id": 49406, "content": "<|startoftext|>", "special": true },
                { "id": 49407, "content": "<|endoftext|>", "special": true }
            ],
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "model": {
                "type": "BPE",
                "end_of_word_suffix": "</w>",
                "unk_token": "<|endoftext|>",
                "vocab": {
                    "<|startoftext|>": 49406,
                    "<|endoftext|>": 49407,
                    "a": 1, "c": 2, "t": 3, "t</w>": 4,
                    "ca": 5, "cat</w>": 6,
                    "a</w>": 7
                },
                "merges": ["c a", "ca t</w>"]
            }
        });
        let tok = Tokenizer::from_json_str(&clip_json.to_string()).unwrap();

        // Standard CLIP-77 prompt with uppercase input -> lowercased + BOS + EOS + padded to 77.
        let enc = tok.encode_with_options("A CAT", EncodeOptions::clip_77());
        assert_eq!(enc.input_ids.len(), 77);
        assert_eq!(enc.attention_mask.len(), 77);
        assert!(!enc.truncated);
        assert_eq!(&enc.input_ids[..4], &[49406, 7, 6, 49407]);
        assert_eq!(&enc.attention_mask[..4], &[1, 1, 1, 1]);
        assert!(enc.input_ids[4..].iter().all(|&id| id == 49407));
        assert!(enc.attention_mask[4..].iter().all(|&m| m == 0));
        assert_eq!(tok.decode(&enc.input_ids[..4], true), "a cat");

        // Long prompt exceeding 77 tokens truncates cleanly while preserving BOS at 0 and EOS at 76.
        let long_prompt = vec!["cat"; 100].join(" ");
        let trunc = tok.encode_with_options(&long_prompt, EncodeOptions::clip_77());
        assert!(trunc.truncated);
        assert_eq!(trunc.input_ids.len(), 77);
        assert_eq!(trunc.input_ids[0], 49406);
        assert_eq!(trunc.input_ids[76], 49407);
        assert!(trunc.input_ids[1..76].iter().all(|&id| id == 6));
        assert!(trunc.attention_mask.iter().all(|&m| m == 1));
    }

    #[test]
    fn metaspace_bpe_with_byte_fallback_and_flux2_512_padding() {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".into(), json!(0));
        vocab.insert("<s>".into(), json!(1));
        vocab.insert("</s>".into(), json!(2));
        vocab.insert("<pad>".into(), json!(3));
        for b in 0u8..=255 {
            vocab.insert(format!("<0x{b:02X}>"), json!(4 + u32::from(b)));
        }
        vocab.insert("▁".into(), json!(300));
        vocab.insert("h".into(), json!(301));
        vocab.insert("i".into(), json!(302));
        vocab.insert("▁h".into(), json!(303));
        vocab.insert("▁hi".into(), json!(304));

        let doc = json!({
            "version": "1.0",
            "added_tokens": [
                { "id": 0, "content": "<unk>", "special": true },
                { "id": 1, "content": "<s>", "special": true },
                { "id": 2, "content": "</s>", "special": true },
                { "id": 3, "content": "<pad>", "special": true }
            ],
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "▁",
                "add_prefix_space": true
            },
            "model": {
                "type": "BPE",
                "byte_fallback": true,
                "unk_token": "<unk>",
                "vocab": vocab,
                "merges": [["▁", "h"], ["▁h", "i"]]
            }
        });

        let tok = Tokenizer::from_json_str(&doc.to_string()).unwrap();
        // "hi é" -> "▁hi" (304) + "▁" (300) + UTF-8 bytes of 'é' (0xC3, 0xA9) via byte fallback!
        let enc = tok.encode_with_options("hi é", EncodeOptions::flux2_512());
        assert_eq!(enc.input_ids.len(), 512);
        assert_eq!(enc.attention_mask.len(), 512);
        assert!(!enc.truncated);
        assert_eq!(
            &enc.input_ids[..6],
            &[1, 304, 300, 4 + 0xC3, 4 + 0xA9, 2]
        );
        assert_eq!(&enc.attention_mask[..6], &[1, 1, 1, 1, 1, 1]);
        assert!(enc.input_ids[6..].iter().all(|&id| id == 3));
        assert!(enc.attention_mask[6..].iter().all(|&m| m == 0));
        assert_eq!(tok.decode(&enc.input_ids[..6], true), "hi é");
    }

    #[test]
    fn wordpiece_and_whitespace_fallback_tokenizers() {
        let wp_json = json!({
            "version": "1.0",
            "normalizer": { "type": "BertNormalizer", "lowercase": true },
            "pre_tokenizer": { "type": "BertPreTokenizer" },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "vocab": {
                    "[PAD]": 0,
                    "[UNK]": 1,
                    "[CLS]": 2,
                    "[SEP]": 3,
                    "play": 4,
                    "##ing": 5,
                    "!": 6
                }
            }
        });
        let wp = Tokenizer::from_json_str(&wp_json.to_string()).unwrap();
        assert_eq!(wp.kind(), TokenizerKind::WordPiece);
        let enc = wp.encode_with_options(
            "Playing! unknown",
            EncodeOptions {
                max_length: Some(8),
                add_bos: true,
                add_eos: true,
                pad_to_max_length: true,
                truncate: true,
            },
        );
        assert_eq!(enc.input_ids, vec![2, 4, 5, 6, 1, 3, 0, 0]);
        assert_eq!(enc.attention_mask, vec![1, 1, 1, 1, 1, 1, 0, 0]);
        assert_eq!(wp.decode(&[2, 4, 5, 6, 3], true), "playing !");

        let ws = Tokenizer::from_whitespace_vocab(&["<pad>", "<s>", "</s>", "<unk>", "red", "fox"]);
        assert_eq!(ws.kind(), TokenizerKind::Whitespace);
        let ws_enc = ws.encode_with_options(
            "Red fox jumps",
            EncodeOptions {
                max_length: Some(6),
                add_bos: true,
                add_eos: true,
                pad_to_max_length: true,
                truncate: true,
            },
        );
        assert_eq!(ws_enc.input_ids, vec![1, 4, 5, 3, 2, 0]);
        assert_eq!(ws_enc.attention_mask, vec![1, 1, 1, 1, 1, 0]);
    }
}
