//! Pure-safe, zero-dependency HuggingFace `tokenizer.json` reader & encoder (`xs-235`).
//!
//! Supports:
//! - Byte-level BPE (`GPT-2`, `CLIP`, `Qwen3`, `Mistral` `tokenizer.json` with `model.vocab`,
//!   `model.merges` in both legacy `"a b"` and modern `["a", "b"]` pair-array formats,
//!   `added_tokens`, special BOS/EOS/PAD/UNK tokens, CLIP `</w>` suffix in both `ByteLevel` and
//!   `WhitespaceSplit` modes, Metaspace `▁` with word-boundary splitting, and `<0xNN>` byte
//!   fallback) using an `O(N log N)` interned indexed linked-list + min-heap merge pass.
//! - WordPiece (`##` continuing-subword greedy longest-match with `max_input_chars_per_word`).
//! - Whitespace fallback tokenization.
//! - Clean truncation and padding to `max_length` (e.g. `77` for SDXL CLIP, `512` for FLUX.2
//!   Qwen3/Mistral), preserving BOS/EOS boundaries and producing an exact `attention_mask`.

#![forbid(unsafe_code)]

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Error, Result};

/// Default HuggingFace WordPiece per-word character limit.
const DEFAULT_MAX_INPUT_CHARS_PER_WORD: usize = 200;

/// Tokenization algorithm selected from `tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerKind {
    ByteLevelBpe,
    WordPiece,
    Unigram,
    Whitespace,
}

/// Pre-tokenization behavior inferred from `tokenizer.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PreTokenizerMode {
    ByteLevel {
        add_prefix_space: bool,
    },
    Metaspace {
        replacement: char,
        add_prefix_space: bool,
        whitespace_split: bool,
    },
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

    /// Standard T5 / Anima Unigram conditioning encoding: tokens + `</s>` (id=1), truncated to 512,
    /// no BOS, no padding (`padding="longest"` on single-prompt batches).
    pub const fn t5_512() -> Self {
        Self {
            max_length: Some(512),
            add_bos: false,
            add_eos: true,
            pad_to_max_length: false,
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

/// SentencePiece `Precompiled` normalizer (Darts Double-Array Trie + null-terminated UTF-8 pool).
#[derive(Debug, Clone)]
struct PrecompiledNormalizer {
    trie: Vec<u32>,
    normalized: Vec<u8>,
}

/// SentencePiece / HuggingFace `Unigram` Viterbi model state.
#[derive(Debug, Clone)]
struct UnigramModel {
    /// Vocabulary pieces mapped to `(token_id, log_prob_score)`.
    pieces: HashMap<String, (u32, f64)>,
    /// Maximum UTF-8 byte length across all vocabulary pieces (bounds DP inner loop).
    max_piece_bytes: usize,
    /// Unigram unknown-token ID (e.g. `2` for T5 `<unk>`).
    unk_id: u32,
    /// Penalty assigned to a single unknown character (`min_score - 10.0`, SentencePiece `kUnkPenalty`).
    unk_score: f64,
}

/// Pure-safe HuggingFace `tokenizer.json` tokenizer.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    kind: TokenizerKind,
    pre_tokenizer: PreTokenizerMode,
    lowercase: bool,
    precompiled: Option<PrecompiledNormalizer>,
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    /// Interned BPE symbol table so `apply_bpe` runs in `O(N log N)` with zero String cloning.
    bpe_sym_to_id: HashMap<String, u32>,
    bpe_id_to_sym: Vec<String>,
    /// Interned merge rules: `(left_sym_id, right_sym_id) -> (rank, merged_sym_id)`.
    bpe_merges: HashMap<(u32, u32), (usize, u32)>,
    unigram: Option<UnigramModel>,
    added_tokens: Vec<(String, u32, bool)>,
    special_token_ids: HashSet<u32>,
    special: SpecialTokens,
    continuing_subword_prefix: String,
    end_of_word_suffix: Option<String>,
    max_input_chars_per_word: usize,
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
        let mut unigram_pieces: HashMap<String, (u32, f64)> = HashMap::new();
        let mut unigram_max_bytes = 0usize;
        let mut unigram_min_score = 0.0f64;
        let mut has_unigram_scores = false;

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
                // Unigram-style `[[token, score], ...]`.
                for (idx, item) in items.iter().enumerate() {
                    if let Some(pair) = item.as_array()
                        && let Some(tok) = pair.first().and_then(Value::as_str)
                    {
                        let id = idx as u32;
                        vocab.insert(tok.to_owned(), id);
                        id_to_token.insert(id, tok.to_owned());
                        if let Some(score) = pair.get(1).and_then(Value::as_f64) {
                            if !has_unigram_scores || score < unigram_min_score {
                                unigram_min_score = score;
                                has_unigram_scores = true;
                            }
                            unigram_max_bytes = unigram_max_bytes.max(tok.len());
                            // Keep first/best score if duplicate pieces appear.
                            unigram_pieces
                                .entry(tok.to_owned())
                                .and_modify(|existing| {
                                    if score > existing.1 {
                                        *existing = (id, score);
                                    }
                                })
                                .or_insert((id, score));
                        }
                    }
                }
            }
            _ => {
                return Err(Error::Config(
                    "tokenizer.json `model.vocab` must be a map or array".into(),
                ));
            }
        }

        let mut bpe_sym_to_id: HashMap<String, u32> = HashMap::new();
        let mut bpe_id_to_sym: Vec<String> = Vec::new();
        let mut intern = |s: &str| -> u32 {
            if let Some(&id) = bpe_sym_to_id.get(s) {
                return id;
            }
            let id = bpe_id_to_sym.len() as u32;
            bpe_sym_to_id.insert(s.to_owned(), id);
            bpe_id_to_sym.push(s.to_owned());
            id
        };

        let mut bpe_merges: HashMap<(u32, u32), (usize, u32)> = HashMap::new();
        if let Some(merge_arr) = model.get("merges").and_then(Value::as_array) {
            for (rank, entry) in merge_arr.iter().enumerate() {
                let pair = if let Some(line) = entry.as_str() {
                    line.split_once(' ')
                } else if let Some(arr) = entry.as_array()
                    && arr.len() == 2
                {
                    arr[0].as_str().zip(arr[1].as_str())
                } else {
                    None
                };
                if let Some((a, b)) = pair {
                    let a_id = intern(a);
                    let b_id = intern(b);
                    let mut merged = String::with_capacity(a.len() + b.len());
                    merged.push_str(a);
                    merged.push_str(b);
                    let merged_id = intern(&merged);
                    // Preserve the earliest (highest-priority) rank when duplicate merge lines occur.
                    bpe_merges.entry((a_id, b_id)).or_insert((rank, merged_id));
                }
            }
        }

        let kind = match model_type.as_str() {
            "bpe" => TokenizerKind::ByteLevelBpe,
            "wordpiece" => TokenizerKind::WordPiece,
            "unigram" => TokenizerKind::Unigram,
            "whitespace" => TokenizerKind::Whitespace,
            _ if !bpe_merges.is_empty() => TokenizerKind::ByteLevelBpe,
            _ if has_unigram_scores => TokenizerKind::Unigram,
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
        let precompiled = parse_precompiled_normalizer(root.get("normalizer"))?;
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

        let max_input_chars_per_word = model
            .get("max_input_chars_per_word")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_MAX_INPUT_CHARS_PER_WORD);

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

        let unigram = if kind == TokenizerKind::Unigram {
            let unk_id = model
                .get("unk_id")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .or_else(|| special.unk.as_ref().map(|(_, id)| *id))
                .unwrap_or(2);
            // Exclude special tokens from Unigram DP pieces so literal `<pad>`/`</s>`/`<unk>`
            // (which carry score 0.0 in T5's vocab array) never hijack normal text; explicit
            // added tokens are already matched by `split_added_tokens` prior to DP.
            for &sid in &special_token_ids {
                if let Some(tok) = id_to_token.get(&sid) {
                    unigram_pieces.remove(tok);
                }
            }
            Some(UnigramModel {
                pieces: unigram_pieces,
                max_piece_bytes: unigram_max_bytes.max(1),
                unk_id,
                unk_score: unigram_min_score - 10.0,
            })
        } else {
            None
        };

        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();

        Ok(Self {
            kind,
            pre_tokenizer,
            lowercase,
            precompiled,
            vocab,
            id_to_token,
            bpe_sym_to_id,
            bpe_id_to_sym,
            bpe_merges,
            unigram,
            added_tokens,
            special_token_ids,
            special,
            continuing_subword_prefix,
            end_of_word_suffix,
            max_input_chars_per_word,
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
            precompiled: None,
            vocab,
            id_to_token,
            bpe_sym_to_id: HashMap::new(),
            bpe_id_to_sym: Vec::new(),
            bpe_merges: HashMap::new(),
            unigram: None,
            added_tokens: Vec::new(),
            special_token_ids,
            special,
            continuing_subword_prefix: String::new(),
            end_of_word_suffix: None,
            max_input_chars_per_word: DEFAULT_MAX_INPUT_CHARS_PER_WORD,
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
                    let pre = match &self.precompiled {
                        Some(norm) => norm.normalize(raw),
                        None => raw.to_owned(),
                    };
                    let normalized = if self.lowercase {
                        pre.to_lowercase()
                    } else {
                        pre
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
            if let Some(eos) = eos_id {
                if ids.len() < max_len {
                    ids.push(eos);
                } else {
                    truncated = true;
                }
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
                        let (body, had_eow) = match self.end_of_word_suffix.as_deref() {
                            Some(suffix) => match piece.strip_suffix(suffix) {
                                Some(stripped) => (stripped, true),
                                None => (piece, false),
                            },
                            None => (piece, false),
                        };
                        for ch in body.chars() {
                            if let Some(&b) = self.byte_decoder.get(&ch) {
                                bytes.push(b);
                            } else {
                                let mut buf = [0u8; 4];
                                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                        }
                        if had_eow {
                            bytes.push(b' ');
                        }
                    }
                    let text = String::from_utf8_lossy(&bytes);
                    if self.end_of_word_suffix.is_some() {
                        text.trim_end_matches(' ').to_owned()
                    } else {
                        text.into_owned()
                    }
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
            TokenizerKind::Unigram => {
                let replacement = match &self.pre_tokenizer {
                    PreTokenizerMode::Metaspace { replacement, .. } => *replacement,
                    _ => '▁',
                };
                let mut bytes = Vec::new();
                for piece in raw_pieces {
                    if let Some(b) = parse_hex_byte_token(piece) {
                        bytes.push(b);
                    } else {
                        let replaced = piece.replace(replacement, " ");
                        bytes.extend_from_slice(replaced.as_bytes());
                    }
                }
                String::from_utf8_lossy(&bytes)
                    .trim_start_matches(' ')
                    .to_owned()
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
            TokenizerKind::Unigram => self.encode_unigram_segment(text, out),
            TokenizerKind::Whitespace => self.encode_whitespace_segment(text, out),
        }
    }

    fn encode_bpe_segment(&self, text: &str, out: &mut Vec<u32>) {
        match &self.pre_tokenizer {
            PreTokenizerMode::ByteLevel { add_prefix_space } => {
                if let Some(ref suffix) = self.end_of_word_suffix {
                    // OpenAI CLIP / HuggingFace `CLIPTokenizer` pre-tokenizes with the exact CLIP
                    // pattern (`<|startoftext|>|<|endoftext|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+`),
                    // byte-encodes each pre-token, and appends `</w>` to each individual pre-token
                    // so punctuation, single digits, contractions, and words are never glued together.
                    for word in pretokenize_clip(text) {
                        let encoded: String = word
                            .as_bytes()
                            .iter()
                            .map(|&b| self.byte_encoder[b as usize])
                            .collect();
                        let mut symbols: Vec<String> =
                            encoded.chars().map(|c| c.to_string()).collect();
                        if let Some(last) = symbols.last_mut() {
                            last.push_str(suffix);
                        }
                        self.apply_bpe_and_push(&symbols, out);
                    }
                    return;
                }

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
                    self.apply_bpe_and_push(&symbols, out);
                }
            }
            PreTokenizerMode::Metaspace {
                replacement,
                add_prefix_space,
                whitespace_split,
            } => {
                if *whitespace_split {
                    for word in text.split_whitespace() {
                        let mut piece = String::with_capacity(word.len() + 4);
                        if *add_prefix_space {
                            piece.push(*replacement);
                        }
                        piece.push_str(word);
                        let symbols: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
                        self.apply_bpe_and_push(&symbols, out);
                    }
                } else {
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
                    // Split on Metaspace replacement boundaries (matching HF `Metaspace(split=True)`)
                    // so BPE runs per word rather than across the entire prompt as a single sequence.
                    for piece in split_metaspace_pieces(&normalized, *replacement) {
                        let symbols: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
                        self.apply_bpe_and_push(&symbols, out);
                    }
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
                    self.apply_bpe_and_push(&symbols, out);
                }
            }
        }
    }

    /// `O(N log N)` indexed doubly-linked-list + min-heap BPE merge pass over interned symbol IDs.
    /// Zero `String` allocations occur during merge probing or pair combining.
    fn apply_bpe_and_push(&self, symbols: &[String], out: &mut Vec<u32>) {
        if symbols.is_empty() {
            return;
        }
        if symbols.len() == 1 || self.bpe_merges.is_empty() {
            for tok in symbols {
                self.push_token_or_fallback(tok, out);
            }
            return;
        }

        #[derive(Clone, Copy)]
        struct Node {
            /// Interned ID in `self.bpe_id_to_sym`, or `None` if uninterned (refer to `orig_idx`).
            sym: Option<u32>,
            orig_idx: usize,
            prev: Option<usize>,
            next: Option<usize>,
            alive: bool,
            version: u32,
        }

        let n = symbols.len();
        let mut nodes: Vec<Node> = Vec::with_capacity(n);
        for (i, s) in symbols.iter().enumerate() {
            nodes.push(Node {
                sym: self.bpe_sym_to_id.get(s.as_str()).copied(),
                orig_idx: i,
                prev: i.checked_sub(1),
                next: if i + 1 < n { Some(i + 1) } else { None },
                alive: true,
                version: 0,
            });
        }

        // Min-heap ordered by `(rank, left_idx, left_ver, right_ver)` so ties break left-to-right.
        let mut heap: BinaryHeap<Reverse<(usize, usize, u32, u32)>> = BinaryHeap::new();
        for i in 0..n.saturating_sub(1) {
            if let (Some(a), Some(b)) = (nodes[i].sym, nodes[i + 1].sym)
                && let Some(&(rank, _)) = self.bpe_merges.get(&(a, b))
            {
                heap.push(Reverse((rank, i, 0, 0)));
            }
        }

        while let Some(Reverse((_rank, left_idx, lv, rv))) = heap.pop() {
            let left = nodes[left_idx];
            if !left.alive || left.version != lv {
                continue;
            }
            let Some(right_idx) = left.next else {
                continue;
            };
            let right = nodes[right_idx];
            if !right.alive || right.version != rv {
                continue;
            }
            let (Some(a), Some(b)) = (left.sym, right.sym) else {
                continue;
            };
            let Some(&(_cur_rank, merged_sym)) = self.bpe_merges.get(&(a, b)) else {
                continue;
            };

            let next_after = right.next;
            nodes[left_idx].sym = Some(merged_sym);
            nodes[left_idx].version = left.version.wrapping_add(1);
            nodes[left_idx].next = next_after;
            nodes[right_idx].alive = false;
            if let Some(after_idx) = next_after {
                nodes[after_idx].prev = Some(left_idx);
            }

            let new_lv = nodes[left_idx].version;
            if let Some(prev_idx) = nodes[left_idx].prev
                && nodes[prev_idx].alive
                && let Some(prev_sym) = nodes[prev_idx].sym
                && let Some(&(r, _)) = self.bpe_merges.get(&(prev_sym, merged_sym))
            {
                heap.push(Reverse((r, prev_idx, nodes[prev_idx].version, new_lv)));
            }
            if let Some(after_idx) = next_after
                && nodes[after_idx].alive
                && let Some(after_sym) = nodes[after_idx].sym
                && let Some(&(r, _)) = self.bpe_merges.get(&(merged_sym, after_sym))
            {
                heap.push(Reverse((r, left_idx, new_lv, nodes[after_idx].version)));
            }
        }

        let mut cur = Some(0usize);
        while let Some(idx) = cur {
            let node = nodes[idx];
            if node.alive {
                let tok = match node.sym {
                    Some(id) => self.bpe_id_to_sym[id as usize].as_str(),
                    None => symbols[node.orig_idx].as_str(),
                };
                self.push_token_or_fallback(tok, out);
            }
            cur = node.next;
        }
    }

    fn encode_wordpiece_segment(&self, text: &str, out: &mut Vec<u32>) {
        for word in split_whitespace_and_punct(text) {
            if let Some(&id) = self.vocab.get(word) {
                out.push(id);
                continue;
            }
            let chars: Vec<char> = word.chars().collect();
            if chars.len() > self.max_input_chars_per_word {
                if let Some((_, unk_id)) = self.special.unk {
                    out.push(unk_id);
                }
                continue;
            }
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

    fn encode_unigram_segment(&self, text: &str, out: &mut Vec<u32>) {
        let Some(ref model) = self.unigram else {
            self.encode_whitespace_segment(text, out);
            return;
        };
        match &self.pre_tokenizer {
            PreTokenizerMode::Metaspace {
                replacement,
                add_prefix_space,
                whitespace_split,
            } => {
                if *whitespace_split {
                    for word in text.split_whitespace() {
                        let mut piece = String::with_capacity(word.len() + 4);
                        if *add_prefix_space {
                            piece.push(*replacement);
                        }
                        piece.push_str(word);
                        self.apply_unigram_viterbi(model, &piece, out);
                    }
                } else {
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
                    for piece in split_metaspace_pieces(&normalized, *replacement) {
                        self.apply_unigram_viterbi(model, piece, out);
                    }
                }
            }
            PreTokenizerMode::Whitespace => {
                for word in text.split_whitespace() {
                    self.apply_unigram_viterbi(model, word, out);
                }
            }
            PreTokenizerMode::ByteLevel { add_prefix_space } => {
                let owned;
                let slice = if *add_prefix_space && !text.starts_with(' ') {
                    owned = format!(" {text}");
                    owned.as_str()
                } else {
                    text
                };
                for chunk in pretokenize_gpt2(slice) {
                    self.apply_unigram_viterbi(model, chunk, out);
                }
            }
        }
    }

    /// SentencePiece / HuggingFace Unigram Viterbi DP segmentation with consecutive `<unk>` fusion.
    fn apply_unigram_viterbi(&self, model: &UnigramModel, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let n = piece.len();
        let mut best_score = vec![f64::NEG_INFINITY; n + 1];
        // `(prev_byte_pos, token_id, is_unk)`
        let mut best_prev: Vec<(usize, u32, bool)> = vec![(0, model.unk_id, true); n + 1];
        best_score[0] = 0.0;

        for (i, ch) in piece.char_indices() {
            let cur_score = best_score[i];
            if !cur_score.is_finite() {
                continue;
            }
            let mut max_end = (i + model.max_piece_bytes).min(n);
            while max_end > i && !piece.is_char_boundary(max_end) {
                max_end -= 1;
            }
            let mut has_single_char_match = false;
            let ch_end = i + ch.len_utf8();

            let rest = &piece[i..max_end];
            for (rel_idx, next_ch) in rest.char_indices() {
                let end = i + rel_idx + next_ch.len_utf8();
                let sub = &piece[i..end];
                if let Some(&(id, score)) = model.pieces.get(sub) {
                    if end == ch_end {
                        has_single_char_match = true;
                    }
                    let cand = cur_score + score;
                    if cand > best_score[end] {
                        best_score[end] = cand;
                        best_prev[end] = (i, id, false);
                    }
                }
            }

            if !has_single_char_match {
                let cand = cur_score + model.unk_score;
                if cand > best_score[ch_end] {
                    best_score[ch_end] = cand;
                    best_prev[ch_end] = (i, model.unk_id, true);
                }
            }
        }

        // Backtrack optimal token sequence.
        let mut rev_tokens: Vec<(u32, bool, usize, usize)> = Vec::new();
        let mut pos = n;
        while pos > 0 {
            let (prev, id, is_unk) = best_prev[pos];
            rev_tokens.push((id, is_unk, prev, pos));
            if prev >= pos {
                break;
            }
            pos = prev;
        }
        rev_tokens.reverse();

        // Emit with SentencePiece `fuse_unk` (or `<0xNN>` byte fallback when enabled).
        let mut prev_was_unk = false;
        for (id, is_unk, start, end) in rev_tokens {
            if is_unk {
                if self.byte_fallback {
                    let sub = &piece[start..end];
                    let mut all_found = true;
                    let mut byte_ids = Vec::with_capacity(sub.len());
                    for &b in sub.as_bytes() {
                        let hex_tok = format!("<0x{b:02X}>");
                        if let Some(&bid) = self.vocab.get(&hex_tok) {
                            byte_ids.push(bid);
                        } else {
                            all_found = false;
                            break;
                        }
                    }
                    if all_found && !byte_ids.is_empty() {
                        out.extend(byte_ids);
                        prev_was_unk = false;
                        continue;
                    }
                }
                if !prev_was_unk {
                    out.push(id);
                    prev_was_unk = true;
                }
            } else {
                out.push(id);
                prev_was_unk = false;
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

/// Split a Metaspace-normalized string on `replacement` boundaries (keeping each `replacement`
/// attached to the start of the following word, matching HF `Metaspace(split=True)`).
fn split_metaspace_pieces(normalized: &str, replacement: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in normalized.char_indices() {
        if ch == replacement && idx > start {
            out.push(&normalized[start..idx]);
            start = idx;
        }
    }
    if start < normalized.len() {
        out.push(&normalized[start..]);
    }
    out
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

/// Case-insensitive English contraction matcher for OpenAI CLIP (`re.IGNORECASE`):
/// `'s|'t|'re|'ve|'m|'ll|'d`.
fn match_contraction_ci(s: &str) -> Option<usize> {
    if !s.starts_with('\'') {
        return None;
    }
    if let Some(p3) = s.get(..3)
        && (p3.eq_ignore_ascii_case("'re")
            || p3.eq_ignore_ascii_case("'ve")
            || p3.eq_ignore_ascii_case("'ll"))
    {
        return Some(3);
    }
    if let Some(p2) = s.get(..2)
        && (p2.eq_ignore_ascii_case("'s")
            || p2.eq_ignore_ascii_case("'t")
            || p2.eq_ignore_ascii_case("'m")
            || p2.eq_ignore_ascii_case("'d"))
    {
        return Some(2);
    }
    None
}

/// Zero-regex OpenAI CLIP / HuggingFace `CLIPTokenizer` pre-tokenizer matching:
/// `<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+`
/// (case-insensitive, skipping whitespace runs — identical to `whitespace_clean(text)` + `pat.findall`).
///
/// Key differences from GPT-2:
/// - Whitespace is discarded (never attached as leading `Ġ`); `</w>` marks word boundaries instead.
/// - `[\p{N}]` matches a **single** numeric character (`"1980s"` -> `"1"`, `"9"`, `"8"`, `"0"`, `"s"`).
/// - Punctuation/symbols (`_`, `,`, `.`, `-`, etc.) are separated into their own pre-tokens so
///   `</w>` attaches to each word and each punctuation token independently.
fn pretokenize_clip(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let len = text.len();

    while i < len {
        let rest = &text[i..];
        let mut chars = rest.char_indices();
        let Some((_, first)) = chars.next() else {
            break;
        };

        if first.is_whitespace() {
            i += first.len_utf8();
            continue;
        }

        // 1. `<|startoftext|>` / `<|endoftext|>` (case-insensitive).
        if first == '<' {
            if let Some(prefix) = rest.get(..15)
                && prefix.eq_ignore_ascii_case("<|startoftext|>")
            {
                out.push(prefix);
                i += 15;
                continue;
            }
            if let Some(prefix) = rest.get(..13)
                && prefix.eq_ignore_ascii_case("<|endoftext|>")
            {
                out.push(prefix);
                i += 13;
                continue;
            }
        }

        // 2. English contractions ('s, 't, 're, 've, 'm, 'll, 'd), case-insensitive.
        if let Some(clen) = match_contraction_ci(rest) {
            out.push(&text[i..i + clen]);
            i += clen;
            continue;
        }

        // 3. `[\p{L}]+` — contiguous run of Unicode letters.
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
            // 4. `[\p{N}]` — single Unicode digit/number char.
            let end = first.len_utf8();
            out.push(&text[i..i + end]);
            i += end;
        } else {
            // 5. `[^\s\p{L}\p{N}]+` — contiguous run of non-whitespace, non-letter, non-number chars.
            let mut end = first.len_utf8();
            for (off, ch) in chars {
                if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
        }
    }
    out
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
    if hex.len() != 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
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
        TokenizerKind::Unigram => PreTokenizerMode::Metaspace {
            replacement: '▁',
            add_prefix_space: true,
            whitespace_split: false,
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
                whitespace_split: false,
            })
        }
        "Whitespace" | "WhitespaceSplit" | "BertPreTokenizer" => Some(PreTokenizerMode::Whitespace),
        "Sequence" => {
            let arr = obj.get("pretokenizers").and_then(Value::as_array)?;
            let mut saw_whitespace_split = false;
            // Prefer ByteLevel / Metaspace if present anywhere in the pre-tokenizer sequence,
            // preserving preceding `WhitespaceSplit` (standard HF T5 Unigram layout).
            for child in arr {
                match inspect_pre_tokenizer(Some(child)) {
                    Some(PreTokenizerMode::Whitespace) => {
                        saw_whitespace_split = true;
                    }
                    Some(PreTokenizerMode::Metaspace {
                        replacement,
                        add_prefix_space,
                        whitespace_split,
                    }) => {
                        return Some(PreTokenizerMode::Metaspace {
                            replacement,
                            add_prefix_space,
                            whitespace_split: whitespace_split || saw_whitespace_split,
                        });
                    }
                    Some(mode @ PreTokenizerMode::ByteLevel { .. }) => {
                        return Some(mode);
                    }
                    None => {}
                }
            }
            if saw_whitespace_split {
                return Some(PreTokenizerMode::Whitespace);
            }
            None
        }
        _ => None,
    }
}

impl PrecompiledNormalizer {
    fn from_base64(b64: &str) -> Result<Self> {
        let raw = decode_base64_minimal(b64)?;
        if raw.len() < 4 {
            return Err(Error::Config(
                "Precompiled normalizer `precompiled_charsmap` shorter than 4 bytes".into(),
            ));
        }
        let trie_size = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        if !trie_size.is_multiple_of(4) || 4 + trie_size > raw.len() {
            return Err(Error::Config(format!(
                "Precompiled normalizer invalid trie_size={trie_size} for payload len={}",
                raw.len()
            )));
        }
        let mut trie = Vec::with_capacity(trie_size / 4);
        for chunk in raw[4..4 + trie_size].chunks_exact(4) {
            trie.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let normalized = raw[4 + trie_size..].to_vec();
        Ok(Self { trie, normalized })
    }

    /// SentencePiece Darts Double-Array Trie longest-prefix match at `&bytes[..]`.
    fn longest_prefix_match(&self, bytes: &[u8]) -> Option<(usize, usize)> {
        if self.trie.is_empty() || bytes.is_empty() {
            return None;
        }
        let mut unit = self.trie[0];
        let mut node_pos = Self::offset(unit);
        let mut best: Option<(usize, usize)> = None;

        for (i, &b) in bytes.iter().enumerate() {
            if b == 0 {
                break;
            }
            node_pos ^= usize::from(b);
            let Some(&next_unit) = self.trie.get(node_pos) else {
                break;
            };
            unit = next_unit;
            if Self::label(unit) != u32::from(b) {
                break;
            }
            node_pos ^= Self::offset(unit);
            if Self::has_leaf(unit)
                && let Some(&leaf) = self.trie.get(node_pos)
            {
                let val = Self::value(leaf);
                best = Some((i + 1, val));
            }
        }
        best
    }

    #[inline]
    fn offset(unit: u32) -> usize {
        ((unit >> 10) << ((unit & (1 << 9)) >> 6)) as usize
    }

    #[inline]
    fn has_leaf(unit: u32) -> bool {
        ((unit >> 8) & 1) != 0
    }

    #[inline]
    fn label(unit: u32) -> u32 {
        unit & ((1 << 31) | 0xFF)
    }

    #[inline]
    fn value(unit: u32) -> usize {
        (unit & ((1 << 31) - 1)) as usize
    }

    fn normalize(&self, input: &str) -> String {
        let bytes = input.as_bytes();
        let mut out = String::with_capacity(input.len());
        let mut pos = 0usize;
        while pos < bytes.len() {
            if let Some((match_len, pool_offset)) = self.longest_prefix_match(&bytes[pos..])
                && match_len > 0
                && input.is_char_boundary(pos + match_len)
                && pool_offset < self.normalized.len()
            {
                let tail = &self.normalized[pool_offset..];
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                if let Ok(repl) = std::str::from_utf8(&tail[..end]) {
                    out.push_str(repl);
                    pos += match_len;
                    continue;
                }
            }
            let ch = input[pos..].chars().next().unwrap_or('\u{FFFD}');
            out.push(ch);
            pos += ch.len_utf8();
        }
        out
    }
}

fn parse_precompiled_normalizer(val: Option<&Value>) -> Result<Option<PrecompiledNormalizer>> {
    let Some(obj) = val.and_then(Value::as_object) else {
        return Ok(None);
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("Precompiled") => {
            if let Some(b64) = obj.get("precompiled_charsmap").and_then(Value::as_str)
                && !b64.is_empty()
            {
                return Ok(Some(PrecompiledNormalizer::from_base64(b64)?));
            }
            Ok(None)
        }
        Some("Sequence") => {
            if let Some(arr) = obj.get("normalizers").and_then(Value::as_array) {
                for child in arr {
                    if let Some(norm) = parse_precompiled_normalizer(Some(child))? {
                        return Ok(Some(norm));
                    }
                }
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

fn decode_base64_minimal(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() / 4) * 3);
    let mut buf = [0u8; 4];
    let mut count = 0usize;
    let mut pad = 0usize;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                pad += 1;
                0
            }
            _ => {
                return Err(Error::Config(format!(
                    "invalid base64 byte 0x{b:02X} in precompiled_charsmap"
                )));
            }
        };
        buf[count] = val;
        count += 1;
        if count == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if pad < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if pad < 1 {
                out.push((buf[2] << 6) | buf[3]);
            }
            count = 0;
            pad = 0;
        }
    }
    Ok(out)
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

    // 3. Model `unk_token` or Unigram integer `unk_id`.
    if let Some(unk_tok) = model.get("unk_token").and_then(Value::as_str)
        && let Some(&id) = vocab.get(unk_tok)
    {
        special.unk = Some((unk_tok.to_owned(), id));
    } else if let Some(unk_id) = model
        .get("unk_id")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
    {
        let tok = id_to_token
            .get(&unk_id)
            .cloned()
            .unwrap_or_else(|| "<unk>".to_owned());
        special.unk = Some((tok, unk_id));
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
    use std::time::Instant;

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
                ["Ġworl", "d"],
                // Duplicate merge line at lower priority must NOT overwrite earliest rank.
                ["h", "e"]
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
                "Ġworl d",
                "h e"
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

            // Truncating with `max_length: Some(1)` and `add_bos && add_eos` drops EOS and sets `truncated: true`.
            let tight = tok.encode_with_options(
                "",
                EncodeOptions {
                    max_length: Some(1),
                    add_bos: true,
                    add_eos: true,
                    pad_to_max_length: false,
                    truncate: true,
                },
            );
            assert_eq!(tight.input_ids, vec![1]);
            assert!(tight.truncated);
        }
    }

    #[test]
    fn clip_bpe_with_eow_suffix_works_for_both_whitespace_and_hf_byte_level() {
        for pre_tok in [
            json!({ "type": "WhitespaceSplit" }),
            json!({ "type": "ByteLevel", "add_prefix_space": false, "use_regex": true }),
        ] {
            let clip_json = json!({
                "version": "1.0",
                "added_tokens": [
                    { "id": 49406, "content": "<|startoftext|>", "special": true },
                    { "id": 49407, "content": "<|endoftext|>", "special": true }
                ],
                "normalizer": { "type": "Lowercase" },
                "pre_tokenizer": pre_tok,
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
    }

    #[test]
    fn clip_pretokenizer_matches_openai_clip_regex_for_punct_digits_contractions_and_tags() {
        assert_eq!(
            pretokenize_clip("a cat, sitting on a mat."),
            vec!["a", "cat", ",", "sitting", "on", "a", "mat", "."]
        );
        assert_eq!(
            pretokenize_clip("cinematic photo of a woman, dramatic lighting, 8k, detailed."),
            vec![
                "cinematic", "photo", "of", "a", "woman", ",", "dramatic", "lighting", ",", "8",
                "k", ",", "detailed", "."
            ]
        );
        assert_eq!(
            pretokenize_clip("don't stop, 1980s retro-futuristic portrait."),
            vec![
                "don", "'t", "stop", ",", "1", "9", "8", "0", "s", "retro", "-", "futuristic",
                "portrait", "."
            ]
        );
        assert_eq!(
            pretokenize_clip("score_9, score_8_up, 1girl, solo, blue_eyes, looking_at_viewer."),
            vec![
                "score", "_", "9", ",", "score", "_", "8", "_", "up", ",", "1", "girl", ",",
                "solo", ",", "blue", "_", "eyes", ",", "looking", "_", "at", "_", "viewer", "."
            ]
        );
        // Greedy punctuation run matches Python `re.findall`: `foo...'t` -> `["foo", "...'", "t"]`.
        assert_eq!(pretokenize_clip("foo...'t"), vec!["foo", "...'", "t"]);
        // Mixed-case contractions and whitespace cleaning.
        assert_eq!(
            pretokenize_clip("  We'Re  \t\n  123a  "),
            vec!["We", "'Re", "1", "2", "3", "a"]
        );

        // End-to-end ByteLevel + `</w>` encoding splits words and punctuation before appending `</w>`.
        let clip_json = json!({
            "version": "1.0",
            "added_tokens": [
                { "id": 49406, "content": "<|startoftext|>", "special": true },
                { "id": 49407, "content": "<|endoftext|>", "special": true }
            ],
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "use_regex": true },
            "model": {
                "type": "BPE",
                "end_of_word_suffix": "</w>",
                "unk_token": "<|endoftext|>",
                "vocab": {
                    "<|startoftext|>": 49406,
                    "<|endoftext|>": 49407,
                    "a</w>": 320,
                    "c": 66, "a": 64, "t</w>": 339, "ca": 500, "cat</w>": 2368,
                    ",</w>": 267,
                    "m": 76, "ma": 501, "mat</w>": 9063,
                    ".</w>": 269,
                    "8</w>": 279, "k</w>": 330
                },
                "merges": ["c a", "ca t</w>", "m a", "ma t</w>"]
            }
        });
        let tok = Tokenizer::from_json_str(&clip_json.to_string()).unwrap();
        assert_eq!(
            tok.encode("A Cat, mat. 8K"),
            vec![320, 2368, 267, 9063, 269, 279, 330]
        );
    }

    #[test]
    fn metaspace_bpe_with_byte_fallback_flux2_512_and_20kb_speed() {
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

        // Malformed hex byte token like `<0x+A>` must NOT parse as a byte.
        assert_eq!(parse_hex_byte_token("<0x+A>"), None);
        assert_eq!(parse_hex_byte_token("<0xC3>"), Some(0xC3));

        // 20 KB prompt with both spaced words and a long contiguous run must encode swiftly in O(N log N).
        let mut large_prompt = "hi ".repeat(5000); // 15 KB spaced words
        large_prompt.push_str(&"hihihihi".repeat(650)); // +5.2 KB single contiguous piece
        assert!(large_prompt.len() >= 20_000);
        let t0 = Instant::now();
        let big_enc = tok.encode_with_options(&large_prompt, EncodeOptions::flux2_512());
        let elapsed = t0.elapsed();
        assert_eq!(big_enc.input_ids.len(), 512);
        assert!(big_enc.truncated);
        assert!(
            elapsed.as_secs_f64() < 2.0,
            "20 KB Metaspace BPE should finish swiftly, took {elapsed:?}"
        );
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
                "max_input_chars_per_word": 16,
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
            "Playing! unknown supercalifragilistic",
            EncodeOptions {
                max_length: Some(8),
                add_bos: true,
                add_eos: true,
                pad_to_max_length: true,
                truncate: true,
            },
        );
        // [CLS], play, ##ing, !, [UNK](unknown), [UNK](>16 chars), [SEP], [PAD]
        assert_eq!(enc.input_ids, vec![2, 4, 5, 6, 1, 1, 3, 0]);
        assert_eq!(enc.attention_mask, vec![1, 1, 1, 1, 1, 1, 1, 0]);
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

    #[test]
    fn unigram_viterbi_metaspace_unk_fusion_and_t5_anima_parity() {
        // 1. Self-contained synthetic T5-style Unigram tokenizer.
        let unigram_json = json!({
            "version": "1.0",
            "added_tokens": [
                { "id": 0, "content": "<pad>", "special": true },
                { "id": 1, "content": "</s>", "special": true },
                { "id": 2, "content": "<unk>", "special": true }
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    { "type": "WhitespaceSplit" },
                    { "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true }
                ]
            },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "SpecialToken": { "id": "</s>", "type_id": 0 } }
                ],
                "special_tokens": {
                    "</s>": { "id": "</s>", "ids": [1], "tokens": ["</s>"] }
                }
            },
            "model": {
                "type": "Unigram",
                "unk_id": 2,
                "byte_fallback": false,
                "vocab": [
                    ["<pad>", 0.0],
                    ["</s>", 0.0],
                    ["<unk>", 0.0],
                    ["▁", -2.0],
                    ["a", -4.0],
                    ["▁cat", -5.0],
                    ["▁c", -6.0],
                    ["at", -6.0],
                    [",", -3.5]
                ]
            }
        });

        let tok = Tokenizer::from_json_str(&unigram_json.to_string()).unwrap();
        assert_eq!(tok.kind(), TokenizerKind::Unigram);
        assert_eq!(tok.special_tokens().eos, Some(("</s>".into(), 1)));
        assert_eq!(tok.special_tokens().unk, Some(("<unk>".into(), 2)));
        assert_eq!(tok.special_tokens().pad, Some(("<pad>".into(), 0)));

        // Empty / whitespace-only -> just `</s>` (id=1).
        let empty = tok.encode_with_options("", EncodeOptions::t5_512());
        assert_eq!(empty.input_ids, vec![1]);
        assert_eq!(empty.attention_mask, vec![1]);
        let spaces = tok.encode_with_options("   \t\n ", EncodeOptions::t5_512());
        assert_eq!(spaces.input_ids, vec![1]);

        // Viterbi picks `"▁cat"` (-5.0) over `"▁c"+"at"` (-12.0), and `"▁"+"a"` (-6.0).
        let enc = tok.encode_with_options("a cat,", EncodeOptions::t5_512());
        assert_eq!(enc.input_ids, vec![3, 4, 5, 8, 1]);
        assert_eq!(tok.decode(&enc.input_ids, true), "a cat,");

        // Consecutive unknown characters fuse into a single `<unk>` (id=2).
        let unk = tok.encode_with_options("日本語", EncodeOptions::t5_512());
        assert_eq!(unk.input_ids, vec![3, 2, 1]);

        // Regression: >20-byte continuous non-ASCII CJK/emoji string without spaces must NEVER
        // panic when `i + max_piece_bytes` lands mid-codepoint (UTF-8 char-boundary safety).
        let long_cjk = "美しいアニメの少女🌸✨美しいアニメの少女🌸✨";
        assert!(long_cjk.len() > 20);
        let long_unk = tok.encode_with_options(long_cjk, EncodeOptions::t5_512());
        assert_eq!(long_unk.input_ids, vec![3, 2, 1]);

        // 2. Exact golden parity against the real Anima `t5_tokenizer/tokenizer.json` fixture.
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../e2e/cpu/tiny/assets/anima/t5_tokenizer/tokenizer.json");
        if fixture.is_file() {
            let t5 = Tokenizer::from_file(&fixture).unwrap();
            assert_eq!(t5.kind(), TokenizerKind::Unigram);
            assert_eq!(t5.special_tokens().eos, Some(("</s>".into(), 1)));
            assert_eq!(t5.special_tokens().unk, Some(("<unk>".into(), 2)));

            let golden: &[(&str, &[u32])] = &[
                ("", &[1]),
                ("   ", &[1]),
                ("a cat", &[3, 9, 1712, 1]),
                (
                    "1girl, solo, masterpiece, best quality, looking at viewer",
                    &[209, 18722, 6, 6729, 6, 20975, 6, 200, 463, 6, 479, 44, 17831, 1],
                ),
                (
                    "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration",
                    &[
                        6025, 463, 6, 731, 463, 6, 2604, 834, 4347, 2604, 834, 4482, 2604, 834,
                        6355, 2377, 564, 6, 16810, 651, 6, 3, 354, 855, 122, 768, 23, 8717, 7, 6,
                        3, 25620, 447, 862, 2661, 1,
                    ],
                ),
                (
                    "Hello,   world!\nNew\tline.",
                    &[8774, 6, 296, 55, 368, 689, 5, 1],
                ),
                (
                    " café naïve 日本語 🌸 ",
                    &[11949, 3, 29, 9, 2, 162, 3, 2, 3, 2, 1],
                ),
                (
                    "score_7_up, rating:safe, (blue eyes:1.2)",
                    &[2604, 834, 940, 834, 413, 6, 5773, 10, 15233, 6, 41, 7060, 15, 2053, 10, 10917, 61, 1],
                ),
                // SentencePiece Precompiled NFKC normalizer cases:
                ("\u{FF21}\u{FF22}\u{FF23}\u{FF11}\u{FF12}\u{FF13}", &[14213, 14574, 1]),
                ("e\u{0301}", &[3, 154, 1]),
                ("\u{FB01}le", &[1042, 1]),
                ("a\u{00A0}b", &[3, 9, 3, 115, 1]),
                ("  hello   world  ", &[21820, 296, 1]),
                ("foo\t\nbar", &[5575, 32, 1207, 1]),
                // >20-byte non-ASCII CJK/emoji strings without spaces (UTF-8 boundary regression).
                ("美しいアニメの少女🌸✨美しいアニメの少女", &[3, 2, 1]),
            ];
            for &(prompt, expected) in golden {
                let got = t5.encode_with_options(prompt, EncodeOptions::t5_512());
                assert_eq!(
                    got.input_ids.as_slice(),
                    expected,
                    "T5 Unigram mismatch for prompt {prompt:?}"
                );
            }
            // Also exercise mixed multi-byte accented + CJK + emoji > 20 bytes without spaces.
            let mixed_long = "café美しいアニメの少女naïve🌸✨美しいアニメの少女";
            assert!(mixed_long.len() > 40);
            let mixed_enc = t5.encode_with_options(mixed_long, EncodeOptions::t5_512());
            assert_eq!(mixed_enc.input_ids.last().copied(), Some(1));
        }
    }
}
