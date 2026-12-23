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
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::tokenizer_regex::{
    TokenizerRegex, is_unicode_letter, is_unicode_number, is_unicode_punct,
};
use crate::{Error, Result};

/// Canonical GPT-2 `ByteLevel(use_regex=true)` pre-tokenizer regex.
const GPT2_BYTE_LEVEL_REGEX: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// Canonical Qwen2 / Qwen2.5 / Qwen3 `Split` pre-tokenizer regex (`cr-418`, `cr-421`).
pub const QWEN2_PRE_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Canonical Qwen3.5 / Qwen4 `Split` pre-tokenizer regex preserving combining marks `[\p{L}\p{M}]+`.
pub const QWEN35_PRE_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Canonical Llama-3 / `llama-bpe` `Split` pre-tokenizer regex (`\p{N}{1,3}`).
pub const LLAMA3_PRE_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Canonical DeepSeek-LLM / DeepSeek-R1 / DeepSeek-V3 `Split` pre-tokenizer regex.
pub const DEEPSEEK_LLM_PRE_REGEX: &str =
    r"[\r\n]|\s?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s+(?!\S)|\s+";

/// Canonical DeepSeek-Coder `Split` pre-tokenizer regex.
pub const DEEPSEEK_CODER_PRE_REGEX: &str =
    r"[\r\n]|\s?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s+(?!\S)|\s+";

/// Canonical Mistral3 Tekken `Split` pre-tokenizer regex (`cr-418`).
pub const MISTRAL3_TEKKEN_PRE_REGEX: &str =
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Map a GGUF `tokenizer.ggml.pre` identifier (`"qwen2"`, `"qwen35"`, `"llama-bpe"`,
/// `"deepseek-llm"`, `"tekken"`, `"gpt-2"`, etc.) to its canonical `cr-418` `Split` regex.
///
/// Returns `None` for SentencePiece/Metaspace families (e.g. `"gemma"`, `"gemma4"`) which use
/// `▁` Metaspace splitting + `<0xNN>` byte fallback rather than byte-level regex splitting.
pub fn gguf_pre_tokenizer_regex(pre: &str) -> Option<&'static str> {
    match pre.to_ascii_lowercase().as_str() {
        "qwen2" | "qwen3" => Some(QWEN2_PRE_REGEX),
        "qwen35" | "qwen3.5" | "qwen4" | "qwen4exp" => Some(QWEN35_PRE_REGEX),
        "llama-bpe" | "llama3" | "llama-v3" | "llama3-bpe" | "falcon3" | "smollm" => {
            Some(LLAMA3_PRE_REGEX)
        }
        "deepseek-llm" | "deepseek-v3" | "deepseek-r1" => Some(DEEPSEEK_LLM_PRE_REGEX),
        "deepseek-coder" => Some(DEEPSEEK_CODER_PRE_REGEX),
        "tekken" | "mistral" | "mistral3" => Some(MISTRAL3_TEKKEN_PRE_REGEX),
        "gemma" | "gemma2" | "gemma3" | "gemma4" => None,
        "gpt-2" | "gpt2" | "default" | "" => Some(GPT2_BYTE_LEVEL_REGEX),
        other if other.contains("qwen4") || other.contains("qwen35") => Some(QWEN35_PRE_REGEX),
        other if other.contains("qwen") => Some(QWEN2_PRE_REGEX),
        other if other.contains("llama") => Some(LLAMA3_PRE_REGEX),
        other if other.contains("deepseek") => Some(DEEPSEEK_LLM_PRE_REGEX),
        other if other.contains("gemma") => None,
        _ => Some(GPT2_BYTE_LEVEL_REGEX),
    }
}

/// Embedded GGUF v2/v3 tokenizer metadata (`tokenizer.ggml.*` and `tokenizer.chat_template`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GgufTokenizerMetadata {
    /// `tokenizer.ggml.model` (e.g. `"gpt2"`, `"gemma4"`, `"llama"`).
    pub model: String,
    /// `tokenizer.ggml.pre` (e.g. `"qwen2"`, `"qwen35"`, `"llama-bpe"`, `"deepseek-llm"`, `"gemma"`).
    pub pre: Option<String>,
    /// `tokenizer.ggml.tokens` (indexed by token ID `0..vocab_size`).
    pub tokens: Vec<String>,
    /// `tokenizer.ggml.merges` (`"left right"` BPE merge lines in rank order).
    pub merges: Vec<String>,
    /// `tokenizer.ggml.token_type` (`1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE`).
    pub token_types: Vec<i32>,
    /// Optional `tokenizer.ggml.scores` (for SentencePiece / Unigram models).
    pub scores: Vec<f32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub eot_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub unk_token_id: Option<u32>,
    pub add_bos_token: Option<bool>,
    pub add_eos_token: Option<bool>,
    pub add_space_prefix: Option<bool>,
    pub chat_template: Option<String>,
}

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

/// HuggingFace `SplitDelimiterBehavior`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplitBehavior {
    Removed,
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

/// HuggingFace `Split` pattern (`{"String": ...}` or `{"Regex": ...}`).
#[derive(Debug, Clone)]
enum SplitPattern {
    String(String),
    Regex(TokenizerRegex),
}

/// HuggingFace `Metaspace` `prepend_scheme`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrependScheme {
    Always,
    First,
    Never,
}

/// Composable HuggingFace `normalizer` pipeline step.
#[derive(Debug, Clone)]
enum NormalizerStep {
    Lowercase,
    BertNormalizer {
        lowercase: bool,
    },
    Precompiled(PrecompiledNormalizer),
    ReplaceString {
        pattern: String,
        content: String,
    },
    ReplaceRegex {
        regex: TokenizerRegex,
        content: String,
    },
    Prepend(String),
    Strip {
        strip_left: bool,
        strip_right: bool,
    },
    Nfc,
    Sequence(Vec<NormalizerStep>),
}

/// Composable HuggingFace `pre_tokenizer` pipeline step.
#[derive(Debug, Clone)]
enum PreTokenizerStep {
    Identity,
    Split {
        pattern: SplitPattern,
        behavior: SplitBehavior,
        invert: bool,
    },
    ByteLevel {
        add_prefix_space: bool,
        use_regex: bool,
        gpt2_regex: Option<TokenizerRegex>,
    },
    Metaspace {
        replacement: char,
        prepend_scheme: PrependScheme,
        split: bool,
    },
    Digits {
        individual_digits: bool,
    },
    Whitespace,
    WhitespaceSplit,
    BertPreTokenizer,
    Punctuation {
        behavior: SplitBehavior,
    },
    Sequence(Vec<PreTokenizerStep>),
}

/// Decoding convention inferred from `tokenizer.json` `decoder` / `pre_tokenizer` / `normalizer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecoderMode {
    ByteLevel,
    Metaspace {
        replacement: char,
        strip_leading_space: bool,
    },
    Plain,
}

/// Parsed entry from `tokenizer.json` `added_tokens`.
#[derive(Debug, Clone)]
struct AddedToken {
    content: String,
    id: u32,
    special: bool,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
}

/// Discovered special token bindings from `tokenizer.json` or GGUF metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecialTokens {
    pub bos: Option<(String, u32)>,
    pub eos: Option<(String, u32)>,
    pub pad: Option<(String, u32)>,
    pub unk: Option<(String, u32)>,
    /// Whether this tokenizer's `post_processor` or GGUF `add_bos_token` inserts BOS when
    /// `add_special_tokens = true` (true for CLIP/BERT/Mistral/Gemma, false for Qwen3/3.5).
    #[serde(default)]
    pub add_bos_default: bool,
    /// Whether this tokenizer's `post_processor` or GGUF `add_eos_token` inserts EOS when
    /// `add_special_tokens = true` (true for CLIP/BERT/T5, false for Qwen3/3.5/Mistral/Gemma).
    #[serde(default)]
    pub add_eos_default: bool,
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
    normalizer: Option<NormalizerStep>,
    pre_tokenizer: PreTokenizerStep,
    decoder_mode: DecoderMode,
    vocab: Arc<HashMap<String, u32>>,
    id_to_token: Arc<HashMap<u32, String>>,
    /// Interned BPE symbol table so `apply_bpe` runs in `O(N log N)` with zero String cloning.
    bpe_sym_to_id: Arc<HashMap<String, u32>>,
    bpe_id_to_sym: Arc<Vec<String>>,
    /// Interned merge rules: `(left_sym_id, right_sym_id) -> (rank, merged_sym_id)`.
    bpe_merges: Arc<HashMap<(u32, u32), (usize, u32)>>,
    unigram: Option<Arc<UnigramModel>>,
    /// Added tokens matched against raw text BEFORE normalization (`special || !normalized`).
    added_raw: Arc<Vec<AddedToken>>,
    /// Added tokens matched against normalized text AFTER normalization (`!special && normalized`).
    added_normalized: Arc<Vec<AddedToken>>,
    /// All added token IDs (bypass byte-level/metaspace decoding to preserve verbatim content).
    added_token_ids: Arc<HashSet<u32>>,
    special_token_ids: Arc<HashSet<u32>>,
    special: SpecialTokens,
    continuing_subword_prefix: String,
    end_of_word_suffix: Option<String>,
    max_input_chars_per_word: usize,
    byte_fallback: bool,
    default_max_length: Option<usize>,
    chat_template: Option<String>,
    byte_encoder: [char; 256],
    byte_decoder: Arc<HashMap<char, u8>>,
}

impl Tokenizer {
    /// Load and parse a HuggingFace `tokenizer.json` file from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    /// Parse a HuggingFace `tokenizer.json` document from UTF-8 bytes.
    pub fn from_hf_tokenizer_json(bytes: &[u8]) -> Result<Self> {
        Self::from_json_bytes(bytes)
    }

    /// Load a HuggingFace tokenizer directory containing `tokenizer.json`, plus optional
    /// `tokenizer_config.json` and `chat_template.jinja`.
    pub fn from_hf_dir(dir: &Path) -> Result<Self> {
        let tok_path = dir.join("tokenizer.json");
        let raw = fs::read(&tok_path)?;
        let mut tok = Self::from_hf_tokenizer_json(&raw)?;
        let cfg_path = dir.join("tokenizer_config.json");
        if cfg_path.is_file() {
            let cfg_bytes = fs::read(&cfg_path)?;
            tok = tok.with_hf_tokenizer_config_json(&cfg_bytes)?;
        }
        if tok.chat_template.is_none() {
            let jinja_path = dir.join("chat_template.jinja");
            if jinja_path.is_file() {
                let tmpl = fs::read_to_string(&jinja_path)?;
                if !tmpl.trim().is_empty() {
                    tok.chat_template = Some(tmpl);
                }
            }
        }
        Ok(tok)
    }

    /// Apply HuggingFace `tokenizer_config.json` metadata (chat template and explicit
    /// BOS/EOS/PAD/UNK/special token declarations) to an already-parsed [`Tokenizer`].
    pub fn with_hf_tokenizer_config_json(mut self, bytes: &[u8]) -> Result<Self> {
        let s = std::str::from_utf8(bytes)
            .map_err(|e| Error::Config(format!("tokenizer_config.json is not valid UTF-8: {e}")))?;
        let root: Value = serde_json::from_str(s)?;
        let Some(obj) = root.as_object() else {
            return Err(Error::Config(
                "tokenizer_config.json must be a JSON object".into(),
            ));
        };

        if let Some(ct_val) = obj.get("chat_template") {
            match ct_val {
                Value::String(tmpl) if !tmpl.trim().is_empty() => {
                    self.chat_template = Some(tmpl.clone());
                }
                Value::Array(items) => {
                    let chosen = items
                        .iter()
                        .find(|item| {
                            item.get("name").and_then(Value::as_str) == Some("default")
                        })
                        .or_else(|| items.first())
                        .and_then(|item| item.get("template").and_then(Value::as_str))
                        .filter(|t| !t.trim().is_empty());
                    if let Some(tmpl) = chosen {
                        self.chat_template = Some(tmpl.to_owned());
                    }
                }
                _ => {}
            }
        }

        let extract_token_str = |key: &str| -> Option<String> {
            match obj.get(key)? {
                Value::String(t) if !t.is_empty() => Some(t.clone()),
                Value::Object(m) => m
                    .get("content")
                    .and_then(Value::as_str)
                    .filter(|t| !t.is_empty())
                    .map(str::to_owned),
                _ => None,
            }
        };

        for (key, slot) in [
            ("bos_token", &mut self.special.bos),
            ("eos_token", &mut self.special.eos),
            ("pad_token", &mut self.special.pad),
            ("unk_token", &mut self.special.unk),
        ] {
            if let Some(tok_str) = extract_token_str(key)
                && let Some(&id) = self.vocab.get(&tok_str)
            {
                *slot = Some((tok_str, id));
                Arc::make_mut(&mut self.special_token_ids).insert(id);
            }
        }

        if let Some(decoder) = obj.get("added_tokens_decoder").and_then(Value::as_object) {
            for (id_str, entry) in decoder {
                if let Some(content) = entry.get("content").and_then(Value::as_str)
                    && let Ok(id) = id_str.parse::<u32>()
                {
                    let is_special = entry
                        .get("special")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if is_special && self.id_to_token.get(&id).map(String::as_str) == Some(content) {
                        Arc::make_mut(&mut self.special_token_ids).insert(id);
                    }
                }
            }
        }

        Ok(self)
    }

    /// Return the attached HuggingFace `tokenizer_config.json` / `chat_template.jinja` / GGUF
    /// chat template string, if present.
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    /// Attach or override the tokenizer's chat template string.
    pub fn with_chat_template(mut self, template: impl Into<String>) -> Self {
        self.chat_template = Some(template.into());
        self
    }

    /// Parse a HuggingFace `tokenizer.json` document from UTF-8 bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let s = std::str::from_utf8(bytes)
            .map_err(|e| Error::Config(format!("tokenizer.json is not valid UTF-8: {e}")))?;
        Self::from_json_str(s)
    }

    /// Construct a Qwen2/Qwen3/Qwen3-VL ByteLevel BPE [`Tokenizer`] directly from HuggingFace
    /// `vocab.json` + `merges.txt` + optional `tokenizer_config.json` (used by checkpoints such as
    /// MiniMax-H3's Qwen3-VL-32B that package `vocab.json` + `merges.txt` without `tokenizer.json`).
    pub fn from_hf_vocab_and_merges(
        vocab_json: &[u8],
        merges_txt: &[u8],
        tokenizer_config_json: Option<&[u8]>,
    ) -> Result<Self> {
        let vocab_str = std::str::from_utf8(vocab_json)
            .map_err(|e| Error::Config(format!("vocab.json is not valid UTF-8: {e}")))?;
        let vocab_val: Value = serde_json::from_str(vocab_str)?;
        if !vocab_val.is_object() {
            return Err(Error::Config("vocab.json root must be a JSON object".into()));
        }

        let merges_str = std::str::from_utf8(merges_txt)
            .map_err(|e| Error::Config(format!("merges.txt is not valid UTF-8: {e}")))?;
        let merges_arr: Vec<Value> = merges_str
            .lines()
            .filter_map(|line| {
                let line = line.trim_end_matches('\r');
                if line.is_empty() || line.starts_with("#version:") {
                    None
                } else {
                    Some(Value::String(line.to_owned()))
                }
            })
            .collect();

        let mut added_tokens: Vec<Value> = Vec::new();
        if let Some(cfg_bytes) = tokenizer_config_json
            && let Ok(cfg_str) = std::str::from_utf8(cfg_bytes)
            && let Ok(cfg_val) = serde_json::from_str::<Value>(cfg_str)
            && let Some(decoder) = cfg_val
                .get("added_tokens_decoder")
                .and_then(Value::as_object)
        {
            let mut entries: Vec<(u32, &serde_json::Map<String, Value>)> = decoder
                .iter()
                .filter_map(|(k, v)| Some((k.parse::<u32>().ok()?, v.as_object()?)))
                .collect();
            entries.sort_by_key(|&(id, _)| id);
            for (id, entry) in entries {
                let Some(content) = entry.get("content").and_then(Value::as_str) else {
                    continue;
                };
                added_tokens.push(serde_json::json!({
                    "id": id,
                    "content": content,
                    "single_word": entry.get("single_word").and_then(Value::as_bool).unwrap_or(false),
                    "lstrip": entry.get("lstrip").and_then(Value::as_bool).unwrap_or(false),
                    "rstrip": entry.get("rstrip").and_then(Value::as_bool).unwrap_or(false),
                    "normalized": entry.get("normalized").and_then(Value::as_bool).unwrap_or(false),
                    "special": entry.get("special").and_then(Value::as_bool).unwrap_or(true),
                }));
            }
        }

        let synthetic = serde_json::json!({
            "version": "1.0",
            "added_tokens": added_tokens,
            "normalizer": { "type": "NFC" },
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": QWEN2_PRE_REGEX },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "vocab": vocab_val,
                "merges": merges_arr
            }
        });

        let tok = Self::from_json_value(&synthetic)?;
        if let Some(cfg_bytes) = tokenizer_config_json {
            tok.with_hf_tokenizer_config_json(cfg_bytes)
        } else {
            Ok(tok)
        }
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

        let mut added_raw: Vec<AddedToken> = Vec::new();
        let mut added_normalized: Vec<AddedToken> = Vec::new();
        let mut added_token_ids = HashSet::new();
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
                let special = obj
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let single_word = obj
                    .get("single_word")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let lstrip = obj
                    .get("lstrip")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let rstrip = obj
                    .get("rstrip")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let normalized = obj
                    .get("normalized")
                    .and_then(Value::as_bool)
                    .unwrap_or(!special);
                vocab.insert(content.to_owned(), id);
                id_to_token.insert(id, content.to_owned());
                added_token_ids.insert(id);
                if special {
                    special_token_ids.insert(id);
                }
                let entry = AddedToken {
                    content: content.to_owned(),
                    id,
                    special,
                    single_word,
                    lstrip,
                    rstrip,
                };
                if special || !normalized {
                    added_raw.push(entry);
                } else {
                    added_normalized.push(entry);
                }
            }
        }
        // Sort longest-first so multi-character added tokens match greedily before shorter prefixes;
        // special tokens break ties before non-special tokens, then lowest id.
        let sort_added = |list: &mut Vec<AddedToken>| {
            list.sort_by(|a, b| {
                b.content
                    .len()
                    .cmp(&a.content.len())
                    .then_with(|| b.special.cmp(&a.special))
                    .then_with(|| a.id.cmp(&b.id))
            });
        };
        sort_added(&mut added_raw);
        sort_added(&mut added_normalized);

        let normalizer = parse_normalizer(root.get("normalizer"))?;
        let pre_tokenizer = parse_pre_tokenizer(root.get("pre_tokenizer"), normalizer.as_ref(), kind)?;
        let decoder_mode =
            infer_decoder_mode(root.get("decoder"), &pre_tokenizer, normalizer.as_ref(), kind);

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
            normalizer,
            pre_tokenizer,
            decoder_mode,
            vocab: Arc::new(vocab),
            id_to_token: Arc::new(id_to_token),
            bpe_sym_to_id: Arc::new(bpe_sym_to_id),
            bpe_id_to_sym: Arc::new(bpe_id_to_sym),
            bpe_merges: Arc::new(bpe_merges),
            unigram: unigram.map(Arc::new),
            added_raw: Arc::new(added_raw),
            added_normalized: Arc::new(added_normalized),
            added_token_ids: Arc::new(added_token_ids),
            special_token_ids: Arc::new(special_token_ids),
            special,
            continuing_subword_prefix,
            end_of_word_suffix,
            max_input_chars_per_word,
            byte_fallback,
            default_max_length,
            chat_template: None,
            byte_encoder,
            byte_decoder: Arc::new(byte_decoder),
        })
    }

    /// Construct a pure-Rust [`Tokenizer`] directly from embedded GGUF v2/v3 metadata
    /// (`tokenizer.ggml.*`) with ZERO external `tokenizer.json` file required (`cr-401` M2D).
    pub fn from_gguf_metadata(meta: &GgufTokenizerMetadata) -> Result<Self> {
        if meta.tokens.is_empty() {
            return Err(Error::Config(
                "GGUF tokenizer metadata has empty `tokenizer.ggml.tokens`".into(),
            ));
        }

        let mut vocab = HashMap::with_capacity(meta.tokens.len());
        let mut id_to_token = HashMap::with_capacity(meta.tokens.len());
        for (idx, tok) in meta.tokens.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|_| {
                Error::Config(format!("GGUF vocab index {idx} overflows u32"))
            })?;
            // Preserve first ID if duplicate placeholders exist, while always storing `id_to_token`.
            vocab.entry(tok.clone()).or_insert(id);
            id_to_token.insert(id, tok.clone());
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

        let mut bpe_merges: HashMap<(u32, u32), (usize, u32)> =
            HashMap::with_capacity(meta.merges.len());
        for (rank, line) in meta.merges.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                let a_id = intern(a);
                let b_id = intern(b);
                let mut merged = String::with_capacity(a.len() + b.len());
                merged.push_str(a);
                merged.push_str(b);
                let merged_id = intern(&merged);
                bpe_merges.entry((a_id, b_id)).or_insert((rank, merged_id));
            }
        }

        let model_lc = meta.model.to_ascii_lowercase();
        let pre_str = meta.pre.as_deref().unwrap_or("");
        let pre_lc = pre_str.to_ascii_lowercase();
        let is_gemma_or_spm = model_lc == "gemma4"
            || model_lc == "gemma"
            || pre_lc.starts_with("gemma")
            || (model_lc == "llama" && bpe_merges.is_empty());

        let mut added_raw: Vec<AddedToken> = Vec::new();
        let mut added_token_ids = HashSet::new();
        let mut special_token_ids = HashSet::new();
        let mut has_byte_type = false;

        let mut register_added = |id: u32, tok: &str, special: bool| {
            if tok.is_empty() {
                return;
            }
            if special {
                special_token_ids.insert(id);
            }
            if added_token_ids.insert(id) {
                added_raw.push(AddedToken {
                    content: tok.to_owned(),
                    id,
                    special,
                    single_word: false,
                    lstrip: false,
                    rstrip: false,
                });
            }
        };

        let is_bracketed_special = |tok: &str| -> bool {
            tok.starts_with("<|")
                && tok.ends_with("|>")
                && tok.len() >= 5
                && !tok.bytes().any(|b| b.is_ascii_whitespace())
        };

        if !meta.token_types.is_empty() {
            for (idx, tok) in meta.tokens.iter().enumerate() {
                let id = idx as u32;
                let tt = meta.token_types.get(idx).copied().unwrap_or(1);
                match tt {
                    3 => register_added(id, tok, true),  // LLAMA_TOKEN_TYPE_CONTROL
                    4 => register_added(id, tok, false), // LLAMA_TOKEN_TYPE_USER_DEFINED
                    5 => {}                              // LLAMA_TOKEN_TYPE_UNUSED
                    6 => has_byte_type = true,           // LLAMA_TOKEN_TYPE_BYTE
                    _ => {
                        // Guard against GGUF exporters that leave `<|...|>` chat/vision control
                        // tokens marked NORMAL (`1`) or emit a shorter `token_type` array.
                        if is_bracketed_special(tok) {
                            register_added(id, tok, true);
                        }
                    }
                }
            }
        } else {
            // Fallback for minimal GGUFs that omit `tokenizer.ggml.token_type`:
            // register canonical Qwen / chat control tokens AND all `<|...|>` control tokens
            // atomically so `encode()` splits on them before BPE.
            const KNOWN_SPECIAL: &[(&str, bool)] = &[
                ("<|endoftext|>", true),
                ("<|im_start|>", true),
                ("<|im_end|>", true),
                ("<|vision_start|>", true),
                ("<|vision_end|>", true),
                ("<|image_pad|>", true),
                ("<|video_pad|>", true),
                ("<think>", false),
                ("</think>", false),
                ("<s>", true),
                ("</s>", true),
                ("<bos>", true),
                ("<eos>", true),
                ("<pad>", true),
                ("<unk>", true),
                ("<|begin_of_text|>", true),
                ("<|end_of_text|>", true),
                ("<|eot_id|>", true),
                ("[INST]", true),
                ("[/INST]", true),
                ("<|channel>", false),
                ("<channel|>", false),
                ("<turn|>", true),
                ("<end_of_turn>", true),
            ];
            for &(tok, is_special) in KNOWN_SPECIAL {
                if let Some(&id) = vocab.get(tok) {
                    register_added(id, tok, is_special);
                }
            }
            for (idx, tok) in meta.tokens.iter().enumerate() {
                if is_bracketed_special(tok) {
                    register_added(idx as u32, tok, true);
                }
            }
        }

        let resolve_id_pair = |opt_id: Option<u32>, fallbacks: &[&str]| -> Option<(String, u32)> {
            if let Some(id) = opt_id
                && let Some(tok) = id_to_token.get(&id)
            {
                return Some((tok.clone(), id));
            }
            lookup_any(&vocab, fallbacks)
        };

        let bos = resolve_id_pair(
            meta.bos_token_id,
            &["<|begin_of_text|>", "<bos>", "<s>", "<|startoftext|>"],
        );
        let eos = resolve_id_pair(
            meta.eos_token_id,
            &["<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<eos>", "</s>"],
        );
        let pad = resolve_id_pair(
            meta.pad_token_id,
            &["<|endoftext|>", "<pad>", "[PAD]"],
        );
        let unk = resolve_id_pair(meta.unk_token_id, &["<unk>", "[UNK]"]);
        let add_bos_default = meta.add_bos_token.unwrap_or_else(|| {
            model_lc == "llama"
                || pre_lc.starts_with("mistral")
                || pre_lc.starts_with("gemma")
        });
        let add_eos_default = meta.add_eos_token.unwrap_or(false);
        let special = SpecialTokens {
            bos,
            eos,
            pad,
            unk,
            add_bos_default,
            add_eos_default,
        };

        for pair in [&special.bos, &special.eos, &special.pad, &special.unk]
            .into_iter()
            .flatten()
        {
            register_added(pair.1, &pair.0, true);
        }
        if let Some(eot_id) = meta.eot_token_id
            && let Some(tok) = id_to_token.get(&eot_id)
        {
            register_added(eot_id, tok, true);
        }

        added_raw.sort_by(|a, b| {
            b.content
                .len()
                .cmp(&a.content.len())
                .then_with(|| b.special.cmp(&a.special))
                .then_with(|| a.id.cmp(&b.id))
        });

        let byte_fallback = has_byte_type || vocab.contains_key("<0x00>");

        let (kind, normalizer, pre_tokenizer, decoder_mode, unigram) = if is_gemma_or_spm {
            let prepend_space = meta.add_space_prefix.unwrap_or(model_lc == "llama");
            let norm = if prepend_space {
                Some(NormalizerStep::Sequence(vec![
                    NormalizerStep::Prepend("▁".to_owned()),
                    NormalizerStep::ReplaceString {
                        pattern: " ".to_owned(),
                        content: "▁".to_owned(),
                    },
                ]))
            } else {
                Some(NormalizerStep::ReplaceString {
                    pattern: " ".to_owned(),
                    content: "▁".to_owned(),
                })
            };
            let decoder = DecoderMode::Metaspace {
                replacement: '▁',
                strip_leading_space: prepend_space,
            };
            if bpe_merges.is_empty() && !meta.scores.is_empty() {
                let mut pieces = HashMap::with_capacity(meta.tokens.len());
                let mut max_piece_bytes = 1usize;
                let mut min_score = 0.0_f64;
                let mut has_min = false;
                for (idx, tok) in meta.tokens.iter().enumerate() {
                    let id = idx as u32;
                    if special_token_ids.contains(&id) {
                        continue;
                    }
                    let sc = f64::from(meta.scores.get(idx).copied().unwrap_or(0.0));
                    if !has_min || sc < min_score {
                        min_score = sc;
                        has_min = true;
                    }
                    max_piece_bytes = max_piece_bytes.max(tok.len());
                    pieces.entry(tok.clone()).or_insert((id, sc));
                }
                let unk_id = special.unk.as_ref().map_or(0, |(_, id)| *id);
                let pre_tok = PreTokenizerStep::Metaspace {
                    replacement: '▁',
                    prepend_scheme: PrependScheme::Never,
                    split: false,
                };
                (
                    TokenizerKind::Unigram,
                    norm,
                    pre_tok,
                    decoder,
                    Some(UnigramModel {
                        pieces,
                        max_piece_bytes,
                        unk_id,
                        unk_score: min_score - 10.0,
                    }),
                )
            } else {
                let nl_re = TokenizerRegex::compile(r"\r\n|\r|\n")?;
                let pre_tok = PreTokenizerStep::Sequence(vec![
                    PreTokenizerStep::Split {
                        pattern: SplitPattern::Regex(nl_re),
                        behavior: SplitBehavior::Isolated,
                        invert: false,
                    },
                    PreTokenizerStep::Split {
                        pattern: SplitPattern::String("▁".to_owned()),
                        behavior: SplitBehavior::MergedWithNext,
                        invert: false,
                    },
                    PreTokenizerStep::Digits {
                        individual_digits: true,
                    },
                ]);
                (TokenizerKind::ByteLevelBpe, norm, pre_tok, decoder, None)
            }
        } else {
            let pat = gguf_pre_tokenizer_regex(pre_str).unwrap_or(GPT2_BYTE_LEVEL_REGEX);
            let re = TokenizerRegex::compile(pat)?;
            let norm = if pre_lc.starts_with("qwen") {
                Some(NormalizerStep::Nfc)
            } else {
                None
            };
            let pre_tok = PreTokenizerStep::Sequence(vec![
                PreTokenizerStep::Split {
                    pattern: SplitPattern::Regex(re),
                    behavior: SplitBehavior::Isolated,
                    invert: false,
                },
                PreTokenizerStep::ByteLevel {
                    add_prefix_space: false,
                    use_regex: false,
                    gpt2_regex: None,
                },
            ]);
            (
                TokenizerKind::ByteLevelBpe,
                norm,
                pre_tok,
                DecoderMode::ByteLevel,
                None,
            )
        };

        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();

        Ok(Self {
            kind,
            normalizer,
            pre_tokenizer,
            decoder_mode,
            vocab: Arc::new(vocab),
            id_to_token: Arc::new(id_to_token),
            bpe_sym_to_id: Arc::new(bpe_sym_to_id),
            bpe_id_to_sym: Arc::new(bpe_id_to_sym),
            bpe_merges: Arc::new(bpe_merges),
            unigram: unigram.map(Arc::new),
            added_raw: Arc::new(added_raw),
            added_normalized: Arc::new(Vec::new()),
            added_token_ids: Arc::new(added_token_ids),
            special_token_ids: Arc::new(special_token_ids),
            special,
            continuing_subword_prefix: String::new(),
            end_of_word_suffix: None,
            max_input_chars_per_word: DEFAULT_MAX_INPUT_CHARS_PER_WORD,
            byte_fallback,
            default_max_length: None,
            chat_template: meta.chat_template.clone(),
            byte_encoder,
            byte_decoder: Arc::new(byte_decoder),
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
            add_bos_default: false,
            add_eos_default: false,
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
            normalizer: None,
            pre_tokenizer: PreTokenizerStep::WhitespaceSplit,
            decoder_mode: DecoderMode::Plain,
            vocab: Arc::new(vocab),
            id_to_token: Arc::new(id_to_token),
            bpe_sym_to_id: Arc::new(HashMap::new()),
            bpe_id_to_sym: Arc::new(Vec::new()),
            bpe_merges: Arc::new(HashMap::new()),
            unigram: None,
            added_raw: Arc::new(Vec::new()),
            added_normalized: Arc::new(Vec::new()),
            added_token_ids: Arc::new(HashSet::new()),
            special_token_ids: Arc::new(special_token_ids),
            special,
            continuing_subword_prefix: String::new(),
            end_of_word_suffix: None,
            max_input_chars_per_word: DEFAULT_MAX_INPUT_CHARS_PER_WORD,
            byte_fallback: false,
            default_max_length: None,
            chat_template: None,
            byte_encoder,
            byte_decoder: Arc::new(byte_decoder),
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

    pub fn is_special_token(&self, id: u32) -> bool {
        self.special_token_ids.contains(&id)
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

    /// Encode text into raw token IDs, optionally bypassing `added_tokens` / special-token
    /// matching (`parse_special = false` treats special token strings as ordinary text).
    pub fn encode_with_special_parsing(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut body = Vec::new();
        if parse_special {
            self.encode_body(text, &mut body);
        } else {
            let normalized = self.normalize_text(text);
            self.encode_text_segment(&normalized, &mut body);
        }
        body
    }

    /// Return the exact pre-tokenized pieces fed into the BPE / Unigram / WordPiece model for
    /// a non-special text span (after normalization and the full `pre_tokenizer` pipeline).
    pub fn pre_tokenize(&self, text: &str) -> Vec<String> {
        if text.is_empty() {
            return Vec::new();
        }
        let normalized = self.normalize_text(text);
        self.pre_tokenizer.apply(
            normalized,
            &self.byte_encoder,
            self.end_of_word_suffix.is_some(),
        )
    }

    fn normalize_text(&self, raw: &str) -> String {
        match &self.normalizer {
            Some(norm) => norm.normalize(raw),
            None => raw.to_owned(),
        }
    }

    fn encode_body(&self, text: &str, body: &mut Vec<u32>) {
        for segment in split_added_tokens(text, &self.added_raw) {
            match segment {
                Segment::Added(id) => body.push(id),
                Segment::Text(raw) => {
                    let normalized = self.normalize_text(raw);
                    if self.added_normalized.is_empty() {
                        self.encode_text_segment(&normalized, body);
                    } else {
                        for norm_seg in split_added_tokens(&normalized, &self.added_normalized) {
                            match norm_seg {
                                Segment::Added(id) => body.push(id),
                                Segment::Text(sub) => self.encode_text_segment(sub, body),
                            }
                        }
                    }
                }
            }
        }
    }

    /// Encode text with explicit BOS/EOS, truncation, and padding options.
    pub fn encode_with_options(&self, text: &str, opts: EncodeOptions) -> EncodedSequence {
        let mut body = Vec::new();
        self.encode_body(text, &mut body);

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

    pub fn decode_token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let piece = self.id_to_token.get(&id)?.as_str();
        if self.added_token_ids.contains(&id) { return Some(piece.as_bytes().to_vec()); }
        match (self.kind, self.decoder_mode) {
            (TokenizerKind::ByteLevelBpe, DecoderMode::ByteLevel) => {
                if let Some(b) = parse_hex_byte_token(piece) { return Some(vec![b]); }
                let (body, eow) = self.end_of_word_suffix.as_deref().and_then(|s| piece.strip_suffix(s).map(|b| (b, true))).unwrap_or((piece, false));
                let mut out = Vec::with_capacity(body.len() + usize::from(eow));
                for ch in body.chars() { if let Some(&b) = self.byte_decoder.get(&ch) { out.push(b); } else { let mut buf = [0u8; 4]; out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes()); } }
                if eow { out.push(b' '); }
                Some(out)
            }
            (TokenizerKind::ByteLevelBpe | TokenizerKind::Unigram, DecoderMode::Metaspace { replacement, .. }) =>
                Some(parse_hex_byte_token(piece).map_or_else(|| piece.replace(replacement, " ").into_bytes(), |b| vec![b])),
            (TokenizerKind::Unigram, _) => Some(parse_hex_byte_token(piece).map_or_else(|| piece.replace('▁', " ").into_bytes(), |b| vec![b])),
            (TokenizerKind::ByteLevelBpe, DecoderMode::Plain) => Some(parse_hex_byte_token(piece).map_or_else(|| self.end_of_word_suffix.as_deref().map_or_else(|| piece.as_bytes().to_vec(), |s| piece.replace(s, " ").into_bytes()), |b| vec![b])),
            (TokenizerKind::WordPiece, _) => Some((!self.continuing_subword_prefix.is_empty()).then(|| piece.strip_prefix(&self.continuing_subword_prefix)).flatten().unwrap_or(piece).as_bytes().to_vec()),
            (TokenizerKind::Whitespace, _) => Some(piece.as_bytes().to_vec()),
        }
    }

    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8> {
        let mut bytes = Vec::new();
        let word_join = matches!(self.kind, TokenizerKind::Whitespace) || (self.kind == TokenizerKind::ByteLevelBpe && self.decoder_mode == DecoderMode::Plain && self.end_of_word_suffix.is_none());
        for &id in ids {
            if skip_special && self.special_token_ids.contains(&id) { continue; }
            let Some(tb) = self.decode_token_bytes(id) else { continue };
            if self.kind == TokenizerKind::WordPiece {
                let p = self.id_to_token.get(&id).map_or("", String::as_str);
                if !(!self.continuing_subword_prefix.is_empty() && p.starts_with(&self.continuing_subword_prefix)) && !bytes.is_empty() { bytes.push(b' '); }
            } else if word_join && !bytes.is_empty() { bytes.push(b' '); }
            bytes.extend_from_slice(&tb);
        }
        match (self.kind, self.decoder_mode) {
            (TokenizerKind::ByteLevelBpe, DecoderMode::ByteLevel) if self.end_of_word_suffix.is_some() => while bytes.last() == Some(&b' ') { bytes.pop(); },
            (TokenizerKind::ByteLevelBpe, DecoderMode::Plain) if self.end_of_word_suffix.is_some() => while bytes.last().is_some_and(u8::is_ascii_whitespace) { bytes.pop(); },
            (TokenizerKind::ByteLevelBpe | TokenizerKind::Unigram, DecoderMode::Metaspace { strip_leading_space: true, .. })
            | (TokenizerKind::Unigram, DecoderMode::ByteLevel | DecoderMode::Plain) if bytes.first() == Some(&b' ') => { bytes.remove(0); }
            _ => {}
        }
        bytes
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String { String::from_utf8_lossy(&self.decode_bytes(ids, skip_special_tokens)).into_owned() }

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
        let pieces = self.pre_tokenizer.apply(
            text.to_owned(),
            &self.byte_encoder,
            self.end_of_word_suffix.is_some(),
        );
        for piece in pieces {
            let mut symbols: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
            if let Some(ref suffix) = self.end_of_word_suffix
                && let Some(last) = symbols.last_mut()
            {
                last.push_str(suffix);
            }
            self.apply_bpe_and_push(&symbols, out);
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
        let pieces = self.pre_tokenizer.apply(
            text.to_owned(),
            &self.byte_encoder,
            self.end_of_word_suffix.is_some(),
        );
        for piece in pieces {
            self.apply_unigram_viterbi(model, &piece, out);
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

fn is_added_word_char(ch: char) -> bool {
    ch == '_' || is_unicode_letter(ch) || is_unicode_number(ch)
}

fn split_added_tokens<'a>(text: &'a str, added: &[AddedToken]) -> Vec<Segment<'a>> {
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
        let mut found: Option<&AddedToken> = None;
        for tok in added {
            if tok.content.is_empty() || !rest.starts_with(tok.content.as_str()) {
                continue;
            }
            if tok.single_word {
                let left_is_word = text[..cursor]
                    .chars()
                    .next_back()
                    .is_some_and(is_added_word_char);
                let after = cursor + tok.content.len();
                let right_is_word = text[after..]
                    .chars()
                    .next()
                    .is_some_and(is_added_word_char);
                if left_is_word || right_is_word {
                    continue;
                }
            }
            found = Some(tok);
            break;
        }
        if let Some(tok) = found {
            let mut match_start = cursor;
            if tok.lstrip {
                while match_start > text_start {
                    let Some(prev) = text[text_start..match_start].chars().next_back() else {
                        break;
                    };
                    if prev.is_whitespace() {
                        match_start -= prev.len_utf8();
                    } else {
                        break;
                    }
                }
            }
            let mut match_end = cursor + tok.content.len();
            if tok.rstrip {
                while match_end < text.len() {
                    let Some(next) = text[match_end..].chars().next() else {
                        break;
                    };
                    if next.is_whitespace() {
                        match_end += next.len_utf8();
                    } else {
                        break;
                    }
                }
            }
            if match_start > text_start {
                out.push(Segment::Text(&text[text_start..match_start]));
            }
            out.push(Segment::Added(tok.id));
            cursor = match_end;
            text_start = match_end;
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

impl NormalizerStep {
    fn normalize(&self, input: &str) -> String {
        match self {
            Self::Lowercase => input.to_lowercase(),
            Self::BertNormalizer { lowercase } => {
                if *lowercase {
                    input.to_lowercase()
                } else {
                    input.to_owned()
                }
            }
            Self::Precompiled(norm) => norm.normalize(input),
            Self::ReplaceString { pattern, content } => {
                if pattern.is_empty() {
                    input.to_owned()
                } else {
                    input.replace(pattern.as_str(), content.as_str())
                }
            }
            Self::ReplaceRegex { regex, content } => {
                let spans = regex.find_all_spans(input);
                if spans.is_empty() {
                    return input.to_owned();
                }
                let mut out = String::with_capacity(input.len());
                let mut cursor = 0usize;
                for (start, end) in spans {
                    out.push_str(&input[cursor..start]);
                    out.push_str(content);
                    cursor = end;
                }
                out.push_str(&input[cursor..]);
                out
            }
            Self::Prepend(prefix) => {
                if input.is_empty() {
                    String::new()
                } else {
                    let mut out = String::with_capacity(prefix.len() + input.len());
                    out.push_str(prefix);
                    out.push_str(input);
                    out
                }
            }
            Self::Strip {
                strip_left,
                strip_right,
            } => {
                let s = if *strip_left { input.trim_start() } else { input };
                let s = if *strip_right { s.trim_end() } else { s };
                s.to_owned()
            }
            Self::Nfc => nfc_normalize_common(input),
            Self::Sequence(steps) => {
                let mut cur = input.to_owned();
                for step in steps {
                    cur = step.normalize(&cur);
                }
                cur
            }
        }
    }

    fn contains_metaspace_replace(&self) -> Option<(char, bool)> {
        match self {
            Self::ReplaceString { pattern, content } if pattern == " " => {
                content.chars().next().map(|ch| (ch, false))
            }
            Self::Prepend(prefix) if prefix == "▁" => Some(('▁', true)),
            Self::Sequence(steps) => {
                let mut replacement = None;
                let mut prepended = false;
                for step in steps {
                    if let Some((ch, prep)) = step.contains_metaspace_replace() {
                        replacement = Some(ch);
                        prepended |= prep;
                    }
                }
                replacement.map(|ch| (ch, prepended))
            }
            _ => None,
        }
    }
}

/// Fast-path NFC composition for ASCII (zero-cost) and common Latin canonical combining sequences
/// (e.g. `e\u{0301}` -> `é`, `a\u{0308}` -> `ä`, `n\u{0303}` -> `ñ`, `c\u{0327}` -> `ç`).
fn nfc_normalize_common(input: &str) -> String {
    if input.is_ascii() {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(base) = chars.next() {
        if let Some(&comb) = chars.peek()
            && let Some(composed) = compose_latin_pair(base, comb)
        {
            chars.next();
            out.push(composed);
            continue;
        }
        out.push(base);
    }
    out
}

fn compose_latin_pair(base: char, comb: char) -> Option<char> {
    match (base, comb) {
        ('A', '\u{0300}') => Some('À'),
        ('A', '\u{0301}') => Some('Á'),
        ('A', '\u{0302}') => Some('Â'),
        ('A', '\u{0303}') => Some('Ã'),
        ('A', '\u{0308}') => Some('Ä'),
        ('A', '\u{030A}') => Some('Å'),
        ('C', '\u{0327}') => Some('Ç'),
        ('E', '\u{0300}') => Some('È'),
        ('E', '\u{0301}') => Some('É'),
        ('E', '\u{0302}') => Some('Ê'),
        ('E', '\u{0308}') => Some('Ë'),
        ('I', '\u{0300}') => Some('Ì'),
        ('I', '\u{0301}') => Some('Í'),
        ('I', '\u{0302}') => Some('Î'),
        ('I', '\u{0308}') => Some('Ï'),
        ('N', '\u{0303}') => Some('Ñ'),
        ('O', '\u{0300}') => Some('Ò'),
        ('O', '\u{0301}') => Some('Ó'),
        ('O', '\u{0302}') => Some('Ô'),
        ('O', '\u{0303}') => Some('Õ'),
        ('O', '\u{0308}') => Some('Ö'),
        ('U', '\u{0300}') => Some('Ù'),
        ('U', '\u{0301}') => Some('Ú'),
        ('U', '\u{0302}') => Some('Û'),
        ('U', '\u{0308}') => Some('Ü'),
        ('Y', '\u{0301}') => Some('Ý'),
        ('a', '\u{0300}') => Some('à'),
        ('a', '\u{0301}') => Some('á'),
        ('a', '\u{0302}') => Some('â'),
        ('a', '\u{0303}') => Some('ã'),
        ('a', '\u{0308}') => Some('ä'),
        ('a', '\u{030A}') => Some('å'),
        ('c', '\u{0327}') => Some('ç'),
        ('e', '\u{0300}') => Some('è'),
        ('e', '\u{0301}') => Some('é'),
        ('e', '\u{0302}') => Some('ê'),
        ('e', '\u{0308}') => Some('ë'),
        ('i', '\u{0300}') => Some('ì'),
        ('i', '\u{0301}') => Some('í'),
        ('i', '\u{0302}') => Some('î'),
        ('i', '\u{0308}') => Some('ï'),
        ('n', '\u{0303}') => Some('ñ'),
        ('o', '\u{0300}') => Some('ò'),
        ('o', '\u{0301}') => Some('ó'),
        ('o', '\u{0302}') => Some('ô'),
        ('o', '\u{0303}') => Some('õ'),
        ('o', '\u{0308}') => Some('ö'),
        ('u', '\u{0300}') => Some('ù'),
        ('u', '\u{0301}') => Some('ú'),
        ('u', '\u{0302}') => Some('û'),
        ('u', '\u{0308}') => Some('ü'),
        ('y', '\u{0301}') => Some('ý'),
        ('y', '\u{0308}') => Some('ÿ'),
        _ => None,
    }
}

impl PreTokenizerStep {
    fn apply(
        &self,
        input: String,
        byte_encoder: &[char; 256],
        has_eow_suffix: bool,
    ) -> Vec<String> {
        if input.is_empty() {
            return Vec::new();
        }
        let mut pieces = vec![input];
        let mut saw_split = false;
        self.apply_in_place(&mut pieces, byte_encoder, has_eow_suffix, &mut saw_split);
        pieces
    }

    fn apply_in_place(
        &self,
        pieces: &mut Vec<String>,
        byte_encoder: &[char; 256],
        has_eow_suffix: bool,
        saw_split: &mut bool,
    ) {
        if pieces.is_empty() {
            return;
        }
        match self {
            Self::Identity => {}
            Self::Split {
                pattern,
                behavior,
                invert,
            } => {
                *saw_split = true;
                let mut next = Vec::with_capacity(pieces.len());
                for piece in pieces.drain(..) {
                    split_piece_with_behavior(&piece, pattern, *behavior, *invert, &mut next);
                }
                *pieces = next;
            }
            Self::ByteLevel {
                add_prefix_space,
                use_regex,
                gpt2_regex,
            } => {
                if *add_prefix_space
                    && let Some(first) = pieces.first_mut()
                    && !first.starts_with(' ')
                {
                    first.insert(0, ' ');
                }
                let mut next = Vec::with_capacity(pieces.len());
                for piece in pieces.drain(..) {
                    if *use_regex {
                        if has_eow_suffix && !*saw_split {
                            for chunk in pretokenize_clip(&piece) {
                                next.push(byte_encode_str(chunk, byte_encoder));
                            }
                        } else if let Some(re) = gpt2_regex {
                            for (start, end) in re.find_all_spans(&piece) {
                                next.push(byte_encode_str(&piece[start..end], byte_encoder));
                            }
                        } else {
                            next.push(byte_encode_str(&piece, byte_encoder));
                        }
                    } else {
                        next.push(byte_encode_str(&piece, byte_encoder));
                    }
                }
                *pieces = next;
            }
            Self::Metaspace {
                replacement,
                prepend_scheme,
                split,
            } => {
                let mut next = Vec::with_capacity(pieces.len());
                for (idx, piece) in pieces.drain(..).enumerate() {
                    if piece.is_empty() {
                        continue;
                    }
                    let mut normalized = String::with_capacity(piece.len() + 4);
                    for ch in piece.chars() {
                        if ch == ' ' {
                            normalized.push(*replacement);
                        } else {
                            normalized.push(ch);
                        }
                    }
                    let should_prepend = match prepend_scheme {
                        PrependScheme::Always => true,
                        PrependScheme::First => idx == 0,
                        PrependScheme::Never => false,
                    };
                    if should_prepend && !normalized.starts_with(*replacement) {
                        normalized.insert(0, *replacement);
                    }
                    if *split {
                        for sub in split_metaspace_pieces(&normalized, *replacement) {
                            next.push(sub.to_owned());
                        }
                    } else {
                        next.push(normalized);
                    }
                }
                *pieces = next;
            }
            Self::Digits { individual_digits } => {
                *saw_split = true;
                let mut next = Vec::with_capacity(pieces.len());
                for piece in pieces.drain(..) {
                    split_digits_piece(&piece, *individual_digits, &mut next);
                }
                *pieces = next;
            }
            Self::WhitespaceSplit => {
                *saw_split = true;
                let mut next = Vec::with_capacity(pieces.len());
                for piece in pieces.drain(..) {
                    for word in piece.split_whitespace() {
                        next.push(word.to_owned());
                    }
                }
                *pieces = next;
            }
            Self::Whitespace => {
                *saw_split = true;
                let mut next = Vec::with_capacity(pieces.len());
                for piece in pieces.drain(..) {
                    split_whitespace_regex(&piece, &mut next);
                }
                *pieces = next;
            }
            Self::BertPreTokenizer => {
                *saw_split = true;
                let mut next = Vec::with_capacity(pieces.len());
                for piece in pieces.drain(..) {
                    for tok in split_whitespace_and_punct(&piece) {
                        next.push(tok.to_owned());
                    }
                }
                *pieces = next;
            }
            Self::Punctuation { behavior } => {
                *saw_split = true;
                let mut next = Vec::with_capacity(pieces.len());
                for piece in pieces.drain(..) {
                    split_punctuation_piece(&piece, *behavior, &mut next);
                }
                *pieces = next;
            }
            Self::Sequence(steps) => {
                for step in steps {
                    step.apply_in_place(pieces, byte_encoder, has_eow_suffix, saw_split);
                }
            }
        }
    }

    fn contains_byte_level(&self) -> bool {
        match self {
            Self::ByteLevel { .. } => true,
            Self::Sequence(steps) => steps.iter().any(Self::contains_byte_level),
            _ => false,
        }
    }

    fn find_metaspace(&self) -> Option<(char, bool)> {
        match self {
            Self::Metaspace {
                replacement,
                prepend_scheme,
                ..
            } => Some((*replacement, *prepend_scheme != PrependScheme::Never)),
            Self::Sequence(steps) => steps.iter().find_map(Self::find_metaspace),
            _ => None,
        }
    }
}

fn byte_encode_str(chunk: &str, byte_encoder: &[char; 256]) -> String {
    chunk
        .as_bytes()
        .iter()
        .map(|&b| byte_encoder[b as usize])
        .collect()
}

fn find_string_matches(text: &str, pat: &str) -> Vec<((usize, usize), bool)> {
    if text.is_empty() {
        return Vec::new();
    }
    if pat.is_empty() {
        return vec![((0, text.len()), false)];
    }
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor < text.len() {
        if let Some(rel) = text[cursor..].find(pat) {
            let start = cursor + rel;
            let end = start + pat.len();
            if start > cursor {
                out.push(((cursor, start), false));
            }
            out.push(((start, end), true));
            cursor = end;
        } else {
            out.push(((cursor, text.len()), false));
            break;
        }
    }
    out
}

fn apply_split_behavior(
    text: &str,
    mut parts: Vec<((usize, usize), bool)>,
    behavior: SplitBehavior,
    invert: bool,
    out: &mut Vec<String>,
) {
    if invert {
        for (_, is_match) in &mut parts {
            *is_match = !*is_match;
        }
    }
    match behavior {
        SplitBehavior::Removed => {
            for ((start, end), is_match) in parts {
                if !is_match && end > start {
                    out.push(text[start..end].to_owned());
                }
            }
        }
        SplitBehavior::Isolated => {
            for ((start, end), _) in parts {
                if end > start {
                    out.push(text[start..end].to_owned());
                }
            }
        }
        SplitBehavior::MergedWithPrevious => {
            let mut merged: Vec<((usize, usize), bool)> = Vec::with_capacity(parts.len());
            for (range, is_match) in parts {
                if is_match
                    && let Some(last) = merged.last_mut()
                    && !last.1
                {
                    last.0.1 = range.1;
                    last.1 = true;
                } else {
                    merged.push((range, is_match));
                }
            }
            for ((start, end), _) in merged {
                if end > start {
                    out.push(text[start..end].to_owned());
                }
            }
        }
        SplitBehavior::MergedWithNext => {
            let mut merged: Vec<((usize, usize), bool)> = Vec::with_capacity(parts.len());
            for (range, is_match) in parts {
                if !is_match
                    && let Some(last) = merged.last_mut()
                    && last.1
                {
                    last.0.1 = range.1;
                    last.1 = false;
                } else {
                    merged.push((range, is_match));
                }
            }
            for ((start, end), _) in merged {
                if end > start {
                    out.push(text[start..end].to_owned());
                }
            }
        }
        SplitBehavior::Contiguous => {
            let mut merged: Vec<((usize, usize), bool)> = Vec::with_capacity(parts.len());
            for (range, is_match) in parts {
                if let Some(last) = merged.last_mut()
                    && last.1 == is_match
                {
                    last.0.1 = range.1;
                } else {
                    merged.push((range, is_match));
                }
            }
            for ((start, end), _) in merged {
                if end > start {
                    out.push(text[start..end].to_owned());
                }
            }
        }
    }
}

fn split_piece_with_behavior(
    piece: &str,
    pattern: &SplitPattern,
    behavior: SplitBehavior,
    invert: bool,
    out: &mut Vec<String>,
) {
    if piece.is_empty() {
        return;
    }
    let parts = match pattern {
        SplitPattern::String(lit) => find_string_matches(piece, lit),
        SplitPattern::Regex(re) => re.find_matches(piece),
    };
    apply_split_behavior(piece, parts, behavior, invert, out);
}

fn split_digits_piece(piece: &str, individual_digits: bool, out: &mut Vec<String>) {
    if piece.is_empty() {
        return;
    }
    let mut start = 0usize;
    let mut cur_is_digit: Option<bool> = None;
    for (idx, ch) in piece.char_indices() {
        let is_d = is_unicode_number(ch);
        if is_d && individual_digits {
            if idx > start {
                out.push(piece[start..idx].to_owned());
            }
            let end = idx + ch.len_utf8();
            out.push(piece[idx..end].to_owned());
            start = end;
            cur_is_digit = None;
            continue;
        }
        match cur_is_digit {
            None => cur_is_digit = Some(is_d),
            Some(prev) if prev != is_d => {
                if idx > start {
                    out.push(piece[start..idx].to_owned());
                }
                start = idx;
                cur_is_digit = Some(is_d);
            }
            Some(_) => {}
        }
    }
    if start < piece.len() {
        out.push(piece[start..].to_owned());
    }
}

fn split_whitespace_regex(piece: &str, out: &mut Vec<String>) {
    let mut start: Option<(usize, bool)> = None;
    for (idx, ch) in piece.char_indices() {
        if ch.is_whitespace() {
            if let Some((s, _)) = start.take() {
                out.push(piece[s..idx].to_owned());
            }
            continue;
        }
        let is_w = is_added_word_char(ch);
        match start {
            None => start = Some((idx, is_w)),
            Some((s, prev_w)) if prev_w != is_w => {
                out.push(piece[s..idx].to_owned());
                start = Some((idx, is_w));
            }
            Some(_) => {}
        }
    }
    if let Some((s, _)) = start {
        out.push(piece[s..].to_owned());
    }
}

fn split_punctuation_piece(piece: &str, behavior: SplitBehavior, out: &mut Vec<String>) {
    if piece.is_empty() {
        return;
    }
    let mut parts = Vec::new();
    let mut text_start = 0usize;
    for (idx, ch) in piece.char_indices() {
        if is_unicode_punct(ch) {
            if idx > text_start {
                parts.push(((text_start, idx), false));
            }
            let end = idx + ch.len_utf8();
            parts.push(((idx, end), true));
            text_start = end;
        }
    }
    if text_start < piece.len() {
        parts.push(((text_start, piece.len()), false));
    }
    apply_split_behavior(piece, parts, behavior, false, out);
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

fn parse_normalizer(val: Option<&Value>) -> Result<Option<NormalizerStep>> {
    let Some(obj) = val.and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(ty) = obj.get("type").and_then(Value::as_str) else {
        return Ok(None);
    };
    match ty {
        "Lowercase" => Ok(Some(NormalizerStep::Lowercase)),
        "BertNormalizer" => Ok(Some(NormalizerStep::BertNormalizer {
            lowercase: obj
                .get("lowercase")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        })),
        "Precompiled" => {
            if let Some(b64) = obj.get("precompiled_charsmap").and_then(Value::as_str)
                && !b64.is_empty()
            {
                Ok(Some(NormalizerStep::Precompiled(
                    PrecompiledNormalizer::from_base64(b64)?,
                )))
            } else {
                Ok(None)
            }
        }
        "Replace" => {
            let content = obj
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if let Some(pat) = obj.get("pattern").and_then(Value::as_object) {
                if let Some(lit) = pat.get("String").and_then(Value::as_str) {
                    return Ok(Some(NormalizerStep::ReplaceString {
                        pattern: lit.to_owned(),
                        content,
                    }));
                }
                if let Some(re_str) = pat.get("Regex").and_then(Value::as_str) {
                    return Ok(Some(NormalizerStep::ReplaceRegex {
                        regex: TokenizerRegex::compile(re_str)?,
                        content,
                    }));
                }
            }
            Ok(None)
        }
        "Prepend" => {
            let prepend = obj
                .get("prepend")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if prepend.is_empty() {
                Ok(None)
            } else {
                Ok(Some(NormalizerStep::Prepend(prepend)))
            }
        }
        "Strip" => Ok(Some(NormalizerStep::Strip {
            strip_left: obj
                .get("strip_left")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            strip_right: obj
                .get("strip_right")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        })),
        "NFC" | "NFKC" => Ok(Some(NormalizerStep::Nfc)),
        "Sequence" => {
            let mut steps = Vec::new();
            if let Some(arr) = obj.get("normalizers").and_then(Value::as_array) {
                for child in arr {
                    if let Some(step) = parse_normalizer(Some(child))? {
                        steps.push(step);
                    }
                }
            }
            match steps.len() {
                0 => Ok(None),
                1 => Ok(steps.pop()),
                _ => Ok(Some(NormalizerStep::Sequence(steps))),
            }
        }
        _ => Ok(None),
    }
}

fn parse_split_behavior(val: Option<&str>) -> Result<SplitBehavior> {
    match val.unwrap_or("Isolated") {
        "Removed" => Ok(SplitBehavior::Removed),
        "Isolated" => Ok(SplitBehavior::Isolated),
        "MergedWithPrevious" => Ok(SplitBehavior::MergedWithPrevious),
        "MergedWithNext" => Ok(SplitBehavior::MergedWithNext),
        "Contiguous" => Ok(SplitBehavior::Contiguous),
        other => Err(Error::Config(format!(
            "unsupported Split pre-tokenizer behavior {other:?}"
        ))),
    }
}

fn parse_split_pattern(val: Option<&Value>) -> Result<SplitPattern> {
    let obj = val.and_then(Value::as_object).ok_or_else(|| {
        Error::Config("Split pre-tokenizer missing `pattern` object".into())
    })?;
    if let Some(lit) = obj.get("String").and_then(Value::as_str) {
        return Ok(SplitPattern::String(lit.to_owned()));
    }
    if let Some(re_str) = obj.get("Regex").and_then(Value::as_str) {
        return Ok(SplitPattern::Regex(TokenizerRegex::compile(re_str)?));
    }
    Err(Error::Config(
        "Split pre-tokenizer `pattern` must contain `String` or `Regex`".into(),
    ))
}

fn parse_pre_tokenizer(
    val: Option<&Value>,
    normalizer: Option<&NormalizerStep>,
    kind: TokenizerKind,
) -> Result<PreTokenizerStep> {
    if let Some(step) = parse_pre_tokenizer_step(val)? {
        return Ok(step);
    }
    match kind {
        TokenizerKind::ByteLevelBpe => {
            if normalizer.and_then(NormalizerStep::contains_metaspace_replace).is_some() {
                Ok(PreTokenizerStep::Identity)
            } else {
                Ok(PreTokenizerStep::ByteLevel {
                    add_prefix_space: false,
                    use_regex: true,
                    gpt2_regex: Some(TokenizerRegex::compile(GPT2_BYTE_LEVEL_REGEX)?),
                })
            }
        }
        TokenizerKind::Unigram => Ok(PreTokenizerStep::Metaspace {
            replacement: '▁',
            prepend_scheme: PrependScheme::Always,
            split: true,
        }),
        TokenizerKind::WordPiece => Ok(PreTokenizerStep::BertPreTokenizer),
        TokenizerKind::Whitespace => Ok(PreTokenizerStep::WhitespaceSplit),
    }
}

fn parse_pre_tokenizer_step(val: Option<&Value>) -> Result<Option<PreTokenizerStep>> {
    let Some(obj) = val.and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(ty) = obj.get("type").and_then(Value::as_str) else {
        return Ok(None);
    };
    match ty {
        "Split" => {
            let pattern = parse_split_pattern(obj.get("pattern"))?;
            let behavior = parse_split_behavior(obj.get("behavior").and_then(Value::as_str))?;
            let invert = obj.get("invert").and_then(Value::as_bool).unwrap_or(false);
            Ok(Some(PreTokenizerStep::Split {
                pattern,
                behavior,
                invert,
            }))
        }
        "ByteLevel" => {
            let add_prefix_space = obj
                .get("add_prefix_space")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let use_regex = obj
                .get("use_regex")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let gpt2_regex = if use_regex {
                Some(TokenizerRegex::compile(GPT2_BYTE_LEVEL_REGEX)?)
            } else {
                None
            };
            Ok(Some(PreTokenizerStep::ByteLevel {
                add_prefix_space,
                use_regex,
                gpt2_regex,
            }))
        }
        "Metaspace" => {
            let replacement = obj
                .get("replacement")
                .and_then(Value::as_str)
                .and_then(|s| s.chars().next())
                .unwrap_or('▁');
            let prepend_scheme = match obj.get("prepend_scheme").and_then(Value::as_str) {
                Some("always") => PrependScheme::Always,
                Some("first") => PrependScheme::First,
                Some("never") => PrependScheme::Never,
                _ => match obj.get("add_prefix_space").and_then(Value::as_bool) {
                    Some(true) | None => PrependScheme::Always,
                    Some(false) => PrependScheme::Never,
                },
            };
            let split = obj.get("split").and_then(Value::as_bool).unwrap_or(true);
            Ok(Some(PreTokenizerStep::Metaspace {
                replacement,
                prepend_scheme,
                split,
            }))
        }
        "Digits" => Ok(Some(PreTokenizerStep::Digits {
            individual_digits: obj
                .get("individual_digits")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        })),
        "Whitespace" => Ok(Some(PreTokenizerStep::Whitespace)),
        "WhitespaceSplit" => Ok(Some(PreTokenizerStep::WhitespaceSplit)),
        "BertPreTokenizer" => Ok(Some(PreTokenizerStep::BertPreTokenizer)),
        "Punctuation" => {
            let behavior = parse_split_behavior(obj.get("behavior").and_then(Value::as_str))?;
            Ok(Some(PreTokenizerStep::Punctuation { behavior }))
        }
        "Sequence" => {
            let Some(arr) = obj.get("pretokenizers").and_then(Value::as_array) else {
                return Ok(None);
            };
            let mut steps = Vec::with_capacity(arr.len());
            for child in arr {
                if let Some(step) = parse_pre_tokenizer_step(Some(child))? {
                    steps.push(step);
                }
            }
            match steps.len() {
                0 => Ok(None),
                1 => Ok(steps.pop()),
                _ => Ok(Some(PreTokenizerStep::Sequence(steps))),
            }
        }
        _ => Ok(None),
    }
}

fn infer_decoder_mode(
    decoder_val: Option<&Value>,
    pre_tokenizer: &PreTokenizerStep,
    normalizer: Option<&NormalizerStep>,
    kind: TokenizerKind,
) -> DecoderMode {
    if let Some(mode) = inspect_decoder(decoder_val) {
        return mode;
    }
    if pre_tokenizer.contains_byte_level() {
        return DecoderMode::ByteLevel;
    }
    if let Some((replacement, strip_leading_space)) = pre_tokenizer.find_metaspace() {
        return DecoderMode::Metaspace {
            replacement,
            strip_leading_space,
        };
    }
    if let Some((replacement, strip_leading_space)) =
        normalizer.and_then(NormalizerStep::contains_metaspace_replace)
    {
        return DecoderMode::Metaspace {
            replacement,
            strip_leading_space,
        };
    }
    if kind == TokenizerKind::Unigram {
        return DecoderMode::Metaspace {
            replacement: '▁',
            strip_leading_space: true,
        };
    }
    DecoderMode::Plain
}

fn inspect_decoder(val: Option<&Value>) -> Option<DecoderMode> {
    let obj = val?.as_object()?;
    match obj.get("type").and_then(Value::as_str)? {
        "ByteLevel" => Some(DecoderMode::ByteLevel),
        "Metaspace" => {
            let replacement = obj
                .get("replacement")
                .and_then(Value::as_str)
                .and_then(|s| s.chars().next())
                .unwrap_or('▁');
            let strip_leading_space = match obj.get("prepend_scheme").and_then(Value::as_str) {
                Some("never") => false,
                Some(_) => true,
                None => obj
                    .get("add_prefix_space")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
            };
            Some(DecoderMode::Metaspace {
                replacement,
                strip_leading_space,
            })
        }
        "Replace" => {
            let pat = obj
                .get("pattern")
                .and_then(|p| p.get("String"))
                .and_then(Value::as_str)?;
            let content = obj.get("content").and_then(Value::as_str)?;
            if content == " " {
                pat.chars().next().map(|replacement| DecoderMode::Metaspace {
                    replacement,
                    strip_leading_space: false,
                })
            } else {
                None
            }
        }
        "Sequence" => {
            let arr = obj.get("decoders").and_then(Value::as_array)?;
            let mut mode = None;
            let mut strip_first = false;
            for child in arr {
                if let Some(cobj) = child.as_object()
                    && cobj.get("type").and_then(Value::as_str) == Some("Strip")
                    && cobj
                        .get("content")
                        .and_then(Value::as_str)
                        .is_some_and(|s| s == " ")
                    && cobj.get("start").and_then(Value::as_u64).unwrap_or(0) > 0
                {
                    strip_first = true;
                }
                if let Some(m) = inspect_decoder(Some(child)) {
                    mode = Some(m);
                }
            }
            match mode {
                Some(DecoderMode::Metaspace {
                    replacement,
                    strip_leading_space,
                }) => Some(DecoderMode::Metaspace {
                    replacement,
                    strip_leading_space: strip_leading_space || strip_first,
                }),
                other => other,
            }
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
                if let Some(name) = first_special
                    && let Some(pair) = lookup_template_special(st_map, &name)
                {
                    if special.bos.is_none() {
                        special.bos = Some(pair);
                    }
                    special.add_bos_default = true;
                }
                if let Some(name) = last_special
                    && let Some(pair) = lookup_template_special(st_map, &name)
                {
                    if special.eos.is_none() {
                        special.eos = Some(pair);
                    }
                    special.add_eos_default = true;
                }
            }
        }
        Some("RobertaProcessing") => {
            if let Some(cls) = obj.get("cls").and_then(Value::as_array)
                && cls.len() == 2
                && let (Some(tok), Some(id)) = (cls[0].as_str(), cls[1].as_u64())
                && let Ok(id) = u32::try_from(id)
            {
                if special.bos.is_none() {
                    special.bos = Some((tok.to_owned(), id));
                }
                special.add_bos_default = true;
            }
            if let Some(sep) = obj.get("sep").and_then(Value::as_array)
                && sep.len() == 2
                && let (Some(tok), Some(id)) = (sep[0].as_str(), sep[1].as_u64())
                && let Ok(id) = u32::try_from(id)
            {
                if special.eos.is_none() {
                    special.eos = Some((tok.to_owned(), id));
                }
                special.add_eos_default = true;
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

    const QWEN2_PAT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const QWEN2_ALT_PAT: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const QWEN35_PAT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const MISTRAL3_TEKKEN_PAT: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    fn decode_byte_pieces(tok: &Tokenizer, pieces: &[String]) -> Vec<String> {
        pieces
            .iter()
            .map(|p| {
                let mut bytes = Vec::with_capacity(p.len());
                for ch in p.chars() {
                    if let Some(&b) = tok.byte_decoder.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                String::from_utf8(bytes).expect("valid UTF-8 pre-token")
            })
            .collect()
    }

    fn build_qwen_style_tokenizer(pattern: &str, with_nfc: bool) -> Tokenizer {
        let (byte_enc, _) = build_gpt2_byte_tables();
        let mut vocab = serde_json::Map::new();
        // Add all 256 single-byte GPT-2 unicode tokens at ids 0..256.
        for b in 0u16..256 {
            vocab.insert(byte_enc[b as usize].to_string(), json!(b));
        }
        // Add representative merged tokens for cr-421 parity checks.
        let extras = [
            (256, "don"),
            (257, "'t"),
            (258, "1920"),
            (259, "\"Hello"),
            (260, "Hello"),
            (261, ".get"),
            (262, "get"),
            (263, "obj"),
            (264, "16"),
            (265, "'ll"),
            (266, "'ve"),
            (267, "Ġworld"),
            (268, "user"),
            (269, "assistant"),
            (271, "ĠĠ"),
            (273, "ĠHello"),
            (274, "café"),
        ];
        for (id, tok) in extras {
            vocab.insert(tok.to_owned(), json!(id));
        }
        // Minimal merges enabling multi-char tokens ONLY when chars live in the SAME pre-token!
        let merges = json!([
            ["d", "o"],
            ["do", "n"],
            ["'", "t"],
            ["'", "l"],
            ["'l", "l"],
            ["'", "v"],
            ["'v", "e"],
            ["1", "9"],
            ["19", "2"],
            ["192", "0"],
            ["1", "6"],
            ["H", "e"],
            ["He", "l"],
            ["Hel", "l"],
            ["Hell", "o"],
            ["\"", "Hello"],
            ["Ġ", "Hello"],
            ["g", "e"],
            ["ge", "t"],
            [".", "get"],
            ["o", "b"],
            ["ob", "j"],
            ["Ġ", "w"],
            ["Ġw", "o"],
            ["Ġwo", "r"],
            ["Ġwor", "l"],
            ["Ġworl", "d"],
            ["u", "s"],
            ["us", "e"],
            ["use", "r"],
            ["Ġ", "Ġ"]
        ]);
        // Also populate intermediate merge strings in vocab so BPE never drops them.
        let mut next_id = 300u32;
        for pair in merges.as_array().unwrap() {
            let merged = format!(
                "{}{}",
                pair[0].as_str().unwrap(),
                pair[1].as_str().unwrap()
            );
            if !vocab.contains_key(&merged) {
                vocab.insert(merged, json!(next_id));
                next_id += 1;
            }
        }
        let doc = json!({
            "version": "1.0",
            "normalizer": if with_nfc { json!({ "type": "NFC" }) } else { Value::Null },
            "added_tokens": [
                { "id": 151643, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 151644, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 151645, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 151652, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 151653, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 151655, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 151660, "content": "<__media__>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false }
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": pattern },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "decoder": { "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": merges
            }
        });
        Tokenizer::from_json_value(&doc).unwrap()
    }

    #[test]
    fn qwen_split_pretokenizer_matches_hf_contractions_digits_punct_whitespace_cjk_emoji() {
        for pat in [QWEN2_PAT, QWEN2_ALT_PAT] {
            let tok = build_qwen_style_tokenizer(pat, true);

            // cr-421 exact regression cases: `1920s`, `16:9`, `"Hello`, `obj.get`.
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("1920s")),
                vec!["1", "9", "2", "0", "s"]
            );
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("16:9")),
                vec!["1", "6", ":", "9"]
            );
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("\"Hello")),
                vec!["\"Hello"]
            );
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("obj.get")),
                vec!["obj", ".get"]
            );

            // Contractions (case-insensitive) + leftmost alternation (`'something` -> `'s` + `omething`).
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("don't I'll we've THEY'RE IT'S I'D I'M")),
                vec!["don", "'t", " I", "'ll", " we", "'ve", " THEY", "'RE", " IT", "'S", " I", "'D", " I", "'M"]
            );
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("'something 'abc")),
                vec!["'s", "omething", " '", "abc"]
            );

            // Multi-line whitespace & negative lookahead `\s+(?!\S)`.
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("   hello")),
                vec!["  ", " hello"]
            );
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("hello   \n  world   ")),
                vec!["hello", "   \n", " ", " world", "   "]
            );
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("   123")),
                vec!["  ", " ", "1", "2", "3"]
            );
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("  123")),
                vec![" ", " ", "1", "2", "3"]
            );
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize(" 123")),
                vec![" ", "1", "2", "3"]
            );
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("hello!\n\n")),
                vec!["hello", "!\n\n"]
            );
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("hello!  \n")),
                vec!["hello", "!", "  \n"]
            );
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("\t!!")),
                vec!["\t", "!!"]
            );

            // CJK, emoji, and NFC normalization (`cafe\u{0301}` -> `café`).
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("日本語テスト 🌸✨ 2026")),
                vec!["日本語テスト", " 🌸✨", " ", "2", "0", "2", "6"]
            );
            assert_eq!(
                decode_byte_pieces(&tok, &tok.pre_tokenize("cafe\u{0301}")),
                vec!["café"]
            );

            // End-to-end token IDs & chat template special tokens stay atomic.
            let chat = "<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|vision_end|>\"Hello obj.get 1920s<|im_end|>\n";
            let ids = tok.encode(chat);
            assert_eq!(ids[0], 151644); // <|im_start|>
            assert_eq!(ids[1], 268); // user
            assert_eq!(ids[2], u32::from(b'\n')); // \n -> single byte
            assert_eq!(&ids[3..7], &[151652, 151655, 151655, 151653]);
            // `"Hello` merges into single token 259 (NOT `"` + `Hello`!), and `.get` merges into 261!
            assert!(ids.contains(&259), "expected `\"Hello` token 259 in {ids:?}");
            assert!(ids.contains(&261), "expected `.get` token 261 in {ids:?}");
            // `1920` MUST NOT merge into 258 because `\p{N}` splits each digit!
            assert!(!ids.contains(&258), "`1920` must NOT merge under Qwen \\p{{N}}: {ids:?}");
            assert_eq!(tok.decode(&ids, true), "user\n\"Hello obj.get 1920s\n");
            assert_eq!(tok.decode(&ids, false), chat);

            // `<__media__>` non-special added token with `normalized: false`.
            let media_ids = tok.encode("Picture 1: <__media__>don't");
            assert!(media_ids.contains(&151660));
            assert!(media_ids.contains(&256)); // don
            assert!(media_ids.contains(&257)); // 't
        }

        // Red/green check (cr-421): without the `Split` step (GPT-2 ByteLevel `use_regex=true`),
        // `1920s`, `"Hello`, and `obj.get` produce DIFFERENT token IDs from Qwen!
        let qwen_tok = build_qwen_style_tokenizer(QWEN2_PAT, false);
        let gpt2_only_json = json!({
            "version": "1.0",
            "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "use_regex": true },
            "model": {
                "type": "BPE",
                "vocab": &*qwen_tok.vocab,
                "merges": [
                    ["1", "9"], ["19", "2"], ["192", "0"],
                    ["H", "e"], ["He", "l"], ["Hel", "l"], ["Hell", "o"], ["\"", "Hello"],
                    ["g", "e"], ["ge", "t"], [".", "get"],
                    ["o", "b"], ["ob", "j"]
                ]
            }
        });
        let gpt2_tok = Tokenizer::from_json_value(&gpt2_only_json).unwrap();
        assert_ne!(qwen_tok.encode("1920s"), gpt2_tok.encode("1920s"));
        assert_ne!(qwen_tok.encode("\"Hello"), gpt2_tok.encode("\"Hello"));
        assert_ne!(qwen_tok.encode("obj.get"), gpt2_tok.encode("obj.get"));
    }

    #[test]
    fn qwen35_qwen4_combining_marks_stay_attached_to_letters() {
        let q35 = build_qwen_style_tokenizer(QWEN35_PAT, false);
        let q2 = build_qwen_style_tokenizer(QWEN2_PAT, false);
        // Combining diacritic `\u{0308}\u{0323}` (`\p{M}`) remains inside `[\p{L}\p{M}]+` for Qwen3.5/4,
        // whereas Qwen2's `\p{L}+` splits before `\p{M}`.
        let input = "a\u{0308}\u{0323}b";
        assert_eq!(
            decode_byte_pieces(&q35, &q35.pre_tokenize(input)),
            vec!["a\u{0308}\u{0323}b"]
        );
        assert_eq!(
            decode_byte_pieces(&q2, &q2.pre_tokenize(input)),
            vec!["a", "\u{0308}\u{0323}", "b"]
        );
    }

    #[test]
    fn mistral3_tekken_split_pretokenizer_matches_hf_camelcase_digits_slash_and_specials() {
        let (byte_enc, _) = build_gpt2_byte_tables();
        let mut vocab = serde_json::Map::new();
        for b in 0u16..256 {
            vocab.insert(byte_enc[b as usize].to_string(), json!(b));
        }
        let doc = json!({
            "version": "1.0",
            "added_tokens": [
                { "id": 1, "content": "<s>", "special": true },
                { "id": 2, "content": "</s>", "special": true },
                { "id": 3, "content": "[INST]", "special": true },
                { "id": 4, "content": "[/INST]", "special": true },
                { "id": 17, "content": "[SYSTEM_PROMPT]", "special": true },
                { "id": 18, "content": "[/SYSTEM_PROMPT]", "special": true }
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": MISTRAL3_TEKKEN_PAT },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "decoder": { "type": "ByteLevel" },
            "model": { "type": "BPE", "vocab": vocab, "merges": [] }
        });
        let tok = Tokenizer::from_json_value(&doc).unwrap();

        // CamelCase splitting, ALL-CAPS, single digits, `/` tail, CJK `Lo`.
        assert_eq!(
            decode_byte_pieces(&tok, &tok.pre_tokenize("HelloWorld fooBar NASA 2026")),
            vec!["Hello", "World", " foo", "Bar", " NASA", " ", "2", "0", "2", "6"]
        );
        assert_eq!(
            decode_byte_pieces(&tok, &tok.pre_tokenize("getHTTPResponse")),
            vec!["get", "HTTPResponse"]
        );
        assert_eq!(
            decode_byte_pieces(&tok, &tok.pre_tokenize("foo///bar\n日本語テスト")),
            vec!["foo", "///", "bar", "\n", "日本語テスト"]
        );
        assert_eq!(
            decode_byte_pieces(&tok, &tok.pre_tokenize("don't 16:9 \"Hello obj.get")),
            vec!["don", "'t", " ", "1", "6", ":", "9", " \"", "Hello", " obj", ".get"]
        );

        // FLUX.2 [dev] Mistral3 prompt template special tokens stay atomic.
        let prompt = "[SYSTEM_PROMPT]Describe[/SYSTEM_PROMPT][INST]a cat[/INST]";
        let ids = tok.encode(prompt);
        assert_eq!(ids[0], 17);
        assert!(ids.contains(&18));
        assert!(ids.contains(&3));
        assert_eq!(*ids.last().unwrap(), 4);
        assert_eq!(tok.decode(&ids, false), prompt);
        assert_eq!(tok.decode(&ids, true), "Describea cat");
    }

    #[test]
    fn gemma4_normalizer_split_digits_byte_fallback_and_roundtrip() {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<pad>".into(), json!(0));
        vocab.insert("<eos>".into(), json!(1));
        vocab.insert("<bos>".into(), json!(2));
        vocab.insert("<unk>".into(), json!(3));
        for b in 0u8..=255 {
            vocab.insert(format!("<0x{b:02X}>"), json!(4 + u32::from(b)));
        }
        let words = [
            (300, "▁"),
            (301, "a"),
            (302, "c"),
            (303, "t"),
            (304, "▁cat"),
            (305, "2"),
            (306, "0"),
            (307, "6"),
            (308, "20"),
            (309, "▁a"),
            (310, "▁c"),
            (311, "▁ca"),
            (312, "\n"),
        ];
        for (id, w) in words {
            vocab.insert(w.into(), json!(id));
        }

        let doc = json!({
            "version": "1.0",
            "added_tokens": [
                { "id": 0, "content": "<pad>", "special": true },
                { "id": 1, "content": "<eos>", "special": true },
                { "id": 2, "content": "<bos>", "special": true },
                { "id": 3, "content": "<unk>", "special": true },
                { "id": 500, "content": "<|channel>", "special": false, "normalized": false },
                { "id": 501, "content": "<channel|>", "special": false, "normalized": false }
            ],
            "normalizer": {
                "type": "Replace",
                "pattern": { "String": " " },
                "content": "▁"
            },
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": r"\r\n|\r|\n" },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "Split",
                        "pattern": { "String": "▁" },
                        "behavior": "MergedWithNext",
                        "invert": false
                    },
                    {
                        "type": "Digits",
                        "individual_digits": true
                    }
                ]
            },
            "decoder": {
                "type": "Replace",
                "pattern": { "String": "▁" },
                "content": " "
            },
            "model": {
                "type": "BPE",
                "byte_fallback": true,
                "unk_token": "<unk>",
                "vocab": vocab,
                "merges": [["▁", "a"], ["▁", "c"], ["▁c", "a"], ["▁ca", "t"], ["2", "0"]]
            }
        });
        let tok = Tokenizer::from_json_value(&doc).unwrap();
        assert_eq!(
            tok.pre_tokenize(" a cat 2026\n"),
            vec!["▁a", "▁cat", "▁", "2", "0", "2", "6", "\n"]
        );
        let ids = tok.encode("<|channel> a cat 2026🌸<channel|>");
        // `20` MUST NOT merge because `Digits { individual_digits: true }` isolated each digit!
        assert!(!ids.contains(&308));
        assert_eq!(ids[0], 500);
        assert_eq!(*ids.last().unwrap(), 501);
        // Round-trip preserves leading space (no `Strip` in Gemma decoder!) and UTF-8 emoji bytes.
        assert_eq!(tok.decode(&ids, true), "<|channel> a cat 2026🌸<channel|>");
    }

    #[test]
    fn split_pretokenizer_all_five_behaviors_and_invert_match_hf_tokenizers() {
        let run = |behavior: &str, invert: bool, pattern: Value, text: &str| -> Vec<String> {
            let doc = json!({
                "version": "1.0",
                "pre_tokenizer": {
                    "type": "Split",
                    "pattern": pattern,
                    "behavior": behavior,
                    "invert": invert
                },
                "model": { "type": "BPE", "vocab": { "a": 0 }, "merges": [] }
            });
            Tokenizer::from_json_value(&doc).unwrap().pre_tokenize(text)
        };

        // Canonical HF `tokenizers` test vector: `"the-final--countdown"` with `String("-")`.
        let s = "the-final--countdown";
        let dash = json!({ "String": "-" });
        assert_eq!(run("Removed", false, dash.clone(), s), vec!["the", "final", "countdown"]);
        assert_eq!(run("Isolated", false, dash.clone(), s), vec!["the", "-", "final", "-", "-", "countdown"]);
        assert_eq!(run("MergedWithPrevious", false, dash.clone(), s), vec!["the-", "final-", "-", "countdown"]);
        assert_eq!(run("MergedWithNext", false, dash.clone(), s), vec!["the", "-final", "-", "-countdown"]);
        assert_eq!(run("Contiguous", false, dash.clone(), s), vec!["the", "-", "final", "--", "countdown"]);

        // With `invert: true`: matches and gaps swap roles!
        assert_eq!(run("Removed", true, dash.clone(), s), vec!["-", "-", "-"]);
        assert_eq!(run("Isolated", true, dash.clone(), s), vec!["the", "-", "final", "-", "-", "countdown"]);
        assert_eq!(run("MergedWithPrevious", true, dash.clone(), s), vec!["the", "-final", "-", "-countdown"]);
        assert_eq!(run("MergedWithNext", true, dash.clone(), s), vec!["the-", "final-", "-", "countdown"]);
        assert_eq!(run("Contiguous", true, dash, s), vec!["the", "-", "final", "--", "countdown"]);

        // Regex + `invert: true` + `Removed` keeps ONLY the regex matches (HF word/token extractor idiom).
        let word_re = json!({ "Regex": r"\p{L}+|\p{N}" });
        assert_eq!(
            run("Removed", true, word_re, "foo, 42! bar"),
            vec!["foo", "4", "2", "bar"]
        );
    }

    #[test]
    fn added_tokens_lstrip_rstrip_single_word_and_normalized_flags() {
        let doc = json!({
            "version": "1.0",
            "normalizer": { "type": "Lowercase" },
            "added_tokens": [
                { "id": 100, "content": "<TAG>", "single_word": false, "lstrip": true, "rstrip": true, "normalized": false, "special": true },
                { "id": 101, "content": "cat", "single_word": true, "lstrip": false, "rstrip": false, "normalized": true, "special": false },
                { "id": 102, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 103, "content": "<|im_", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
            ],
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "model": {
                "type": "BPE",
                "vocab": {
                    "a": 1, "b": 2, "c": 3, "t": 4, "s": 5, "h": 6, "i": 7,
                    "hi": 10, "cats": 11, "<": 20, "|": 21, "im": 22, "_": 23, "start": 24, ">": 25
                },
                "merges": [["h", "i"], ["c", "a"], ["ca", "t"], ["cat", "s"]]
            }
        });
        let tok = Tokenizer::from_json_value(&doc).unwrap();

        // `lstrip` + `rstrip` swallow surrounding whitespace around `<TAG>` (matched raw before Lowercase!).
        assert_eq!(tok.encode("HI   <TAG>   HI"), vec![10, 100, 10]);

        // `single_word: true` + `normalized: true`: `"CAT"` (lowercased to `"cat"`) matches 101,
        // while `"CATS"` does NOT match 101 because `'s'` is a word char!
        assert_eq!(tok.encode("CAT"), vec![101]);
        assert_eq!(tok.encode("CATS"), vec![11]);

        // Longest-match priority: `<|im_start|>` (102) beats prefix `<|im_` (103).
        assert_eq!(tok.encode("<|im_start|>"), vec![102]);

        // `encode_with_special_parsing(..., false)` bypasses added tokens.
        assert_ne!(tok.encode_with_special_parsing("<TAG>", false), vec![100]);
    }

    #[test]
    fn from_gguf_metadata_splits_control_user_defined_and_bracketed_special_tokens_before_bpe() {
        let (byte_enc, _) = build_gpt2_byte_tables();
        let mut tokens: Vec<String> = (0..256).map(|b| byte_enc[b].to_string()).collect();
        let mut merges: Vec<String> = Vec::new();
        let mut add_merge = |a: &str, b: &str| -> u32 {
            merges.push(format!("{a} {b}"));
            let id = tokens.len() as u32;
            tokens.push(format!("{a}{b}"));
            id
        };
        // Normal BPE tokens for "user", "Hi", "assistant", and sub-pieces of "<|im_start|>"
        // to prove BPE would split `<|im_start|>` if it were NOT registered atomically!
        add_merge("u", "s");
        add_merge("us", "e");
        let user_id = add_merge("use", "r");
        let hi_id = add_merge("H", "i");
        add_merge("a", "s");
        add_merge("as", "s");
        add_merge("ass", "i");
        add_merge("assi", "s");
        add_merge("assis", "t");
        add_merge("assist", "a");
        add_merge("assista", "n");
        let assistant_id = add_merge("assistan", "t");
        add_merge("i", "m");
        add_merge("s", "t");
        add_merge("st", "a");
        add_merge("sta", "r");
        add_merge("star", "t");

        let nl_id = tokens
            .iter()
            .position(|t| t == &byte_enc[b'\n' as usize].to_string())
            .unwrap() as u32;

        let base_len = tokens.len();
        let im_start_id = tokens.len() as u32;
        tokens.push("<|im_start|>".to_owned());
        let im_end_id = tokens.len() as u32;
        tokens.push("<|im_end|>".to_owned());
        let eot_id = tokens.len() as u32;
        tokens.push("<|endoftext|>".to_owned());
        let vis_start_id = tokens.len() as u32;
        tokens.push("<|vision_start|>".to_owned());
        let vis_end_id = tokens.len() as u32;
        tokens.push("<|vision_end|>".to_owned());
        let custom_box_id = tokens.len() as u32;
        tokens.push("<|box_start|>".to_owned());
        let user_def_id = tokens.len() as u32;
        tokens.push("<think>".to_owned());

        let chat = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
        let expected_chat = vec![
            im_start_id,
            user_id,
            nl_id,
            hi_id,
            im_end_id,
            nl_id,
            im_start_id,
            assistant_id,
            nl_id,
        ];

        // 1. Standard GGUF with `token_type` (`3 = CONTROL`, `4 = USER_DEFINED`).
        let mut tt_explicit = vec![1i32; base_len];
        tt_explicit.extend([3, 3, 3, 3, 3, 3, 4]);
        let tok_explicit = Tokenizer::from_gguf_metadata(&GgufTokenizerMetadata {
            model: "gpt2".to_owned(),
            pre: Some("qwen2".to_owned()),
            tokens: tokens.clone(),
            merges: merges.clone(),
            token_types: tt_explicit,
            eos_token_id: Some(im_end_id),
            ..GgufTokenizerMetadata::default()
        })
        .unwrap();
        assert_eq!(tok_explicit.encode(chat), expected_chat);
        assert_eq!(
            tok_explicit.encode("<|vision_start|><|box_start|><think><|vision_end|><|endoftext|>"),
            vec![vis_start_id, custom_box_id, user_def_id, vis_end_id, eot_id]
        );
        // `USER_DEFINED` (`<think>`) remains visible when `skip_special_tokens == true`, while `CONTROL` is stripped.
        assert_eq!(
            tok_explicit.decode(&[im_start_id, user_def_id, hi_id, im_end_id], true),
            "<think>Hi"
        );

        // 2. Minimal GGUF omitting `tokenizer.ggml.token_type` completely (`token_types = []`).
        let tok_no_types = Tokenizer::from_gguf_metadata(&GgufTokenizerMetadata {
            model: "gpt2".to_owned(),
            pre: Some("qwen2".to_owned()),
            tokens: tokens.clone(),
            merges: merges.clone(),
            token_types: Vec::new(),
            eos_token_id: Some(im_end_id),
            ..GgufTokenizerMetadata::default()
        })
        .unwrap();
        assert_eq!(tok_no_types.encode(chat), expected_chat);
        assert_eq!(
            tok_no_types.encode("<|vision_start|><|box_start|><|vision_end|>"),
            vec![vis_start_id, custom_box_id, vis_end_id]
        );

        // 3. Defective GGUF where `token_type` marks `<|...|>` entries as `1` (NORMAL).
        let tok_all_normal = Tokenizer::from_gguf_metadata(&GgufTokenizerMetadata {
            model: "gpt2".to_owned(),
            pre: Some("qwen2".to_owned()),
            tokens,
            merges,
            token_types: vec![1i32; base_len + 7],
            eos_token_id: Some(im_end_id),
            ..GgufTokenizerMetadata::default()
        })
        .unwrap();
        assert_eq!(tok_all_normal.encode(chat), expected_chat);
    }

    #[test]
    fn decode_token_bytes_and_decode_bytes_preserve_split_utf8_and_hex_fallback() {
        let ((enc, _), rocket) = (build_gpt2_byte_tables(), "🚀".as_bytes());
        let sym = |bs: &[u8]| bs.iter().map(|&b| enc[b as usize]).collect::<String>();
        let tok = Tokenizer::from_json_value(&serde_json::json!({"added_tokens":[{"id":0,"content":"<|im_end|>","special":true}],"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"<|im_end|>":0,sym(&rocket[..2]):1,sym(&rocket[2..]):2},"merges":[]}})).unwrap();
        assert_eq!((tok.decode_token_bytes(1).as_deref(), tok.decode_token_bytes(2).as_deref(), tok.decode_bytes(&[1, 2, 0], true), tok.decode_bytes(&[1, 2, 0], false), tok.is_special_token(0), tok.is_special_token(1)), (Some(&rocket[..2]), Some(&rocket[2..]), rocket.to_vec(), [rocket, b"<|im_end|>"].concat(), true, false));
        let spm = Tokenizer::from_gguf_metadata(&GgufTokenizerMetadata { model: "gemma4".into(), tokens: vec!["<eos>".into(), "▁hi".into(), "<0xC3>".into(), "<0xA9>".into()], token_types: vec![3, 1, 6, 6], eos_token_id: Some(0), add_space_prefix: Some(true), ..GgufTokenizerMetadata::default() }).unwrap();
        assert_eq!((spm.decode_token_bytes(1).as_deref(), spm.decode_token_bytes(2).as_deref(), spm.decode_token_bytes(3).as_deref(), spm.decode_bytes(&[1, 2, 3, 0], true)), (Some(b" hi".as_slice()), Some(&[0xC3][..]), Some(&[0xA9][..]), "hié".as_bytes().to_vec()));
    }

    #[test]
    fn hf_tokenizer_json_and_tokenizer_config_wire_chat_template_and_specials() {
        let tok_json = serde_json::json!({
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "special": true},
                {"id": 1, "content": "<|im_start|>", "special": true},
                {"id": 2, "content": "<|im_end|>", "special": true}
            ],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {
                    "<|endoftext|>": 0,
                    "<|im_start|>": 1,
                    "<|im_end|>": 2,
                    "hi": 3
                },
                "merges": []
            }
        });
        let cfg_json = serde_json::json!({
            "bos_token": null,
            "eos_token": {"content": "<|im_end|>"},
            "pad_token": "<|endoftext|>",
            "chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        });
        let tok = Tokenizer::from_hf_tokenizer_json(&serde_json::to_vec(&tok_json).unwrap())
            .unwrap()
            .with_hf_tokenizer_config_json(&serde_json::to_vec(&cfg_json).unwrap())
            .unwrap();
        assert_eq!(tok.special_tokens().eos, Some(("<|im_end|>".to_owned(), 2)));
        assert_eq!(
            tok.special_tokens().pad,
            Some(("<|endoftext|>".to_owned(), 0))
        );
        assert!(tok.chat_template().unwrap().contains("<|im_start|>"));
        assert!(tok.is_special_token(2));
    }
}
