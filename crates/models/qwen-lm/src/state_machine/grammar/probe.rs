//! The fixed JSON qualification workload. User schemas go through
//! GrammarState::from_json_schema with their own full tokenizer environment.
use std::sync::Arc;

use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenizerEnv};
use serde_json::{Value, json};

use super::{GrammarState, StateResult, grammar_error};
use crate::QwenTokenizer;

struct ProbeTokenizer {
    trie: TokTrie,
    model: Option<QwenTokenizer>,
}

impl TokenizerEnv for ProbeTokenizer {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        if let Some(tok) = &self.model
            && let Ok(text) = std::str::from_utf8(bytes)
        {
            return tok.inner().encode_with_special_parsing(text, false);
        }
        // The synthetic tokenizer's vocabulary is prefix-free.
        self.trie.greedy_tokenize(bytes)
    }
}

impl GrammarState {
    /// Build the benchmark's compact JSON Schema. A checkpoint must provide its
    /// tokenizer and EOS. Only synthetic models use the small fixture vocabulary.
    pub fn json_probe(
        tokenizer: Option<&QwenTokenizer>,
        vocab_size: usize,
        eos_id: u32,
    ) -> StateResult<Self> {
        let size = u32::try_from(vocab_size).map_err(grammar_error)?;
        if eos_id >= size {
            return Err(grammar_error("invalid probe EOS"));
        }
        let mut words = vec![Vec::new(); vocab_size];
        if let Some(tok) = tokenizer {
            // Only ASCII tokens can occur in this schema. Exclude partial UTF-8,
            // padding, control tokens and pieces outside the schema alphabet.
            for (id, word) in words.iter_mut().enumerate() {
                let piece = tok.decode(&[id as u32], true);
                if piece.bytes().all(|b| br#"{}"ab:,12truefals"#.contains(&b)) {
                    *word = piece.into_bytes();
                }
            }
        } else {
            if vocab_size < 20 || (10..20).contains(&eos_id) {
                return Err(grammar_error("invalid synthetic JSON vocabulary"));
            }
            for (word, text) in words[10..20].iter_mut().zip([
                "{", "\"a\"", ":", "1", "2", ",", "\"b\"", "true", "false", "}",
            ]) {
                *word = text.as_bytes().to_vec();
            }
        }
        words[eos_id as usize] = b"\xff<eos>".to_vec();
        let trie = TokTrie::from(&TokRxInfo::new(size, eos_id), &words);
        let env: TokEnv = Arc::new(ProbeTokenizer {
            trie,
            model: tokenizer.cloned(),
        });
        for a in [1, 2] {
            for b in [true, false] {
                let text = format!(r#"{{"a":{a},"b":{b}}}"#);
                let ids = env.tokenize(&text);
                if ids.iter().any(|&id| id >= size)
                    || env.tok_trie().decode(&ids) != text.as_bytes()
                {
                    return Err(grammar_error(
                        "model tokenizer cannot round-trip JSON probe",
                    ));
                }
            }
        }
        Self::from_json_schema(
            &env,
            json!({
                "type": "object",
                "properties": {"a": {"enum": [1, 2]}, "b": {"type": "boolean"}},
                "required": ["a", "b"],
                "additionalProperties": false,
                "x-guidance": {"whitespace_flexible": false}
            }),
        )
    }

    /// Validate the emitted sequence independently of matcher progress. Return
    /// the decoded text only on a complete probe terminated by exactly one EOS.
    pub fn checked_probe_text(&self, tokens: &[u32]) -> Option<String> {
        let (&eos, body) = tokens.split_last()?;
        if !self.is_eos_token(eos)
            || body
                .iter()
                .any(|&t| self.is_eos_token(t) || t as usize >= self.vocab_size)
        {
            return None;
        }
        let env = self.matcher.tok_env().ok()?;
        let text = String::from_utf8(env.tok_trie().decode(body)).ok()?;
        let value: Value = serde_json::from_str(&text).ok()?;
        (value.as_object()?.len() == 2
            && matches!(value["a"].as_u64(), Some(1 | 2))
            && value["b"].is_boolean())
        .then_some(text)
    }
}
