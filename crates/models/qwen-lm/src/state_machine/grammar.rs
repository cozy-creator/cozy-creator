//! Host-synchronous constrained decoding. The matcher sees completion tokens only.
mod probe;
#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;

use llguidance::{
    CancellationHandle, Matcher, ParserFactory, api::TopLevelGrammar,
    toktrie::{TokEnv, TokRxInfo, TokTrie, TokenizerEnv},
};
use serde_json::Value;

use super::{StateMachineError, StateResult, TokenMask};
use crate::QwenTokenizer;

pub(crate) struct QwenTokEnv { trie: TokTrie, tokenizer: QwenTokenizer }

impl QwenTokEnv {
    pub(crate) fn from_tokenizer(tokenizer: &QwenTokenizer, vocab_size: Option<usize>) -> StateResult<Self> {
        let inner = tokenizer.inner();
        let max_eos = tokenizer.eos_token_ids().iter().copied().max().map_or(0, |id| id as usize + 1);
        let eff_vocab = vocab_size.unwrap_or_else(|| inner.vocab_size().max(max_eos)).max(1);
        let size = u32::try_from(eff_vocab).map_err(grammar_error)?;
        let eos_ids: Vec<u32> = tokenizer.eos_token_ids().iter().copied().filter(|&id| id < size).collect();
        if eos_ids.is_empty() { return Err(grammar_error("QwenTokEnv requires an in-vocabulary EOS/EOT token")); }
        let mut words = vec![Vec::new(); eff_vocab];
        for (id, slot) in words.iter_mut().enumerate() {
            let id_u32 = id as u32;
            if eos_ids.contains(&id_u32) || inner.is_special_token(id_u32) {
                let lbl = inner.id_to_token(id_u32).unwrap_or("");
                *slot = [ &[TokTrie::SPECIAL_TOKEN_MARKER][..], if lbl.is_empty() { b"<special>" } else { lbl.as_bytes() } ].concat();
            } else if let Some(b) = inner.decode_token_bytes(id_u32) && !b.is_empty() && b[0] != TokTrie::SPECIAL_TOKEN_MARKER {
                *slot = b;
            }
        }
        let mut info = TokRxInfo::new(size, eos_ids[0]);
        info.tok_end_of_turn = eos_ids.get(1).copied();
        let mut trie = TokTrie::from(&info, &words);
        if eos_ids.len() > 1 { trie = trie.with_eos_tokens(&eos_ids); }
        Ok(Self { trie, tokenizer: tokenizer.clone() })
    }
}

impl TokenizerEnv for QwenTokEnv {
    fn tok_trie(&self) -> &TokTrie { &self.trie }
    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        if bytes.is_empty() { return Vec::new(); }
        if let Ok(text) = std::str::from_utf8(bytes) {
            let ids = self.tokenizer.inner().encode_with_special_parsing(text, false);
            if ids.iter().all(|&id| (id as usize) < self.trie.vocab_size()) && self.trie.decode(&ids) == bytes { return ids; }
        }
        self.trie.greedy_tokenize(bytes)
    }
}

/// A clone has the same grammar cursor and independent cancellation state.
#[derive(Clone)]
pub struct GrammarState {
    matcher: Matcher,
    vocab_size: usize,
    eos: Vec<u32>,
    committed: usize,
    // llguidance may stop at the last byte. The sampler must still emit the EOS row.
    emitted_eos: bool,
}

impl fmt::Debug for GrammarState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrammarState")
            .field("committed", &self.committed)
            .field("emitted_eos", &self.emitted_eos)
            .field("stop_reason", &self.matcher.stop_reason())
            .finish()
    }
}

fn grammar_error(err: impl fmt::Display) -> StateMachineError {
    StateMachineError::Grammar(err.to_string())
}

impl GrammarState {
    pub fn tok_env(tokenizer: &QwenTokenizer, vocab_size: Option<usize>) -> StateResult<TokEnv> { Ok(Arc::new(QwenTokEnv::from_tokenizer(tokenizer, vocab_size)?)) }
    pub fn from_tokenizer_json_schema(env: &TokEnv, schema: &Value) -> StateResult<Self> {
        if !schema.is_object() { return Err(grammar_error("JSON schema must be a JSON object")); }
        Self::from_json_schema(env, schema.clone())
    }
    pub fn validate_json_value(value: &Value, schema: &Value) -> std::result::Result<(), String> {
        if !schema.is_object() { return Err("invalid JSON schema at `$`: expected object".into()); }
        validate_json_node(value, schema, schema, "$", 0)
    }

    /// Compile a JSON Schema over the model's exact token byte trie.
    /// Canonical tokenizer environments also support fast-forward splices.
    pub fn from_json_schema(env: &TokEnv, schema: Value) -> StateResult<Self> {
        let trie = env.tok_trie();
        let eos = trie.eos_tokens().to_vec();
        if eos.is_empty() || eos.iter().any(|&id| id as usize >= trie.vocab_size()) {
            return Err(grammar_error("grammar requires an in-vocabulary EOS"));
        }
        let factory = ParserFactory::new(env, Default::default(), &[]).map_err(grammar_error)?;
        let parser = factory.create_parser(TopLevelGrammar::from_json_schema(schema));
        let matcher = Matcher::new(parser).into_cancellable();
        if let Some(err) = matcher.get_error() {
            return Err(grammar_error(err));
        }
        Ok(Self {
            matcher,
            vocab_size: trie.vocab_size(),
            eos,
            committed: 0,
            emitted_eos: false,
        })
    }

    pub fn cancellation_handle(&self) -> CancellationHandle {
        self.matcher
            .cancellation_handle()
            .expect("cancellable matcher")
    }

    pub fn committed_len(&self) -> usize {
        self.committed
    }

    pub fn is_stopped(&self) -> bool {
        self.emitted_eos
    }

    pub fn eos_token(&self) -> u32 {
        self.eos[0]
    }

    pub fn is_eos_token(&self, token: u32) -> bool {
        self.eos.contains(&token)
    }

    fn operation_error(&self, err: impl fmt::Display) -> StateMachineError {
        if self.matcher.is_cancelled() {
            StateMachineError::GrammarCancelled
        } else {
            grammar_error(err)
        }
    }

    fn check_active(&self) -> StateResult<()> {
        if let Some(err) = self.matcher.get_error() {
            return Err(self.operation_error(err));
        }
        if self.emitted_eos {
            return Err(grammar_error("cannot continue a completed grammar"));
        }
        Ok(())
    }

    pub fn compute_ff_tokens(&mut self) -> StateResult<Vec<u32>> {
        self.check_active()?;
        if self.matcher.is_stopped() {
            return Ok(Vec::new());
        }
        let tokens = self.matcher.compute_ff_tokens();
        // Matcher returns an empty list on errors, including cancellation.
        self.check_active()?;
        Ok(tokens
            .into_iter()
            .take_while(|&t| !self.is_eos_token(t))
            .collect())
    }

    pub fn next_mask(&mut self) -> StateResult<TokenMask> {
        self.check_active()?;
        let mask = self
            .matcher
            .compute_mask_or_eos()
            .map_err(|e| self.operation_error(e))?;
        let mut allowed = vec![false; self.vocab_size];
        mask.iter_set_entries(|idx| allowed[idx] = true);
        Ok(TokenMask { allowed })
    }

    /// Collect one mask per draft plus the bonus row. Invalid tokens and every EOS
    /// cut the speculative prefix before consumption. Roll back only real tokens.
    pub fn compute_tentative_draft_masks(
        &mut self,
        draft_tokens: &[u32],
    ) -> StateResult<(Vec<TokenMask>, usize)> {
        let mut masks = Vec::with_capacity(draft_tokens.len() + 1);
        let mut consumed = 0;
        let result: StateResult<()> = (|| {
            let mut mask = self.next_mask()?;
            for &token in draft_tokens {
                if self.is_eos_token(token) || !mask.is_allowed(token) {
                    break;
                }
                masks.push(mask);
                self.matcher
                    .consume_token(token)
                    .map_err(|e| self.operation_error(e))?;
                consumed += 1;
                mask = self.next_mask()?;
            }
            masks.resize(draft_tokens.len() + 1, mask);
            Ok(())
        })();
        if consumed > 0 {
            self.matcher
                .rollback(consumed)
                .map_err(|e| self.operation_error(e))?;
        }
        result?;
        Ok((masks, consumed))
    }

    /// Validate the entire accepted splice before publishing its cursor. Keep the
    /// original matcher so a cancellation handle remains valid across commits.
    pub fn commit_tokens(&mut self, tokens: &[u32]) -> StateResult<()> {
        self.check_active()?;
        let mut consumed = 0;
        for (i, &token) in tokens.iter().enumerate() {
            let eos = self.is_eos_token(token);
            if (eos && i + 1 != tokens.len()) || !self.next_mask()?.is_allowed(token) {
                self.matcher
                    .rollback(consumed)
                    .map_err(|e| self.operation_error(e))?;
                return Err(StateMachineError::GrammarRejected {
                    token,
                    reason: format!("forbidden token or nonfinal EOS at offset {i}"),
                });
            }
            if !self.matcher.is_stopped() {
                self.matcher
                    .consume_token(token)
                    .map_err(|e| self.operation_error(e))?;
            }
            if eos {
                self.emitted_eos = true;
            } else {
                consumed += 1;
            }
        }
        self.committed += consumed;
        Ok(())
    }
}

fn validate_json_node(value: &Value, schema: &Value, root: &Value, path: &str, depth: usize) -> std::result::Result<(), String> {
    if depth > 32 { return Err(format!("schema depth exceeds 32 at `{path}`")); }
    let obj = schema.as_object().ok_or_else(|| format!("schema at `{path}` must be an object"))?;
    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
        let ptr = ref_str.strip_prefix('#').ok_or_else(|| format!("unsupported `$ref` `{ref_str}`"))?;
        let mut cur = root;
        if let Some(rest) = ptr.strip_prefix('/') { for seg in rest.split('/') { cur = cur.get(&seg.replace("~1", "/").replace("~0", "~")).ok_or_else(|| format!("unresolved `$ref` `{ref_str}`"))?; } }
        else if !ptr.is_empty() { return Err(format!("invalid `$ref` `{ref_str}`")); }
        return validate_json_node(value, cur, root, path, depth + 1);
    }
    if obj.get("const").is_some_and(|c| !json_eq(value, c)) { return Err(format!("`{path}` const mismatch")); }
    if obj.get("enum").and_then(Value::as_array).is_some_and(|a| a.is_empty() || !a.iter().any(|x| json_eq(value, x))) { return Err(format!("`{path}` not in enum")); }
    if let Some(bs) = obj.get("allOf").and_then(Value::as_array) { for (i, b) in bs.iter().enumerate() { validate_json_node(value, b, root, &format!("{path}.allOf[{i}]"), depth + 1)?; } }
    if obj.get("anyOf").and_then(Value::as_array).is_some_and(|bs| bs.is_empty() || !bs.iter().any(|b| validate_json_node(value, b, root, path, depth + 1).is_ok())) { return Err(format!("`{path}` matched no `anyOf`")); }
    if obj.get("oneOf").and_then(Value::as_array).is_some_and(|bs| bs.iter().filter(|b| validate_json_node(value, b, root, path, depth + 1).is_ok()).count() != 1) { return Err(format!("`{path}` must match 1 `oneOf`")); }
    if let Some(tv) = obj.get("type") {
        let ok = match tv { Value::String(t) => matches_json_type(value, t), Value::Array(ts) if !ts.is_empty() => ts.iter().filter_map(Value::as_str).any(|t| matches_json_type(value, t)), _ => return Err(format!("`{path}` invalid `type`")) };
        if !ok { return Err(format!("`{path}` type mismatch: expected {tv}")); }
    }
    match value {
        Value::Object(map) => {
            if let Some(rs) = obj.get("required").and_then(Value::as_array) { for k in rs.iter().filter_map(Value::as_str) { if !map.contains_key(k) { return Err(format!("`{path}` missing `{k}`")); } } }
            let props = obj.get("properties").and_then(Value::as_object);
            for (k, v) in map {
                let cp = format!("{path}.{k}");
                if let Some(ps) = props.and_then(|p| p.get(k)) { validate_json_node(v, ps, root, &cp, depth + 1)?; }
                else if let Some(ap) = obj.get("additionalProperties") { match ap { Value::Bool(false) => return Err(format!("`{cp}` additional property forbidden")), Value::Object(_) => validate_json_node(v, ap, root, &cp, depth + 1)?, _ => {} } }
            }
        }
        Value::Array(items) => {
            if obj.get("minItems").and_then(Value::as_u64).is_some_and(|m| (items.len() as u64) < m) || obj.get("maxItems").and_then(Value::as_u64).is_some_and(|m| (items.len() as u64) > m) { return Err(format!("`{path}` array len out of bounds")); }
            if let Some(is) = obj.get("items") { for (i, it) in items.iter().enumerate() { validate_json_node(it, is, root, &format!("{path}[{i}]"), depth + 1)?; } }
        }
        Value::String(s) => {
            let n = s.chars().count() as u64;
            if obj.get("minLength").and_then(Value::as_u64).is_some_and(|m| n < m) || obj.get("maxLength").and_then(Value::as_u64).is_some_and(|m| n > m) { return Err(format!("`{path}` string len out of bounds")); }
        }
        Value::Number(num) => if let Some(x) = num.as_f64() {
            if obj.get("minimum").and_then(Value::as_f64).is_some_and(|m| x < m) || obj.get("maximum").and_then(Value::as_f64).is_some_and(|m| x > m)
                || obj.get("exclusiveMinimum").and_then(Value::as_f64).is_some_and(|m| x <= m) || obj.get("exclusiveMaximum").and_then(Value::as_f64).is_some_and(|m| x >= m)
            { return Err(format!("`{path}` number out of bounds")); }
        },
        Value::Bool(_) | Value::Null => {}
    }
    Ok(())
}

fn matches_json_type(v: &Value, expected: &str) -> bool {
    match expected {
        "object" => v.is_object(), "array" => v.is_array(), "string" => v.is_string(), "boolean" => v.is_boolean(), "null" => v.is_null(), "number" => v.is_number(),
        "integer" => v.as_i64().is_some() || v.as_u64().is_some() || v.as_f64().is_some_and(|f| f.is_finite() && f.fract() == 0.0),
        _ => false,
    }
}

fn json_eq(a: &Value, b: &Value) -> bool {
    match (a, b) { (Value::Number(x), Value::Number(y)) => x == y || (x.as_f64().is_some() && x.as_f64() == y.as_f64()), _ => a == b }
}

#[cfg(test)]
mod full_vocab_tests {
    use super::*;
    use serde_json::json;
    use strassen::tokenizer::{EncodeOptions, Tokenizer};
    #[test]
    fn qwen_tok_env_multibyte_utf8_and_validate_json_value() {
        let tok = Tokenizer::from_json_value(&json!({"added_tokens":[{"id":0,"content":"<|endoftext|>","special":true},{"id":1,"content":"<|im_end|>","special":true}],"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"<|endoftext|>":0,"<|im_end|>":1,"{":2,"}":3,"\"":4,":":5,"s":6,"c":7,"a":8,"f":9,"\u{00C3}":10,"\u{00A9}":11},"merges":[]}})).unwrap();
        let qtok = QwenTokenizer::from_hf_tokenizer(tok, EncodeOptions::raw());
        let env = GrammarState::tok_env(&qtok, Some(16)).unwrap();
        assert!(env.tok_trie().is_special_token(0) && env.tok_trie().is_special_token(1) && env.tok_trie().eos_tokens().contains(&1) && env.tok_trie().token(10) == [0xC3] && env.tok_trie().token(11) == [0xA9]);
        let s1 = json!({"type":"object","properties":{"s":{"const":"café"}},"required":["s"],"additionalProperties":false,"x-guidance":{"whitespace_flexible":false}});
        let mut g = GrammarState::from_tokenizer_json_schema(&env, &s1).unwrap();
        let mut ids = qtok.encode("{\"s\":\"café\"}");
        assert!(ids.contains(&10) && ids.contains(&11));
        ids.push(1);
        g.commit_tokens(&ids).unwrap();
        assert!(g.is_stopped() && GrammarState::validate_json_value(&serde_json::from_slice(&qtok.inner().decode_bytes(&ids, true)).unwrap(), &s1).is_ok());
        let schema = json!({"type":"object","required":["name","tags","score","kind","mode"],"additionalProperties":false,"properties":{"name":{"type":"string","minLength":2,"maxLength":5},"tags":{"type":"array","minItems":1,"maxItems":2,"items":{"type":"string"}},"score":{"allOf":[{"type":"number","minimum":0},{"maximum":10}]},"kind":{"enum":["a","b"]},"mode":{"const":1},"extra":{"anyOf":[{"type":"boolean"},{"type":"null"}]},"choice":{"oneOf":[{"type":"integer","minimum":5},{"type":"integer","maximum":3}]}}});
        assert!(GrammarState::validate_json_value(&json!({"name":"cat","tags":["x"],"score":7.5,"kind":"a","mode":1,"extra":null,"choice":6}), &schema).is_ok());
        for bad in [json!({"name":"x","tags":["x"],"score":5,"kind":"a","mode":1}), json!({"name":"cat","tags":[],"score":5,"kind":"a","mode":1}), json!({"name":"cat","tags":["x"],"score":11,"kind":"a","mode":1}), json!({"name":"cat","tags":["x"],"score":5,"kind":"c","mode":1}), json!({"name":"cat","tags":["x"],"score":5,"kind":"a","mode":2}), json!({"name":"cat","tags":["x"],"score":5,"kind":"a","mode":1,"u":1}), json!({"name":"cat","tags":["x"],"score":5,"kind":"a","mode":1,"choice":4})] { assert!(GrammarState::validate_json_value(&bad, &schema).is_err()); }
    }
}
