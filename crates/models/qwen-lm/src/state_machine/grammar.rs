//! Host-synchronous constrained decoding. The matcher sees completion tokens only.
mod probe;
#[cfg(test)]
mod tests;

use std::fmt;

use llguidance::{
    CancellationHandle, Matcher, ParserFactory, api::TopLevelGrammar, toktrie::TokEnv,
};
use serde_json::Value;

use super::{StateMachineError, StateResult, TokenMask};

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
