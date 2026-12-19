use super::*;
use crate::{
    DecodeStateMachine, DecodeStepMode, QwenArch, QwenLmConfig, VerifyTokenOutputs,
    decode_state_config_from_model,
};
use llguidance::toktrie::ApproximateTokEnv;
use serde_json::json;

fn ids(bytes: &[u8]) -> Vec<u32> {
    bytes.iter().copied().map(u32::from).collect()
}

fn string_grammar() -> GrammarState {
    GrammarState::from_json_schema(
        &ApproximateTokEnv::single_byte_env(),
        json!({
            "type": "string", "pattern": "^[ab]{4}$",
            "x-guidance": {"whitespace_flexible": false}
        }),
    )
    .unwrap()
}

fn machine(grammar: GrammarState) -> DecodeStateMachine {
    let cfg = decode_state_config_from_model(
        &QwenLmConfig::tiny_for_arch(QwenArch::Qwen3),
        DecodeStepMode::HostSyncMtp { draft_len: 4 },
        64,
    );
    DecodeStateMachine::new(cfg, Some(grammar)).unwrap()
}

fn output(sm: &DecodeStateMachine) -> VerifyTokenOutputs {
    let kv = vec![vec![0.; sm.kv.kv_dim]; sm.kv.num_layers];
    VerifyTokenOutputs {
        kv_k: kv.clone(),
        kv_v: kv,
        gdn_tokens: vec![],
        gdn_conv_cols: vec![],
        qsa_indexer_k: vec![],
        ple_conv_col: vec![],
        mtp_k: vec![],
        mtp_v: vec![],
        mtp_indexer_k: vec![],
        mtp_next_pending_h: vec![0.; sm.mtp.hidden_dim],
    }
}

fn stage(sm: &mut DecodeStateMachine, width: usize) {
    sm.stage_verify_outputs(vec![output(sm); width]).unwrap();
}

fn after_quote() -> DecodeStateMachine {
    let mut sm = machine(string_grammar());
    sm.step_undrafted_token(b'"'.into(), output(&sm)).unwrap();
    sm
}

#[test]
fn tentative_masks_and_commit_match_sequential_for_every_acceptance_count() {
    let drafts = ids(b"abba");
    for accepted in 0..=drafts.len() {
        let mut sm = after_quote();
        let mut initial = sm.grammar.clone().unwrap();
        let plan = sm.begin_draft(&drafts).unwrap();
        assert_eq!(plan.effective_drafts, drafts);
        assert_eq!(plan.valid_grammar_draft_prefix, drafts.len());
        assert_eq!(plan.masks.len(), drafts.len() + 1);
        let mut replay = initial.clone();
        for (i, mask) in plan.masks.iter().enumerate() {
            assert_eq!(mask, &replay.next_mask().unwrap());
            if let Some(&token) = drafts.get(i) {
                replay.commit_tokens(&[token]).unwrap();
            }
        }
        assert_eq!(
            sm.grammar.as_mut().unwrap().next_mask().unwrap(),
            plan.masks[0]
        );
        stage(&mut sm, plan.masks.len());
        let bonus = match drafts.get(accepted) {
            None => b'"',
            Some(&t) if t == u32::from(b'a') => b'b',
            Some(_) => b'a',
        };
        sm.verify_draft(accepted, Some(bonus.into())).unwrap();
        let committed = sm.commit_accepted().unwrap();
        let mut expected = drafts[..accepted].to_vec();
        expected.push(bonus.into());
        assert_eq!(committed, expected);
        for token in expected {
            initial.commit_tokens(&[token]).unwrap();
        }
        let actual = sm.grammar.as_mut().unwrap();
        assert_eq!(actual.committed_len(), 2 + accepted);
        assert_eq!(sm.pos_c, actual.committed_len());
        assert_eq!(actual.next_mask().unwrap(), initial.next_mask().unwrap());
        assert_eq!(
            actual.compute_ff_tokens().unwrap(),
            initial.compute_ff_tokens().unwrap()
        );
    }
}

#[test]
fn forced_splice_and_eos_cut_preserve_cursor() {
    let mut sm = machine(GrammarState::json_probe(None, 64, 2).unwrap());
    let plan = sm.begin_draft(&[2, 50, 51, 52]).unwrap();
    assert!(plan.used_ff_tokens);
    assert_eq!(plan.effective_drafts, [10, 11, 12]);
    for (i, &token) in plan.effective_drafts.iter().enumerate() {
        assert_eq!(plan.masks[i], TokenMask::singleton(64, token));
    }
    stage(&mut sm, 4);
    sm.verify_draft(3, Some(14)).unwrap();
    sm.commit_accepted().unwrap();
    let grammar = sm.grammar.as_mut().unwrap();
    assert_eq!(grammar.compute_ff_tokens().unwrap(), [15, 16, 12]);
    grammar.commit_tokens(&[15, 16, 12]).unwrap();
    let initial = grammar.next_mask().unwrap();
    for rejected in [2, 51] {
        let (masks, count) = grammar
            .compute_tentative_draft_masks(&[17, rejected, 19])
            .unwrap();
        assert_eq!(count, 1);
        assert_eq!(masks[1], TokenMask::singleton(64, 19));
        assert_eq!(masks[3], masks[1]);
        assert_eq!(grammar.next_mask().unwrap(), initial);
    }
    let (masks, count) = grammar.compute_tentative_draft_masks(&[18, 19, 2]).unwrap();
    assert_eq!(count, 2);
    assert_eq!(masks[2], TokenMask::singleton(64, 2));
    assert_eq!(grammar.next_mask().unwrap(), initial);
    grammar.commit_tokens(&[18, 19, 2]).unwrap();
    assert_eq!(grammar.committed_len(), 9);
    assert!(grammar.is_stopped());
    assert!(grammar.commit_tokens(&[2]).is_err());
}

#[test]
fn cancelling_before_or_after_staging_discards_every_tentative_token() {
    for staged in [false, true] {
        let mut sm = after_quote();
        let handle = sm.grammar.as_ref().unwrap().cancellation_handle();
        let mut independent = sm.grammar.clone().unwrap();
        if staged {
            sm.begin_draft(&ids(b"abba")).unwrap();
            stage(&mut sm, 5);
            sm.verify_draft(3, Some(b'a'.into())).unwrap();
        }
        handle.cancel();
        if staged {
            assert_eq!(
                sm.commit_accepted(),
                Err(StateMachineError::GrammarCancelled)
            );
            sm.rollback_rejected().unwrap();
        } else {
            assert_eq!(
                sm.begin_draft(&ids(b"abba")).unwrap_err(),
                StateMachineError::GrammarCancelled
            );
        }
        assert!(sm.is_committed());
        assert_eq!(sm.output_stream, ids(b"\""));
        assert_eq!(sm.kv.kv_seq_len, 1);
        assert_eq!(sm.grammar.as_ref().unwrap().committed_len(), 1);
        assert!(independent.next_mask().unwrap().is_allowed(b'a'.into()));
    }
}

#[test]
fn bpe_probe_uses_actual_model_tokens_eos_and_complete_decoded_json() {
    use crate::QwenTokenizer;
    use strassen::internal::tokenizer::{EncodeOptions, Tokenizer};

    // Different IDs and boundaries from the small rollback fixture. The first
    // token spans both a brace and a quote, and EOS is inside a padded vocab.
    let tok = Tokenizer::from_json_bytes(
        &serde_json::to_vec(&json!({
            "added_tokens": [{"id": 3, "content": "<|im_end|>", "special": true}],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {
                    "{": 0, "}": 1, "\"": 2, "<|im_end|>": 3,
                    "a": 4, "b": 5, ":": 6, ",": 7, "1": 8, "2": 9,
                    "t": 10, "r": 11, "u": 12, "e": 13, "f": 14,
                    "l": 15, "s": 16, "{\"": 17
                },
                "merges": [["{", "\""]]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let tok = QwenTokenizer::from_hf_tokenizer(tok, EncodeOptions::raw());
    let eos = tok.eos_token_id().unwrap();
    let mut grammar = GrammarState::json_probe(Some(&tok), 32, eos).unwrap();
    let text = r#"{"a":2,"b":false}"#;
    let mut row = tok.encode(text);
    assert_eq!(row[0], 17);
    assert_eq!(grammar.compute_ff_tokens().unwrap()[0], 17);
    assert_eq!(grammar.eos_token(), 3);
    assert!(grammar.checked_probe_text(&row).is_none());
    row.push(eos);
    grammar.commit_tokens(&row).unwrap();
    assert_eq!(grammar.checked_probe_text(&row).as_deref(), Some(text));
    row[1] = 5;
    assert!(grammar.checked_probe_text(&row).is_none());
}

#[test]
fn bad_schema_is_rejected_before_drafting() {
    let env = ApproximateTokEnv::single_byte_env();
    assert!(GrammarState::from_json_schema(&env, json!({"type": "no-such-type"})).is_err());
}

#[test]
fn rejected_bonus_preserves_the_committed_state_and_live_cancellation_handle() {
    let mut sm = after_quote();
    let handle = sm.grammar.as_ref().unwrap().cancellation_handle();
    let before = sm.begin_draft(&ids(b"abba")).unwrap();
    stage(&mut sm, 5);
    sm.verify_draft(2, Some(b'z'.into())).unwrap();
    assert!(matches!(
        sm.commit_accepted(),
        Err(StateMachineError::GrammarRejected { .. })
    ));
    sm.rollback_rejected().unwrap();
    assert_eq!(sm.pos_c, 1);
    assert_eq!(sm.output_stream, ids(b"\""));
    let retry = sm.begin_draft(&ids(b"abba")).unwrap();
    assert_eq!(before.masks, retry.masks);
    stage(&mut sm, 5);
    sm.verify_draft(2, Some(b'a'.into())).unwrap();
    sm.commit_accepted().unwrap();
    assert_eq!(sm.output_stream, ids(b"\"aba"));
    handle.cancel();
    assert_eq!(
        sm.begin_draft(&ids(b"b")).unwrap_err(),
        StateMachineError::GrammarCancelled
    );
}
