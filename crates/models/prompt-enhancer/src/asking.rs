//! How a language model is asked for a text here: by [`ask`], the only place in this package that asks one (`cl-1813`).

use cozy_model_catalog::models::{qwen3_5, qwen4};
use cozy_plugin_spec::content_rule;
use serde_json::{Map, Value};
use strassen::prelude::*;
use strassen_model::child_call::{
    ChildCallEnvelope, ChildCallResponse, LlmAskChildOp, SavedChildFile, llm_ask_child_op, llm_ask_schema_hash,
};

/// One question to a language model.
pub(crate) struct Question {
    /// Its function: `qwen4/ask` or `qwen3.5/ask`.
    pub(crate) target: &'static str,
    pub(crate) payload: Map<String, Value>,
    pub(crate) models: Value,
    pub(crate) saved: Vec<SavedChildFile>,
    /// Its instructions hold the content rule already.
    pub(crate) says_content_rule: bool,
}

/// The answer to `question`, whose model is told the content rule after its own instructions, whoever wrote those.
pub(crate) async fn ask(req: &mut Request<'_>, question: Question) -> Result<ChildCallResponse> {
    let Question { target, mut payload, models, saved, says_content_rule } = question;
    if !says_content_rule {
        payload.insert("system_after".into(), content_rule::FOR_REWRITERS.into());
    }
    let asked = ChildCallEnvelope::new(Value::Object(payload)).with_models(models).with_saved(saved);
    match target.strip_prefix("_/").unwrap_or(target) {
        "qwen4/ask" => req.spawn(QWEN4_ASK_OP, asked).await,
        "qwen3.5/ask" => req.spawn(QWEN3_5_ASK_OP, asked).await,
        other => Err(AuthorError::InvalidOp {
            op: "official_enhancer_unsupported_target".into(),
            detail: format!("unsupported official rewriter target {other:?}"),
        }),
    }
}

/// Exact wire-schema compatibility hash matching `qwen_lm::qwen4_ops::ASK`.
pub fn qwen4_ask_schema_hash() -> u64 {
    llm_ask_schema_hash::<qwen4::AskInput>("_/qwen4")
}

/// Exact wire-schema compatibility hash matching `qwen_lm::qwen3_5_ops::ASK`.
pub fn qwen3_5_ask_schema_hash() -> u64 {
    llm_ask_schema_hash::<qwen3_5::AskInput>("_/qwen3.5")
}

const QWEN4_ASK_OP: LlmAskChildOp = llm_ask_child_op("_/qwen4", qwen4_ask_schema_hash);
const QWEN3_5_ASK_OP: LlmAskChildOp = llm_ask_child_op("_/qwen3.5", qwen3_5_ask_schema_hash);
