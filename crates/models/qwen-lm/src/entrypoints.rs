//! Thin declarative `#[entrypoint]` registrations for `_/qwen3`, `_/qwen3.5`, and `_/qwen4`
//! (`cr-470`, `#5495`).
//!
//! All generic LLM orchestration (whole conversations, `<__media__>` placement, `PromptInput`
//! alignment, video sampling, `DraftPolicy`, streaming deltas, batch completion metadata,
//! checkpoint validation, and mount planning) lives in `strassen_model::llm_entrypoint`.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero raw request JSON, zero `TargetQwenPackage` switching:
//! exports three independent [`TypedEntrypointPackage`]s ([`qwen3_package`], [`qwen3_5_package`],
//! [`qwen4_package`]).

#![forbid(unsafe_code)]

use cozy_model_catalog::models::{qwen3, qwen3_5, qwen4};
use strassen::prelude::*;
use strassen_model::{
    LlmAskRequest, LlmPromptTurnRequest, TextBatchOutput, TextOutput, TypedEntrypointPackage,
    VideoSamplingParams, build_llm_ask_plan, build_llm_prompt_turn_plan, llm_package,
    prepare_llm_ask_hints, prepare_llm_prompt_turn_hints, run_llm_batch_entrypoint,
    run_llm_text_entrypoint,
};

pub use strassen_model::DEFAULT_CAPTION_PROMPT;

// ============================================================================
// Pure Typed Request Adapters (Zero Raw Request JSON)
// ============================================================================

macro_rules! video_params {
    ($i:ident) => {
        VideoSamplingParams {
            fps: $i.fps,
            min_frames: $i.min_frames.map(|v| v as usize),
            max_frames: $i.max_frames.map(|v| v as usize),
            max_edge: $i.max_edge.map(|v| v as u32),
            video_end: $i.video_end,
        }
    };
}

fn qwen35_ask_req(i: &qwen3_5::AskInput) -> LlmAskRequest<'_> {
    LlmAskRequest {
        prompt: &i.prompt,
        images: &i.images,
        videos: &i.videos,
        prompts: &i.prompts,
        messages: &i.messages,
        system: &i.system,
        thinking: i.thinking,
        reasoning_effort: i.reasoning_effort.as_deref(),
        max_tokens: i.max_tokens,
        temperature: i.temperature,
        top_p: i.top_p,
        top_k: i.top_k,
        seed: i.seed,
        presence_penalty: i.presence_penalty,
        stop: &i.stop,
        video: video_params!(i),
        schema: i.schema.as_ref(),
        tools: i.tools.as_ref(),
        draft_policy: i.draft_policy.as_deref(),
        batch_output: true,
    }
}

fn qwen35_caption_req(i: &qwen3_5::CaptionInput) -> LlmAskRequest<'_> {
    LlmAskRequest {
        prompt: &i.prompt,
        images: &i.images,
        videos: &i.videos,
        prompts: &i.prompts,
        messages: &[],
        system: &i.system,
        thinking: i.thinking,
        reasoning_effort: i.reasoning_effort.as_deref(),
        max_tokens: Some(i.max_tokens),
        temperature: Some(i.temperature),
        top_p: Some(i.top_p),
        top_k: None,
        seed: Some(i.seed),
        presence_penalty: Some(i.presence_penalty),
        stop: &i.stop,
        video: video_params!(i),
        schema: None,
        tools: None,
        draft_policy: i.draft_policy.as_deref(),
        batch_output: true,
    }
}

fn qwen35_write_req(i: &qwen3_5::WriteInput) -> LlmPromptTurnRequest<'_> {
    LlmPromptTurnRequest {
        prompt: &i.prompt,
        messages: &i.messages,
        system: &i.system,
        thinking: i.thinking,
        reasoning_effort: i.reasoning_effort.as_deref(),
        max_tokens: i.max_tokens,
        temperature: i.temperature,
        top_p: i.top_p,
        top_k: None,
        seed: i.seed,
        presence_penalty: i.presence_penalty,
        schema: i.schema.as_ref(),
        tools: i.tools.as_ref(),
        draft_policy: i.draft_policy.as_deref(),
    }
}

fn qwen3_ask_req(i: &qwen3::AskInput) -> LlmAskRequest<'_> {
    LlmAskRequest {
        prompt: &i.prompt,
        images: &i.images,
        videos: &i.videos,
        prompts: &i.prompts,
        messages: &i.messages,
        system: &i.system,
        thinking: i.thinking,
        reasoning_effort: i.reasoning_effort.as_deref(),
        max_tokens: i.max_tokens,
        temperature: i.temperature,
        top_p: i.top_p,
        top_k: i.top_k,
        seed: i.seed,
        presence_penalty: i.presence_penalty,
        stop: &i.stop,
        video: video_params!(i),
        schema: i.schema.as_ref(),
        tools: i.tools.as_ref(),
        draft_policy: i.draft_policy.as_deref(),
        batch_output: true,
    }
}

fn qwen3_caption_req(i: &qwen3::CaptionInput) -> LlmPromptTurnRequest<'_> {
    LlmPromptTurnRequest {
        prompt: &i.prompt,
        messages: &[],
        system: &i.system,
        thinking: i.thinking,
        reasoning_effort: i.reasoning_effort.as_deref(),
        max_tokens: i.max_tokens,
        temperature: i.temperature,
        top_p: i.top_p,
        top_k: i.top_k,
        seed: i.seed,
        presence_penalty: i.presence_penalty,
        schema: None,
        tools: None,
        draft_policy: i.draft_policy.as_deref(),
    }
}

fn qwen3_write_req(i: &qwen3::WriteInput) -> LlmPromptTurnRequest<'_> {
    LlmPromptTurnRequest {
        prompt: &i.prompt,
        messages: &i.messages,
        system: &i.system,
        thinking: i.thinking,
        reasoning_effort: i.reasoning_effort.as_deref(),
        max_tokens: i.max_tokens,
        temperature: i.temperature,
        top_p: i.top_p,
        top_k: i.top_k,
        seed: i.seed,
        presence_penalty: i.presence_penalty,
        schema: i.schema.as_ref(),
        tools: i.tools.as_ref(),
        draft_policy: i.draft_policy.as_deref(),
    }
}

fn qwen4_ask_req(i: &qwen4::AskInput) -> LlmAskRequest<'_> {
    LlmAskRequest {
        prompt: &i.prompt,
        images: &i.images,
        videos: &i.videos,
        prompts: &i.prompts,
        messages: &i.messages,
        system: &i.system,
        thinking: i.thinking,
        reasoning_effort: i.reasoning_effort.as_deref(),
        max_tokens: i.max_tokens,
        temperature: i.temperature,
        top_p: i.top_p,
        top_k: i.top_k,
        seed: i.seed,
        presence_penalty: i.presence_penalty,
        stop: &i.stop,
        video: video_params!(i),
        schema: i.schema.as_ref(),
        tools: i.tools.as_ref(),
        draft_policy: i.draft_policy.as_deref(),
        batch_output: true,
    }
}

fn qwen4_caption_req(i: &qwen4::CaptionInput) -> LlmAskRequest<'_> {
    LlmAskRequest {
        prompt: &i.prompt,
        images: &i.images,
        videos: &i.videos,
        prompts: &i.prompts,
        messages: &[],
        system: &i.system,
        thinking: i.thinking,
        reasoning_effort: i.reasoning_effort.as_deref(),
        max_tokens: Some(i.max_tokens),
        temperature: Some(i.temperature),
        top_p: Some(i.top_p),
        top_k: None,
        seed: Some(i.seed),
        presence_penalty: Some(i.presence_penalty),
        stop: &i.stop,
        video: video_params!(i),
        schema: None,
        tools: None,
        draft_policy: i.draft_policy.as_deref(),
        batch_output: true,
    }
}

fn qwen4_write_req(i: &qwen4::WriteInput) -> LlmPromptTurnRequest<'_> {
    LlmPromptTurnRequest {
        prompt: &i.prompt,
        messages: &i.messages,
        system: &i.system,
        thinking: i.thinking,
        reasoning_effort: i.reasoning_effort.as_deref(),
        max_tokens: i.max_tokens,
        temperature: i.temperature,
        top_p: i.top_p,
        top_k: None,
        seed: i.seed,
        presence_penalty: i.presence_penalty,
        schema: i.schema.as_ref(),
        tools: i.tools.as_ref(),
        draft_policy: i.draft_policy.as_deref(),
    }
}

fn fallback_ask(op: &'static str, req: &LlmAskRequest<'_>) -> Result<strassen_model::LlmResolvedPlan> {
    build_llm_ask_plan(req, None, false)
        .map(|(plan, _, _)| plan)
        .map_err(|e| AuthorError::InvalidOp {
            op: op.into(),
            detail: e.to_string(),
        })
}

fn fallback_write(
    op: &'static str,
    req: &LlmPromptTurnRequest<'_>,
) -> Result<strassen_model::LlmResolvedPlan> {
    build_llm_prompt_turn_plan(req, None, false)
        .map(|(plan, _, _)| plan)
        .map_err(|e| AuthorError::InvalidOp {
            op: op.into(),
            detail: e.to_string(),
        })
}

// ============================================================================
// Pure `#[entrypoint]` Operations (`_/qwen3.5`, `_/qwen3`, `_/qwen4`)
// ============================================================================

pub mod qwen3_5_ops {
    use super::*;

    #[entrypoint(package = "_/qwen3.5")]
    async fn ask(req: &mut Request<'_>, input: qwen3_5::AskInput) -> Result<TextBatchOutput> {
        run_llm_batch_entrypoint(req, || fallback_ask("qwen3_5::ask", &qwen35_ask_req(&input)))
            .await
    }

    #[entrypoint(package = "_/qwen3.5")]
    async fn caption(
        req: &mut Request<'_>,
        input: qwen3_5::CaptionInput,
    ) -> Result<TextBatchOutput> {
        run_llm_batch_entrypoint(req, || {
            fallback_ask("qwen3_5::caption", &qwen35_caption_req(&input))
        })
        .await
    }

    #[entrypoint(package = "_/qwen3.5")]
    async fn write(req: &mut Request<'_>, input: qwen3_5::WriteInput) -> Result<TextOutput> {
        run_llm_text_entrypoint(req, || fallback_write("qwen3_5::write", &qwen35_write_req(&input)))
            .await
    }
}

pub mod qwen3_ops {
    use super::*;

    #[entrypoint(package = "_/qwen3")]
    async fn ask(req: &mut Request<'_>, input: qwen3::AskInput) -> Result<TextBatchOutput> {
        run_llm_batch_entrypoint(req, || fallback_ask("qwen3::ask", &qwen3_ask_req(&input))).await
    }

    #[entrypoint(package = "_/qwen3")]
    async fn caption(req: &mut Request<'_>, input: qwen3::CaptionInput) -> Result<TextOutput> {
        run_llm_text_entrypoint(req, || {
            fallback_write("qwen3::caption", &qwen3_caption_req(&input))
        })
        .await
    }

    #[entrypoint(package = "_/qwen3")]
    async fn write(req: &mut Request<'_>, input: qwen3::WriteInput) -> Result<TextOutput> {
        run_llm_text_entrypoint(req, || fallback_write("qwen3::write", &qwen3_write_req(&input)))
            .await
    }
}

pub mod qwen4_ops {
    use super::*;

    #[entrypoint(package = "_/qwen4")]
    async fn ask(req: &mut Request<'_>, input: qwen4::AskInput) -> Result<TextBatchOutput> {
        run_llm_batch_entrypoint(req, || fallback_ask("qwen4::ask", &qwen4_ask_req(&input))).await
    }

    #[entrypoint(package = "_/qwen4")]
    async fn caption(
        req: &mut Request<'_>,
        input: qwen4::CaptionInput,
    ) -> Result<TextBatchOutput> {
        run_llm_batch_entrypoint(req, || {
            fallback_ask("qwen4::caption", &qwen4_caption_req(&input))
        })
        .await
    }

    #[entrypoint(package = "_/qwen4")]
    async fn write(req: &mut Request<'_>, input: qwen4::WriteInput) -> Result<TextOutput> {
        run_llm_text_entrypoint(req, || fallback_write("qwen4::write", &qwen4_write_req(&input)))
            .await
    }
}

// ============================================================================
// Three Independent Declarative `TypedEntrypointPackage`s (Zero Switch)
// ============================================================================

/// Standalone declarative [`TypedEntrypointPackage`] for `_/qwen3`.
pub fn qwen3_package() -> TypedEntrypointPackage {
    crate::arch::register_global_architectures();
    llm_package(&qwen3::SPEC)
        .with_entrypoint(&qwen3_ops::ASK_REGISTRATION, |i: &qwen3::AskInput, ctx| {
            prepare_llm_ask_hints(&qwen3_ask_req(i), ctx)
        })
        .with_entrypoint(
            &qwen3_ops::CAPTION_REGISTRATION,
            |i: &qwen3::CaptionInput, ctx| prepare_llm_prompt_turn_hints(&qwen3_caption_req(i), ctx),
        )
        .with_entrypoint(
            &qwen3_ops::WRITE_REGISTRATION,
            |i: &qwen3::WriteInput, ctx| prepare_llm_prompt_turn_hints(&qwen3_write_req(i), ctx),
        )
}

/// Standalone declarative [`TypedEntrypointPackage`] for `_/qwen3.5`.
pub fn qwen3_5_package() -> TypedEntrypointPackage {
    crate::arch::register_global_architectures();
    llm_package(&qwen3_5::SPEC)
        .with_entrypoint(&qwen3_5_ops::ASK_REGISTRATION, |i: &qwen3_5::AskInput, ctx| {
            prepare_llm_ask_hints(&qwen35_ask_req(i), ctx)
        })
        .with_entrypoint(
            &qwen3_5_ops::CAPTION_REGISTRATION,
            |i: &qwen3_5::CaptionInput, ctx| prepare_llm_ask_hints(&qwen35_caption_req(i), ctx),
        )
        .with_entrypoint(
            &qwen3_5_ops::WRITE_REGISTRATION,
            |i: &qwen3_5::WriteInput, ctx| prepare_llm_prompt_turn_hints(&qwen35_write_req(i), ctx),
        )
}

/// Standalone declarative [`TypedEntrypointPackage`] for `_/qwen4`.
pub fn qwen4_package() -> TypedEntrypointPackage {
    crate::arch::register_global_architectures();
    llm_package(&qwen4::SPEC)
        .with_entrypoint(&qwen4_ops::ASK_REGISTRATION, |i: &qwen4::AskInput, ctx| {
            prepare_llm_ask_hints(&qwen4_ask_req(i), ctx)
        })
        .with_entrypoint(
            &qwen4_ops::CAPTION_REGISTRATION,
            |i: &qwen4::CaptionInput, ctx| prepare_llm_ask_hints(&qwen4_caption_req(i), ctx),
        )
        .with_entrypoint(
            &qwen4_ops::WRITE_REGISTRATION,
            |i: &qwen4::WriteInput, ctx| prepare_llm_prompt_turn_hints(&qwen4_write_req(i), ctx),
        )
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use cozy_plugin_spec::{MediaKind, ModelInputs as _, ResolvedStagedMedia, StagedInputs};
    use serde_json::{Value, json};
    use strassen_model::{
        DEFAULT_MAX_TOKENS, LlmResolvedPlan, PlanPart, PrepareMeta, opened, user_message,
    };

    use super::*;

    #[test]
    fn qwen_packages_register_independently_with_exact_wire_contracts_and_zero_switching() {
        let pkg3 = qwen3_package();
        let pkg35 = qwen3_5_package();
        let pkg4 = qwen4_package();

        assert_eq!(pkg3.spec.id, "_/qwen3");
        assert_eq!(pkg35.spec.id, "_/qwen3.5");
        assert_eq!(pkg4.spec.id, "_/qwen4");
        assert_eq!(pkg3.entrypoints.len(), 3);
        assert_eq!(pkg35.entrypoints.len(), 3);
        assert_eq!(pkg4.entrypoints.len(), 3);

        // Verify Qwen4 entrypoints (ask, caption, write).
        let meta = PrepareMeta::default();
        let hints_q4 = pkg4
            .prepare_invocation(
                "ask",
                json!({
                    "system": "Be concise.",
                    "prompt": "Summarize Qwen4 MoE.",
                    "max_tokens": 64,
                    "temperature": 0.0
                }),
                &meta,
                None,
            )
            .expect("qwen4 ask prepare succeeds");
        assert_eq!(hints_q4.target_package, Some("_/qwen4"));
        assert!(hints_q4.resolved_slot_configs.is_empty());
        assert!(hints_q4.decoded_input.is_present());
        assert_eq!(
            hints_q4.output_meta.text_output_field.as_deref(),
            Some("texts")
        );
        let cap_q4 = pkg4
            .prepare_invocation("caption", json!({ "prompt": "Describe." }), &meta, None)
            .expect("qwen4 caption prepares");
        assert_eq!(cap_q4.target_package, Some("_/qwen4"));
        assert_eq!(cap_q4.output_meta.text_output_field.as_deref(), Some("texts"));
        let write_q4 = pkg4
            .prepare_invocation("write", json!({ "prompt": "Draft a tagline." }), &meta, None)
            .expect("qwen4 write prepares");
        assert_eq!(write_q4.target_package, Some("_/qwen4"));
        assert_eq!(write_q4.output_meta.text_output_field.as_deref(), Some("text"));

        // Verify Qwen3.5 whole-conversation `messages` + assistant `thinking` replay.
        let hints_35 = pkg35
            .prepare_invocation(
                "ask",
                json!({
                    "system": "Be brief.",
                    "messages": [
                        { "role": "user", "text": "Hello" },
                        { "role": "assistant", "text": "Hi there!", "thinking": "A greeting." },
                        { "role": "user", "text": "Count to 3." }
                    ],
                    "max_tokens": 32,
                    "temperature": 0.0
                }),
                &meta,
                None,
            )
            .expect("multi-turn ask prepare succeeds");
        assert_eq!(hints_35.target_package, Some("_/qwen3.5"));
        assert_eq!(
            hints_35.output_meta.text_output_field.as_deref(),
            Some("texts")
        );
        let plan_35 = hints_35.prepared_state::<LlmResolvedPlan>().expect("typed plan");
        assert_eq!(plan_35.draft_policy, DraftPolicy::Auto);
        assert_eq!(plan_35.conversations.len(), 1);
        let said = &plan_35.conversations[0];
        assert_eq!(said.len(), 3);
        assert_eq!(said[1].thinking, "A greeting.");
        assert_eq!(
            said[2],
            user_message(vec![PlanPart::Text {
                text: "Count to 3.".into()
            }])[0]
        );

        // Verify Qwen3 `reasoning_effort`, explicit `draft_policy`, and unset sampling defaults.
        let hints_q3 = pkg3
            .prepare_invocation(
                "ask",
                json!({
                    "prompt": "Explain Rust.",
                    "reasoning_effort": "low",
                    "draft_policy": "force:3"
                }),
                &meta,
                None,
            )
            .expect("qwen3 ask with reasoning_effort + explicit draft_policy succeeds");
        assert_eq!(hints_q3.target_package, Some("_/qwen3"));
        let plan_q3 = hints_q3.prepared_state::<LlmResolvedPlan>().expect("typed plan");
        assert_eq!(plan_q3.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(plan_q3.draft_policy, DraftPolicy::Force(3));
        assert_eq!(plan_q3.max_tokens, DEFAULT_MAX_TOKENS);
        assert_eq!(plan_q3.temperature, None);
        assert_eq!(plan_q3.top_p, None);
        assert_eq!(plan_q3.top_k, None);
        assert_eq!(plan_q3.presence_penalty, None);

        // Verify caption/write output shapes across packages.
        let cap_35 = pkg35
            .prepare_invocation("caption", json!({ "prompt": "Describe this." }), &meta, None)
            .expect("qwen3.5 caption prepares");
        assert_eq!(cap_35.output_meta.text_output_field.as_deref(), Some("texts"));
        let write_35 = pkg35
            .prepare_invocation("write", json!({ "prompt": "Draft a haiku." }), &meta, None)
            .expect("qwen3.5 write prepares");
        assert_eq!(write_35.output_meta.text_output_field.as_deref(), Some("text"));
        let cap_3 = pkg3
            .prepare_invocation("caption", json!({ "prompt": "Describe this." }), &meta, None)
            .expect("qwen3 caption prepares");
        assert_eq!(cap_3.output_meta.text_output_field.as_deref(), Some("text"));

        // Retired `instructions` field is refused loudly on every Qwen package.
        for pkg in [&pkg3, &pkg35, &pkg4] {
            let retired_err = pkg
                .prepare_invocation(
                    "ask",
                    json!({ "prompt": "Hi", "instructions": "old knob" }),
                    &meta,
                    None,
                )
                .unwrap_err();
            assert!(
                retired_err.to_string().contains("instructions"),
                "expected retired field refusal on {}, got: {retired_err}",
                pkg.spec.id
            );
        }
    }

    #[test]
    fn write_puts_each_file_where_the_prompt_mentions_it() {
        let pkg3 = qwen3_package();
        let pkg35 = qwen3_5_package();
        let staged = ["a", "b", "c"]
            .iter()
            .fold(StagedInputs::new(), |staged, name| {
                staged.with(ResolvedStagedMedia::from_path(
                    *name,
                    MediaKind::Image,
                    PathBuf::from(format!("{name}.png")),
                ))
            });
        let read = |pkg: &TypedEntrypointPackage, ep: &str, text: &str, names: &[&str]| -> Vec<String> {
            let references: Vec<Value> = names
                .iter()
                .map(|n| json!({ "name": n, "file": n }))
                .collect();
            let input = json!({ "prompt": { "text": text, "references": references } });
            let hints = pkg
                .prepare_invocation(ep, input, &PrepareMeta::default(), Some(&staged))
                .unwrap();
            let plan = hints.prepared_state::<LlmResolvedPlan>().unwrap();
            plan.conversations[0][0]
                .parts
                .iter()
                .map(|part| match part {
                    PlanPart::Text { text } => text.clone(),
                    PlanPart::Image { artifact_id } | PlanPart::Video { artifact_id, .. } => hints
                        .staged_media
                        .iter()
                        .find(|m| m.artifact_id == *artifact_id)
                        .unwrap()
                        .path
                        .display()
                        .to_string(),
                })
                .collect()
        };
        for pkg in [&pkg35, &pkg3] {
            let compare = |text: &str, names: &[&str]| read(pkg, "write", text, names);
            assert_eq!(
                compare("Compare <b> with <a>", &["a", "b"]),
                ["Compare ", "b.png", " with ", "a.png"]
            );
            assert_eq!(
                compare("Compare <a> with <b>", &["a", "b"]),
                ["Compare ", "a.png", " with ", "b.png"]
            );
            assert_eq!(
                compare("Compare <b> with <a> and <b> again", &["a", "b"]),
                ["Compare ", "b.png", " with ", "a.png", " and <b> again"]
            );
            assert_eq!(
                compare("Compare <b> with <a>", &["a", "b", "c"]),
                ["c.png", "Compare ", "b.png", " with ", "a.png"]
            );
        }
        let words = read(&pkg3, "caption", "", &["a", "b"]);
        assert_eq!(words, ["a.png", "b.png", DEFAULT_CAPTION_PROMPT]);

        // Said again as an earlier turn, a question reads as it did when asked, or the model would
        // read the whole conversation anew at each turn.
        let asked =
            |text: &str| json!({ "text": text, "references": [{ "name": "a", "file": "a" }] });
        let plan = |input: Value| {
            pkg35
                .prepare_invocation("write", input, &PrepareMeta::default(), Some(&staged))
                .unwrap()
                .prepared_state::<LlmResolvedPlan>()
                .unwrap()
        };
        let words = |parts: &[PlanPart]| -> Vec<Option<String>> {
            let part = |part: &PlanPart| match part {
                PlanPart::Text { text } => Some(text.clone()),
                _ => None,
            };
            parts.iter().map(part).collect()
        };
        for question in ["What is in <a>?", "What is this?", "Plain words"] {
            let first = plan(json!({ "prompt": asked(question) }));
            let next = plan(json!({
                "messages": [
                    { "role": "user", "text": asked(question) },
                    { "role": "assistant", "text": "A fox." }
                ],
                "prompt": "And its colour?"
            }));
            let turns = &next.conversations[0];
            assert_eq!(turns.len(), 3);
            assert_eq!(words(&turns[0].parts), words(&first.conversations[0][0].parts));
            assert_eq!(words(&turns[2].parts), [Some("And its colour?".to_owned())]);
        }
    }

    #[test]
    fn draft_policy_defaults_to_auto_and_passes_strict_wire_schema_across_all_nine_entrypoints() {
        let pkg3 = qwen3_package();
        let pkg35 = qwen3_5_package();
        let pkg4 = qwen4_package();
        let meta = PrepareMeta::default();

        for (pkg, ep) in [
            (&pkg35, "ask"),
            (&pkg35, "caption"),
            (&pkg35, "write"),
            (&pkg3, "ask"),
            (&pkg3, "caption"),
            (&pkg3, "write"),
            (&pkg4, "ask"),
            (&pkg4, "caption"),
            (&pkg4, "write"),
        ] {
            let hints = pkg
                .prepare_invocation(ep, json!({ "prompt": "Hello" }), &meta, None)
                .unwrap_or_else(|e| {
                    panic!("default prepare failed for {}/{ep}: {e}", pkg.spec.id)
                });
            let plan = hints.prepared_state::<LlmResolvedPlan>().unwrap();
            assert_eq!(
                plan.draft_policy,
                DraftPolicy::Auto,
                "{}/{ep} default draft_policy must be Auto",
                pkg.spec.id
            );
        }

        for (raw, expected) in [
            ("off", DraftPolicy::Off),
            ("auto", DraftPolicy::Auto),
            ("force:1", DraftPolicy::Force(1)),
            ("force:3", DraftPolicy::Force(3)),
            ("force:16", DraftPolicy::Force(16)),
        ] {
            let parsed = qwen3_5::AskInput::from_wire_value(json!({
                "prompt": "Hi",
                "draft_policy": raw,
            }))
            .expect("strict catalog schema must accept declared `draft_policy`");
            assert_eq!(parsed.draft_policy.as_deref(), Some(raw));

            let hints = pkg35
                .prepare_invocation("ask", json!({ "prompt": "Hi", "draft_policy": raw }), &meta, None)
                .expect("prepare with explicit draft_policy succeeds");
            let plan = hints.prepared_state::<LlmResolvedPlan>().unwrap();
            assert_eq!(plan.draft_policy, expected);
        }

        for bad in ["force:0", "force:17", "bogus"] {
            let err = pkg35
                .prepare_invocation("ask", json!({ "prompt": "Hi", "draft_policy": bad }), &meta, None)
                .unwrap_err();
            assert!(
                err.to_string().contains("invalid `draft_policy`"),
                "expected invalid draft_policy refusal for {bad:?}, got: {err}"
            );
        }
    }

    #[test]
    fn prompt_writers_read_default_system_and_inline_media_markers_on_qwen3_5() {
        let pkg35 = qwen3_5_package();
        let meta = PrepareMeta::default();
        let plan = |input: Value| {
            let hints = pkg35
                .prepare_invocation("ask", input, &meta, None)
                .expect("valid ask request");
            hints.prepared_state::<LlmResolvedPlan>().unwrap()
        };
        let picture = |n: usize| format!("sha256:{}", format!("{n:x}").repeat(64));
        let read = |plan: &LlmResolvedPlan, default: Option<&str>| {
            let (system, asked) = opened(&plan.system, default, None, &plan.conversations[0], |_| {
                Ok((1024, 576))
            })
            .unwrap();
            let words: String = asked[0]
                .parts
                .iter()
                .map(|part| match part {
                    PlanPart::Text { text } => text.clone(),
                    PlanPart::Image { artifact_id } | PlanPart::Video { artifact_id, .. } => {
                        format!("[{}]", artifact_id.rsplit('.').next().unwrap())
                    }
                })
                .collect();
            (system.into_owned(), words)
        };

        let barn = plan(json!({"prompt": "a red barn in winter", "thinking": true}));
        assert_eq!(
            read(&barn, Some("Verbatim system_prompt.txt")),
            ("Verbatim system_prompt.txt".into(), "a red barn in winter".into())
        );

        let klein = plan(
            json!({"system": "You upsample prompts.", "prompt": "TARGET CANVAS: 16:9\na sunlit conservatory"}),
        );
        assert_eq!(
            read(&klein, Some("Verbatim system_prompt.txt")),
            (
                "You upsample prompts.".into(),
                "TARGET CANVAS: 16:9\na sunlit conservatory".into()
            )
        );

        let mug = "<Picture 1>: <__media__><Picture 2>: <__media__>Edit Image 1: swap mug";
        let swap = plan(json!({"prompt": mug, "images": [picture(1), picture(2)]}));
        assert_eq!(
            read(&swap, None).1,
            "<Picture 1>: [0]<Picture 2>: [1]Edit Image 1: swap mug"
        );
        let one = plan(json!({"prompt": mug, "images": [picture(1)]}));
        assert_eq!(
            read(&one, None).1,
            "<Picture 1>: [0]<Picture 2>: <__media__>Edit Image 1: swap mug"
        );
        let said =
            plan(json!({"messages": [{"role": "user", "text": mug, "images": [picture(1)]}]}));
        assert_eq!(read(&said, None).1, format!("[0]{mug}"));
    }
}
