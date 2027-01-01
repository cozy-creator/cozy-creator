//! Qwen3 / Qwen3-VL / Qwen3.5 / Qwen3.8 / Qwen4 ChatML & Jinja chat templating dialect.
//!
//! Pure function-pointer [`ChatDialectSpec`] wired onto `qwen3::MODEL`, `qwen3_vl::MODEL`,
//! `qwen3_5::MODEL`, and `qwen4::MODEL`, keeping Strassen core completely Qwen-agnostic.

#![forbid(unsafe_code)]

use strassen::llm::prelude::*;
use strassen::prelude::*;

/// Qwen3.8 states the reasoning effort in the system turn (its `chat_template.jinja`, verbatim).
pub const EFFORT_XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
/// Qwen3.8 low reasoning effort guidance (verbatim).
pub const EFFORT_LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

/// How Qwen ends a thought early (<https://qwen.readthedocs.io/en/latest/getting_started/thinking_budget.html>, verbatim).
pub const THOUGHT_CUT: &str = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n";

/// How a Qwen checkpoint's chat template announces reasoning effort in the system turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EffortStyle {
    None,
    /// Qwen3.8: verbose effort guidance merged into the first system turn when thinking is enabled.
    Verbose,
    /// Qwen4: dedicated first system turn `Reasoning effort is set to {xhigh|high|low|off}.`.
    CompactTurn,
}

/// Where the Qwen chat templates differ, read from the checkpoint's own template.
#[derive(Debug, Clone, Copy)]
struct TemplateDialect {
    /// Qwen3.5 and Qwen3.8 strip the outer whitespace of every turn (`render_content(...)|trim`).
    trims: bool,
    /// Qwen3.8 and Qwen4 keep the thinking of earlier turns, and write an empty block where there was none.
    keeps_thinking: bool,
    /// How the template announces reasoning effort in the system turn.
    effort_style: EffortStyle,
    /// Qwen3.5 and later open the thinking block themselves; Qwen3 leaves that to the model.
    opens_thinking: bool,
    /// Models that can think are told not to by an empty block; the others never see one.
    closes_thinking: bool,
    /// Qwen4 uses compact `<think>...</think>` with no surrounding newlines; Qwen3/3.5/3.8 use
    /// `<think>\n...\n</think>\n\n`.
    compact_thinking: bool,
}

impl TemplateDialect {
    fn of(template: Option<&str>) -> Self {
        let has = |needle: &str| template.is_some_and(|t| t.contains(needle));
        let has_think_pair = has("<think>") && has("</think>");
        let has_spaced_think = has(r"<think>\n") || has("<think>\n");
        let compact_thinking = has_think_pair
            && !has_spaced_think
            && (has("'<think>'") || has("\"<think>\"") || has("<think></think>"));
        let effort_style = if has("Please think carefully through the task") {
            EffortStyle::Verbose
        } else if has("Reasoning effort is set to") {
            if has("effort == 'off'") || has("Supported efforts are") || compact_thinking {
                EffortStyle::CompactTurn
            } else {
                EffortStyle::Verbose
            }
        } else {
            EffortStyle::None
        };
        let opens_thinking = template.is_none()
            || has(r"{{- '<think>\n' }}")
            || has(r"<|im_start|>assistant\n<think>\n")
            || has("{{- '<think>' -}}")
            || has("{{- '<think>' }}")
            || (compact_thinking && has("add_generation_prompt"));
        let closes_thinking = template.is_none() || has_think_pair;
        Self {
            trims: has("render_content(") && effort_style != EffortStyle::CompactTurn,
            keeps_thinking: has("preserve_thinking is undefined")
                || has("preserve_thinking | default(true)"),
            effort_style,
            opens_thinking,
            closes_thinking,
            compact_thinking,
        }
    }

    fn effort(self, reasoning: Reasoning) -> &'static str {
        match self.effort_style {
            EffortStyle::None => "",
            EffortStyle::Verbose => match reasoning {
                Reasoning::On | Reasoning::High | Reasoning::XHigh => EFFORT_XHIGH,
                Reasoning::Low | Reasoning::Minimal => EFFORT_LOW,
                _ => "",
            },
            EffortStyle::CompactTurn => match reasoning {
                Reasoning::Off => "Reasoning effort is set to off.",
                Reasoning::Low | Reasoning::Minimal => "Reasoning effort is set to low.",
                Reasoning::XHigh => "Reasoning effort is set to xhigh.",
                Reasoning::On | Reasoning::Medium | Reasoning::High | Reasoning::Default => {
                    "Reasoning effort is set to high."
                }
            },
        }
    }
}

/// Sniff Qwen3 / Qwen3.5 / Qwen3.8 / Qwen4 tool-call wire syntax from `chat_template.jinja`.
/// Returns `Some(CallForm::Json)` when no template is embedded (matching Qwen3 default), and
/// `None` when an explicit template omits tool definitions.
pub fn qwen_call_form(template: Option<&str>) -> Option<CallForm> {
    let Some(template) = template else {
        return Some(CallForm::Json);
    };
    let has = |needle: &str| template.contains(needle);
    if has("<function={function-name}>") {
        Some(CallForm::XmlCompact)
    } else if has("<function=example_function_name>") {
        Some(CallForm::Xml {
            python: has("args_value is mapping or (args_value is sequence"),
        })
    } else if has(r#"{\"name\": <function-name>"#) || has(r#"{"name": <function-name>"#) {
        Some(CallForm::Json)
    } else {
        None
    }
}

/// Qwen early thinking cutoff string (compact `</think>` for Qwen4's bare `<think>` prefix).
pub fn qwen_thinking_cutoff(generation_prefix: &str) -> String {
    match generation_prefix {
        "<think>" => THOUGHT_CUT.replace("\n</think>\n\n", "</think>"),
        _ => THOUGHT_CUT.to_owned(),
    }
}

fn write_thinking(out: &mut PromptBuilder<'_>, thought: &str, compact: bool) {
    out.control("<think>");
    if compact {
        out.text(thought);
        out.control("</think>");
    } else {
        out.text("\n");
        out.text(thought);
        out.text("\n");
        out.control("</think>");
        out.text("\n\n");
    }
}

/// Emit multimodal media with Qwen3-VL video `<{mid:.1} seconds>` timestamp annotations.
fn write_qwen_media(out: &mut PromptBuilder<'_>, media: &Media) -> AuthorResult<()> {
    let layout = out.resolve_media_layout(media)?;
    let span_start = out.len();
    let is_video = matches!(media, Media::Video { .. });
    let mut rows_total = 0usize;
    for (piece_idx, piece) in layout.pieces.iter().enumerate() {
        if is_video
            && matches!(piece, MediaPiece::Delimiter(_))
            && let Some(MediaPiece::Span { source, .. }) = layout.pieces.get(piece_idx + 1)
            && source.times.len() >= 2
        {
            let mid = (source.times[0] + source.times[1]) * 0.5;
            let mid = if mid == 0.0 { 0.0 } else { mid };
            out.text(&format!("<{mid:.1} seconds>"));
        }
        match piece {
            MediaPiece::Delimiter(delims) => {
                out.len();
                for &d in delims {
                    out.push_special(d);
                }
            }
            MediaPiece::Span { positions: mp, rows, .. } => {
                let names = if is_video {
                    ["<|video_pad|>", "<|image_pad|>"]
                } else {
                    ["<|image_pad|>", "<|video_pad|>"]
                };
                let pad = names
                    .iter()
                    .find_map(|n| out.tokenizer().token_to_id(n))
                    .unwrap_or(0);
                out.push_media_rows(pad, mp, *rows);
                rows_total += *rows as usize;
            }
        }
    }
    out.record_media(media, layout, span_start, rows_total);
    Ok(())
}

/// What a system turn says: the effort, what the app says, and `functions`, in template order.
fn write_system(
    form: CallForm,
    effort: &str,
    functions: Option<&[Function]>,
    says: &str,
    out: &mut PromptBuilder<'_>,
) {
    out.text(effort);
    let apart = |out: &mut PromptBuilder<'_>, before: bool| {
        if before {
            out.text("\n\n");
        }
    };
    if let Some(functions) = functions.filter(|_| form.before_system()) {
        apart(out, !effort.is_empty());
        form.write_functions(functions, out);
        apart(out, !says.is_empty());
        out.text(says);
    } else {
        apart(out, !effort.is_empty() && !says.is_empty());
        out.text(says);
        if let Some(functions) = functions {
            apart(out, !(effort.is_empty() && says.is_empty()));
            form.write_functions(functions, out);
        }
    }
}

/// What each [`Turn::Tool`] holds, reordered to match the preceding assistant tool calls.
fn results_in_order<'a>(turns: &[Turn<'a>]) -> Vec<&'a [UserPart<'a>]> {
    let mut results: Vec<&'a [UserPart<'a>]> = turns
        .iter()
        .map(|turn| match turn {
            Turn::Tool { content, .. } => *content,
            _ => &[],
        })
        .collect();
    let mut calls: Vec<&str> = Vec::new();
    let mut at = 0;
    while at < turns.len() {
        if let Turn::Assistant(parts) = &turns[at] {
            calls = parts
                .iter()
                .filter_map(|part| match part {
                    Part::ToolCall { id, .. } => Some(id.as_str()),
                    _ => None,
                })
                .collect();
        }
        let ids: Vec<&str> = turns[at..]
            .iter()
            .map_while(|turn| match turn {
                Turn::Tool { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        let places: Option<Vec<usize>> = ids
            .iter()
            .map(|id| calls.iter().position(|call| call == id))
            .collect();
        if let Some(places) = places {
            let mut run: Vec<_> = places.into_iter().zip(results[at..].iter().copied()).collect();
            run.sort_by_key(|(place, _)| *place);
            results[at..]
                .iter_mut()
                .zip(run)
                .for_each(|(result, (_, content))| *result = content);
        }
        at += ids.len().max(1);
    }
    results
}

/// Render `chat` following Qwen3 / Qwen3-VL / Qwen3.5 / Qwen3.8 / Qwen4 ChatML Jinja templates.
pub fn render_qwen_chat(
    chat: &Chat<'_>,
    form: Option<CallForm>,
    out: &mut PromptBuilder<'_>,
) -> AuthorResult<()> {
    let dialect = TemplateDialect::of(out.tokenizer().chat_template());
    let form = form.unwrap_or(CallForm::Json);
    let tools = chat.tools.filter(|tools| !tools.functions.is_empty());
    // Told of functions it may not call, a model writes a call all the same, as words.
    let functions = tools
        .filter(|tools| tools.choice != ToolChoice::None)
        .map(|tools| tools.functions.as_slice());
    let trimmed = |s: &'_ str| -> String {
        if dialect.trims { s.trim().to_owned() } else { s.to_owned() }
    };
    let effort = dialect.effort(chat.reasoning);
    let last_user_idx = chat.turns.iter().rposition(|t| matches!(t, Turn::User(_)));
    let results = results_in_order(chat.turns);
    let write_parts = |out: &mut PromptBuilder<'_>, parts: &[UserPart<'_>]| -> AuthorResult<()> {
        for (i, part) in parts.iter().enumerate() {
            match part {
                UserPart::Text(txt) => {
                    let mut txt: &str = txt;
                    if dialect.trims && i == 0 {
                        txt = txt.trim_start();
                    }
                    if dialect.trims && i + 1 == parts.len() {
                        txt = txt.trim_end();
                    }
                    out.text(txt);
                }
                UserPart::Media(media) => write_qwen_media(out, media)?,
            }
        }
        Ok(())
    };

    if dialect.effort_style == EffortStyle::CompactTurn {
        // Qwen4 emits a dedicated effort system turn first (`Reasoning effort is set to ...`),
        // followed by any caller system turn as its own `<|im_start|>system` block.
        out.control("<|im_start|>");
        out.text("system\n");
        out.text(effort);
        if let Some(functions) = functions {
            out.len();
            out.text("\n\n");
            out.len();
            form.write_functions(functions, out);
        }
        out.close();
        let len = out.len();
        out.set_system_prefix_len(len);
    } else if (functions.is_some() || !effort.is_empty())
        && !matches!(chat.turns.first(), Some(Turn::System(_)))
    {
        out.control("<|im_start|>");
        out.text("system\n");
        write_system(form, effort, functions, "", out);
        out.close();
        let len = out.len();
        out.set_system_prefix_len(len);
    }

    for (turn_idx, turn) in chat.turns.iter().enumerate() {
        match turn {
            Turn::System(sys) => {
                out.control("<|im_start|>");
                out.text("system\n");
                let sys = trimmed(sys);
                if dialect.effort_style != EffortStyle::CompactTurn && turn_idx == 0 {
                    write_system(form, effort, functions, &sys, out);
                } else {
                    out.text(&sys);
                }
                out.close();
                if turn_idx == 0 {
                    let len = out.len();
                    out.set_system_prefix_len(len);
                }
            }
            Turn::User(parts) => {
                out.open("user");
                write_parts(out, parts)?;
                out.close();
            }
            Turn::Assistant(parts) => {
                out.open("assistant");
                let thought: String = parts
                    .iter()
                    .filter_map(|p| match p {
                        Part::Thinking(t) => Some(t.as_str()),
                        _ => None,
                    })
                    .collect();
                let thought = thought.trim();
                let after_question = last_user_idx.is_none_or(|lu| turn_idx > lu);
                if dialect.keeps_thinking
                    || (after_question && (dialect.trims || !thought.is_empty()))
                {
                    write_thinking(out, thought, dialect.compact_thinking);
                }
                let (mut words, mut made) = (false, 0);
                for part in *parts {
                    match part {
                        Part::Thinking(_) | Part::Calling(_) => {}
                        Part::Text(txt)
                            if txt.trim().is_empty()
                                && (dialect.trims || dialect.compact_thinking) => {}
                        Part::Text(txt) => {
                            words |= !txt.is_empty();
                            if dialect.trims || dialect.compact_thinking {
                                out.text(txt.trim());
                            } else {
                                out.text(txt);
                            }
                        }
                        Part::ToolCall { name, arguments, .. } => {
                            form.write_call(made, words, name, arguments, out)?;
                            made += 1;
                        }
                    }
                }
                out.close();
            }
            Turn::Tool { .. } => {
                let is_result = |at: usize| matches!(chat.turns.get(at), Some(Turn::Tool { .. }));
                form.open_result(turn_idx == 0 || !is_result(turn_idx - 1), out);
                write_parts(out, results[turn_idx])?;
                form.close_result(!is_result(turn_idx + 1), out);
            }
        }
    }

    let mut generation_prefix = String::new();
    if chat.generation_prompt {
        out.open("assistant");
        match chat.reasoning {
            Reasoning::Off if dialect.closes_thinking => {
                write_thinking(out, "", dialect.compact_thinking);
                if dialect.compact_thinking {
                    generation_prefix.push_str("<think></think>");
                } else {
                    generation_prefix.push_str("<think>\n\n</think>\n\n");
                }
            }
            Reasoning::Off => {}
            _ if dialect.opens_thinking => {
                out.control("<think>");
                if dialect.compact_thinking {
                    generation_prefix.push_str("<think>");
                } else {
                    out.text("\n");
                    generation_prefix.push_str("<think>\n");
                }
            }
            _ => {}
        }
    }
    out.set_generation_prefix(generation_prefix);
    out.set_template_id_prefix("chatml-qwen3/1");
    Ok(())
}

/// Shared [`ChatDialectSpec`] wired onto `qwen3`, `qwen3_vl`, `qwen3_5`, and `qwen4` [`Lm`] models.
pub const QWEN_CHAT_DIALECT: ChatDialectSpec = ChatDialectSpec {
    render: render_qwen_chat,
    thinking_cutoff: qwen_thinking_cutoff,
    call_form: qwen_call_form,
};

#[cfg(test)]
mod tests {
    use serde_json::json;
    use strassen::author::llm::render_chat_template;

    use super::*;

    fn test_tokenizer(template: Option<&str>) -> Tokenizer {
        let tok = Tokenizer::from_whitespace_vocab(&[
            "<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
            "system", "user", "assistant", "guide", "hello", "plan", "reply", "followup",
            "Reasoning", "effort", "is", "set", "to", "off.", "high.", "low.", "xhigh.",
        ]);
        match template {
            Some(t) => tok.with_chat_template(t),
            None => tok,
        }
    }

    fn render(tok: &Tokenizer, turns: &[Turn<'_>], reasoning: Reasoning) -> Tokens {
        let chat = Chat { turns, generation_prompt: true, reasoning, tools: None };
        render_chat_template("llm", &crate::qwen3::MODEL, tok, None, &chat)
            .expect("render qwen chat template")
    }

    const QWEN4_TEMPLATE: &str = r#"{%- macro render_content(content) -%}{{- content -}}{%- endmacro -%}
{%- set effort = 'off' if enable_thinking is false else 'high' -%}
{%- set preserve_thinking = preserve_thinking | default(true) -%}
{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}{{- '<|im_end|>\n' -}}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{{- '<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}{%- endif -%}"#;

    const QWEN35_TEMPLATE: &str = r#"{%- macro render_content(c, v) -%}{{- c -}}{%- endmacro -%}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- else %}{{- '<think>\n' }}{%- endif %}{%- endif %}"#;

    const QWEN3_TEMPLATE: &str = r#"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}{%- endif %}"#;

    const QWEN38_TEMPLATE: &str = r#"{%- macro render_content(c) -%}{{- c -}}{%- endmacro -%}
{%- if preserve_thinking is undefined %}{%- endif -%}
Reasoning effort is set to xhigh. Please think carefully through the task
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- else %}{{- '<think>\n' }}{%- endif %}{%- endif %}"#;

    const QWEN25_NON_THINKING_TEMPLATE: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    #[test]
    fn qwen4_reasoning_off_emits_effort_off_and_closed_compact_think_block() {
        let dialect = TemplateDialect::of(Some(QWEN4_TEMPLATE));
        assert!(
            dialect.closes_thinking
                && dialect.opens_thinking
                && dialect.compact_thinking
                && dialect.keeps_thinking
        );
        assert_eq!(dialect.effort_style, EffortStyle::CompactTurn);

        let tok = test_tokenizer(Some(QWEN4_TEMPLATE));
        let u1 = [UserPart::Text("hello")];
        let turns = [Turn::System("guide"), Turn::User(&u1)];

        let off = render(&tok, &turns, Reasoning::Off);
        assert_eq!(
            off.effective_prompt(),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
             <|im_start|>system\nguide<|im_end|>\n\
             <|im_start|>user\nhello<|im_end|>\n\
             <|im_start|>assistant\n<think></think>"
        );
        assert_eq!(off.generation_prefix(), "<think></think>");

        let on = render(&tok, &turns, Reasoning::On);
        assert_eq!(
            on.effective_prompt(),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>system\nguide<|im_end|>\n\
             <|im_start|>user\nhello<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
        assert_eq!(on.generation_prefix(), "<think>");

        let a1 = [Part::Thinking("plan".to_owned()), Part::Text("reply".to_owned())];
        let u2 = [UserPart::Text("followup")];
        let multi = render(
            &tok,
            &[Turn::User(&u1), Turn::Assistant(&a1), Turn::User(&u2)],
            Reasoning::Off,
        );
        assert!(
            multi
                .effective_prompt()
                .contains("<|im_start|>assistant\n<think>plan</think>reply<|im_end|>\n")
        );
        assert!(multi.effective_prompt().ends_with("<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn template_dialect_handles_qwen3_qwen35_qwen38_multiline_and_non_thinking_models() {
        let u1 = [UserPart::Text("hello")];
        let turns = [Turn::User(&u1)];

        let off35 = render(&test_tokenizer(Some(QWEN35_TEMPLATE)), &turns, Reasoning::Off);
        assert!(
            off35
                .effective_prompt()
                .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        );
        assert_eq!(off35.generation_prefix(), "<think>\n\n</think>\n\n");

        let tok3 = test_tokenizer(Some(QWEN3_TEMPLATE));
        assert!(
            render(&tok3, &turns, Reasoning::On)
                .effective_prompt()
                .ends_with("<|im_start|>assistant\n")
        );
        assert!(
            render(&tok3, &turns, Reasoning::Off)
                .effective_prompt()
                .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        );

        let d_nl = TemplateDialect::of(Some(
            "{% if enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}",
        ));
        assert!(d_nl.closes_thinking && !d_nl.compact_thinking);

        let d38 = TemplateDialect::of(Some(QWEN38_TEMPLATE));
        assert_eq!(d38.effort_style, EffortStyle::Verbose);
        assert!(d38.keeps_thinking && d38.closes_thinking);
        assert_eq!(
            (d38.effort(Reasoning::Off), d38.effort(Reasoning::On)),
            ("", EFFORT_XHIGH)
        );

        let off25 = render(
            &test_tokenizer(Some(QWEN25_NON_THINKING_TEMPLATE)),
            &turns,
            Reasoning::Off,
        );
        assert!(off25.effective_prompt().ends_with("<|im_start|>assistant\n"));
        assert_eq!(off25.generation_prefix(), "");

        // cr-672 [P2-8]: `Reasoning::Default` aligns with `qwen4.jinja` (`<think>`) and
        // `qwen3.5.jinja` / `qwen3.8.jinja` (`<think>\n`), while leaving `qwen3.jinja` and
        // non-thinking templates without a forced `<think>` prefix.
        let def4 = render(&test_tokenizer(Some(QWEN4_TEMPLATE)), &turns, Reasoning::Default);
        assert!(
            def4.effective_prompt()
                .contains("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
        );
        assert!(def4.effective_prompt().ends_with("<|im_start|>assistant\n<think>"));
        assert_eq!(def4.generation_prefix(), "<think>");

        let def35 = render(&test_tokenizer(Some(QWEN35_TEMPLATE)), &turns, Reasoning::Default);
        assert!(def35.effective_prompt().ends_with("<|im_start|>assistant\n<think>\n"));
        assert_eq!(def35.generation_prefix(), "<think>\n");

        let def38 = render(&test_tokenizer(Some(QWEN38_TEMPLATE)), &turns, Reasoning::Default);
        assert!(def38.effective_prompt().ends_with("<|im_start|>assistant\n<think>\n"));
        assert_eq!(def38.generation_prefix(), "<think>\n");

        let def3 = render(&tok3, &turns, Reasoning::Default);
        assert!(def3.effective_prompt().ends_with("<|im_start|>assistant\n"));
        assert_eq!(def3.generation_prefix(), "");

        let def25 = render(
            &test_tokenizer(Some(QWEN25_NON_THINKING_TEMPLATE)),
            &turns,
            Reasoning::Default,
        );
        assert!(def25.effective_prompt().ends_with("<|im_start|>assistant\n"));
        assert_eq!(def25.generation_prefix(), "");
    }

    /// Exact verbatim Jinja parity test across published Qwen3, Qwen3.5, Qwen3.8, and Qwen4 templates.
    #[test]
    fn each_checkpoint_is_given_functions_calls_and_results_as_its_own_template_writes_them() {
        let city = json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer", "minimum": 1},
                "tiny": {"type": "number", "default": 1e-05}
            },
            "required": ["city"],
            "additionalProperties": false
        });
        let tools = Tools {
            functions: vec![
                Function {
                    name: "get_weather".into(),
                    description: "The weather in a city, <now>.".into(),
                    parameters: city,
                    strict: None,
                },
                Function {
                    name: "now".into(),
                    description: String::new(),
                    parameters: json!({"type": "object", "properties": {}}),
                    strict: None,
                },
            ],
            choice: ToolChoice::Auto,
            allowed: Vec::new(),
            parallel: true,
        };
        let call = |id: &str, name: &str, arguments: &str| Part::ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: arguments.into(),
        };
        let arguments = r#"{"city": "Zürich \"old\"\ntown", "days": 3, "tiny": 1e-05, "big": 1e+16, "exact": true, "none": null, "list": [1, "a", {"b": false}]}"#;
        let looks = [
            Part::Thinking("I'll look.".into()),
            Part::Text("Let me look.".into()),
            call("a", "get_weather", arguments),
            call("b", "now", "{}"),
        ];
        let clear = [Part::Thinking("Clear.".into()), Part::Text("It's clear.".into())];
        let again = [
            Part::Thinking("Once more.".into()),
            call("c", "get_weather", r#"{"city": "Zürich"}"#),
        ];
        let turns = [
            Turn::System("You are brief."),
            Turn::User(&[UserPart::Text("Weather in Zürich?")]),
            Turn::Assistant(&looks),
            Turn::Tool { id: "b", content: &[UserPart::Text("12:00")] },
            Turn::Tool { id: "a", content: &[UserPart::Text(r#"{"sky": "<clear>"}"#)] },
            Turn::Assistant(&clear),
            Turn::User(&[UserPart::Text("And tomorrow?")]),
            Turn::Assistant(&again),
            Turn::Tool { id: "c", content: &[UserPart::Text("rain")] },
        ];
        macro_rules! published {
            ($($name:literal),*) => { [$(($name,
                include_str!(concat!("../tests/data/chat_templates/", $name, ".jinja")),
                include_str!(concat!("../tests/data/chat_templates/", $name, ".txt")))),*] };
        }
        for (name, template, expected) in published!["qwen3", "qwen3.5", "qwen3.8", "qwen4"] {
            let tok = Tokenizer::from_whitespace_vocab(&["<unk>", "<|im_start|>", "<|im_end|>"])
                .with_chat_template(template);
            let chat = Chat {
                turns: &turns,
                generation_prompt: true,
                reasoning: Reasoning::On,
                tools: Some(&tools),
            };
            let prompt =
                render_chat_template("llm", &crate::qwen3::MODEL, &tok, None, &chat).unwrap();
            assert!(
                prompt.effective_prompt() == expected,
                "{name}:\n{}\nis not\n{expected}",
                prompt.effective_prompt()
            );
            let closed = Tools { choice: ToolChoice::Closed, ..tools.clone() };
            let chat = Chat { tools: Some(&closed), ..chat };
            let prompt =
                render_chat_template("llm", &crate::qwen3::MODEL, &tok, None, &chat).unwrap();
            assert!(prompt.effective_prompt() == expected, "{name}: it reads of them all the same");
            let none = Tools { choice: ToolChoice::None, ..tools.clone() };
            let chat = Chat { turns: &turns[..2], tools: Some(&none), ..chat };
            let prompt =
                render_chat_template("llm", &crate::qwen3::MODEL, &tok, None, &chat).unwrap();
            assert!(!prompt.effective_prompt().contains("get_weather"), "{name}");
        }
    }
}
