//! Official Qwen-Image 2.1 Prompt Enhancer (`PE-T2I` & `PE-I2I`) formatting & response parsing.
//!
//! Mirrors official upstream `QwenLM/Qwen-Image-2.1@ab96caa9` (`prompt_rewrite/pe_core.py` and
//! `prompt_rewrite/run_vllm.py`) and Cozy's `packages/qwen-image-2/qwen_image_2/rewriter.py`:
//! - Uses each enhancer checkpoint's own embedded `system_prompt.txt` asset verbatim (nothing
//!   prepended or rewritten in the system prompt).
//! - Appends Cozy's single RGBA transparency template instruction to the user turn (matching
//!   `Qwen/Qwen-Image-2.1` model card's "Transparent Image Generation (RGBA)").
//! - Uses official upstream sampling (`temperature = 1.0`, `top_p = 0.95`, `top_k = 20`,
//!   `presence_penalty = 1.5` for T2I / `0.0` for I2I, `max_tokens = 16256` for T2I / `24000`
//!   for I2I, `MAX_PIXELS = 1024 * 1024` for reference images).
//! - Parses thinking output (`<think>...</think>`) strictly so truncated thoughts never leak into
//!   generation prompts, extracting the last balanced JSON object with `rewritten_prompt` (or
//!   upstream's training typo `rewrited_prompt`) plus optional `wh_ratio` / `ratio_follow`.

use serde_json::Value;

/// Official upstream sampling temperature (`pe_core.Profile`).
pub const QWEN2_PE_TEMPERATURE: f32 = 1.0;
/// Official upstream nucleus sampling `top_p` (`pe_core.Profile`).
pub const QWEN2_PE_TOP_P: f32 = 0.95;
/// Official upstream `top_k` (`pe_core.Profile`).
pub const QWEN2_PE_TOP_K: i32 = 20;
/// Official upstream presence penalty for `PE-T2I` (`pe_core.PROFILES["t2i"]`).
pub const QWEN2_PE_T2I_PRESENCE_PENALTY: f32 = 1.5;
/// Official upstream presence penalty for `PE-I2I` (`pe_core.PROFILES["edit"]`).
pub const QWEN2_PE_I2I_PRESENCE_PENALTY: f32 = 0.0;
/// Official upstream decode budget (thought + answer) for `PE-T2I` (`pe_core.PROFILES["t2i"]`).
pub const QWEN2_PE_T2I_MAX_TOKENS: u32 = 16_256;
/// Official upstream decode budget (thought + answer) for `PE-I2I` (`pe_core.PROFILES["edit"]`).
pub const QWEN2_PE_I2I_MAX_TOKENS: u32 = 24_000;
/// Checkpoint asset name carrying Qwen's official `PE-T2I` or `PE-I2I` system prompt.
pub const QWEN2_PE_SYSTEM_PROMPT_ASSET: &str = "system_prompt.txt";
/// Maximum pixel area per reference image fed to `PE-I2I` (`pe_core.load_image`: `1024 * 1024`).
pub const QWEN2_PE_MAX_IMAGE_PIXELS: u64 = 1024 * 1024;
/// Default multimodal image placeholder understood by `cozy-llama` `libmtmd`.
pub const QWEN2_PE_MEDIA_MARKER: &str = "<__media__>";
/// Official Qwen3.5 stop tokens.
pub const QWEN2_PE_STOP_TOKENS: &[&str] = &["<|im_end|>", "<|endoftext|>"];

/// Cozy's single user-turn addition for RGBA transparency requests (Owner decision, 2026-11-19;
/// `packages/qwen-image-2/qwen_image_2/rewriter.py::TRANSPARENCY`, template from HF
/// `Qwen/Qwen-Image-2.1` "Transparent Image Generation (RGBA)").
pub const QWEN2_PE_TRANSPARENCY_INSTRUCTION: &str = "If this request asks for a transparent background, or for the background to be removed with nothing put in its place, write rewritten_prompt in Qwen-Image-2.1's transparency template: \"This is an RGBA image with transparency. <description>. The image has alpha channel and the background is transparent.\", and describe no backdrop, white background or checkerboard.";

/// Parsed Qwen-Image 2.1 Prompt Enhancer response (`pe_core.parse_answer`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen2PromptRewrite {
    /// Expanded prompt (`rewritten_prompt` or upstream's `rewrited_prompt`).
    pub prompt: String,
    /// Optional explicit aspect ratio (`"W:H"`) recommended by the enhancer.
    pub wh_ratio: Option<String>,
    /// Optional 1-based picture index (`<imageN>`) when `wh_ratio` is absent.
    pub ratio_follow: Option<usize>,
}

/// Shrink `(width, height)` proportionally to at most [`QWEN2_PE_MAX_IMAGE_PIXELS`] (`1024²`),
/// matching `pe_core.load_image` / `rewriter.py::reference`.
pub fn bound_qwen2_pe_image_size(width: u32, height: u32) -> (u32, u32) {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if width == 0 || height == 0 || pixels <= QWEN2_PE_MAX_IMAGE_PIXELS {
        return (width, height);
    }
    let scale = (QWEN2_PE_MAX_IMAGE_PIXELS as f64 / pixels as f64).sqrt();
    let nw = ((f64::from(width) * scale).floor() as u32).max(1);
    let nh = ((f64::from(height) * scale).floor() as u32).max(1);
    (nw, nh)
}

/// Format the official Qwen3.5 ChatML thinking prompt (`enable_thinking=True`) for
/// `Qwen-Image-2.1-PE-T2I` (`image_count == 0`) or `Qwen-Image-2.1-PE-I2I` (`image_count > 0`).
pub fn format_qwen2_pe_prompt(
    user_prompt: &str,
    system_prompt: &str,
    image_count: usize,
) -> String {
    let mut media_prefix = String::with_capacity(image_count * QWEN2_PE_MEDIA_MARKER.len());
    for _ in 0..image_count {
        media_prefix.push_str(QWEN2_PE_MEDIA_MARKER);
    }
    let user_text = format!(
        "{}\n\n{QWEN2_PE_TRANSPARENCY_INSTRUCTION}",
        user_prompt.trim()
    );
    format!(
        "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{media_prefix}{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n",
        system_prompt.trim()
    )
}

/// Split `<think>...</think>` reasoning from the final answer (`pe_core.split_thinking`).
///
/// When `prompt_opened_think` is `true` (or `<think>` appears) and no `</think>` closing tag is
/// present, the decode exhausted its token budget mid-thought and the answer is returned as `""`
/// so private reasoning is never rendered as an image prompt.
pub fn split_qwen2_pe_thinking(raw_output: &str, prompt_opened_think: bool) -> (&str, &str) {
    if let Some((before, after)) = raw_output.split_once("</think>") {
        let thought = before
            .split_once("<think>")
            .map_or(before, |(_, t)| t)
            .trim();
        return (thought, after.trim());
    }
    if prompt_opened_think || raw_output.contains("<think>") {
        let thought = raw_output
            .split_once("<think>")
            .map_or(raw_output, |(_, t)| t)
            .trim();
        return (thought, "");
    }
    ("", raw_output.trim())
}

fn balanced_json_spans(answer: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    for (i, ch) in answer.char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
            continue;
        }
        match ch {
            '"' if depth > 0 => quoted = true,
            '{' => {
                if depth == 0 {
                    start = i;
                }
                depth += 1;
            }
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    spans.push(&answer[start..=i]);
                }
            }
            _ => {}
        }
    }
    spans
}

fn is_unsigned_decimal(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let mut parts = s.split('.');
    let Some(int_part) = parts.next() else {
        return false;
    };
    if int_part.is_empty() || !int_part.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    match parts.next() {
        None => true,
        Some(frac_part) => {
            !frac_part.is_empty()
                && frac_part.bytes().all(|b| b.is_ascii_digit())
                && parts.next().is_none()
        }
    }
}

fn parse_positive_wh_ratio(raw: &str) -> Option<String> {
    let (lhs, rhs) = raw.split_once(':')?;
    let lhs = lhs.trim();
    let rhs = rhs.trim();
    if !is_unsigned_decimal(lhs) || !is_unsigned_decimal(rhs) {
        return None;
    }
    let w: f64 = lhs.parse().ok()?;
    let h: f64 = rhs.parse().ok()?;
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return None;
    }
    Some(format!("{lhs}:{rhs}"))
}

fn parse_ratio_follow(raw: &str, num_pictures: usize) -> Option<usize> {
    let trimmed = raw.trim();
    let inner = trimmed.strip_prefix("<image")?.strip_suffix('>')?;
    if inner.is_empty() || !inner.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: usize = inner.parse().ok()?;
    (1..=num_pictures).contains(&idx).then_some(idx)
}

fn parse_json_object(candidate: &str) -> Option<serde_json::Map<String, Value>> {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(candidate) {
        return Some(map);
    }
    // Lightweight trailing-comma cleanup for slightly malformed LLM JSON (`{"a": "b",}`).
    let trimmed = candidate.trim();
    if let Some(body) = trimmed.strip_suffix('}') {
        let cleaned_body = body.trim_end();
        if let Some(without_comma) = cleaned_body.strip_suffix(',') {
            let repaired = format!("{without_comma}}}");
            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&repaired) {
                return Some(map);
            }
        }
    }
    None
}

/// Parse a raw `Qwen-Image-2.1-PE-T2I` / `PE-I2I` decode response (`pe_core.parse_answer`).
///
/// Returns the last balanced JSON object containing a non-empty `"rewritten_prompt"` (or
/// upstream's `"rewrited_prompt"`), plus its optional `wh_ratio` or `ratio_follow`. Returns
/// `None` if thinking was unclosed or no valid JSON rewrite object was found.
pub fn parse_qwen2_pe_answer(
    raw_output: &str,
    num_pictures: usize,
    prompt_opened_think: bool,
) -> Option<Qwen2PromptRewrite> {
    let (_, answer) = split_qwen2_pe_thinking(raw_output, prompt_opened_think);
    if answer.is_empty() {
        return None;
    }
    for span in balanced_json_spans(answer).into_iter().rev() {
        let Some(map) = parse_json_object(span) else {
            continue;
        };
        let Some(prompt) = map
            .get("rewritten_prompt")
            .or_else(|| map.get("rewrited_prompt"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let wh_ratio = map
            .get("wh_ratio")
            .and_then(Value::as_str)
            .and_then(parse_positive_wh_ratio);
        let ratio_follow = if wh_ratio.is_some() {
            None
        } else {
            map.get("ratio_follow")
                .and_then(Value::as_str)
                .and_then(|s| parse_ratio_follow(s, num_pictures))
        };
        return Some(Qwen2PromptRewrite {
            prompt: prompt.to_owned(),
            wh_ratio,
            ratio_follow,
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen2_pe_prompt_format_matches_upstream_t2i_and_i2i() {
        let t2i = format_qwen2_pe_prompt("  a red barn in winter  ", "System T2I\n", 0);
        assert!(t2i.starts_with("<|im_start|>system\nSystem T2I<|im_end|>\n<|im_start|>user\n"));
        assert!(!t2i.contains(QWEN2_PE_MEDIA_MARKER));
        assert!(t2i.contains("a red barn in winter\n\n"));
        assert!(t2i.contains(QWEN2_PE_TRANSPARENCY_INSTRUCTION));
        assert!(t2i.ends_with("<|im_end|>\n<|im_start|>assistant\n<think>\n"));

        let i2i = format_qwen2_pe_prompt("put <image1> beside <image2>", "System I2I", 2);
        assert!(
            i2i.contains(
                "<|im_start|>user\n<__media__><__media__>put <image1> beside <image2>\n\n"
            )
        );
        assert_eq!(i2i.matches(QWEN2_PE_MEDIA_MARKER).count(), 2);
    }

    #[test]
    fn qwen2_pe_parser_extracts_last_json_handles_typo_and_rejects_unclosed_think() {
        // 1. Pre-opened think closed with `</think>`, multiple JSON blocks -> last valid wins.
        let raw = "analyzing {braces}...\n</think>\n{\"draft\": true}\n{\"rewritten_prompt\": \"A glowing {lantern} with \\\"gold\\\" trim\", \"wh_ratio\": \" 16 : 9 \"}";
        let parsed = parse_qwen2_pe_answer(raw, 0, true).expect("must parse");
        assert_eq!(parsed.prompt, "A glowing {lantern} with \"gold\" trim");
        assert_eq!(parsed.wh_ratio.as_deref(), Some("16:9"));
        assert_eq!(parsed.ratio_follow, None);

        // 2. Upstream misspelt `rewrited_prompt` + `ratio_follow` on I2I.
        let i2i_raw = "<think>planning edit</think>\n{\"rewrited_prompt\": \"Keep <image1> and change coat to crimson.\", \"ratio_follow\": \"<image2>\",}";
        let i2i =
            parse_qwen2_pe_answer(i2i_raw, 2, true).expect("must parse typo + trailing comma");
        assert_eq!(i2i.prompt, "Keep <image1> and change coat to crimson.");
        assert_eq!(i2i.wh_ratio, None);
        assert_eq!(i2i.ratio_follow, Some(2));

        // Out-of-bounds ratio_follow is ignored.
        let oob = parse_qwen2_pe_answer(i2i_raw, 1, true).expect("must parse");
        assert_eq!(oob.ratio_follow, None);

        // 3. Unclosed thought (token budget exhausted) returns None (never renders thinking).
        let unclosed = "still thinking {\"rewritten_prompt\": \"never finished\"}";
        assert!(parse_qwen2_pe_answer(unclosed, 0, true).is_none());

        // 4. `wh_ratio` takes precedence over `ratio_follow` (mutually exclusive per upstream).
        let both = "ok</think>{\"rewritten_prompt\": \"wide shot\", \"wh_ratio\": \"3:2\", \"ratio_follow\": \"<image1>\"}";
        let both_parsed = parse_qwen2_pe_answer(both, 1, true).expect("must parse");
        assert_eq!(both_parsed.wh_ratio.as_deref(), Some("3:2"));
        assert_eq!(both_parsed.ratio_follow, None);

        // 5. Stray unmatched quote in prose before `{...}` must not swallow the JSON span.
        let stray_quote = "ok</think>Here's a \"quote before JSON:\n{\"rewritten_prompt\": \"misty fjord at dawn\", \"wh_ratio\": \"16:9\"}";
        let stray_parsed =
            parse_qwen2_pe_answer(stray_quote, 0, true).expect("must parse after stray quote");
        assert_eq!(stray_parsed.prompt, "misty fjord at dawn");
        assert_eq!(stray_parsed.wh_ratio.as_deref(), Some("16:9"));
    }

    #[test]
    fn qwen2_pe_image_size_bounds_to_one_megapixel() {
        assert_eq!(bound_qwen2_pe_image_size(800, 600), (800, 600));
        assert_eq!(bound_qwen2_pe_image_size(1024, 1024), (1024, 1024));
        let (w, h) = bound_qwen2_pe_image_size(2048, 2048);
        assert_eq!((w, h), (1024, 1024));
        let (pw, ph) = bound_qwen2_pe_image_size(3000, 1500);
        assert!(u64::from(pw) * u64::from(ph) <= QWEN2_PE_MAX_IMAGE_PIXELS);
        assert!(pw > ph);
    }
}
