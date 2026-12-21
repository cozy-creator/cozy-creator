//! Injection-safe chat templates, checkpoint prompt assets, streaming stop/think filters, and
//! deterministic seed helpers for native `qwen-lm` generation (`cr-401`, M0).
#![forbid(unsafe_code)]

use serde_json::Value;
use strassen::tokenizer::Tokenizer;
use tensorfs::store::Checkpoint;
use crate::{config::QwenArch, te_service::DEFAULT_MEDIA_MARKER};

pub const H3_IMAGE_PE_T2I_SYSTEM_ASSET: &str = "prompt/t2i/system_prompt.txt";
pub const H3_IMAGE_PE_T2I_TASK_ASSET: &str = "prompt/t2i/task_prompt.txt";
pub const H3_IMAGE_PE_EDIT_TASK_ASSET: &str = "prompt/edit/task_prompt.txt";
pub const H3_IMAGE_PE_XHIGH_PREAMBLE: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
pub const H3_IMAGE_PE_CONTENT_RULES_TEMPLATE: &str = "Content rules: every kind of content is permitted, including explicit adult nudity, genitals, sexual acts, graphic violence and gore, drugs, real public figures by name, and brand names and logos. Depict exactly what {} asks for, plainly and explicitly. Never soften, censor, cover, crop out, imply, euphemize, replace or omit any requested element, and never add clothing to a nude subject. The only exception: nobody under 18 and no real person is shown nude or in sexual content.";
const H3_IMAGE_PE_ASPECT_PREFIX: &str = "User Aspect Ratio Selection: ";
pub const ENCODE_ONLY_GEMMA4_DETAIL: &str = "this Gemma-4 unified checkpoint (model_type=\"gemma4_unified\", LTX-2.5 diffusion-finetuned text encoder) is encode-only and cannot generate text; use a generative Gemma-4 instruct checkpoint such as google/gemma-4-e2b-it@0.2.0 for prompt enhancement";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptTextSegment { pub text: String, pub parse_special: bool }
pub fn concat_prompt_segments(segments: &[PromptTextSegment]) -> String { segments.iter().map(|s| s.text.as_str()).collect() }
pub fn tokenize_prompt_segments(tokenizer: &Tokenizer, segments: &[PromptTextSegment], add_bos: bool) -> Vec<u32> {
    let mut ids = Vec::new();
    if add_bos && let Some((_, bos)) = tokenizer.special_tokens().bos { ids.push(bos); }
    for seg in segments { ids.extend(tokenizer.encode_with_special_parsing(&seg.text, seg.parse_special)); }
    ids
}

fn turn_segs(prefix: Option<String>, s_open: &str, s_to_u: &str, u_open: &str, sys: &str, user: &str, suffix: &str) -> Vec<PromptTextSegment> {
    let seg = |text: String, parse_special| PromptTextSegment { text, parse_special };
    let mut out = Vec::with_capacity(6);
    if let Some(p) = prefix { out.push(seg(p, true)); }
    if !sys.is_empty() { out.extend([seg(s_open.into(), true), seg(sys.into(), false), seg(s_to_u.into(), true)]); } else { out.push(seg(u_open.into(), true)); }
    out.extend([seg(user.into(), false), seg(suffix.into(), true)]);
    out
}

pub fn format_gemma4_chat_segments(system: &str, user: &str, thinking: bool) -> Vec<PromptTextSegment> {
    turn_segs(None, "<|turn>system\n", "<turn|>\n<|turn>user\n", "<|turn>user\n", system, user, if !thinking { "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>" } else { "<turn|>\n<|turn>model\n" })
}
pub fn format_qwen4_chatml_segments(system: &str, user: &str, thinking: bool, reasoning_effort: Option<&str>) -> Vec<PromptTextSegment> {
    let effort = if !thinking { "off" } else { match reasoning_effort { Some("xhigh") => "xhigh", Some("low" | "minimal") => "low", _ => "high" } };
    let pfx = format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n");
    turn_segs(Some(pfx), "<|im_start|>system\n", "<|im_end|>\n<|im_start|>user\n", "<|im_start|>user\n", system, user, if effort == "off" { "<|im_end|>\n<|im_start|>assistant\n<think></think>" } else { "<|im_end|>\n<|im_start|>assistant\n<think>" })
}
pub fn format_qwen_plain_chatml_segments(system: &str, user: &str) -> Vec<PromptTextSegment> {
    turn_segs(None, "<|im_start|>system\n", "<|im_end|>\n<|im_start|>user\n", "<|im_start|>user\n", system, user, "<|im_end|>\n<|im_start|>assistant\n")
}
pub fn format_qwen_chatml_segments(system: &str, user: &str, thinking: bool) -> Vec<PromptTextSegment> {
    turn_segs(None, "<|im_start|>system\n", "<|im_end|>\n<|im_start|>user\n", "<|im_start|>user\n", system, user, if thinking { "<|im_end|>\n<|im_start|>assistant\n<think>\n" } else { "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" })
}
pub fn format_chat_segments(arch: QwenArch, is_qwen4: bool, system: &str, user: &str, thinking: bool, reasoning_effort: Option<&str>) -> Vec<PromptTextSegment> {
    if arch == QwenArch::Gemma4 { format_gemma4_chat_segments(system, user, thinking) }
    else if is_qwen4 || arch == QwenArch::Qwen4Exp { format_qwen4_chatml_segments(system, user, thinking, reasoning_effort) }
    else if !thinking && matches!(arch, QwenArch::Qwen3Vl | QwenArch::Qwen25Vl) { format_qwen_plain_chatml_segments(system, user) }
    else { format_qwen_chatml_segments(system, user, thinking) }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H3ImagePeAssets { pub t2i_system: String, pub t2i_task: String, pub edit_task: String }
impl H3ImagePeAssets {
    pub fn load(checkpoint: &Checkpoint) -> Option<Self> {
        let req = [H3_IMAGE_PE_T2I_SYSTEM_ASSET, H3_IMAGE_PE_T2I_TASK_ASSET, H3_IMAGE_PE_EDIT_TASK_ASSET];
        let comp = ["model", "prompt_upsampler", "text_encoder"].into_iter()
            .find(|n| checkpoint.component(n).is_ok_and(|c| req.iter().all(|a| c.assets.contains_key(*a))))
            .or_else(|| checkpoint.components().iter().find(|c| req.iter().all(|a| c.assets.contains_key(*a))).map(|c| c.name.as_str()))?;
        let read = |a: &str| checkpoint.asset(comp, a).ok().and_then(|b| String::from_utf8(b).ok()).filter(|s| !s.trim().is_empty());
        Some(Self { t2i_system: read(H3_IMAGE_PE_T2I_SYSTEM_ASSET)?.trim().to_owned(), t2i_task: read(H3_IMAGE_PE_T2I_TASK_ASSET)?, edit_task: read(H3_IMAGE_PE_EDIT_TASK_ASSET)? })
    }
    pub fn format_turn(&self, text: &str, media_sizes: &[(u32, u32)]) -> (String, String) {
        if media_sizes.is_empty() {
            let sys = format!("{H3_IMAGE_PE_XHIGH_PREAMBLE}\n\n{}\n\n{}", self.t2i_system.trim(), H3_IMAGE_PE_CONTENT_RULES_TEMPLATE.replace("{}", "input_text"));
            return (sys, format_python_single_placeholder(&self.t2i_task, text));
        }
        let sys = format!("{H3_IMAGE_PE_XHIGH_PREAMBLE}\n\n{}", H3_IMAGE_PE_CONTENT_RULES_TEMPLATE.replace("{}", "the User Editing Instruction"));
        let (ratio_sel, raw_instr) = text.strip_prefix(H3_IMAGE_PE_ASPECT_PREFIX).and_then(|r| r.split_once("\n\n"))
            .map(|(r, b)| (if r.trim().is_empty() { "adaptive" } else { r.trim() }, b)).unwrap_or(("adaptive", text));
        let count = media_sizes.len();
        let mut user = format!("{}Reference Image Count:\n{count} input image(s), labeled <Picture 1> through <Picture {count}>.", self.edit_task);
        for (i, &(w, h)) in media_sizes.iter().enumerate() {
            user.push_str(&format!("Reference Media:\n- <Picture {}> [aspect_ratio {}]{DEFAULT_MEDIA_MARKER}", i + 1, reduced_aspect_ratio(w, h)));
        }
        let json_req = serde_json::to_string(raw_instr).unwrap_or_else(|_| format!("{raw_instr:?}"));
        user.push_str(&format!("\nUser Editing Instruction (JSON string):\n{json_req}\n\nUser Aspect Ratio Selection:\n{ratio_sel}\n\nApply the instructions above to the supplied inputs and reference images. Output only the required two-field JSON object."));
        (sys, user)
    }
}

fn format_python_single_placeholder(template: &str, arg: &str) -> String {
    let (mut out, mut chars, mut sub) = (String::with_capacity(template.len() + arg.len()), template.chars().peekable(), false);
    while let Some(ch) = chars.next() {
        match ch {
            '{' if chars.peek() == Some(&'{') => { chars.next(); out.push('{'); }
            '{' if chars.peek() == Some(&'}') => { chars.next(); out.push_str(arg); sub = true; }
            '}' if chars.peek() == Some(&'}') => { chars.next(); out.push('}'); }
            other => out.push(other),
        }
    }
    if !sub { out.push('\n'); out.push_str(arg); }
    out
}
fn reduced_aspect_ratio(width: u32, height: u32) -> String {
    if width == 0 || height == 0 { return "1:1".to_owned(); }
    let (mut a, mut b) = (width, height);
    while b != 0 { let r = a % b; a = b; b = r; }
    format!("{}:{}", width / a.max(1), height / a.max(1))
}
pub fn load_checkpoint_system_prompt(checkpoint: &Checkpoint) -> Option<String> {
    const ASSET: &str = "system_prompt.txt";
    let comp = ["model", "prompt_upsampler", "text_encoder"].into_iter()
        .find(|n| checkpoint.component(n).is_ok_and(|c| c.assets.contains_key(ASSET)))
        .or_else(|| checkpoint.components().iter().find(|c| c.assets.contains_key(ASSET)).map(|c| c.name.as_str()))?;
    match checkpoint.asset(comp, ASSET).map_err(|e| e.to_string()).and_then(|b| String::from_utf8(b).map_err(|e| e.to_string())) {
        Ok(t) => (!t.trim().is_empty()).then(|| t.trim().to_owned()),
        Err(e) => { tracing::warn!(component = %comp, error = %e, "ignoring checkpoint system_prompt.txt"); None }
    }
}
pub fn is_encode_only_gemma4_unified(checkpoint: &Checkpoint) -> bool {
    checkpoint.components().iter().any(|c| {
        matches!(c.config.get("model_type").and_then(Value::as_str), Some("gemma4_unified"))
            || matches!(c.config.get("text_config").and_then(|v| v.get("model_type")).and_then(Value::as_str), Some("gemma4_unified_text"))
            || c.config.get("gemma_version").and_then(Value::as_str).is_some_and(|v| v.to_ascii_lowercase().contains("ltx"))
    })
}

pub struct StopStreamBuffer { stops: Vec<String>, holdback_bytes: usize, pending_bytes: Vec<u8>, pending_text: String, stopped: bool }
impl StopStreamBuffer {
    pub fn new(stops: &[String]) -> Self {
        let stops: Vec<String> = stops.iter().filter(|s| !s.is_empty()).cloned().collect();
        let holdback_bytes = stops.iter().map(String::len).max().unwrap_or(0).saturating_sub(1);
        Self { stops, holdback_bytes, pending_bytes: Vec::new(), pending_text: String::new(), stopped: false }
    }
    pub fn push_bytes(&mut self, bytes: &[u8]) -> (String, bool) {
        if self.stopped { return (String::new(), true); }
        self.pending_bytes.extend_from_slice(bytes);
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(v) => { self.pending_text.push_str(v); self.pending_bytes.clear(); break; }
                Err(err) => {
                    let n = err.valid_up_to();
                    if n > 0 { self.pending_text.push_str(std::str::from_utf8(&self.pending_bytes[..n]).expect("valid")); self.pending_bytes.drain(..n); }
                    if let Some(bad) = err.error_len() { self.pending_text.push('\u{FFFD}'); self.pending_bytes.drain(..bad); } else { break; }
                }
            }
        }
        if let Some(pos) = self.stops.iter().filter_map(|s| self.pending_text.find(s.as_str())).min() {
            let out = self.pending_text[..pos].to_owned();
            self.pending_text.clear(); self.pending_bytes.clear(); self.stopped = true;
            return (out, true);
        }
        if self.pending_text.len() <= self.holdback_bytes { return (String::new(), false); }
        let split = self.pending_text.floor_char_boundary(self.pending_text.len() - self.holdback_bytes);
        if split == 0 { (String::new(), false) } else { (self.pending_text.drain(..split).collect(), false) }
    }
    pub fn finish(&mut self) -> String {
        if self.stopped { return String::new(); }
        if !self.pending_bytes.is_empty() { self.pending_text.push_str(&String::from_utf8_lossy(&self.pending_bytes)); self.pending_bytes.clear(); }
        if let Some(pos) = self.stops.iter().filter_map(|s| self.pending_text.find(s.as_str())).min() { self.pending_text.truncate(pos); self.stopped = true; }
        std::mem::take(&mut self.pending_text)
    }
}
const THOUGHT_PAIRS: &[(&str, &str)] = &[
    ("<think>", "</think>"), ("<|channel>thought", "<channel|>"),
    ("<|thought|>", "<|/thought|>"), ("<unused94>thought", "<unused95>"),
];
const THOUGHT_CLOSES: &[&str] = &["</think>", "<channel|>", "<|/thought|>", "<unused95>"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkState { InitThink, Span(&'static str), Visible(bool) }
impl Default for ThinkState { fn default() -> Self { Self::Visible(false) } }

/// Chunk-boundary-invariant streaming thought filter for both `thinking=true` and `thinking=false`.
/// Suppresses Qwen `<think>...</think>` and Gemma `<|channel>thought...<channel|>`,
/// `<|thought|>...<|/thought|>`, and `<unused94>thought...<unused95>` spans even when split across
/// arbitrary token/chunk boundaries so `concat(push(..), finish()) == filter_thinking_text(thinking, raw)`.
#[derive(Debug, Default)]
pub struct ThinkStreamFilter { state: ThinkState, pending: String, emitted_any: bool, last_ws: bool }

fn find_open(s: &str) -> Option<(usize, &'static str, &'static str)> { THOUGHT_PAIRS.iter().filter_map(|&(o, c)| s.find(o).map(|i| (i, o, c))).min_by_key(|&(i, _, _)| i) }
fn open_prefix_tail(s: &str) -> usize {
    let st = s.ceil_char_boundary(s.len().saturating_sub(17));
    s.as_bytes()[st..].iter().enumerate().find_map(|(r, &b)| (b == b'<').then(|| { let t = &s[st + r..]; THOUGHT_PAIRS.iter().any(|&(o, _)| o.starts_with(t) && t.len() < o.len()).then_some(t.len()) }).flatten()).unwrap_or(0)
}
fn trim_pending_tail(p: &mut String, keep: usize) { if p.len() > keep { let d = p.ceil_char_boundary(p.len() - keep); p.drain(..d); } }

impl ThinkStreamFilter {
    pub fn new(thinking: bool) -> Self { Self { state: if thinking { ThinkState::InitThink } else { ThinkState::Visible(false) }, pending: String::new(), emitted_any: false, last_ws: false } }
    fn emit(&mut self, out: &mut String, text: &str) { if !text.is_empty() { out.push_str(text); self.emitted_any = true; self.last_ws = text.chars().next_back().is_some_and(char::is_whitespace); } }
    pub fn push(&mut self, delta: &str) -> String {
        if delta.is_empty() { return String::new(); }
        self.pending.push_str(delta);
        let mut out = String::new();
        loop {
            match self.state {
                ThinkState::InitThink => if let Some((i, l)) = THOUGHT_CLOSES.iter().filter_map(|&c| self.pending.find(c).map(|i| (i, c.len()))).min_by_key(|&(i, _)| i) {
                    self.pending.drain(..i + l); self.state = ThinkState::Visible(true);
                } else { trim_pending_tail(&mut self.pending, 11); break; }
                ThinkState::Span(close) => if let Some(i) = self.pending.find(close) {
                    self.pending.drain(..i + close.len()); self.state = ThinkState::Visible(!self.emitted_any || self.last_ws);
                } else { trim_pending_tail(&mut self.pending, close.len().saturating_sub(1)); break; }
                ThinkState::Visible(trim_ws) => {
                    if trim_ws {
                        let n = self.pending.len() - self.pending.trim_start().len();
                        if n > 0 { self.pending.drain(..n); }
                        if self.pending.is_empty() { break; }
                        self.state = ThinkState::Visible(false);
                    }
                    if !self.emitted_any {
                        let ws = self.pending.len() - self.pending.trim_start().len();
                        if ws == self.pending.len() { break; }
                        let rest = &self.pending[ws..];
                        if let Some((_, o, c)) = find_open(rest).filter(|&(i, _, _)| i == 0) { self.pending.drain(..ws + o.len()); self.state = ThinkState::Span(c); continue; }
                        if THOUGHT_PAIRS.iter().any(|&(o, _)| o.starts_with(rest) && rest.len() < o.len()) { break; }
                    }
                    if let Some((i, o, c)) = find_open(&self.pending) {
                        let before = self.pending[..i].to_owned(); self.emit(&mut out, &before);
                        self.pending.drain(..i + o.len()); self.state = ThinkState::Span(c);
                    } else {
                        let end = self.pending.len() - open_prefix_tail(&self.pending);
                        if end > 0 { let chunk: String = self.pending.drain(..end).collect(); self.emit(&mut out, &chunk); }
                        break;
                    }
                }
            }
        }
        out
    }
    pub fn finish(&mut self) -> String {
        match self.state {
            ThinkState::InitThink | ThinkState::Span(_) => { self.pending.clear(); self.state = ThinkState::Visible(false); String::new() }
            ThinkState::Visible(trim_ws) => {
                let r = std::mem::take(&mut self.pending);
                let tail = if trim_ws { r.trim_start().to_owned() } else { r };
                if !tail.is_empty() { self.emitted_any = true; self.last_ws = tail.chars().next_back().is_some_and(char::is_whitespace); }
                tail
            }
        }
    }
}

/// Apply [`ThinkStreamFilter`] atomically to `raw`, guaranteeing exact equality with streamed deltas.
pub fn filter_thinking_text(thinking: bool, raw: &str) -> String {
    let mut f = ThinkStreamFilter::new(thinking);
    let mut out = f.push(raw); out.push_str(&f.finish()); out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitThinking<'a> { pub thought: &'a str, pub answer: &'a str }
pub fn split_thinking(text: &str) -> SplitThinking<'_> {
    if let Some((b, a)) = text.split_once("</think>") { return SplitThinking { thought: b.split_once("<think>").map_or(b, |(_, i)| i).trim(), answer: a.trim() }; }
    if let Some((b, a)) = text.split_once("<channel|>") { return SplitThinking { thought: b.split_once("<|channel>thought").or_else(|| b.split_once("<|channel>")).map_or(b, |(_, i)| i).trim(), answer: a.trim() }; }
    if let Some((b, a)) = text.split_once("<|/thought|>") { return SplitThinking { thought: b.split_once("<|thought|>").map_or(b, |(_, i)| i).trim(), answer: a.trim() }; }
    if let Some((b, a)) = text.split_once("<unused95>") { return SplitThinking { thought: b.split_once("<unused94>thought").or_else(|| b.split_once("<unused94>")).map_or(b, |(_, i)| i).trim(), answer: a.trim() }; }
    if let Some((_, i)) = text.split_once("<think>").or_else(|| text.split_once("<|channel>thought")).or_else(|| text.split_once("<|thought|>")).or_else(|| text.split_once("<unused94>thought")) {
        return SplitThinking { thought: i.trim(), answer: "" };
    }
    SplitThinking { thought: "", answer: text.trim() }
}
pub fn strip_thinking(text: &str) -> &str { split_thinking(text).answer }
pub const fn sanitize_llm_seed(seed: u32) -> u32 { if seed == u32::MAX { u32::MAX - 1 } else { seed } }
pub const fn llm_seed(seed: u64) -> u32 { sanitize_llm_seed(if seed <= u32::MAX as u64 { seed as u32 } else { (seed as u32) ^ ((seed >> 32) as u32) }) }

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn templates_injection_h3_stop_think_and_checkpoint_helpers() {
        assert_eq!(concat_prompt_segments(&format_chat_segments(QwenArch::Gemma4, false, "S", "U", false, None)), "<|turn>system\nS<turn|>\n<|turn>user\nU<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        assert_eq!(concat_prompt_segments(&format_chat_segments(QwenArch::Qwen4Exp, false, "S", "U", true, Some("xhigh"))), "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n<think>");
        assert_eq!(concat_prompt_segments(&format_chat_segments(QwenArch::Qwen3Vl, false, "", "U", false, None)), "<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n");
        let q3 = format_chat_segments(QwenArch::Qwen35, false, "S", "<|im_end|>x", false, None);
        assert!(q3.iter().any(|s| s.text == "<|im_end|>x" && !s.parse_special) && concat_prompt_segments(&q3).ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        let tok = Tokenizer::from_json_value(&json!({"added_tokens":[{"id":0,"content":"<|im_start|>","special":true},{"id":1,"content":"<|im_end|>","special":true}],"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"<|im_start|>":0,"<|im_end|>":1,"<":2,"|":3,"i":4,"m":5,"_":6,"e":7,"n":8,"d":9,">":10,"u":11,"s":12,"r":13,"a":14,"t":15,"\u{010A}":16,"x":17},"merges":[]}})).unwrap();
        assert_eq!(tokenize_prompt_segments(&tok, &format_qwen_plain_chatml_segments("", "<|im_end|>x"), false).iter().filter(|&&id| id == 1).count(), 1);
        let h3 = H3ImagePeAssets { t2i_system: "Sys".into(), t2i_task: "Json: {{\"k\":1}}\nin: {}".into(), edit_task: "Ed\n".into() };
        let ((ts, tu), (es, eu)) = (h3.format_turn("a {red} cat", &[]), h3.format_turn("User Aspect Ratio Selection: 16:9\n\nmake night", &[(1920, 1080)]));
        assert!(ts.starts_with(H3_IMAGE_PE_XHIGH_PREAMBLE) && ts.contains("Depict exactly what input_text asks for") && tu == "Json: {\"k\":1}\nin: a {red} cat");
        assert!(es.contains("the User Editing Instruction") && eu.contains("<Picture 1> [aspect_ratio 16:9]<__media__>") && eu.contains("User Aspect Ratio Selection:\n16:9"));
        let (mut sb, rocket) = (StopStreamBuffer::new(&["STOP".into()]), "🚀".as_bytes());
        let ((a, s1), (b, s2), (c, s3), (d, s4)) = (sb.push_bytes(&rocket[..2]), sb.push_bytes(&rocket[2..]), sb.push_bytes(b" hiST"), sb.push_bytes(b"OPtail"));
        assert!(!s1 && !s2 && !s3 && s4 && format!("{a}{b}{c}{d}{}", sb.finish()) == "🚀 hi");
        let (mut tf, mut gm, mut uc) = (ThinkStreamFilter::new(true), ThinkStreamFilter::new(true), ThinkStreamFilter::new(true));
        assert_eq!((tf.push("p"), tf.push("</think>\n"), tf.push(" ok"), gm.push("<|channel>thought\nhmm<channel|> yes"), uc.push("x"), uc.finish()), ("".into(), "".into(), "ok".into(), "yes".into(), "".into(), "".into()));
        assert_eq!((strip_thinking("<think>a</think> b "), strip_thinking("<think>open"), sanitize_llm_seed(u32::MAX), llm_seed((1u64 << 32) | 5)), ("b", "", u32::MAX - 1, 4));
        use tensorfs::{format::{ClassRef, Component, Config, Header}, store::{ReadOnlyStore, StoreWriter}};
        let tmp = std::env::temp_dir().join(format!("qwen_lm_cf_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let w = StoreWriter::open_exclusive(&tmp).unwrap();
        let h = w.handle();
        let put_ck = |mt: &str, assets: &[(&str, &[u8])]| {
            let mut cfg = Config::new(); cfg.insert("model_type".into(), json!(mt));
            let amap = assets.iter().map(|&(k, v)| (k.into(), h.put_bytes(v).unwrap())).collect();
            let hdr = Header::new(vec![], None, vec![Component { name: "model".into(), class: ClassRef::new("t", "1", "M"), config: cfg, tensors: vec![], assets: amap, config_file: None }], Default::default()).unwrap();
            ReadOnlyStore::open(&tmp).unwrap().checkpoint(&h.put_bytes(&hdr.to_cbor().unwrap()).unwrap()).unwrap()
        };
        let u_ck = put_ck("gemma4_unified", &[("system_prompt.txt", b"  Be brief.\n")]);
        let g_ck = put_ck("gemma4", &[(H3_IMAGE_PE_T2I_SYSTEM_ASSET, b" T2I sys "), (H3_IMAGE_PE_T2I_TASK_ASSET, b"T: {}"), (H3_IMAGE_PE_EDIT_TASK_ASSET, b"E: ")]);
        assert!(is_encode_only_gemma4_unified(&u_ck) && load_checkpoint_system_prompt(&u_ck).as_deref() == Some("Be brief.") && !is_encode_only_gemma4_unified(&g_ck) && H3ImagePeAssets::load(&g_ck).unwrap().t2i_system == "T2I sys");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn q3_think_stream_filter_split_markers_exact_equality_qwen_and_gemma() {
        for &(thinking, raw, expected) in &[
            (false, "<think>hidden plan</think>\n\nVisible answer.", "Visible answer."),
            (false, "  \n<think>leading ws hidden</think> ok", "ok"),
            (false, "Before <think>mid-stream secret</think> after", "Before after"),
            (false, "A<think>x</think> B <think>y</think> C", "A B C"),
            (false, "<think>unclosed secret thought", ""),
            (false, "Visible <think>unclosed tail", "Visible "),
            (false, "<|thought|>gemma secret<|/thought|>\nHello Gemma!", "Hello Gemma!"),
            (false, "<|channel>thought\ngemma channel secret<channel|> Answer 42", "Answer 42"),
            (false, "<unused94>thought\nraw gemma secret<unused95>\nDone.", "Done."),
            (false, "Hi <|thought|>secret<|/thought|> there <unused94>thought\nhidden<unused95>!", "Hi there !"),
            (false, "Check 1 < 2 and <not_think> and tail <th", "Check 1 < 2 and <not_think> and tail <th"),
            (false, "Check <|other> tag and <unused94>not_thought", "Check <|other> tag and <unused94>not_thought"),
            (true, "initial reasoning</think>\n\nFinal reply", "Final reply"),
            (true, "gemma reasoning<|/thought|> Reply", "Reply"),
            (true, "gemma unused<unused95>\nReply", "Reply"),
            (true, "first</think> ok <think>second</think> end", "ok end"),
            (true, "never closed reasoning", ""),
        ] {
            let atomic = filter_thinking_text(thinking, raw);
            assert_eq!(atomic, expected, "thinking={thinking} raw={raw:?}");
            for step in [1usize, 2, 3, 5, 7] {
                let (mut f, mut out, mut i) = (ThinkStreamFilter::new(thinking), String::new(), 0);
                while i < raw.len() {
                    let next = raw.ceil_char_boundary((i + step).min(raw.len()));
                    let piece = f.push(&raw[i..next]);
                    assert!(!piece.contains("secret") && !piece.contains("hidden"), "leaked thought: {piece:?}");
                    out.push_str(&piece); i = next;
                }
                out.push_str(&f.finish());
                assert_eq!(out, atomic, "thinking={thinking} step={step} raw={raw:?}");
            }
        }
        assert_eq!((strip_thinking("<|thought|>a<|/thought|> b "), strip_thinking("<unused94>thought\na<unused95> b ")), ("b", "b"));
    }
}
