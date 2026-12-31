use std::sync::Arc;

use cozytensors::sha256::Sha256;

use crate::author::net::{AuthorError, AuthorResult};
use crate::author::text::TokenKind;
use crate::author::tool_calls::{CallForm, Calls, ToolChoice};
use crate::tokenizer::Tokenizer;

use super::contract::pack_mrope_planes;
use super::{
    Chat, Lm, Media, MediaInfo, MediaKind, MediaLayout, MediaModel, MediaPiece, MediaPositions,
    MediaSpan, Part, SlotFacts, Tokens, Turn, UserPart,
};

// ============================================================================
// Chat Templating (`Request::template`)
// ============================================================================

/// Default forced early-termination string when a model provides no custom [`ChatDialectSpec`].
pub(super) const DEFAULT_THOUGHT_CUT: &str = "\n</think>\n\n";

/// A prompt being rendered. Neighbouring words are joined before they are encoded, so their tokens
/// are those of the whole rendered string; only [`Self::control`] / [`Self::push_special`] can
/// emit control or special tokens.
pub struct PromptBuilder<'t> {
    tok: &'t Tokenizer,
    role: &'t str,
    media: Option<MediaModel>,
    slot_config: Option<&'t serde_json::Value>,
    ids: Vec<u32>,
    kinds: Vec<TokenKind>,
    positions: Vec<i32>,
    mrope_t: Vec<i32>,
    mrope_h: Vec<i32>,
    mrope_w: Vec<i32>,
    next_pos: i32,
    turn_boundaries: Vec<usize>,
    media_spans: Vec<MediaSpan>,
    media_layouts: Vec<MediaLayout>,
    unencoded: String,
    rendered: String,
    system_prefix_len: usize,
    generation_prefix: String,
    template_id: Option<String>,
}

impl<'t> PromptBuilder<'t> {
    /// Construct a standalone [`PromptBuilder`] over `tok` (without media resolution context).
    pub fn new(tok: &'t Tokenizer) -> Self {
        Self::new_for_role(tok, "", None, None)
    }

    pub(crate) fn new_for_role(
        tok: &'t Tokenizer,
        role: &'t str,
        media: Option<MediaModel>,
        slot_config: Option<&'t serde_json::Value>,
    ) -> Self {
        Self {
            tok,
            role,
            media,
            slot_config,
            ids: Vec::new(),
            kinds: Vec::new(),
            positions: Vec::new(),
            mrope_t: Vec::new(),
            mrope_h: Vec::new(),
            mrope_w: Vec::new(),
            next_pos: 0,
            turn_boundaries: Vec::new(),
            media_spans: Vec::new(),
            media_layouts: Vec::new(),
            unencoded: String::new(),
            rendered: String::new(),
            system_prefix_len: 0,
            generation_prefix: String::new(),
            template_id: None,
        }
    }

    /// Borrow the active tokenizer (e.g. to inspect `chat_template()` or look up token IDs).
    #[inline]
    pub fn tokenizer(&self) -> &'t Tokenizer {
        self.tok
    }

    /// Role name being rendered (e.g. `"llm"`).
    #[inline]
    pub fn role(&self) -> &'t str {
        self.role
    }

    /// Human-readable rendered prompt text accumulated so far.
    #[inline]
    pub fn rendered(&self) -> &str {
        &self.rendered
    }

    fn push(&mut self, id: u32, kind: TokenKind) {
        self.ids.push(id);
        self.kinds.push(kind);
        self.positions.push(self.next_pos);
        self.mrope_t.push(self.next_pos);
        self.mrope_h.push(self.next_pos);
        self.mrope_w.push(self.next_pos);
        self.next_pos += 1;
    }

    /// Words, which can never become a control token whatever they say.
    pub fn text(&mut self, s: &str) {
        self.unencoded.push_str(s);
        self.rendered.push_str(s);
    }

    /// The tokens written so far, every pending word encoded.
    pub fn len(&mut self) -> usize {
        if !self.unencoded.is_empty() {
            let words = std::mem::take(&mut self.unencoded);
            for id in self.tok.encode_with_special_parsing(&words, false) {
                self.push(id, TokenKind::Text);
            }
        }
        self.ids.len()
    }

    /// True if no tokens have been written yet (after flushing any pending words).
    pub fn is_empty(&mut self) -> bool {
        self.len() == 0
    }

    /// Emit a control token (or special-parsed token sequence) flushed cleanly against surrounding text.
    pub fn control(&mut self, s: &str) {
        self.len();
        self.rendered.push_str(s);
        if let Some(id) = self.tok.token_to_id(s) {
            self.push(id, TokenKind::Special);
            return;
        }
        for id in self.tok.encode_with_special_parsing(s, true) {
            self.push(id, TokenKind::Special);
        }
    }

    /// Emit one raw special token ID (e.g. a media delimiter token) without appending text.
    pub fn push_special(&mut self, id: u32) {
        self.len();
        self.push(id, TokenKind::Special);
    }

    /// Record the current token offset as a resumable conversation turn boundary.
    pub fn mark_turn_boundary(&mut self) {
        let at = self.len();
        self.turn_boundaries.push(at);
    }

    /// Open a ChatML turn (`<|im_start|>{role}\n`) at a resumable turn boundary.
    pub fn open(&mut self, role: &str) {
        self.open_bare(role);
        self.text("\n");
    }

    /// Open a ChatML turn without trailing newline (`<|im_start|>{role}`) at a turn boundary.
    pub fn open_bare(&mut self, role: &str) {
        self.mark_turn_boundary();
        self.control("<|im_start|>");
        self.text(role);
    }

    /// Close a ChatML turn (`<|im_end|>\n`).
    pub fn close(&mut self) {
        self.control("<|im_end|>");
        self.text("\n");
    }

    /// Record the token offset where the system prefix ends (used by headless text encoders).
    pub fn set_system_prefix_len(&mut self, len: usize) {
        self.system_prefix_len = len;
    }

    /// Record the trailing generation prefix (e.g. `"<think>\n"` or `"<think></think>"`).
    pub fn set_generation_prefix(&mut self, prefix: impl Into<String>) {
        self.generation_prefix = prefix.into();
    }

    /// Override the template identifier prefix hashed with `Tokenizer::chat_template()` on finish
    /// (e.g. `"chatml-qwen3/1"` -> `"chatml-qwen3/1:<8-hex>"`).
    pub fn set_template_id_prefix(&mut self, prefix: impl Into<String>) {
        self.template_id = Some(prefix.into());
    }

    /// Resolve a [`MediaLayout`] for `media` through the active model's [`MediaModel`].
    pub fn resolve_media_layout(&self, media: &Media) -> AuthorResult<MediaLayout> {
        let Some(mm) = self.media else {
            return Err(AuthorError::Unsupported {
                op: "Request::template".into(),
                detail: format!(
                    "role '{}' model has no MediaModel tower to accept multimodal input",
                    self.role
                ),
            });
        };
        let facts = SlotFacts::new(
            self.role,
            self.slot_config.cloned().unwrap_or(serde_json::Value::Null),
        );
        (mm.layout)(&facts, &media_to_info(media))
    }

    /// Emit `rows` vision placeholder tokens with 3D M-RoPE coordinates and advance `next_pos`.
    pub fn push_media_rows(&mut self, pad_token_id: u32, mp: &MediaPositions, rows: u32) {
        self.len();
        let rows = rows as usize;
        for r in 0..rows {
            let at = |axis: &[i32]| self.next_pos + axis.get(r).copied().unwrap_or(0);
            let (t, h, w) = (at(&mp.temporal), at(&mp.height), at(&mp.width));
            self.ids.push(pad_token_id);
            self.kinds.push(TokenKind::Vision);
            self.positions.push(t);
            self.mrope_t.push(t);
            self.mrope_h.push(h);
            self.mrope_w.push(w);
        }
        self.next_pos += mp.dims[0].max(mp.dims[1]).max(mp.dims[2]).max(1) as i32;
    }

    /// Record a completed media span and layout onto the prompt metadata.
    pub fn record_media(
        &mut self,
        media: &Media,
        layout: MediaLayout,
        span_start: usize,
        rows_total: usize,
    ) {
        self.media_spans.push(MediaSpan {
            media_index: self.media_spans.len(),
            media: media.clone(),
            start: span_start,
            len: self.ids.len() - span_start,
            digest: media.content_digest(),
        });
        self.media_layouts.push(layout);
        self.rendered.push_str(&format!("<|media:{rows_total}|>"));
    }

    /// Generic media emission helper: resolves layout via [`Self::resolve_media_layout`], emits
    /// special delimiters and media placeholder rows without dialect-specific text annotations.
    pub fn media(&mut self, media: &Media) -> AuthorResult<()> {
        let layout = self.resolve_media_layout(media)?;
        let span_start = self.len();
        let is_video = matches!(media, Media::Video { .. });
        let mut rows_total = 0usize;
        for piece in &layout.pieces {
            match piece {
                MediaPiece::Delimiter(delims) => {
                    self.len();
                    for &d in delims {
                        self.push_special(d);
                    }
                }
                MediaPiece::Span { positions: mp, rows, .. } => {
                    let names = if is_video {
                        ["<|video_pad|>", "<|image_pad|>"]
                    } else {
                        ["<|image_pad|>", "<|video_pad|>"]
                    };
                    let pad = names.iter().find_map(|n| self.tok.token_to_id(n)).unwrap_or(0);
                    self.push_media_rows(pad, mp, *rows);
                    rows_total += *rows as usize;
                }
            }
        }
        self.record_media(media, layout, span_start, rows_total);
        Ok(())
    }

    fn finish(mut self, role: &str, calls: Option<Calls>) -> AuthorResult<Tokens> {
        self.len();
        let prefix = self.template_id.as_deref().unwrap_or("chatml/1");
        let template_id = match self.tok.chat_template() {
            Some(tmpl) => {
                let mut h = Sha256::new();
                h.update(b"strassen.chat_template/1:");
                h.update(tmpl.as_bytes());
                let d = h.finish();
                format!("{prefix}:{:02x}{:02x}{:02x}{:02x}", d[0], d[1], d[2], d[3])
            }
            None => prefix.to_owned(),
        };
        let mrope_positions = (!self.media_spans.is_empty())
            .then(|| pack_mrope_planes(&self.mrope_t, &self.mrope_h, &self.mrope_w));
        let toks = Tokens::from_parts(
            self.ids,
            self.media_spans,
            self.kinds,
            self.positions,
            self.turn_boundaries,
            Some(role.to_owned()),
            Some(self.tok.vocab_size()),
            Some(template_id),
            self.generation_prefix,
            self.rendered,
            self.system_prefix_len,
        )
        .with_media_mrope(self.media_layouts, mrope_positions, self.next_pos);
        toks.validate_vocab(self.tok.vocab_size())?;
        Ok(Tokens { calls: calls.map(Arc::new), ..toks })
    }
}

/// Minimal architecture-neutral ChatML fallback used when `Lm::chat_dialect` is `None`.
pub(super) fn render_generic_chatml(
    chat: &Chat<'_>,
    form: Option<CallForm>,
    out: &mut PromptBuilder<'_>,
) -> AuthorResult<()> {
    let form = form.unwrap_or(CallForm::Json);
    let functions = chat
        .tools
        .filter(|tools| !tools.functions.is_empty() && tools.choice != ToolChoice::None)
        .map(|tools| tools.functions.as_slice());
    let write_parts = |out: &mut PromptBuilder<'_>, parts: &[UserPart<'_>]| -> AuthorResult<()> {
        for part in parts {
            match part {
                UserPart::Text(txt) => out.text(txt),
                UserPart::Media(media) => out.media(media)?,
            }
        }
        Ok(())
    };

    if let Some(functions) = functions
        && !matches!(chat.turns.first(), Some(Turn::System(_)))
    {
        out.control("<|im_start|>");
        out.text("system\n");
        form.write_functions(functions, out);
        out.close();
        let len = out.len();
        out.set_system_prefix_len(len);
    }

    for (turn_idx, turn) in chat.turns.iter().enumerate() {
        match turn {
            Turn::System(sys) => {
                out.control("<|im_start|>");
                out.text("system\n");
                out.text(sys);
                if turn_idx == 0
                    && let Some(functions) = functions
                {
                    if !sys.is_empty() {
                        out.text("\n\n");
                    }
                    form.write_functions(functions, out);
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
                let (mut words, mut made) = (false, 0);
                for part in *parts {
                    match part {
                        Part::Thinking(_) | Part::Calling(_) => {}
                        Part::Text(txt) => {
                            words |= !txt.is_empty();
                            out.text(txt);
                        }
                        Part::ToolCall { name, arguments, .. } => {
                            form.write_call(made, words, name, arguments, out)?;
                            made += 1;
                        }
                    }
                }
                out.close();
            }
            Turn::Tool { content, .. } => {
                let is_result = |at: usize| matches!(chat.turns.get(at), Some(Turn::Tool { .. }));
                form.open_result(turn_idx == 0 || !is_result(turn_idx - 1), out);
                write_parts(out, content)?;
                form.close_result(!is_result(turn_idx + 1), out);
            }
        }
    }

    if chat.generation_prompt {
        out.open("assistant");
    }
    Ok(())
}

/// Render `chat` through `model.chat_dialect` (or the minimal generic ChatML fallback when `None`),
/// recording turn boundaries and tool-call grammar metadata on the returned [`Tokens`].
pub fn render_chat_template(
    role: &str,
    model: &'static Lm,
    tok: &Tokenizer,
    slot_config: Option<&serde_json::Value>,
    chat: &Chat<'_>,
) -> AuthorResult<Tokens> {
    let tools = chat.tools.filter(|tools| !tools.functions.is_empty());
    let calls_used = chat.turns.iter().any(|turn| match turn {
        Turn::Tool { .. } => true,
        Turn::Assistant(parts) => parts.iter().any(|part| matches!(part, Part::ToolCall { .. })),
        _ => false,
    });
    let detected_form = match model.chat_dialect {
        Some(d) => (d.call_form)(tok.chat_template()),
        None => Some(CallForm::Json),
    };
    let form = match detected_form {
        None if tools.is_some() || calls_used => {
            return Err(AuthorError::Unsupported {
                op: "Request::template".into(),
                detail: format!("role '{role}': this checkpoint's chat template has no functions"),
            });
        }
        other => other,
    };
    let calls = tools
        .map(|tools| Calls::new(tools, form.unwrap_or(CallForm::Json)))
        .transpose()?;
    let mut out = PromptBuilder::new_for_role(tok, role, model.media, slot_config);
    match model.chat_dialect {
        Some(d) => (d.render)(chat, form, &mut out)?,
        None => render_generic_chatml(chat, form, &mut out)?,
    }
    out.finish(role, calls)
}

pub(super) fn media_to_info(media: &Media) -> MediaInfo {
    match media {
        Media::Image(img) => MediaInfo {
            kind: MediaKind::Image,
            width: img.width(),
            height: img.height(),
            frames: 1,
            fps: 0.0,
            sample_fps: None,
            frame_times: vec![0.0],
            samples: 0,
            sample_rate: 0,
            channels: 3,
        },
        Media::Video {
            video,
            fps,
            frame_times,
        } => {
            let v_fps = video.fps();
            let source_fps_f64 = if v_fps.num > 0 && v_fps.den > 0 {
                f64::from(v_fps.num) / f64::from(v_fps.den)
            } else {
                0.0
            };
            let source_fps = source_fps_f64 as f32;
            let requested_sample_fps = (*fps > 0.0 && fps.is_finite()).then_some(*fps);
            let effective_times = if !frame_times.is_empty() {
                frame_times.clone()
            } else {
                video.frame_times_secs()
            };
            MediaInfo {
                kind: MediaKind::Video,
                width: video.width(),
                height: video.height(),
                frames: video.frame_count(),
                fps: if source_fps.is_finite() && source_fps > 0.0 {
                    source_fps
                } else {
                    *fps
                },
                sample_fps: requested_sample_fps,
                frame_times: effective_times,
                samples: 0,
                sample_rate: 0,
                channels: 3,
            }
        }
        Media::Audio(audio) => MediaInfo {
            kind: MediaKind::Audio,
            width: 0,
            height: 0,
            frames: 0,
            fps: 0.0,
            sample_fps: None,
            frame_times: Vec::new(),
            samples: audio
                .duration_ms()
                .saturating_mul(u64::from(audio.sample_rate()))
                / 1000,
            sample_rate: audio.sample_rate(),
            channels: u32::from(audio.channels()),
        },
    }
}
