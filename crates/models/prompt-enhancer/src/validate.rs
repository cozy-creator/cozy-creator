//! Strict output sanitization and invariant validation for `_/prompt-enhancer/enhance`
//! (`cl-1454`, moved out of `crates/api/src/canonical_prompt.rs` in `cl-1496`).

use std::{collections::HashSet, fmt};

use api::{
    canonical_prompt::{CanonicalPrompt, contains_media_label},
    think::{has_unclosed_think_block, strip_think_blocks},
};

/// Strict sanity failure returned by [`validate_enhanced_output`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValidationError {
    Empty,
    UnclosedThink,
    LeakedReasoning(&'static str),
    ChatbotChatter(&'static str),
    MissingMediaLabel(String),
    UnrequestedDialogue(&'static str),
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("enhancer returned empty output"),
            Self::UnclosedThink => f.write_str("enhancer returned an unclosed <think> block"),
            Self::LeakedReasoning(marker) => {
                write!(f, "enhancer leaked chain-of-thought reasoning ({marker:?})")
            }
            Self::ChatbotChatter(phrase) => {
                write!(f, "enhancer returned chatbot/refusal chatter ({phrase:?})")
            }
            Self::MissingMediaLabel(label) => {
                write!(f, "enhancer dropped required media reference label {label:?}")
            }
            Self::UnrequestedDialogue(marker) => {
                write!(
                    f,
                    "enhancer hallucinated unrequested dialogue or speaker tag ({marker:?})"
                )
            }
        }
    }
}

impl std::error::Error for ValidationError {}

/// Leading conversational preambles that indicate meta-chatter rather than a visual prompt.
const CHATTER_PREFIXES: &[&str] = &[
    "yes, that's correct",
    "yes, that is correct",
    "sure, here",
    "sure! here",
    "certainly! here",
    "certainly, here",
    "of course! here",
    "of course, here",
    "here is the enhanced",
    "here's the enhanced",
    "here is the rewritten",
    "here's the rewritten",
    "here is your enhanced",
    "here's your enhanced",
    "here is your prompt",
    "here's your prompt",
    "i'm sorry, i cannot",
    "i'm sorry, i can't",
    "i am sorry, i cannot",
    "i am sorry, i can't",
    "i apologize, but i cannot",
    "i cannot fulfill",
    "i can't fulfill",
    "i cannot assist",
    "i can't assist",
    "i cannot generate",
    "i can't generate",
    "as an ai",
];

/// Anywhere-in-output chatbot sign-offs or refusal phrases that never belong in an image/video prompt.
const CHATTER_SUBSTRINGS: &[&str] = &[
    "let me know if you'd like",
    "let me know if you would like",
    "let me know if you want",
    "let me know if you need",
    "would you like me to",
    "feel free to ask",
    "hope this helps",
    "is there anything else i can help",
    "as an ai language model",
    "as an ai assistant",
    "i cannot fulfill this request",
    "i can't fulfill this request",
    "i cannot comply with",
    "i can't comply with",
];

/// Leading chain-of-thought / scratchpad meta-analysis preambles (caught on `qwen2_e5_outpaint`).
const COT_PREFIXES: &[&str] = &[
    "let me carefully",
    "let me analyze",
    "let me examine",
    "let me inspect",
    "let me break down",
    "let me think",
    "let's analyze",
    "let's carefully",
    "let's examine",
    "let's break down",
    "first, let's",
    "first, let me",
    "thinking process:",
    "thought process:",
    "edge scan:",
    "user instruction:",
    "now let me compose",
    "let me draft:",
];

/// Line-leading scratchpad section headers that never belong in a final generative prompt.
const COT_LINE_PREFIXES: &[&str] = &[
    "edge scan:",
    "user instruction:",
    "thinking process:",
    "thought process:",
    "now let me compose",
    "let me draft:",
];

/// Anywhere-in-output meta-analysis phrases or leaked tool-call blocks that indicate scratchpad
/// monologue rather than a clean visual prompt.
const COT_SUBSTRINGS: &[&str] = &[
    "let me carefully analyze",
    "now let me compose the rewritten",
    "<tool_call>",
    "</tool_call>",
    "<function=",
];

/// Strip closed `<think>...</think>` reasoning blocks, reject unclosed reasoning blocks, empty
/// output, leaked chain-of-thought scratchpads, and chatbot refusal/chatter, unwrap a benign
/// leading markdown heading/bold title line, deduplicate exact repeated paragraphs, and verify
/// every referenced media label from `canonical` survived cleanly.
pub fn validate_enhanced_output(
    canonical: &CanonicalPrompt,
    raw: &str,
) -> Result<String, ValidationError> {
    if has_unclosed_think_block(raw) {
        return Err(ValidationError::UnclosedThink);
    }
    let stripped = strip_think_blocks(raw);
    let unwrapped = unwrap_single_fence(stripped.trim()).trim();
    let untitled = strip_leading_markdown_title(unwrapped).trim();
    if untitled.is_empty() {
        return Err(ValidationError::Empty);
    }

    let deduped = deduplicate_paragraphs(untitled);
    let cleaned = strip_inline_exact_duplicate(&deduped).trim();
    if cleaned.is_empty() {
        return Err(ValidationError::Empty);
    }

    let lower = cleaned.to_ascii_lowercase();
    for &prefix in CHATTER_PREFIXES {
        if lower.starts_with(prefix) {
            return Err(ValidationError::ChatbotChatter(prefix));
        }
    }
    for &phrase in CHATTER_SUBSTRINGS {
        if lower.contains(phrase) {
            return Err(ValidationError::ChatbotChatter(phrase));
        }
    }
    for &prefix in COT_PREFIXES {
        if lower.starts_with(prefix) {
            return Err(ValidationError::LeakedReasoning(prefix));
        }
    }
    for &phrase in COT_SUBSTRINGS {
        if lower.contains(phrase) {
            return Err(ValidationError::LeakedReasoning(phrase));
        }
    }
    for line in lower.lines() {
        let trimmed_line = line.trim();
        for &marker in COT_LINE_PREFIXES {
            if trimmed_line.starts_with(marker) {
                return Err(ValidationError::LeakedReasoning(marker));
            }
        }
    }

    for media in &canonical.media {
        let label = media.label.trim();
        if label.is_empty() {
            continue;
        }
        // Only require labels that were actually emitted into the compiled prompt.
        if !contains_media_label(&canonical.prompt, label) {
            continue;
        }
        if !contains_media_label(cleaned, label) {
            return Err(ValidationError::MissingMediaLabel(label.to_owned()));
        }
    }

    // Hard anti-talking guard (`cr-675`): reject enhancer-invented `<d>` / `</d>` or `(S1)`
    // speaker tags when the user did not ask for speech/dialogue/singing (and no audio reference
    // was attached), or when the target clip is explicitly silent (`generate_audio == Some(false)`
    // without source audio).
    if let Some(marker) = find_dialogue_or_speaker_tag(cleaned) {
        let explicitly_silent = canonical.generate_audio == Some(false)
            && canonical.hear_source_audio != Some(true);
        let user_explicit_markup = find_dialogue_or_speaker_tag(&canonical.prompt).is_some();
        let has_audio_media = canonical
            .media
            .iter()
            .any(|m| m.kind.eq_ignore_ascii_case("audio"));
        let speech_requested = has_audio_media || prompt_requests_speech(&canonical.prompt);
        if (explicitly_silent && !user_explicit_markup) || !speech_requested {
            return Err(ValidationError::UnrequestedDialogue(marker));
        }
    }

    Ok(cleaned.to_owned())
}

/// Whether `text` is Qwen4's notes on the way to a prompt: a line begins with a bold label or title (`1. **Analyze the Request:**`,
/// `**FLUX.3 Klein Prompt** — Text-to-Image`), which no guide asks for.
pub fn holds_notes(text: &str) -> bool {
    let list = |c: char| c.is_whitespace() || c.is_ascii_digit() || "-*•.)".contains(c);
    text.lines().any(|line| {
        let Some((label, after)) = line.split_once("**").filter(|(before, _)| before.chars().all(list)).and_then(|(_, rest)| rest.split_once("**")) else { return false };
        label.trim_end().ends_with([':', '：']) || after.trim_start().starts_with([':', '：', '—', '–', '|', '·'])
    })
}

/// Whole-word ASCII cues indicating the user asked for speech, dialogue, voiceover, or singing.
const SPEECH_REQUEST_WORDS: &[&str] = &[
    "say",
    "says",
    "saying",
    "said",
    "speak",
    "speaks",
    "speaking",
    "spoke",
    "spoken",
    "speech",
    "speaker",
    "speakers",
    "talk",
    "talks",
    "talking",
    "talked",
    "ask",
    "asks",
    "asking",
    "asked",
    "reply",
    "replies",
    "replying",
    "replied",
    "respond",
    "responds",
    "responding",
    "responded",
    "answer",
    "answers",
    "answering",
    "answered",
    "sing",
    "sings",
    "singing",
    "sang",
    "sung",
    "singer",
    "singers",
    "song",
    "songs",
    "lyric",
    "lyrics",
    "rap",
    "raps",
    "rapping",
    "rapper",
    "rapped",
    "chant",
    "chants",
    "chanting",
    "lullaby",
    "aria",
    "opera",
    "karaoke",
    "serenade",
    "serenading",
    "duet",
    "choir",
    "chorus",
    "vocal",
    "vocals",
    "vocalist",
    "vocalists",
    "voice",
    "voiced",
    "voicing",
    "vo",
    "v.o.",
    "whisper",
    "whispers",
    "whispering",
    "whispered",
    "shout",
    "shouts",
    "shouting",
    "shouted",
    "yell",
    "yells",
    "yelling",
    "yelled",
    "scream",
    "screams",
    "screaming",
    "screamed",
    "exclaim",
    "exclaims",
    "exclaiming",
    "exclaimed",
    "narrate",
    "narrates",
    "narrating",
    "narrated",
    "narration",
    "narrator",
    "dialogue",
    "dialog",
    "monologue",
    "monolog",
    "conversation",
    "converse",
    "converses",
    "conversing",
    "conversed",
    "chat",
    "chats",
    "chatting",
    "chatted",
    "banter",
    "interview",
    "interviews",
    "interviewing",
    "interviewed",
    "interviewer",
    "interviewee",
    "podcast",
    "podcaster",
    "podcasting",
    "presenter",
    "presenting",
    "broadcast",
    "broadcaster",
    "newscaster",
    "commentator",
    "commentary",
    "vlog",
    "vlogger",
    "vlogging",
    "voiceover",
    "voice-over",
    "aloud",
    "tell",
    "tells",
    "telling",
    "told",
    "announce",
    "announces",
    "announcing",
    "announced",
    "announcement",
    "greet",
    "greets",
    "greeting",
    "greeted",
    "introduce",
    "introduces",
    "introducing",
    "introduced",
    "recite",
    "recites",
    "reciting",
    "recited",
    "mutter",
    "mutters",
    "muttering",
    "muttered",
    "murmur",
    "murmurs",
    "murmuring",
    "murmured",
    "mumble",
    "mumbles",
    "mumbling",
    "mumbled",
    "argue",
    "argues",
    "arguing",
    "argued",
    "debate",
    "debates",
    "debating",
    "debated",
    "lecture",
    "lectures",
    "lecturing",
    "lectured",
    "explain",
    "explains",
    "explaining",
    "explained",
    "confess",
    "confesses",
    "confessing",
    "confessed",
    "declare",
    "declares",
    "declaring",
    "declared",
    "plead",
    "pleads",
    "pleading",
    "pleaded",
    "lip-sync",
    "lipsync",
    "lip-syncing",
    "lipsyncing",
    "lip-synced",
    "lipsynced",
    "dub",
    "dubs",
    "dubbed",
    "dubbing",
];

const SPEECH_REQUEST_PHRASES: &[&str] = &[
    "voice over",
    "lip sync",
    "lip syncing",
    "lip synced",
    "news anchor",
    "out loud",
    "read aloud",
    "reads aloud",
    "reading aloud",
    "call out",
    "calls out",
    "calling out",
    "called out",
];

/// Unambiguous multi-character CJK/Japanese/Korean speech, dialogue, narration, and singing cues
/// (avoids single-character false positives such as `"小说"` / `"说明"` / `"歌剧院"`).
const SPEECH_REQUEST_CJK: &[&str] = &[
    "说道",
    "说话",
    "说出",
    "说着",
    "对话",
    "台词",
    "旁白",
    "配音",
    "朗读",
    "独白",
    "唱歌",
    "歌唱",
    "演唱",
    "清唱",
    "吟唱",
    "歌声",
    "歌词",
    "話す",
    "言う",
    "喋る",
    "しゃべる",
    "セリフ",
    "台詞",
    "歌う",
    "ナレーション",
    "吹き替え",
    "말하",
    "대사",
    "노래",
    "내레이션",
];

const SPEECH_NEGATORS: &[&str] = &[
    "no",
    "not",
    "never",
    "without",
    "zero",
    "neither",
    "nor",
    "non",
    "avoid",
    "avoiding",
    "forbid",
    "ban",
    "mute",
    "muted",
    "don't",
    "dont",
    "doesn't",
    "doesnt",
    "didn't",
    "didnt",
    "won't",
    "wont",
    "can't",
    "cant",
    "cannot",
    "isn't",
    "isnt",
    "aren't",
    "arent",
    "wasn't",
    "wasnt",
    "weren't",
    "werent",
    "shouldn't",
    "shouldnt",
    "mustn't",
    "mustnt",
];

const SPEECH_NEGATION_MODIFIERS: &[&str] = &[
    "any",
    "more",
    "further",
    "extra",
    "audible",
    "human",
    "spoken",
    "verbal",
    "background",
    "on-screen",
    "off-screen",
    "unrequested",
    "added",
    "new",
    "other",
    "at",
    "all",
    "ever",
    "even",
    "just",
    "really",
    "actually",
    "to",
    "a",
    "an",
    "the",
];

const SPEECH_NEGATION_LIST_CONJUNCTIONS: &[&str] = &["or", "nor", "and"];

const SPEECH_NEGATION_EXTRA_AUDIO_NOUNS: &[&str] = &[
    "vocalization",
    "vocalizations",
    "words",
    "chatter",
    "sound",
    "sounds",
    "audio",
    "music",
    "sfx",
];

const CLAUSE_CONTRAST_WORDS: &[&str] = &[
    "but",
    "however",
    "except",
    "while",
    "instead",
    "yet",
    "although",
    "though",
];

const SIGNAGE_PRECEDING_WORDS: &[&str] = &[
    "sign",
    "signs",
    "reading",
    "reads",
    "labeled",
    "labelled",
    "label",
    "labels",
    "written",
    "printed",
    "engraved",
    "carved",
    "titled",
    "logo",
    "logos",
    "text",
    "banner",
    "banners",
    "inscribed",
    "stamped",
    "embroidered",
    "billboard",
    "poster",
    "plaque",
];

const SIGNAGE_CONNECTOR_WORDS: &[&str] = &["with", "of", "as", "on", "in", "that"];

/// Returns the first MiniMax-H3 dialogue tag (`<d>`, `</d>`) or speaker ID (`(S1)`, `(S1,S2)`)
/// present in `text`, if any.
pub fn find_dialogue_or_speaker_tag(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    if lower.contains("<d>") {
        return Some("<d>");
    }
    if lower.contains("</d>") {
        return Some("</d>");
    }
    if contains_speaker_tag(text) {
        return Some("(Sx)");
    }
    None
}

/// Matches MiniMax-H3 speaker IDs such as `(S1)`, `(S2)`, `(S10)`, `(S1,S2)`, or `(S1, S2)`.
fn contains_speaker_tag(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i + 3 < bytes.len() {
        if bytes[i] == b'(' && bytes[i + 1] == b'S' && bytes[i + 2].is_ascii_digit() {
            let mut j = i + 2;
            loop {
                let d0 = j;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j == d0 {
                    break;
                }
                if j < bytes.len() && bytes[j] == b')' {
                    return true;
                }
                if j < bytes.len() && bytes[j] == b',' {
                    j += 1;
                    while j < bytes.len() && bytes[j] == b' ' {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b'S' {
                        j += 1;
                        continue;
                    }
                }
                break;
            }
        }
        i += 1;
    }
    false
}

/// Tokenize a clause prefix into lowercase word tokens and comma markers (preserving contractions
/// like `don't` and hyphenated compounds like `on-screen` / `lip-sync`).
fn tokenize_clause_prefix(prefix: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, tokens: &mut Vec<String>| {
        let trimmed = cur.trim_matches(['\'', '-']);
        if !trimmed.is_empty() {
            tokens.push(trimmed.to_ascii_lowercase());
        }
        cur.clear();
    };
    for ch in prefix.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '\'' | '-' | '.') {
            cur.push(ch);
        } else {
            flush(&mut cur, &mut tokens);
            if ch == ',' {
                tokens.push(",".to_owned());
            }
        }
    }
    flush(&mut cur, &mut tokens);
    tokens
}

/// Returns `true` when the speech cue starting at `match_start` sits inside a negated phrase
/// such as `"no talking"`, `"no dialogue, speech, or vocals"`, `"without any voiceover"`,
/// `"never speaks"`, or `"don't talk"`, without falsely negating across sentence boundaries or
/// contrast conjunctions (`"No music, but she says hello."`, `"Without hesitation, she speaks."`).
fn is_negated_at(prompt: &str, match_start: usize) -> bool {
    let prefix = &prompt[..match_start];
    let clause_start = prefix
        .rfind(['.', '!', '?', ';', '\n'])
        .map_or(0, |idx| idx + 1);
    let mut tokens = tokenize_clause_prefix(&prefix[clause_start..]);
    if let Some(pos) = tokens
        .iter()
        .rposition(|t| CLAUSE_CONTRAST_WORDS.contains(&t.as_str()))
    {
        tokens.drain(..=pos);
    }
    if tokens.is_empty() {
        return false;
    }

    // Direct negation (no comma boundary): up to 3 intervening modifier/filler words.
    let mut idx = tokens.len();
    let mut mods = 0usize;
    while idx > 0 {
        let tok = tokens[idx - 1].as_str();
        if SPEECH_NEGATORS.contains(&tok) {
            return true;
        }
        if tok == "," || mods >= 3 || !SPEECH_NEGATION_MODIFIERS.contains(&tok) {
            break;
        }
        mods += 1;
        idx -= 1;
    }

    // Coordinated negated list (`"no talking, dialogue, or human vocals"`, `"without speech or singing"`).
    let mut j = tokens.len();
    while j > 0 {
        let tok = tokens[j - 1].as_str();
        if SPEECH_NEGATORS.contains(&tok) {
            return true;
        }
        let allowed_in_list = tok == ","
            || SPEECH_NEGATION_LIST_CONJUNCTIONS.contains(&tok)
            || SPEECH_NEGATION_MODIFIERS.contains(&tok)
            || SPEECH_REQUEST_WORDS.contains(&tok)
            || SPEECH_NEGATION_EXTRA_AUDIO_NOUNS.contains(&tok);
        if !allowed_in_list {
            break;
        }
        j -= 1;
    }

    false
}

fn contains_unnegated_ascii_word_ci(haystack: &str, needle: &str) -> bool {
    let hay = haystack.as_bytes();
    let ndl = needle.as_bytes();
    if ndl.is_empty() || ndl.len() > hay.len() {
        return false;
    }
    for start in 0..=hay.len() - ndl.len() {
        let end = start + ndl.len();
        if !hay[start..end].eq_ignore_ascii_case(ndl) {
            continue;
        }
        let left_ok = start == 0 || !hay[start - 1].is_ascii_alphanumeric();
        let right_ok = end == hay.len() || !hay[end].is_ascii_alphanumeric();
        if left_ok && right_ok && !is_negated_at(haystack, start) {
            return true;
        }
    }
    false
}

fn is_signage_quote_prefix(prefix: &str) -> bool {
    let trimmed = prefix.trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, ':' | '-' | '=' | '(' | '[')
    });
    let words: Vec<String> = trimmed
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let mut idx = words.len();
    let mut skipped = 0usize;
    while idx > 0 {
        let w = words[idx - 1].as_str();
        if SIGNAGE_PRECEDING_WORDS.contains(&w) {
            return true;
        }
        if skipped >= 2 || !SIGNAGE_CONNECTOR_WORDS.contains(&w) {
            break;
        }
        skipped += 1;
        idx -= 1;
    }
    false
}

fn has_quoted_speech(prompt: &str) -> bool {
    for (open, close) in [
        ('"', '"'),
        ('\u{201c}', '\u{201d}'),
        ('\u{300c}', '\u{300d}'),
        ('\u{300e}', '\u{300f}'),
    ] {
        let mut offset = 0usize;
        while let Some(rel) = prompt[offset..].find(open) {
            let open_pos = offset + rel;
            let content_start = open_pos + open.len_utf8();
            let Some(rel_end) = prompt[content_start..].find(close) else {
                break;
            };
            let content = &prompt[content_start..content_start + rel_end];
            if content.chars().any(char::is_alphanumeric)
                && !is_signage_quote_prefix(&prompt[..open_pos])
            {
                return true;
            }
            offset = content_start + rel_end + close.len_utf8();
        }
    }
    false
}

fn prompt_requests_speech(prompt: &str) -> bool {
    if find_dialogue_or_speaker_tag(prompt).is_some() || has_quoted_speech(prompt) {
        return true;
    }
    if SPEECH_REQUEST_WORDS
        .iter()
        .any(|w| contains_unnegated_ascii_word_ci(prompt, w))
    {
        return true;
    }
    if SPEECH_REQUEST_PHRASES
        .iter()
        .any(|p| contains_unnegated_ascii_word_ci(prompt, p))
    {
        return true;
    }
    SPEECH_REQUEST_CJK.iter().any(|cjk| prompt.contains(cjk))
}

fn normalize_paragraph_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for word in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

/// Drops verbatim duplicated paragraphs or substantial lines (`>= 24` normalized bytes) whether
/// separated by blank lines (`\n\n`) or a single newline (`\n`, caught live on `klein_e5_outpaint`).
fn deduplicate_paragraphs(text: &str) -> String {
    const MIN_DUP_LEN: usize = 24;
    let mut seen: HashSet<String> = HashSet::new();
    let mut out_blocks: Vec<String> = Vec::new();
    let mut current_block: Vec<&str> = Vec::new();
    let mut dropped_any = false;

    let flush_block = |block: &mut Vec<&str>,
                       seen: &mut HashSet<String>,
                       out_blocks: &mut Vec<String>,
                       dropped_any: &mut bool| {
        if block.is_empty() {
            return;
        }
        let mut kept_lines: Vec<&str> = Vec::with_capacity(block.len());
        for line in block.drain(..) {
            let norm = normalize_paragraph_key(line);
            if norm.len() >= MIN_DUP_LEN && !seen.insert(norm) {
                *dropped_any = true;
                continue;
            }
            kept_lines.push(line);
        }
        if kept_lines.is_empty() {
            return;
        }
        let joined = kept_lines.join("\n");
        if kept_lines.len() > 1 {
            let block_norm = normalize_paragraph_key(&joined);
            if block_norm.len() >= MIN_DUP_LEN && !seen.insert(block_norm) {
                *dropped_any = true;
                return;
            }
        }
        out_blocks.push(joined);
    };

    for line in text.lines() {
        if line.trim().is_empty() {
            flush_block(&mut current_block, &mut seen, &mut out_blocks, &mut dropped_any);
        } else {
            current_block.push(line.trim_end());
        }
    }
    flush_block(&mut current_block, &mut seen, &mut out_blocks, &mut dropped_any);

    if !dropped_any {
        return text.to_owned();
    }
    out_blocks.join("\n\n")
}

/// Trims an exact inline 2x repetition separated only by whitespace (`"<para> <para>"`).
fn strip_inline_exact_duplicate(text: &str) -> &str {
    let trimmed = text.trim();
    if trimmed.len() < 48 || trimmed.contains('\n') {
        return trimmed;
    }
    let mid = trimmed.len() / 2;
    for (idx, ch) in trimmed.char_indices() {
        if !ch.is_whitespace() || idx < 24 || idx.abs_diff(mid) > 8 {
            continue;
        }
        let left = trimmed[..idx].trim();
        let right = trimmed[idx..].trim();
        if left.len() >= 24 && left == right {
            return left;
        }
    }
    trimmed
}

fn unwrap_single_fence(text: &str) -> &str {
    let Some(rest) = text.strip_prefix("```") else {
        return text;
    };
    let Some(after_lang) = rest.find('\n').map(|idx| &rest[idx + 1..]) else {
        return text;
    };
    let Some(body) = after_lang.strip_suffix("```") else {
        return text;
    };
    if body.contains("```") {
        return text;
    }
    body.trim()
}

/// Strips a single benign leading markdown heading (`# ...`) or standalone short bold title line
/// (`**FLUX.3 Klein Prompt**`, `**Expanded Prompt:**`) emitted ahead of real prompt prose
/// (observed live on Qwen-4 `thinking=false` runs). Never strips lines containing media tags,
/// structured MiniMax-H3 section headers, or long prose sentences, and never produces empty output.
fn strip_leading_markdown_title(text: &str) -> &str {
    let Some((first_raw, rest_raw)) = text.split_once('\n') else {
        return text;
    };
    let first = first_raw.trim();
    let rest = rest_raw.trim_start();
    if first.is_empty() || rest.is_empty() || first.len() > 80 {
        return text;
    }
    let lower = first.to_ascii_lowercase();
    if lower.contains("<picture")
        || lower.contains("<image")
        || lower.contains("<subject")
        || lower.contains("<tool_call")
        || lower.contains("integrated_multimodal_description:")
    {
        return text;
    }
    let is_md_heading = first.starts_with('#') && first.trim_start_matches('#').starts_with(' ');
    // A full stop inside a name (`FLUX.3`, `Qwen-Image 2.1`) ends no sentence.
    let words = first.trim_matches(['*', ':']);
    let ends_a_sentence = words.ends_with('.') || words.contains(". ");
    let is_standalone_bold_title = first.starts_with("**")
        && (first.ends_with("**") || first.ends_with("**:"))
        && first.matches("**").count() == 2
        && !ends_a_sentence;
    if is_md_heading || is_standalone_bold_title {
        rest
    } else {
        text
    }
}

#[cfg(test)]
mod tests {
    use api::canonical_prompt::CanonicalMedia;

    use super::*;

    fn sample_edit_prompt() -> CanonicalPrompt {
        CanonicalPrompt {
            prompt: "Edit <Picture 1> swap person-1 with <Picture 2> and person-2 with <Picture 3>"
                .into(),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "image".into(),
                    label: "<Picture 1>".into(),
                    asset: "sha256:1111".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 2>".into(),
                    asset: "sha256:2222".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 3,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 3>".into(),
                    asset: "sha256:3333".into(),
                    description: None,
                },
            ],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: Some("16:9".into()),
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
        }
    }

    fn single_edit(prompt: &str, label: &str) -> CanonicalPrompt {
        CanonicalPrompt {
            prompt: prompt.into(),
            media: vec![CanonicalMedia {
                slot: 1,
                role: "edit".into(),
                kind: "image".into(),
                label: label.into(),
                asset: "sha256:1111".into(),
                description: None,
            }],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
        }
    }

    #[test]
    fn validator_strips_think_and_accepts_clean_enhanced_prompt() {
        let canonical = sample_edit_prompt();
        let raw = "<think>Bind Picture 1 as base edit scene.</think>\n\n\
            The photo in <Picture 1> is <Subject 1>. The woman in <Picture 2> is <Subject 2>. \
            The man in <Picture 3> is <Subject 3>.";
        let out = validate_enhanced_output(&canonical, raw).expect("valid enhanced prompt");
        assert!(!out.contains("<think>"));
        assert!(out.contains("<Picture 1>"));
        assert!(out.contains("<Picture 2>"));
        assert!(out.contains("<Picture 3>"));
    }

    #[test]
    fn validator_rejects_empty_chatter_and_dropped_labels() {
        let canonical = sample_edit_prompt();
        assert_eq!(
            validate_enhanced_output(&canonical, "<think>only reasoning</think>   "),
            Err(ValidationError::Empty)
        );
        assert!(matches!(
            validate_enhanced_output(
                &canonical,
                "Yes, that's correct! <Picture 1> <Picture 2> <Picture 3>"
            ),
            Err(ValidationError::ChatbotChatter(_))
        ));
        assert!(matches!(
            validate_enhanced_output(
                &canonical,
                "Edit <Picture 1> with <Picture 2> and <Picture 3>. Let me know if you'd like any changes!"
            ),
            Err(ValidationError::ChatbotChatter(_))
        ));
        assert_eq!(
            validate_enhanced_output(
                &canonical,
                "The target image edits <Picture 1> using <Picture 2> cleanly."
            ),
            Err(ValidationError::MissingMediaLabel("<Picture 3>".into()))
        );
    }

    #[test]
    fn notes_on_the_way_to_a_prompt_are_no_prompt() {
        // Answers of the RC on 2026-12-26, cut short: two with notes, what it put under a third and over a fourth. The last is made up.
        for notes in [
            "1.  **Analyze the Request:**\n    *   **User Prompt:** \"A red moth\"\n\nA square album cover of a red moth.",
            "- User wants a large wall print.\n\n**Drafting the prompt:**\n\nA map.\n\n**Refining:** This is good.",
            "A cat naps on a sill.\n\n**Negative prompt:** blurry",
            "**FLUX.3 Klein Prompt** — Text-to-Image · 1:1\n\nA cat naps on a sill.",
            "**分析请求**：一只红色的飞蛾\n\n黑色天鹅绒上的红色飞蛾。",
        ] {
            assert!(holds_notes(notes), "{notes}");
        }
        for prompt in ["summary:\n[video editing] A **bold** red coat: wool.\n- Guide plate: partially_preserved", "A sign reads **OPEN**. Rain.", "**A cat** naps."] {
            assert!(!holds_notes(prompt), "{prompt}");
        }
    }

    #[test]
    fn validator_checks_word_boundaries_and_natural_ordinal_aliases() {
        let canonical = CanonicalPrompt {
            prompt: "Replace the jacket in image 1 with the leather coat from image 2".into(),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "image".into(),
                    label: "image 1".into(),
                    asset: "sha256:aaaa".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "image 2".into(),
                    asset: "sha256:bbbb".into(),
                    description: None,
                },
            ],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
        };
        assert_eq!(
            validate_enhanced_output(&canonical, "Keep image 10 steady using image 2."),
            Err(ValidationError::MissingMediaLabel("image 1".into()))
        );
        assert!(
            validate_enhanced_output(
                &canonical,
                "In the first image, replace the jacket with the leather coat from the second image."
            )
            .is_ok()
        );
        assert_eq!(
            validate_enhanced_output(
                &sample_edit_prompt(),
                "Edit the first image using the second image and the third image."
            ),
            Err(ValidationError::MissingMediaLabel("<Picture 1>".into()))
        );
    }

    #[test]
    fn validator_rejects_tool_call_leaks_and_strips_markdown_wrappers() {
        let t2i = CanonicalPrompt {
            prompt: "a red fox in snow".into(),
            media: Vec::new(),
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: Some("1:1".into()),
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
        };

        let tool_leak = "<tool_call>// Text-to-Image\n<function=think>plan</function></tool_call>\nA red fox standing in fresh snow.";
        assert!(matches!(
            validate_enhanced_output(&t2i, tool_leak),
            Err(ValidationError::LeakedReasoning("<tool_call>"))
        ));
        assert!(matches!(
            validate_enhanced_output(&t2i, "A red fox.\n<function=think>draft</function>"),
            Err(ValidationError::LeakedReasoning("<function="))
        ));

        let prose = "A red fox stands alert in fresh winter snow beneath soft overcast daylight.";
        assert_eq!(
            validate_enhanced_output(&t2i, &format!("```markdown\n{prose}\n```")).unwrap(),
            prose
        );
        assert_eq!(
            validate_enhanced_output(&t2i, &format!("**FLUX.3 Klein Prompt**\n\n{prose}")).unwrap(),
            prose
        );
        assert_eq!(
            validate_enhanced_output(&t2i, &format!("### Enhanced Prompt\n\n{prose}")).unwrap(),
            prose
        );

        let edit = single_edit("Extend <image1> naturally.", "<image1>");
        assert_eq!(
            validate_enhanced_output(&edit, "<think>Still analyzing <image1>"),
            Err(ValidationError::UnclosedThink)
        );
        let para = "Extend <image1> beyond its left and right edges, continuing the scene naturally with more trees.";
        assert_eq!(
            validate_enhanced_output(&edit, &format!("{para}\n{para}")).unwrap(),
            para
        );
    }

    #[test]
    fn validator_rejects_unrequested_dialogue_and_speaker_tags_while_allowing_requested_speech() {
        let non_speech = CanonicalPrompt {
            prompt: "A woman in a dark wool coat walks across a quiet rainy courtyard with a stalk of lavender and an essay notebook.".into(),
            media: Vec::new(),
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: Some("16:9".into()),
            duration_s: Some(15.0),
            generate_audio: Some(true),
            hear_source_audio: Some(false),
        };

        // Hallucinated `<d>` or `(S1)` must be rejected when user did not ask for speech
        // (even with words like `stalk` / `essay` containing `talk` / `say` substrings).
        assert_eq!(
            validate_enhanced_output(
                &non_speech,
                "integrated_multimodal_description: [Shot 1] The woman says: <d>[English] What a quiet rain.</d>\noverall_soundscape: Rain.\nnon_diegetic_music: N/A"
            ),
            Err(ValidationError::UnrequestedDialogue("<d>"))
        );
        assert_eq!(
            validate_enhanced_output(
                &non_speech,
                "integrated_multimodal_description: [Shot 1] The woman (S1) looks up calmly.\noverall_soundscape: Rain.\nnon_diegetic_music: N/A"
            ),
            Err(ValidationError::UnrequestedDialogue("(Sx)"))
        );
        assert_eq!(
            validate_enhanced_output(
                &non_speech,
                "integrated_multimodal_description: [Shot 1] Two hikers (S1, S2) pause by the arch.\noverall_soundscape: Rain.\nnon_diegetic_music: N/A"
            ),
            Err(ValidationError::UnrequestedDialogue("(Sx)"))
        );

        // Clean silent rewrite passes.
        assert!(
            validate_enhanced_output(
                &non_speech,
                "integrated_multimodal_description: [Shot 1] One continuous unbroken single take with zero camera cuts. The woman remains silent with lips closed as she crosses the courtyard.\noverall_soundscape: No dialogue, speech, or human vocalizations; only steady rain and soft footsteps.\nnon_diegetic_music: N/A"
            )
            .is_ok()
        );

        // Explicitly muted (`generate_audio: false, hear_source_audio: false`) rejects `<d>` and `(S1)`
        // even if the user mentioned talking visually (unless they supplied raw `<d>` markup).
        let muted = CanonicalPrompt {
            prompt: "Two friends talking silently across a snowy street.".into(),
            generate_audio: Some(false),
            hear_source_audio: Some(false),
            ..non_speech.clone()
        };
        assert_eq!(
            validate_enhanced_output(
                &muted,
                "integrated_multimodal_description: [Shot 1] Friend one (S1) says <d>[English] Hi.</d>"
            ),
            Err(ValidationError::UnrequestedDialogue("<d>"))
        );

        // Requested dialogue via speech verb, podcast, lip-syncing, quoted line, or singing passes cleanly.
        for prompt in [
            "The baker says welcome to the morning crowd.",
            "The woman turns to the camera: \"We leave at dawn.\"",
            "The sailor sings a quiet shanty in the rain.",
            "Off-screen voiceover describing the harbor.",
            "A studio podcast host leans toward the microphone.",
            "A close-up of a performer lip-syncing cleanly in warm stage light.",
            "A vocalist performing opera under a spotlight.",
            "No music, but the host says welcome back.",
            "Without hesitation, she responds calmly.",
        ] {
            let speech = CanonicalPrompt {
                prompt: prompt.into(),
                ..non_speech.clone()
            };
            assert!(
                validate_enhanced_output(
                    &speech,
                    "integrated_multimodal_description: [Shot 1] The speaker (S1) delivers <d>[English] We leave at dawn.</d> Their lips close calmly.\noverall_soundscape: Soft wind.\nnon_diegetic_music: N/A"
                )
                .is_ok(),
                "expected speech prompt {prompt:?} to allow <d>/(S1)"
            );
        }

        // Attached `kind == "audio"` reference allows `<d>` / `(S1)` (e.g. voice-timbre cloning).
        let with_audio_ref = CanonicalPrompt {
            prompt: "A portrait of <Picture 1> in a warm café using voice <Audio 1>.".into(),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 1>".into(),
                    asset: "sha256:1111".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "audio".into(),
                    label: "<Audio 1>".into(),
                    asset: "sha256:2222".into(),
                    description: None,
                },
            ],
            ..non_speech.clone()
        };
        assert!(
            validate_enhanced_output(
                &with_audio_ref,
                "subject_definitions:\n<Subject 1> is the person in <Picture 1>.\n<Audio 1> is the voice-timbre reference for <Subject 1> (S1).\ndetailed_description:\n[Shot 1] <Subject 1> (S1) says <d>[English] Good morning.</d> Her lips close."
            )
            .is_ok()
        );
        // Even without a speech word in the prompt, an attached `kind == "audio"` media item allows `<d>`/`(S1)`.
        let audio_media_only = CanonicalPrompt {
            prompt: "<Picture 1> in a studio with <Audio 1>.".into(),
            ..with_audio_ref
        };
        assert!(
            validate_enhanced_output(
                &audio_media_only,
                "subject_definitions:\n<Subject 1> is <Picture 1>.\n<Audio 1> guides <Subject 1> (S1).\ndetailed_description:\n[Shot 1] <Subject 1> (S1) says <d>[English] Ready.</d>"
            )
            .is_ok()
        );

        // Negated speech instructions, ambient false triggers (hum / prayer flags / CJK 小说 / 歌剧院),
        // and signage quotes (`neon sign reading "OPEN"`) MUST still reject hallucinated `<d>` / `(S1)`.
        for non_dialogue in [
            "No talking, no dialogue, just rain on cobblestone.",
            "Quiet walk without any vocals or voiceover.",
            "She never speaks as she walks past the doorway.",
            "Don't talk while crossing the misty bridge.",
            "Silent courtyard without dialogue, speech, or singing.",
            "A neon sign humming above distant hum of traffic.",
            "Colorful prayer flags fluttering beside a praying mantis.",
            "A neon sign reading \"OPEN\" in a quiet rainy alley.",
            "A ceramic mug labeled \"MORNING\" on a wooden table.",
            "A bronze plaque engraved with \"1924\" in soft sunlight.",
            "雨夜的歌剧院外，桌子上放着一本小说和说明书。",
        ] {
            let p = CanonicalPrompt {
                prompt: non_dialogue.into(),
                ..non_speech.clone()
            };
            assert!(
                matches!(
                    validate_enhanced_output(
                        &p,
                        "integrated_multimodal_description: [Shot 1] A figure (S1) says <d>[English] Hello.</d>"
                    ),
                    Err(ValidationError::UnrequestedDialogue(_))
                ),
                "expected non-dialogue prompt {non_dialogue:?} to reject hallucinated <d>/(S1)"
            );
        }
    }
}
