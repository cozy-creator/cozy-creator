//! Parse and lock Cozy `<Edit:...>` and Character / `<Face:...>` mentions in code
//! before any model call. Mirrors Calcifer's `project::graph` and `format::character`
//! rules without linking the server crate.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

pub(crate) const MAX_CAST: usize = 4;

const FORBIDDEN_H3_HEADERS: [&str; 7] = [
    "subject_definitions:",
    "summary:",
    "retention_analysis:",
    "detailed_description:",
    "integrated_multimodal_description:",
    "overall_soundscape:",
    "non_diegetic_music:",
];

/// Returns true if `text` contains a MiniMax-H3 section header (case-insensitive) that could
/// break `six_section::render`'s `split_once("summary:")` or corrupt 6-section prompt structure.
pub(crate) fn contains_forbidden_h3_header(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    FORBIDDEN_H3_HEADERS.iter().any(|h| lower.contains(h))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Scope {
    Full,
    FaceOnly,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct SourceRef {
    pub(crate) node: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) version: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct CastSlot {
    pub(crate) id: String,
    pub(crate) character: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) look: Option<String>,
    pub(crate) scope: Scope,
    pub(crate) tag: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedBrief {
    pub(crate) instruction: String,
    /// Mention-redacted copy safe for `cozy run _/qwen4/ask`: `<Edit:...>` -> `[source_video]`,
    /// `<Character...>` / `<Face:...>` -> `[slot_N]`, with zero `<` or `>` characters.
    pub(crate) redacted_instruction: String,
    pub(crate) source: Option<SourceRef>,
    pub(crate) slots: Vec<CastSlot>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExplicitRole {
    pub(crate) slot: CastSlot,
    pub(crate) source_cue: String,
}

/// Match Calcifer's `project::graph::name_key` without linking the server.
pub(crate) fn name_key(name: &str) -> String {
    name.replace(['_', '-'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

pub(crate) fn is_name(text: &str) -> bool {
    !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-'))
}

pub(crate) fn slot_id(index: usize) -> String {
    format!("slot_{}", index + 1)
}

/// Normalize a performer cue for duplicate/collision comparison.
pub(crate) fn normalize_cue_key(text: &str) -> String {
    let collapsed = collapse_ws(text).to_lowercase();
    let trimmed = collapsed.trim_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '!' | '?'));
    for article in ["the ", "a ", "an "] {
        if let Some(rest) = trimmed.strip_prefix(article) {
            return rest.trim().to_owned();
        }
    }
    trimmed.to_owned()
}

pub(crate) fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn format_character_tag(character: &str, look: Option<&str>, scope: Scope) -> String {
    let prefix = match scope {
        Scope::Full => "",
        Scope::FaceOnly => "Face:",
    };
    match look {
        Some(l) => format!("<{prefix}{character}.{l}>"),
        None => format!("<{prefix}{character}>"),
    }
}

fn validate_actor_and_look(raw_target: &str) -> Result<(String, Option<String>), String> {
    if raw_target.is_empty() || raw_target.contains(':') {
        return Err(format!("Invalid Character reference `{raw_target}`."));
    }
    let mut parts = raw_target.split('.');
    let actor = parts.next().unwrap_or_default();
    let look = parts.next();
    if parts.next().is_some() {
        return Err(format!(
            "Invalid Character reference `{raw_target}`: use Character or Character.Look."
        ));
    }
    let actor_key = name_key(actor);
    if !is_name(actor) || matches!(actor_key.as_str(), "" | "self") {
        return Err(format!(
            "Invalid Character name `{actor}`: use letters, digits, `_`, or `-` (not `self`)."
        ));
    }
    if let Some(l) = look {
        let look_key = name_key(l);
        if !is_name(l)
            || !l.chars().any(char::is_alphabetic)
            || matches!(
                look_key.as_str(),
                "" | "cleaned" | "image" | "video" | "audio" | "file"
            )
        {
            return Err(format!(
                "Invalid Look `{l}` on Character `{actor}`: use a valid Look name."
            ));
        }
    }
    Ok((actor.to_owned(), look.map(str::to_owned)))
}

fn parse_edit_target(raw_target: &str) -> Result<SourceRef, String> {
    if raw_target.is_empty() {
        return Err("Empty `<Edit:...>` video mention.".into());
    }
    if raw_target.contains(':') {
        return Err(format!(
            "Unsupported span in `<Edit:{raw_target}>`: pass `<Edit:VideoNode>` or `<Edit:VideoNode.Take>`."
        ));
    }
    let mut parts = raw_target.split('.');
    let node = parts.next().unwrap_or_default();
    let second = parts.next();
    if parts.next().is_some() {
        return Err(format!(
            "Invalid `<Edit:{raw_target}>` mention: use `<Edit:VideoNode>` or `<Edit:VideoNode.Take>`."
        ));
    }
    let node_key = name_key(node);
    if !is_name(node) || matches!(node_key.as_str(), "" | "self") {
        return Err(format!(
            "Invalid video node name `{node}` in `<Edit:{raw_target}>`."
        ));
    }
    let version = match second {
        None => None,
        Some(v) if !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) => {
            let n = v
                .parse::<u32>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("Invalid take number `{v}` in `<Edit:{raw_target}>`."))?;
            Some(n)
        }
        Some(other) => {
            return Err(format!(
                "Unsupported selector `.{other}` in `<Edit:{raw_target}>`: expected an optional numeric take."
            ));
        }
    };
    Ok(SourceRef {
        node: node.to_owned(),
        version,
    })
}

/// Parse a single Character reference (without enclosing angle brackets):
/// `Character`, `Character.Look`, `Face:Character`, or `Face:Character.Look`.
fn parse_character_inner(inner: &str) -> Result<(String, Option<String>, Scope), String> {
    let inner = inner.trim();
    if let Some((prefix, rest)) = inner.split_once(':') {
        if prefix.eq_ignore_ascii_case("face") {
            let (actor, look) = validate_actor_and_look(rest)?;
            return Ok((actor, look, Scope::FaceOnly));
        }
        return Err(format!(
            "Unsupported mention prefix `{prefix}:` in `<{inner}>`. Use `<Edit:VideoNode>`, `<Character>`, `<Character.Look>`, `<Face:Character>`, or `<Face:Character.Look>`."
        ));
    }
    let (actor, look) = validate_actor_and_look(inner)?;
    Ok((actor, look, Scope::Full))
}

struct ScannedMention<'a> {
    start: usize,
    end: usize,
    inner: &'a str,
}

/// Extract every `<...>` mention token with byte offsets in `text`, rejecting empty `<>` or unclosed mention-like `<...`.
fn scan_mentions(text: &str) -> Result<Vec<ScannedMention<'_>>, String> {
    let mut found = Vec::new();
    let mut cursor = 0;
    while let Some(rel_open) = text[cursor..].find('<') {
        let open = cursor + rel_open;
        let after = &text[open + 1..];
        match after.find(['<', '>', '\n']) {
            Some(0) if after.as_bytes()[0] == b'>' => {
                return Err("Empty `<>` mention in brief.".into());
            }
            Some(end) if after.as_bytes()[end] == b'>' => {
                let close = open + 1 + end;
                found.push(ScannedMention {
                    start: open,
                    end: close + 1,
                    inner: &after[..end],
                });
                cursor = close + 1;
            }
            Some(end) => {
                let fragment = &after[..end];
                if fragment
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | ':'))
                {
                    return Err(format!("Unclosed mention `<{fragment}` in brief."));
                }
                cursor = open + 1 + end;
            }
            None => {
                if after
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | ':'))
                {
                    return Err(format!("Unclosed mention `<{after}` in brief."));
                }
                break;
            }
        }
    }
    Ok(found)
}

fn sanitize_literal_segment(segment: &str) -> String {
    segment.replace('<', "(").replace('>', ")")
}

/// Parse and strictly validate a natural-language brief containing `<Edit:VideoNode>` (optional)
/// and 1 to 4 distinct `<Character>` / `<Character.Look>` / `<Face:Character>` / `<Face:Character.Look>` tags.
pub(crate) fn parse_brief(instruction: &str) -> Result<ParsedBrief, String> {
    let instruction = instruction.trim();
    if instruction.is_empty() {
        return Err("Provide a non-empty natural-language instruction with `--brief`.".into());
    }
    let tokens = scan_mentions(instruction)?;
    let mut source: Option<SourceRef> = None;
    let mut slots: Vec<CastSlot> = Vec::new();
    let mut seen_actors: BTreeMap<String, (Scope, String, String)> = BTreeMap::new();
    let mut redacted = String::with_capacity(instruction.len());
    let mut last_end = 0;

    for token in tokens {
        redacted.push_str(&sanitize_literal_segment(&instruction[last_end..token.start]));
        let raw = token.inner;
        let trimmed = raw.trim();
        if trimmed != raw || trimmed.is_empty() {
            return Err(format!("Malformed mention `<{raw}>`: remove surrounding spaces."));
        }
        if let Some((prefix, rest)) = raw.split_once(':')
            && prefix.eq_ignore_ascii_case("edit")
        {
            let parsed_src = parse_edit_target(rest)?;
            if source.is_some() {
                return Err("Specify at most one `<Edit:VideoNode>` source mention.".into());
            }
            source = Some(parsed_src);
            redacted.push_str("[source_video]");
            last_end = token.end;
            continue;
        }
        let (character, look, scope) = parse_character_inner(raw)?;
        let actor_key = name_key(&character);
        let look_key = look
            .as_deref()
            .map(name_key)
            .unwrap_or_else(|| "default".to_owned());
        if let Some((prev_scope, prev_look, prev_tag)) = seen_actors.get(&actor_key) {
            let tag = format_character_tag(&character, look.as_deref(), scope);
            if *prev_scope != scope {
                return Err(format!(
                    "Conflicting scopes for Character `{character}` (`{prev_tag}` vs `{tag}`): cannot mix full and Face: references."
                ));
            }
            if *prev_look != look_key {
                return Err(format!(
                    "Conflicting Looks for Character `{character}` (`{prev_tag}` vs `{tag}`)."
                ));
            }
            return Err(format!(
                "Duplicate Character `{character}` (`{prev_tag}` and `{tag}`): mention each replacement Character once."
            ));
        }
        let tag = format_character_tag(&character, look.as_deref(), scope);
        seen_actors.insert(actor_key, (scope, look_key, tag.clone()));
        let id = slot_id(slots.len());
        redacted.push_str(&format!("[{id}]"));
        last_end = token.end;
        slots.push(CastSlot {
            id,
            character,
            look,
            scope,
            tag,
        });
    }
    redacted.push_str(&sanitize_literal_segment(&instruction[last_end..]));

    if let Some(src) = &source {
        let src_key = name_key(&src.node);
        if seen_actors.contains_key(&src_key) {
            return Err(format!(
                "Source video node `{}` cannot also be used as a replacement Character.",
                src.node
            ));
        }
    }

    if !(1..=MAX_CAST).contains(&slots.len()) {
        return Err(format!(
            "Mention between 1 and {MAX_CAST} replacement Characters in `--brief` (found {}).",
            slots.len()
        ));
    }

    Ok(ParsedBrief {
        instruction: instruction.to_owned(),
        redacted_instruction: redacted,
        source,
        slots,
    })
}

/// Parse explicit `--replace 'SOURCE_CUE=CHARACTER'` specifications.
/// Supports `Character`, `Character.Look`, `Face:Character`, `Face:Character.Look`
/// (with or without enclosing `<...>`).
pub(crate) fn parse_explicit_roles(specs: &[String]) -> Result<Vec<ExplicitRole>, String> {
    if !(1..=MAX_CAST).contains(&specs.len()) {
        return Err(format!(
            "Provide between 1 and {MAX_CAST} source performers with `--replace`."
        ));
    }
    let mut cues = BTreeSet::new();
    let mut actors: BTreeMap<String, (Scope, String, String)> = BTreeMap::new();
    let mut out = Vec::with_capacity(specs.len());

    for (idx, spec) in specs.iter().enumerate() {
        let (raw_cue, raw_target) = spec
            .split_once('=')
            .ok_or("Use --replace 'source cue=Character.Look' or 'source cue=Face:Character'")?;
        let cue = collapse_ws(raw_cue);
        if cue.is_empty()
            || cue.len() > 256
            || cue.contains(['<', '>'])
            || contains_forbidden_h3_header(&cue)
        {
            return Err(
                "Use plain source cues (1–256 chars, no `<`, `>`, or H3 section headers) on the left of `=`."
                    .into(),
            );
        }
        let target = raw_target
            .trim()
            .strip_prefix('<')
            .and_then(|s| s.strip_suffix('>'))
            .unwrap_or(raw_target.trim());
        let (character, look, scope) = parse_character_inner(target)?;
        let cue_key = normalize_cue_key(&cue);
        if cue_key.is_empty() || !cues.insert(cue_key) {
            return Err("Each source cue must be non-empty and distinct.".into());
        }
        let actor_key = name_key(&character);
        let look_key = look
            .as_deref()
            .map(name_key)
            .unwrap_or_else(|| "default".to_owned());
        let tag = format_character_tag(&character, look.as_deref(), scope);
        if let Some((prev_scope, prev_look, prev_tag)) = actors.get(&actor_key) {
            if *prev_scope != scope {
                return Err(format!(
                    "Conflicting scopes for Character `{character}` (`{prev_tag}` vs `{tag}`)."
                ));
            }
            if *prev_look != look_key {
                return Err(format!(
                    "Conflicting Looks for Character `{character}` (`{prev_tag}` vs `{tag}`)."
                ));
            }
            return Err(format!(
                "Duplicate replacement Character `{character}` (`{prev_tag}` and `{tag}`)."
            ));
        }
        actors.insert(actor_key, (scope, look_key, tag.clone()));
        out.push(ExplicitRole {
            slot: CastSlot {
                id: slot_id(idx),
                character,
                look,
                scope,
                tag,
            },
            source_cue: cue,
        });
    }
    Ok(out)
}

/// Validate a `--video-node` or `--apply` node name (optionally `Node.Take` for source node).
pub(crate) fn parse_video_node_arg(raw: &str, allow_version: bool) -> Result<SourceRef, String> {
    let trimmed = raw.trim();
    let parsed = parse_edit_target(trimmed)?;
    if !allow_version && parsed.version.is_some() {
        return Err(format!(
            "Target node `{trimmed}` cannot include a take version; pass the video node name."
        ));
    }
    Ok(parsed)
}
