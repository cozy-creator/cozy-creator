//! What reads what, over any assets: names, `<mentions>`, and topological order.
use std::{cmp::Reverse, collections::BinaryHeap};

pub(crate) use needs::labels::name_key;
use serde_json::Value;

fn in_a_name(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-')
}

/// Whether `text` can be a name: only letters, digits, `_` and `-`. A `.` selects inside a box, and `:` a part of its video.
pub(crate) fn is_name(text: &str) -> bool {
    !text.is_empty() && text.chars().all(in_a_name)
}

/// What a box calls itself in its own text: `<self.2>`, a version of it.
pub(crate) const SELF: &str = "self";

/// The semantic role of a mention: a plain `<name>` reference, an `<edit:name>` edit target,
/// or an interface-driven `<slot:name>` attachment targeting a tool's declared media slot
/// (e.g. `<first-frame:hero>`, `<last-frame:end>`, `<plate:clip>`, `<mask:cutout>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MentionRole<'a> {
    Reference,
    Edit,
    /// Raw slot prefix as written before `:` (e.g. `"first-frame"` or `"first_frame"`).
    Slot(&'a str),
}

impl MentionRole<'_> {
    /// Character scope uses the existing prefix grammar and keeps its original spelling.
    pub(crate) fn is_face(&self) -> bool {
        matches!(self, Self::Slot(raw) if raw.eq_ignore_ascii_case("face"))
    }

    pub(crate) fn is_reference(&self) -> bool {
        matches!(self, Self::Reference)
    }

    pub(crate) fn is_edit(&self) -> bool {
        matches!(self, Self::Edit)
    }

    /// Normalized snake_case slot field key (`"first-frame"` -> `"first_frame"`), if this is a slot role.
    pub(crate) fn slot_key(&self) -> Option<String> {
        match self {
            Self::Slot(raw) => Some(slot_field_key(raw)),
            _ => None,
        }
    }

    /// Byte length of the leading prefix including `:`, as written in the raw mention.
    pub(crate) fn raw_prefix_len(&self) -> usize {
        match self {
            Self::Reference => 0,
            Self::Edit => 5,
            Self::Slot(raw) => raw.len() + 1,
        }
    }

    /// The prefix written before the box name, preserving the user's raw slot spelling (`"edit:"`, `"first-frame:"`, `"first_frame:"`, or `""`).
    pub(crate) fn written_prefix(&self) -> String {
        match self {
            Self::Reference => String::new(),
            Self::Edit => "edit:".to_owned(),
            Self::Slot(raw) => format!("{raw}:"),
        }
    }

    /// Canonical normalized prefix for memo keys and equivalence checks (`"edit:"`, `"first_frame:"`, or `""`).
    pub(crate) fn canonical_prefix(&self) -> String {
        match self {
            Self::Reference => String::new(),
            Self::Edit => "edit:".to_owned(),
            Self::Slot(raw) => format!("{}:", slot_field_key(raw)),
        }
    }
}

/// Preserve the written prefix on rename, but bind all three frame spellings
/// to the same slot. Other field names retain their separators.
pub(crate) fn slot_field_key(text: &str) -> String {
    let key = text.replace('-', "_").to_ascii_lowercase();
    match key.as_str() {
        "firstframe" => "first_frame".into(),
        "lastframe" => "last_frame".into(),
        _ => key,
    }
}

fn is_role_prefix(text: &str) -> bool {
    !text.is_empty()
        && text.as_bytes()[0].is_ascii_alphabetic()
        && text.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

/// A mention, `<name.2.cleaned:48-120>`, `<edit:name.2.cleaned:48-120>`, or `<first-frame:name.2>`: an optional role/slot prefix, a box, a version of it, an extra of that version, and a part of its video.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mention<'a> {
    pub role: MentionRole<'a>,
    pub name: &'a str,
    pub version: Option<u32>,
    /// An extra output of the version: `<page.cleaned>`.
    pub part: Option<&'a str>,
    pub span: Option<Span>,
}

/// What a mention names of a video or timeline shot, after its `:`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Span {
    /// Frames `in` to `out` (not counting it), or to its end: `:48-120`, `:48-` -> `"video"`.
    Frames(u32, Option<u32>),
    /// Single 0-based frame index: `:0`, `:172` -> `"image"`.
    Frame(u32),
    /// Single frame at timestamp in seconds: `:7.2s`, `:0s`, `:12.5s` -> `"image"`.
    Second(f64),
    /// Final visible frame of a video or shot: `:last` -> `"image"`.
    LastFrame,
    /// An orbit's frame at this angle, as a picture: `:120deg` -> `"image"`.
    Angle(f64),
    /// An orbit's turn from one angle to another, as a clip: `:90deg-180deg` -> `"video"`.
    Turn(f64, f64),
}

impl Span {
    /// Whether this span selects a single still image frame rather than a video clip.
    pub(crate) fn is_single_frame(self) -> bool {
        matches!(self, Self::Frame(_) | Self::Second(_) | Self::LastFrame | Self::Angle(_))
    }
}

impl Mention<'_> {
    /// How a function hears it, its box's own name in place of how it was typed (bare canonical key, without `edit:`).
    pub(crate) fn spelled(&self, name: &str) -> String {
        let mut out = name.to_owned();
        if let Some(version) = self.version {
            out.push_str(&format!(".{version}"));
        }
        if let Some(part) = self.part {
            out.push_str(&format!(".{part}"));
        }
        match self.span {
            None => {}
            Some(Span::Frames(from, to)) => out.push_str(&format!(":{from}-{}", to.map_or_else(String::new, |to| to.to_string()))),
            Some(Span::Frame(at)) => out.push_str(&format!(":{at}")),
            Some(Span::Second(sec)) => out.push_str(&format!(":{sec}s")),
            Some(Span::LastFrame) => out.push_str(":last"),
            Some(Span::Angle(at)) => out.push_str(&format!(":{at}deg")),
            Some(Span::Turn(from, to)) => out.push_str(&format!(":{from}deg-{to}deg")),
        }
        out
    }

    pub(crate) fn is_edit(&self) -> bool {
        self.role.is_edit()
    }

    pub(crate) fn slot_key(&self) -> Option<String> {
        self.role.slot_key()
    }

    /// The prefix written before the box name: `"edit:"`, `"<slot>:"`, or `""`.
    pub(crate) fn written_prefix(&self) -> String {
        self.role.written_prefix()
    }

    /// Canonical normalized prefix for memo keys and equality (`"edit:"`, `"first_frame:"`, or `""`).
    pub(crate) fn canonical_prefix(&self) -> String {
        self.role.canonical_prefix()
    }

    /// Everything after the prefix and box name in `inner` (`.version`, `.part`, `:span`).
    pub(crate) fn suffix<'a>(&self, inner: &'a str) -> &'a str {
        inner.get(self.role.raw_prefix_len() + self.name.len()..).unwrap_or("")
    }
}

fn is_known_media_slot(head: &str) -> bool {
    matches!(
        slot_field_key(head).as_str(),
        "first_frame" | "last_frame" | "plate" | "mask" | "face"
    )
}

/// Strips a leading role/slot prefix (`edit:` or `<slot-name>:`) when present, keeping `<clip:48-120>`,
/// `<Video1:7.2s>`, `<seg1:172>`, `<seg1:last>`, and `<orbit:90deg>` spans unambiguous while preserving
/// known media slot prefixes targeting a box literally named `last` (`<first-frame:last>`).
pub(crate) fn strip_role(inner: &str) -> (MentionRole<'_>, &str) {
    let Some((head, tail)) = inner.split_once(':') else {
        return (MentionRole::Reference, inner);
    };
    if head.eq_ignore_ascii_case("edit") {
        return (MentionRole::Edit, tail);
    }
    if is_role_prefix(head) && !tail.starts_with("//") {
        if !tail.contains(':') && span_of(tail).is_some() {
            if tail.eq_ignore_ascii_case("last") && is_known_media_slot(head) {
                return (MentionRole::Slot(head), tail);
            }
            return (MentionRole::Reference, inner);
        }
        return (MentionRole::Slot(head), tail);
    }
    (MentionRole::Reference, inner)
}

/// `inner` as a mention, if it is one.
pub(crate) fn mention(inner: &str) -> Option<Mention<'_>> {
    let (role, rest) = strip_role(inner);
    let (head, span) = match rest.split_once(':') {
        None => (rest, None),
        Some((head, span)) => (head, Some(span_of(span)?)),
    };
    let mut parts = head.split('.');
    let name = parts.next().filter(|name| is_name(name))?;
    // Guard ratios (`<16:9>`) and clock timestamps (`<3:00>`, `<0:07>`, `<12:30s>`):
    // single-frame selectors require at least one non-ASCII-digit in the target name.
    if matches!(span, Some(Span::Frame(_) | Span::Second(_) | Span::LastFrame))
        && name.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let (mut version, mut part) = (None, None);
    for (n, word) in parts.enumerate() {
        match word.parse::<u32>() {
            Ok(number) if n == 0 && word.bytes().all(|byte| byte.is_ascii_digit()) => version = Some(number),
            _ if part.is_none() && is_name(word) => part = Some(word),
            _ => return None,
        }
    }
    Some(Mention { role, name, version, part, span })
}

/// If `inner` carries a role/slot prefix (`edit:` or `<slot>:`) but is not a valid mention, returns that role.
pub(crate) fn malformed_role(inner: &str) -> Option<MentionRole<'_>> {
    let (role, _) = strip_role(inner);
    (!role.is_reference() && mention(inner).is_none()).then_some(role)
}

/// Whether `inner` starts with `edit:` (any case) but is not a valid mention (e.g. `edit:`, `edit:foo:bar`, `edit: a`).
#[cfg(test)]
pub(crate) fn is_malformed_edit(inner: &str) -> bool {
    matches!(malformed_role(inner), Some(MentionRole::Edit))
}

/// `48-120`, `48-`, `172`, `0`, `7.2s`, `last`, `120deg` or `90deg-180deg`.
fn span_of(text: &str) -> Option<Span> {
    let uint = |s: &str| {
        (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .then(|| s.parse::<u32>().ok())
            .flatten()
    };
    // Single-frame index forbids multi-digit leading zeros ("00", "07") so clock times never match.
    let single_frame = |s: &str| {
        if s.len() > 1 && s.starts_with('0') {
            return None;
        }
        uint(s)
    };
    let decimal_with_suffix = |s: &str, suffix: &str| {
        let digits = s.strip_suffix(suffix)?;
        let (whole, fraction) = digits.split_once('.').unwrap_or((digits, "0"));
        let plain = |part: &str| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
        (plain(whole) && plain(fraction))
            .then(|| digits.parse::<f64>().ok())
            .flatten()
            .filter(|at| at.is_finite() && *at >= 0.0)
    };
    if text.eq_ignore_ascii_case("last") {
        return Some(Span::LastFrame);
    }
    match text.split_once('-') {
        None => {
            if let Some(deg) = decimal_with_suffix(text, "deg") {
                Some(Span::Angle(deg))
            } else if let Some(sec) = decimal_with_suffix(text, "s") {
                Some(Span::Second(sec))
            } else {
                Some(Span::Frame(single_frame(text)?))
            }
        }
        Some((from, to)) if from.ends_with("deg") => {
            Some(Span::Turn(decimal_with_suffix(from, "deg")?, decimal_with_suffix(to, "deg")?))
        }
        Some((from, to)) => {
            Some(Span::Frames(uint(from)?, if to.is_empty() { None } else { Some(uint(to)?) }))
        }
    }
}

/// `abr.2` as the name it's a version of, and that number.
pub(crate) fn version_of(mention: &str) -> Option<(&str, u32)> {
    let read = self::mention(mention)?;
    Some((read.name, read.version?))
}

/// Whether something new can go by `name`: no `.`, and `self` is the box a text is in.
pub(crate) fn can_take(name: &str) -> bool {
    is_name(name) && name_key(name) != SELF
}

/// `mention` once `from` is called `to`, what follows its name with it: `<from>`, `<edit:from.2>`, `<from:4-9>`. None: it doesn't say `from`.
pub(crate) fn mention_moved(mention: &str, from: &str, to: &str) -> Option<String> {
    let read = self::mention(mention)?;
    (name_key(read.name) == name_key(from)).then(|| format!("{}{to}{}", read.written_prefix(), read.suffix(mention)))
}

/// `text` as it could be a name: what a name can't hold becomes `_`.
pub(crate) fn as_name(text: &str) -> String {
    let parts = text.split(|c| !in_a_name(c)).filter(|part| !part.is_empty());
    parts.collect::<Vec<_>>().join("_")
}

/// Every `<…>` in `text`, as written between its brackets, in order: no brackets or line break inside.
pub(crate) fn bracketed(text: &str) -> Vec<&str> {
    let mut found = vec![];
    let mut rest = text;
    while let Some(open) = rest.find('<') {
        let after = &rest[open + 1..];
        match after.find(['<', '>', '\n']) {
            Some(end) if end > 0 && after.as_bytes()[end] == b'>' => {
                found.push(&after[..end]);
                rest = &after[end + 1..];
            }
            Some(end) => rest = &after[end..],
            None => break,
        }
    }
    found
}

/// `text` in parts that a rename of what it mentions leaves as many as they were: each character, and each `<…>` as one.
pub(crate) fn parts(text: &str) -> Vec<&str> {
    let (mut parts, mut rest) = (vec![], text);
    while let Some(first) = rest.chars().next() {
        // Looked for only where a mention can begin: from every character, a long line would take the square of its length.
        let end = if first == '<' { rest[1..].find(['<', '>', '\n']).filter(|&end| end > 0 && rest.as_bytes()[end + 1] == b'>') } else { None };
        let (part, after) = rest.split_at(end.map_or(first.len_utf8(), |end| end + 2));
        parts.push(part);
        rest = after;
    }
    parts
}

/// `text` with each mention `with` has words for replaced by them, brackets and all. The rest stays as written.
pub(crate) fn mentions_replaced(text: &str, with: &mut dyn FnMut(&str) -> Option<String>) -> String {
    let (mut said, mut rest) = (String::with_capacity(text.len()), text);
    while let Some(open) = rest.find('<') {
        let after = &rest[open + 1..];
        let inner = after.find(['<', '>', '\n']).filter(|&end| after.as_bytes()[end] == b'>').map(|end| &after[..end]);
        said.push_str(&rest[..open]);
        match inner.filter(|inner| mention(inner).is_some()).and_then(|inner| Some((inner, with(inner)?))) {
            Some((inner, words)) => {
                said.push_str(&words);
                rest = &after[inner.len() + 1..];
            }
            None => {
                said.push('<');
                rest = after;
            }
        }
    }
    said.push_str(rest);
    said
}

/// Every mention in `text`: a `<…>` holding a name, and what selects in it.
pub(crate) fn mentions(text: &str) -> Vec<&str> {
    bracketed(text).into_iter().filter(|text| mention(text).is_some()).collect()
}

/// `Post office` or `Hanne's_kitchen` as a box could be called: people and models write a name as it's said. None: it's no name, or one as it stands.
pub(crate) fn as_said(inner: &str) -> Option<String> {
    let word = |c: char| in_a_name(c) || matches!(c, ' ' | ':' | '.' | '\'' | '’');
    if mention(inner).is_some() || !inner.chars().all(word) || !inner.trim().starts_with(char::is_alphanumeric) {
        return None;
    }
    let name: String = inner.trim().chars().map(|c| if in_a_name(c) || matches!(c, ':' | '.') { c } else { '_' }).collect();
    mention(&name).is_some().then_some(name)
}

/// Whether `inner` counts something, as `Subject 1` and `Picture 2` do, which models are told of by that.
pub(crate) fn counts(inner: &str) -> bool {
    inner.trim().rsplit_once(' ').is_some_and(|(_, number)| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
}

/// Every mention in any text under `value`.
pub(crate) fn mentions_in(value: &Value) -> Vec<String> {
    match value {
        Value::String(text) => mentions(text).into_iter().map(str::to_owned).collect(),
        Value::Array(items) => items.iter().flat_map(mentions_in).collect(),
        Value::Object(fields) => fields.values().flat_map(mentions_in).collect(),
        _ => vec![],
    }
}

/// How many single-character edits turn `a` into `b`.
pub(crate) fn edits(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let cost = if x == y { diagonal } else { diagonal.min(row[j]).min(row[j + 1]) + 1 };
            diagonal = row[j + 1];
            row[j + 1] = cost;
        }
    }
    row[b.len()]
}

pub(crate) struct Graph {
    pub upstream: Vec<Vec<usize>>,
    /// Topological: every asset after what it reads.
    pub order: Vec<usize>,
    /// Mentions that would close a cycle, left out: the reader, and what it mentions.
    pub closing: Vec<(usize, usize)>,
}

impl Graph {
    /// Each asset's reads ordered; a mention that closes a cycle is left out, the text staying as written (`closing`), and
    /// `fixed` (an entity's edge to what it links) goes last.
    pub(crate) fn new(mut upstream: Vec<Vec<usize>>, fixed: &[Vec<usize>]) -> Self {
        let mut closing = vec![];
        let order = loop {
            let cycle = match topological(&upstream) {
                Ok(order) => break order,
                Err(cycle) => cycle,
            };
            // The step that closes it first, among those made only of mentions.
            let steps: Vec<(usize, usize)> = (0..cycle.len()).rev().map(|n| (cycle[n], cycle[(n + 1) % cycle.len()])).collect();
            let (reader, read) = steps.iter().copied().find(|(reader, read)| !fixed[*reader].contains(read)).unwrap_or(steps[0]);
            upstream[reader].retain(|edge| *edge != read);
            closing.push((reader, read));
        };
        Self { upstream, order, closing }
    }
}

/// Each asset after what it reads, else in file order; what is left over holds a cycle, returned as
/// its assets, each reading the next and the last the first.
fn topological(upstream: &[Vec<usize>]) -> Result<Vec<usize>, Vec<usize>> {
    let mut placed = vec![false; upstream.len()];
    let mut order = vec![];
    let mut readers = vec![vec![]; upstream.len()];
    let mut waits: Vec<usize> = upstream.iter().map(Vec::len).collect();
    for (i, reads) in upstream.iter().enumerate() {
        for &read in reads {
            readers[read].push(i);
        }
    }
    let mut ready: BinaryHeap<Reverse<usize>> = (0..upstream.len()).filter(|&i| waits[i] == 0).map(Reverse).collect();
    while let Some(Reverse(i)) = ready.pop() {
        placed[i] = true;
        order.push(i);
        for &reader in &readers[i] {
            waits[reader] -= 1;
            if waits[reader] == 0 {
                ready.push(Reverse(reader));
            }
        }
    }
    let Some(start) = (0..upstream.len()).find(|&i| !placed[i]) else {
        return Ok(order);
    };
    let mut path = vec![start];
    loop {
        let at = *path.last().expect("a path");
        let up = upstream[at].iter().copied().find(|&j| !placed[j]).expect("an asset left over reads one");
        if let Some(from) = path.iter().position(|&i| i == up) {
            return Err(path[from..].to_vec());
        }
        path.push(up);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pasted book without a line break is told apart at once: by the square of its length this would take hours.
    #[test]
    fn a_long_line_is_in_as_many_parts_as_characters() {
        assert_eq!(parts("a<b> <c<d>\n<>é"), ["a", "<b>", " ", "<", "c", "<d>", "\n", "<", ">", "é"]);
        assert_eq!(parts(&"é".repeat(4 << 20)).len(), 4 << 20);
        assert_eq!(parts(&"<".repeat(1 << 20)).len(), 1 << 20);
    }

    #[test]
    fn mention_parses_edit_prefix_and_preserves_box_named_edit() {
        assert_eq!(mention("edit"), Some(Mention { role: MentionRole::Reference, name: "edit", version: None, part: None, span: None }));
        assert_eq!(mention("edit.2"), Some(Mention { role: MentionRole::Reference, name: "edit", version: Some(2), part: None, span: None }));
        assert_eq!(mention("edit:hero"), Some(Mention { role: MentionRole::Edit, name: "hero", version: None, part: None, span: None }));
        assert_eq!(mention("EDIT:hero.2"), Some(Mention { role: MentionRole::Edit, name: "hero", version: Some(2), part: None, span: None }));
        assert_eq!(mention("edit:hero.cleaned"), Some(Mention { role: MentionRole::Edit, name: "hero", version: None, part: Some("cleaned"), span: None }));
        assert_eq!(
            mention("edit:clip:48-120"),
            Some(Mention { role: MentionRole::Edit, name: "clip", version: None, part: None, span: Some(Span::Frames(48, Some(120))) })
        );
        assert_eq!(
            mention("EDIT:hero.2:48-120"),
            Some(Mention { role: MentionRole::Edit, name: "hero", version: Some(2), part: None, span: Some(Span::Frames(48, Some(120))) })
        );
        assert_eq!(
            mention("edit:orbit:90deg"),
            Some(Mention { role: MentionRole::Edit, name: "orbit", version: None, part: None, span: Some(Span::Angle(90.0)) })
        );
        assert_eq!(
            mention("edit:orbit:90deg-180deg"),
            Some(Mention { role: MentionRole::Edit, name: "orbit", version: None, part: None, span: Some(Span::Turn(90.0, 180.0)) })
        );
        assert_eq!(mention("edit:self.1"), Some(Mention { role: MentionRole::Edit, name: "self", version: Some(1), part: None, span: None }));

        // spelled() always returns the bare canonical key without role prefix
        let m = mention("EDIT:hero.2:48-120").unwrap();
        assert_eq!(m.spelled("Hero"), "Hero.2:48-120");
        assert_eq!(m.written_prefix(), "edit:");
        assert_eq!(m.canonical_prefix(), "edit:");
        assert_eq!(m.suffix("EDIT:hero.2:48-120"), ".2:48-120");
    }

    #[test]
    fn mention_parses_generalized_slot_prefixes_and_preserves_spans_and_urls() {
        assert_eq!(mention("first-frame"), Some(Mention { role: MentionRole::Reference, name: "first-frame", version: None, part: None, span: None }));
        assert_eq!(mention("last-frame"), Some(Mention { role: MentionRole::Reference, name: "last-frame", version: None, part: None, span: None }));

        let ff = mention("first-frame:hero").unwrap();
        assert_eq!(ff, Mention { role: MentionRole::Slot("first-frame"), name: "hero", version: None, part: None, span: None });
        assert_eq!(ff.slot_key().as_deref(), Some("first_frame"));
        assert_eq!(ff.written_prefix(), "first-frame:");
        assert_eq!(ff.canonical_prefix(), "first_frame:");
        assert_eq!(ff.spelled("Hero"), "Hero");

        let frame = mention("FirstFrame:shot.2").unwrap();
        assert_eq!(frame.canonical_prefix(), "first_frame:");
        assert_eq!(frame.written_prefix(), "FirstFrame:");
        assert_eq!(mention_moved("LastFrame:shot.2", "shot", "Hero"), Some("LastFrame:Hero.2".into()));
        assert_eq!(mention("FirstFrame").unwrap().slot_key(), None);

        let ff_snake = mention("FIRST_FRAME:shot.2").unwrap();
        assert_eq!(ff_snake, Mention { role: MentionRole::Slot("FIRST_FRAME"), name: "shot", version: Some(2), part: None, span: None });
        assert_eq!(ff_snake.slot_key().as_deref(), Some("first_frame"));
        assert_eq!(ff_snake.written_prefix(), "FIRST_FRAME:");
        assert_eq!(ff_snake.canonical_prefix(), "first_frame:");
        assert_eq!(ff_snake.suffix("FIRST_FRAME:shot.2"), ".2");

        let lf = mention("last-frame:ending.cleaned").unwrap();
        assert_eq!(lf, Mention { role: MentionRole::Slot("last-frame"), name: "ending", version: None, part: Some("cleaned"), span: None });
        assert_eq!(lf.slot_key().as_deref(), Some("last_frame"));

        let ff_angle = mention("first-frame:orbit:90deg").unwrap();
        assert_eq!(
            ff_angle,
            Mention { role: MentionRole::Slot("first-frame"), name: "orbit", version: None, part: None, span: Some(Span::Angle(90.0)) }
        );
        assert_eq!(ff_angle.suffix("first-frame:orbit:90deg"), ":90deg");

        let plate = mention("plate:clip.2:48-120").unwrap();
        assert_eq!(
            plate,
            Mention { role: MentionRole::Slot("plate"), name: "clip", version: Some(2), part: None, span: Some(Span::Frames(48, Some(120))) }
        );
        assert_eq!(plate.slot_key().as_deref(), Some("plate"));
        assert_eq!(plate.suffix("plate:clip.2:48-120"), ".2:48-120");

        let mask = mention("mask:cutout").unwrap();
        assert_eq!(mask, Mention { role: MentionRole::Slot("mask"), name: "cutout", version: None, part: None, span: None });

        assert_eq!(
            mention("first-frame:self.1"),
            Some(Mention { role: MentionRole::Slot("first-frame"), name: "self", version: Some(1), part: None, span: None })
        );
        assert_eq!(
            mention("first-frame:日本語"),
            Some(Mention { role: MentionRole::Slot("first-frame"), name: "日本語", version: None, part: None, span: None })
        );

        // Existing frame/angle spans remain plain references, never mistaken for slot prefixes
        assert_eq!(
            mention("clip:48-120"),
            Some(Mention { role: MentionRole::Reference, name: "clip", version: None, part: None, span: Some(Span::Frames(48, Some(120))) })
        );
        assert_eq!(
            mention("clip:48-"),
            Some(Mention { role: MentionRole::Reference, name: "clip", version: None, part: None, span: Some(Span::Frames(48, None)) })
        );
        assert_eq!(
            mention("orbit:90deg"),
            Some(Mention { role: MentionRole::Reference, name: "orbit", version: None, part: None, span: Some(Span::Angle(90.0)) })
        );
        assert_eq!(
            mention("orbit:90deg-180deg"),
            Some(Mention { role: MentionRole::Reference, name: "orbit", version: None, part: None, span: Some(Span::Turn(90.0, 180.0)) })
        );

        // Numeric ratios and URLs are not mentions or malformed roles
        assert_eq!(mention("16:9"), None);
        assert_eq!(mention("3:00"), None);
        assert_eq!(mention("https://example.com"), None);
        assert_eq!(malformed_role("16:9"), None);
        assert_eq!(malformed_role("https://example.com"), None);

        // Malformed slot mentions are detected
        assert_eq!(malformed_role("first-frame:"), Some(MentionRole::Slot("first-frame")));
        assert_eq!(malformed_role("first-frame: a"), Some(MentionRole::Slot("first-frame")));
        assert_eq!(malformed_role("first-frame:foo:bar"), Some(MentionRole::Slot("first-frame")));
        assert_eq!(malformed_role("first-frame:edit:hero"), Some(MentionRole::Slot("first-frame")));
    }

    #[test]
    fn is_malformed_edit_detects_bad_edit_mentions_only() {
        assert!(is_malformed_edit("edit:"));
        assert!(is_malformed_edit("EDIT:"));
        assert!(is_malformed_edit("edit: a"));
        assert!(is_malformed_edit("edit:foo:bar"));
        assert!(is_malformed_edit("edit:edit:hero"));
        assert!(is_malformed_edit("edit:hero.a.b"));

        assert!(!is_malformed_edit("edit"));
        assert!(!is_malformed_edit("edit.2"));
        assert!(!is_malformed_edit("edit:hero"));
        assert!(!is_malformed_edit("edit:clip:48-120"));
        assert!(!is_malformed_edit("first-frame:"));
        assert!(!is_malformed_edit("hero"));
        assert!(!is_malformed_edit("日本語"));
        assert_eq!(mention("日本語"), Some(Mention { role: MentionRole::Reference, name: "日本語", version: None, part: None, span: None }));
        assert_eq!(mention("edit:日本語"), Some(Mention { role: MentionRole::Edit, name: "日本語", version: None, part: None, span: None }));
    }

    #[test]
    fn mention_moved_preserves_role_prefixes_and_selectors() {
        assert_eq!(mention_moved("hero", "hero", "protagonist"), Some("protagonist".into()));
        assert_eq!(mention_moved("edit:hero", "hero", "protagonist"), Some("edit:protagonist".into()));
        assert_eq!(mention_moved("EDIT:hero.2:48-120", "hero", "protagonist"), Some("edit:protagonist.2:48-120".into()));
        assert_eq!(mention_moved("edit:hero.cleaned", "hero", "protagonist"), Some("edit:protagonist.cleaned".into()));
        assert_eq!(mention_moved("first-frame:hero", "hero", "protagonist"), Some("first-frame:protagonist".into()));
        assert_eq!(mention_moved("first_frame:hero.2", "hero", "protagonist"), Some("first_frame:protagonist.2".into()));
        assert_eq!(mention_moved("last-frame:hero.cleaned", "hero", "protagonist"), Some("last-frame:protagonist.cleaned".into()));
        assert_eq!(mention_moved("plate:hero:48-120", "hero", "protagonist"), Some("plate:protagonist:48-120".into()));
        assert_eq!(mention_moved("edit", "edit", "cut"), Some("cut".into()));
        assert_eq!(mention_moved("first-frame", "first-frame", "opening"), Some("opening".into()));
        assert_eq!(mention_moved("edit:other", "hero", "protagonist"), None);
        assert_eq!(mention_moved("first-frame:other", "hero", "protagonist"), None);
    }

    #[test]
    fn single_frame_selectors_disambiguate_ratios_clocks_urls_and_slot_named_last() {
        assert_eq!(
            mention("Video1:7.2s"),
            Some(Mention { role: MentionRole::Reference, name: "Video1", version: None, part: None, span: Some(Span::Second(7.2)) })
        );
        assert_eq!(
            mention("Video1.2:7.2s"),
            Some(Mention { role: MentionRole::Reference, name: "Video1", version: Some(2), part: None, span: Some(Span::Second(7.2)) })
        );
        assert_eq!(
            mention("seg1:7.2s"),
            Some(Mention { role: MentionRole::Reference, name: "seg1", version: None, part: None, span: Some(Span::Second(7.2)) })
        );
        assert_eq!(
            mention("seg1:172"),
            Some(Mention { role: MentionRole::Reference, name: "seg1", version: None, part: None, span: Some(Span::Frame(172)) })
        );
        assert_eq!(
            mention("seg1:0"),
            Some(Mention { role: MentionRole::Reference, name: "seg1", version: None, part: None, span: Some(Span::Frame(0)) })
        );
        assert_eq!(
            mention("seg1:last"),
            Some(Mention { role: MentionRole::Reference, name: "seg1", version: None, part: None, span: Some(Span::LastFrame) })
        );
        assert_eq!(
            mention("first-frame:seg1:last"),
            Some(Mention { role: MentionRole::Slot("first-frame"), name: "seg1", version: None, part: None, span: Some(Span::LastFrame) })
        );
        assert_eq!(
            mention("first-frame:Video1:7.2s"),
            Some(Mention { role: MentionRole::Slot("first-frame"), name: "Video1", version: None, part: None, span: Some(Span::Second(7.2)) })
        );
        // Box literally named `last` under a known slot prefix stays Slot(first-frame), name = "last".
        assert_eq!(
            mention("first-frame:last"),
            Some(Mention { role: MentionRole::Slot("first-frame"), name: "last", version: None, part: None, span: None })
        );
        assert_eq!(
            mention("edit:last"),
            Some(Mention { role: MentionRole::Edit, name: "last", version: None, part: None, span: None })
        );
        assert!(Span::Frame(172).is_single_frame());
        assert!(Span::Second(7.2).is_single_frame());
        assert!(Span::LastFrame.is_single_frame());
        assert!(Span::Angle(90.0).is_single_frame());
        assert!(!Span::Frames(0, Some(24)).is_single_frame());
        assert!(!Span::Turn(0.0, 90.0).is_single_frame());

        // Ratios, clock timestamps, and URLs are never parsed as mentions.
        for non_mention in ["16:9", "3:00", "0:07", "12:30s", "https://example.com"] {
            assert_eq!(mention(non_mention), None, "unexpected mention for {non_mention}");
            assert_eq!(malformed_role(non_mention), None, "unexpected malformed role for {non_mention}");
        }

        // Rename preservation across single-frame selectors.
        assert_eq!(mention_moved("Video1:7.2s", "Video1", "Intro"), Some("Intro:7.2s".into()));
        assert_eq!(mention_moved("Video1.2:last", "Video1", "Intro"), Some("Intro.2:last".into()));
        assert_eq!(mention_moved("first-frame:Video1:172", "Video1", "Intro"), Some("first-frame:Intro:172".into()));
        assert_eq!(mention("seg1:7.2s").unwrap().spelled("seg1"), "seg1:7.2s");
        assert_eq!(mention("seg1:172").unwrap().spelled("seg1"), "seg1:172");
        assert_eq!(mention("seg1:last").unwrap().spelled("seg1"), "seg1:last");
    }
}
