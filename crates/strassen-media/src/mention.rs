//! What stands between `<` and `>` in a prompt: a box or a shot, and what of it is meant.
use crate::timeline::FrameSelector;

pub fn in_a_name(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-')
}

/// Whether `text` can be a name: only letters, digits, `_` and `-`. A `.` selects inside a box, and `:` a part of its video.
pub fn is_name(text: &str) -> bool {
    !text.is_empty() && text.chars().all(in_a_name)
}

/// The slot that no model has: what a shot comes after.
pub const AFTER: &str = "after";

/// The semantic role of a mention: a plain `<name>` reference, an `<edit:name>` edit target,
/// or an interface-driven `<slot:name>` attachment targeting a tool's declared media slot
/// (e.g. `<first-frame:hero>`, `<last-frame:end>`, `<plate:clip>`, `<mask:cutout>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MentionRole<'a> {
    Reference,
    Edit,
    /// Raw slot prefix as written before `:` (e.g. `"first-frame"` or `"first_frame"`).
    Slot(&'a str),
}

impl MentionRole<'_> {
    /// Character scope uses the existing prefix grammar and keeps its original spelling.
    pub fn is_face(&self) -> bool {
        matches!(self, Self::Slot(raw) if raw.eq_ignore_ascii_case("face"))
    }

    pub fn is_reference(&self) -> bool {
        matches!(self, Self::Reference)
    }

    pub fn is_edit(&self) -> bool {
        matches!(self, Self::Edit)
    }

    /// Normalized snake_case slot field key (`"first-frame"` -> `"first_frame"`), if this is a slot role.
    pub fn slot_key(&self) -> Option<String> {
        match self {
            Self::Slot(raw) => Some(slot_field_key(raw)),
            _ => None,
        }
    }

    /// Byte length of the leading prefix including `:`, as written in the raw mention.
    pub fn raw_prefix_len(&self) -> usize {
        match self {
            Self::Reference => 0,
            Self::Edit => 5,
            Self::Slot(raw) => raw.len() + 1,
        }
    }

    /// The prefix written before the box name, preserving the user's raw slot spelling (`"edit:"`, `"first-frame:"`, `"first_frame:"`, or `""`).
    pub fn written_prefix(&self) -> String {
        match self {
            Self::Reference => String::new(),
            Self::Edit => "edit:".to_owned(),
            Self::Slot(raw) => format!("{raw}:"),
        }
    }

    /// Canonical normalized prefix for memo keys and equivalence checks (`"edit:"`, `"first_frame:"`, or `""`).
    pub fn canonical_prefix(&self) -> String {
        match self {
            Self::Reference => String::new(),
            Self::Edit => "edit:".to_owned(),
            Self::Slot(raw) => format!("{}:", slot_field_key(raw)),
        }
    }
}

/// Preserve the written prefix on rename, but bind all three frame spellings
/// to the same slot. Other field names retain their separators.
pub fn slot_field_key(text: &str) -> String {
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
pub struct Mention<'a> {
    pub role: MentionRole<'a>,
    pub name: &'a str,
    pub version: Option<u32>,
    /// What it has beside its main output, by name: `<page.cleaned>`, or a picture kept of a shot, `<Quay.robot>`.
    pub part: Option<&'a str>,
    pub span: Option<Span>,
}

/// What a mention names of a video or timeline shot, after its `:`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Span {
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
    /// The frame it selects, if it's one by its number or second, or the last.
    pub fn frame(self) -> Option<FrameSelector> {
        match self {
            Self::Frame(frame) => Some(FrameSelector::Frame { frame }),
            Self::Second(at_s) => Some(FrameSelector::Seconds { at_s }),
            Self::LastFrame => Some(FrameSelector::Last),
            Self::Frames(..) | Self::Angle(_) | Self::Turn(..) => None,
        }
    }

    /// Whether this span selects a single still image frame rather than a video clip.
    pub fn is_single_frame(self) -> bool {
        matches!(self, Self::Frame(_) | Self::Second(_) | Self::LastFrame | Self::Angle(_))
    }
}

impl Mention<'_> {
    /// The one frame it selects, as a plan's shot is given by.
    pub fn frame(&self) -> Option<FrameSelector> {
        self.span.and_then(Span::frame)
    }

    /// How a function hears it, its box's own name in place of how it was typed (bare canonical key, without `edit:`).
    pub fn spelled(&self, name: &str) -> String {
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

    pub fn is_edit(&self) -> bool {
        self.role.is_edit()
    }

    pub fn slot_key(&self) -> Option<String> {
        self.role.slot_key()
    }

    /// `<after:Quay>`: a shot after a cut, written from what Quay showed. Its model is given nothing by it.
    pub fn comes_after(&self) -> bool {
        matches!(self.role, MentionRole::Slot(raw) if raw.eq_ignore_ascii_case(AFTER))
    }

    /// The prefix written before the box name: `"edit:"`, `"<slot>:"`, or `""`.
    pub fn written_prefix(&self) -> String {
        self.role.written_prefix()
    }

    /// Canonical normalized prefix for memo keys and equality (`"edit:"`, `"first_frame:"`, or `""`).
    pub fn canonical_prefix(&self) -> String {
        self.role.canonical_prefix()
    }

    /// Everything after the prefix and box name in `inner` (`.version`, `.part`, `:span`).
    pub fn suffix<'a>(&self, inner: &'a str) -> &'a str {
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
pub fn strip_role(inner: &str) -> (MentionRole<'_>, &str) {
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
pub fn mention(inner: &str) -> Option<Mention<'_>> {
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
pub fn malformed_role(inner: &str) -> Option<MentionRole<'_>> {
    let (role, _) = strip_role(inner);
    (!role.is_reference() && mention(inner).is_none()).then_some(role)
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

/// Every `<…>` in `text`, as written between its brackets, in order: no brackets or line break inside.
pub fn bracketed(text: &str) -> Vec<&str> {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Every form that something can be called by, beside those that look like one.
    #[test]
    fn every_form_beside_the_others() {
        use MentionRole::{Edit, Reference, Slot};
        let of = |role, name, version, part, span| Some(Mention { role, name, version, part, span });
        let forms = [
            // A box, a version of it, what it has beside its main output, and a picture kept of a shot.
            ("hero", of(Reference, "hero", None, None, None)),
            ("日本語", of(Reference, "日本語", None, None, None)),
            ("hero.2", of(Reference, "hero", Some(2), None, None)),
            ("self.1", of(Reference, "self", Some(1), None, None)),
            ("page.cleaned", of(Reference, "page", None, Some("cleaned"), None)),
            ("Quay.robot", of(Reference, "Quay", None, Some("robot"), None)),
            ("Quay.2.robot", of(Reference, "Quay", Some(2), Some("robot"), None)),
            ("Quay.robot2", of(Reference, "Quay", None, Some("robot2"), None)),
            // A frame, a clip, an angle and a turn.
            ("seg1:172", of(Reference, "seg1", None, None, Some(Span::Frame(172)))),
            ("seg1:0", of(Reference, "seg1", None, None, Some(Span::Frame(0)))),
            ("Video1.2:7.2s", of(Reference, "Video1", Some(2), None, Some(Span::Second(7.2)))),
            ("seg1:last", of(Reference, "seg1", None, None, Some(Span::LastFrame))),
            ("clip:48-120", of(Reference, "clip", None, None, Some(Span::Frames(48, Some(120))))),
            ("clip:48-", of(Reference, "clip", None, None, Some(Span::Frames(48, None)))),
            ("orbit:90deg", of(Reference, "orbit", None, None, Some(Span::Angle(90.0)))),
            ("orbit:90deg-180deg", of(Reference, "orbit", None, None, Some(Span::Turn(90.0, 180.0)))),
            // What it's for comes before a colon. A colon behind the name is a part of a video, so a kept picture has a dot.
            ("EDIT:hero.2:48-120", of(Edit, "hero", Some(2), None, Some(Span::Frames(48, Some(120))))),
            ("first-frame:hero", of(Slot("first-frame"), "hero", None, None, None)),
            ("FIRST_FRAME:shot.2", of(Slot("FIRST_FRAME"), "shot", Some(2), None, None)),
            ("first-frame:Quay.robot", of(Slot("first-frame"), "Quay", None, Some("robot"), None)),
            ("first-frame:seg1:last", of(Slot("first-frame"), "seg1", None, None, Some(Span::LastFrame))),
            ("plate:clip.2:48-120", of(Slot("plate"), "clip", Some(2), None, Some(Span::Frames(48, Some(120))))),
            ("first-frame:orbit:90deg", of(Slot("first-frame"), "orbit", None, None, Some(Span::Angle(90.0)))),
            ("Quay:robot", of(Slot("Quay"), "robot", None, None, None)),
            ("Quay:07", of(Slot("Quay"), "07", None, None, None)),
            // Boxes that are called like one of the words.
            ("edit", of(Reference, "edit", None, None, None)),
            ("edit.2", of(Reference, "edit", Some(2), None, None)),
            ("first-frame", of(Reference, "first-frame", None, None, None)),
            ("first-frame:last", of(Slot("first-frame"), "last", None, None, None)),
            ("edit:last", of(Edit, "last", None, None, None)),
            // A ratio, a time of day, an address, and what isn't whole.
            ("16:9", None),
            ("3:00", None),
            ("0:07", None),
            ("12:30s", None),
            ("https://example.com", None),
            ("hero.a.b", None),
            ("hero.", None),
            ("hero..a", None),
            ("edit:", None),
            ("edit: a", None),
            ("first-frame:foo:bar", None),
            ("first-frame:edit:hero", None),
        ];
        for (written, read) in forms {
            assert_eq!(mention(written), read, "<{written}>");
            if let Some(read) = read {
                assert!((read.written_prefix() + &read.spelled(read.name)).eq_ignore_ascii_case(written), "<{written}>");
            }
        }
        let frame = |written| mention(written).and_then(|read| read.frame());
        assert_eq!(frame("seg1:172"), Some(FrameSelector::Frame { frame: 172 }));
        assert_eq!(frame("seg1.2:7.2s"), Some(FrameSelector::Seconds { at_s: 7.2 }));
        assert_eq!(frame("seg1:last"), Some(FrameSelector::Last));
        assert!(["seg1", "seg1:48-120", "seg1:90deg", "seg1.robot"].into_iter().all(|written| frame(written).is_none()));
        for (written, role) in [("edit:", Some(Edit)), ("first-frame: a", Some(Slot("first-frame"))), ("first-frame:foo:bar", Some(Slot("first-frame"))), ("16:9", None), ("https://example.com", None)] {
            assert_eq!(malformed_role(written), role, "<{written}>");
        }
    }
}
