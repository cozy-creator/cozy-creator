//! What reads what, over any assets: names, `<mentions>`, and topological order.
use std::{cmp::Reverse, collections::BinaryHeap};

pub(crate) use needs::labels::name_key;
use serde_json::Value;
pub(crate) use strassen_media::mention::{AFTER, in_a_name, Mention, MentionRole, Span, bracketed, is_name, malformed_role, mention, slot_field_key, strip_role};

/// What a box calls itself in its own text: `<self.2>`, a version of it.
pub(crate) const SELF: &str = "self";

/// Whether `inner` starts with `edit:` (any case) but is not a valid mention (e.g. `edit:`, `edit:foo:bar`, `edit: a`).
#[cfg(test)]
pub(crate) fn is_malformed_edit(inner: &str) -> bool {
    matches!(malformed_role(inner), Some(MentionRole::Edit))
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
    let parts = text.split(|c| !strassen_media::mention::in_a_name(c)).filter(|part| !part.is_empty());
    parts.collect::<Vec<_>>().join("_")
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
    fn a_mention_is_said_without_what_its_for_and_its_prefix_kept() {
        let m = mention("EDIT:hero.2:48-120").unwrap();
        assert_eq!((m.spelled("Hero").as_str(), m.suffix("EDIT:hero.2:48-120")), ("Hero.2:48-120", ".2:48-120"));
        assert_eq!((m.written_prefix().as_str(), m.canonical_prefix().as_str()), ("edit:", "edit:"));
        for (written, prefix) in [("first-frame:hero", "first-frame:"), ("FirstFrame:shot.2", "FirstFrame:"), ("FIRST_FRAME:shot.2", "FIRST_FRAME:")] {
            let read = mention(written).unwrap();
            assert_eq!((read.written_prefix().as_str(), read.canonical_prefix().as_str(), read.slot_key().as_deref()), (prefix, "first_frame:", Some("first_frame")));
        }
        assert_eq!(mention("FirstFrame").unwrap().slot_key(), None);
        assert_eq!(mention_moved("LastFrame:shot.2", "shot", "Hero"), Some("LastFrame:Hero.2".into()));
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
    fn a_rename_keeps_the_frame_that_is_meant() {
        assert_eq!(mention_moved("Video1:7.2s", "Video1", "Intro"), Some("Intro:7.2s".into()));
        assert_eq!(mention_moved("Video1.2:last", "Video1", "Intro"), Some("Intro.2:last".into()));
        assert_eq!(mention_moved("first-frame:Video1:172", "Video1", "Intro"), Some("first-frame:Intro:172".into()));
        assert_eq!(mention_moved("Quay.robot", "Quay", "Pier"), Some("Pier.robot".into()));
    }
}
