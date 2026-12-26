//! What a change of a text is: the few edits that make it, so what two people change in one text merges, each in its place (cl-1660).
//! The page works it out the same way (`edits` in `web/app/src/canvas/words.ts`); `edits.json` holds for both.
use std::ops::Range;

use api::calcifer::project::Splice;

/// With more words than this put in or taken out, one text is not a change of the other.
const ANOTHER: usize = 2000;

/// What turns `from` into `to`, whole words staying whole words where they're the same: the last first, so each one's place is as `from`
/// has it. Words kept between two longer changes go with them: two rewrites of a text read better one after the other than mixed.
pub(super) fn edits(from: &str, to: &str) -> Vec<Splice> {
    let (was, is) = (words(from), words(to));
    let kept = kept(from, to, &was, &is);
    let (mut found, mut at, mut here, mut there) = (vec![], 0, 0, 0);
    let ends = (from.len()..from.len(), to.len()..to.len());
    for (old, new) in kept.into_iter().map(|(old, new)| (was[old].clone(), is[new].clone())).chain([ends]) {
        let (before, after) = (&from[here..old.start], &to[there..new.start]);
        if before != after {
            let change = differing(before, after);
            found.push(Splice { at: at + change.at, ..change });
        }
        at += from[here..old.end].chars().count() as u32;
        (here, there) = (old.end, new.end);
    }
    found.reverse();
    found
}

/// The words of `from` that `to` still has, by their places in each.
fn kept(from: &str, to: &str, was: &[Range<usize>], is: &[Range<usize>]) -> Vec<(usize, usize)> {
    let mut kept = shared(&was.iter().map(|word| &from[word.clone()]).collect::<Vec<_>>(), &is.iter().map(|word| &to[word.clone()]).collect::<Vec<_>>());
    let (mut gone, mut next): (Vec<Range<usize>>, usize) = (vec![], 0);
    for &(word, _) in kept.iter().chain(&[(was.len(), is.len())]) {
        if next < word {
            gone.push(next..word);
        }
        next = word + 1;
        while let [.., one, other] = &gone[..]
            && other.start - one.end < one.len().min(other.len())
        {
            let both = one.start..other.end;
            gone.truncate(gone.len() - 2);
            gone.push(both);
        }
    }
    kept.retain(|(word, _)| !gone.iter().any(|gone| gone.contains(word)));
    kept
}

/// Whether `to` is another text than `from`, and no change of it: less than half of its words are left.
pub(super) fn anew(from: &str, to: &str) -> bool {
    let (was, is) = (words(from), words(to));
    kept(from, to, &was, &is).len() * 2 < was.len() || was.is_empty()
}

/// What a text becomes that two sides changed apart (cl-1574).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Merged {
    One,
    Other,
    /// Both are changes of one text, and merge letter by letter.
    Letters,
    /// They're two texts now, of which one stands whole. Whether each side wrote it anew: at least one did.
    Two { one: bool, other: bool },
}

/// What becomes of a text that said `was` when two sides parted, and says `one` and `other` now. It's two texts once both changed the same words,
/// or one wrote in or beside what the other took out, and one of them left less than half of the old text, or there was none.
pub(super) fn merged(was: &str, one: &str, other: &str) -> Merged {
    let empty = |text: &str| text.trim().is_empty();
    match (one == other || other == was, one == was) {
        (true, _) => return Merged::One,
        (_, true) => return Merged::Other,
        // Taken out by one, and written in by the other: what's written stands.
        _ if empty(other) => return Merged::One,
        _ if empty(one) => return Merged::Other,
        _ => {}
    }
    let held = words(was);
    let [(mine, anew), (theirs, theirs_anew)] = [one, other].map(|to| {
        let is = words(to);
        let kept = kept(was, to, &held, &is);
        // Each change: the words it took out, and whether it put any in.
        let (mut changes, mut here, mut there) = (vec![], 0, 0);
        for &(old, new) in kept.iter().chain(&[(held.len(), is.len())]) {
            if here < old || there < new {
                changes.push((here..old, there < new));
            }
            (here, there) = (old + 1, new + 1);
        }
        (changes, kept.len() * 2 < held.len() || held.is_empty())
    });
    let beside = |(out, _): &(Range<usize>, bool), (at, puts): &(Range<usize>, bool)| *puts && !out.is_empty() && at.start <= out.end && out.start <= at.end;
    let same = |a: &(Range<usize>, bool), b: &(Range<usize>, bool)| a.0.start.max(b.0.start) < a.0.end.min(b.0.end) || beside(a, b) || beside(b, a);
    let meet = held.is_empty() || mine.iter().any(|a| theirs.iter().any(|b| same(a, b)));
    if meet && (anew || theirs_anew) { Merged::Two { one: anew, other: theirs_anew } } else { Merged::Letters }
}

/// Whether `letter` is a word by itself: its script is written without spaces.
pub(super) fn alone(letter: char) -> bool {
    matches!(letter, '\u{e00}'..='\u{eff}' | '\u{1000}'..='\u{109f}' | '\u{1780}'..='\u{17ff}' | '\u{2e80}'..='\u{a4cf}' | '\u{f900}'..='\u{faff}' | '\u{20000}'..)
}

/// Where each word of `text` is.
fn words(text: &str) -> Vec<Range<usize>> {
    let (mut found, mut joins): (Vec<Range<usize>>, bool) = (vec![], false);
    for (at, letter) in text.char_indices().filter(|(_, letter)| letter.is_alphanumeric()) {
        let end = at + letter.len_utf8();
        match found.last_mut() {
            Some(word) if word.end == at && joins && !alone(letter) => word.end = end,
            _ => found.push(at..end),
        }
        joins = !alone(letter);
    }
    found
}

/// The words `was` and `is` have in common, by their places in each: as many as there are (Myers), or none if one isn't a change of the other.
fn shared(was: &[&str], is: &[&str]) -> Vec<(usize, usize)> {
    // How far into `was` so many changes get, by how many of them take a word out; the others put one in.
    let mut rows: Vec<Vec<usize>> = vec![];
    // Where a row's entry starts from: the entry of the row before that got further, and a change.
    let start = |before: &[usize], out: usize| {
        let (taken, put) = (if out > 0 { before[out - 1] + 1 } else { 0 }, before.get(out).copied().unwrap_or(0));
        if put >= taken { (put, out) } else { (taken, out - 1) }
    };
    while rows.len() <= ANOTHER {
        let (changes, mut row) = (rows.len(), vec![]);
        for out in 0..=changes {
            let before = rows.last().map_or(&[][..], Vec::as_slice);
            let there = |at: usize| at - out + (changes - out);
            let mut at = start(before, out).0;
            while at < was.len() && there(at) < is.len() && was[at] == is[there(at)] {
                at += 1;
            }
            row.push(at);
            if at < was.len() || there(at) < is.len() {
                continue;
            }
            rows.push(row);
            let (mut found, mut out) = (vec![], out);
            for changes in (0..rows.len()).rev() {
                let before = if changes > 0 { &rows[changes - 1][..] } else { &[] };
                let (first, less) = start(before, out);
                found.extend((first..rows[changes][out]).rev().map(|at| (at, at - out + (changes - out))));
                out = less;
            }
            found.reverse();
            return found;
        }
        rows.push(row);
    }
    vec![]
}

/// The one replacement that turns `from` into `to`, in characters. It cuts a word only where that's all the change is: `fox` to `foxes`.
fn differing(from: &str, to: &str) -> Splice {
    let trimmed = |cut: fn(&char) -> bool| {
        let same = |(a, b): &(char, char)| a == b && cut(a);
        let start = from.chars().zip(to.chars()).take_while(same).count();
        let (delete, put) = (from.chars().count() - start, to.chars().count() - start);
        let end = from.chars().rev().zip(to.chars().rev()).take(delete.min(put)).take_while(same).count();
        Splice { at: start as u32, delete: (delete - end) as u32, insert: to.chars().skip(start).take(put - end).collect() }
    };
    let small = trimmed(|_| true);
    if small.delete > 0 && !small.insert.is_empty() && words(from).len() > 1 { trimmed(|letter| !letter.is_alphanumeric()) } else { small }
}

#[cfg(test)]
mod tests {
    use automerge::{AutoCommit, ObjType, ROOT, ReadDoc as _, transaction::Transactable as _};
    use serde_json::{Value, json};

    /// What `edits.json` says of two texts, from both sides.
    #[test]
    fn two_texts_or_two_changes_of_one() {
        use super::Merged::{Letters, One, Other, Two};
        let cases: Value = serde_json::from_str(include_str!("edits.json")).unwrap();
        let text = |held: &Value| held.as_str().unwrap().to_owned();
        for case in cases["two"].as_array().unwrap() {
            let [from, one, other] = ["from", "one", "other"].map(|key| text(&case[key]));
            let (made, turned) = match &text(&case["made"])[..] {
                "same" => (One, One),
                "one" => (One, Other),
                "other" => (Other, One),
                "letters" => (Letters, Letters),
                "one anew" => (Two { one: true, other: false }, Two { one: false, other: true }),
                "both anew" => (Two { one: true, other: true }, Two { one: true, other: true }),
                made => panic!("{made}"),
            };
            assert_eq!((super::merged(&from, &one, &other), super::merged(&from, &other, &one)), (made, turned), "{from:?} -> {one:?} | {other:?}");
        }
    }

    /// What `edits.json` says: the edits of a change, and what two changes of one text make together.
    #[test]
    fn edits_as_the_page_has_them() {
        let cases: Value = serde_json::from_str(include_str!("edits.json")).unwrap();
        let text = |held: &Value| held.as_str().unwrap().to_owned();
        for case in cases["edits"].as_array().unwrap() {
            let (from, to) = (text(&case["from"]), text(&case["to"]));
            let found = super::edits(&from, &to);
            assert_eq!(json!(found), case["edits"], "{from:?} -> {to:?}");
        }
        for case in cases["merged"].as_array().unwrap() {
            let mut base = AutoCommit::new();
            let held = base.put_object(ROOT, "text", ObjType::Text).unwrap();
            let from = text(&case["from"]);
            base.splice_text(&held, 0, 0, &from).unwrap();
            let [one, other] = ["one", "other"].map(|side| {
                let (mut doc, to) = (base.fork(), text(&case[side]));
                for edit in super::edits(&from, &to) {
                    doc.splice_text(&held, edit.at as usize, edit.delete as isize, &edit.insert).unwrap();
                }
                assert_eq!(doc.text(&held).unwrap(), to);
                doc
            });
            assert_eq!(super::super::crdt::together(one, other, &held).unwrap(), text(&case["merged"]));
        }
    }
}
