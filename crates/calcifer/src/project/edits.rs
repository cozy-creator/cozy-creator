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

/// Where each word of `text` is. In a script written without spaces each letter is one.
fn words(text: &str) -> Vec<Range<usize>> {
    let alone = |letter| matches!(letter, '\u{e00}'..='\u{eff}' | '\u{1000}'..='\u{109f}' | '\u{1780}'..='\u{17ff}' | '\u{2e80}'..='\u{a4cf}' | '\u{f900}'..='\u{faff}' | '\u{20000}'..);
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
/// Other words it puts in bring the space on each side with them: they'd run into the next word if another took out one beside them, space
/// and all.
fn differing(from: &str, to: &str) -> Splice {
    let (was, is): (Vec<char>, Vec<char>) = (from.chars().collect(), to.chars().collect());
    let same = |cut: fn(&char) -> bool| {
        let same = |(a, b): &(&char, &char)| a == b && cut(a);
        let start = was.iter().zip(&is).take_while(same).count();
        (start, was[start..].iter().rev().zip(is[start..].iter().rev()).take_while(same).count())
    };
    let (mut start, mut end) = same(|_| true);
    if start + end < was.len().min(is.len()) && words(from).len() > 1 {
        (start, end) = same(|letter| !letter.is_alphanumeric());
    }
    if let [first, .., last] | [first @ last] = &is[start..is.len() - end] {
        let beside = |put: &char, held: Option<&char>, like: fn(char) -> bool| put.is_alphanumeric() && held.is_some_and(|held| like(*held));
        let (before, after) = (start.checked_sub(1).map(|at| &was[at]), was.get(was.len() - end));
        if !beside(first, before, char::is_alphanumeric) && !beside(last, after, char::is_alphanumeric) {
            start -= usize::from(beside(first, before, char::is_whitespace));
            end -= usize::from(beside(last, after, char::is_whitespace));
        }
    }
    Splice { at: start as u32, delete: (was.len() - start - end) as u32, insert: is[start..is.len() - end].iter().collect() }
}

#[cfg(test)]
mod tests {
    use automerge::{AutoCommit, ObjType, ROOT, ReadDoc as _, transaction::Transactable as _};
    use serde_json::{Value, json};

    /// What `edits.json` says: the edits of a change, and what two changes of one text make together, as Automerge merges them.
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
            let [mut one, mut other] = ["one", "other"].map(|side| {
                let (mut doc, to) = (base.fork(), text(&case[side]));
                for edit in super::edits(&from, &to) {
                    doc.splice_text(&held, edit.at as usize, edit.delete as isize, &edit.insert).unwrap();
                }
                assert_eq!(doc.text(&held).unwrap(), to);
                doc
            });
            one.merge(&mut other).unwrap();
            assert_eq!(one.text(&held).unwrap(), text(&case["merged"]));
        }
    }
}
