//! A V1 clip has no occurrence ID. Its source can stand in only if it occurs
//! once in each version and neither writer added, removed or replaced a clip.
use std::collections::{HashMap, HashSet};

use serde_json::Value;

use super::graph;

const CHANGED: &str = "the clip list changed and the clips cannot be matched safely";

fn sources(
    timeline: &Value,
    key: &impl Fn(&graph::Mention<'_>) -> String,
) -> Result<Vec<String>, &'static str> {
    let [track] = timeline["tracks"].as_array().ok_or(CHANGED)?.as_slice() else {
        return Err(CHANGED);
    };
    let mut seen = HashSet::new();
    let mut order = vec![];
    for clip in track["clips"].as_array().ok_or(CHANGED)? {
        let source = clip["clip"].as_str().ok_or(CHANGED)?;
        let read = source
            .strip_prefix('<')
            .and_then(|s| s.strip_suffix('>'))
            .and_then(graph::mention)
            .ok_or(CHANGED)?;
        // Count aliases together. Require the spelling itself to be stable
        // across versions so matching never rewrites a reference.
        if !seen.insert(key(&read)) {
            return Err("a source occurs more than once and the intended clip is ambiguous");
        }
        order.push(source.to_owned());
    }
    Ok(order)
}

/// Put the three lists in the agreed order before comparing or merging
/// fields. On failure leave both drafts intact for the conflict reply.
/// Returns whether the project alone moved clips since this draft's rev.
pub(super) fn align(
    mine: &mut Value,
    base: &mut Value,
    theirs: &mut Value,
    key: impl Fn(&graph::Mention<'_>) -> String,
) -> Result<bool, &'static str> {
    let ours = sources(mine, &key)?;
    let was = sources(base, &key)?;
    let now = sources(theirs, &key)?;
    let kept_order = ours == was && now != was;
    let order = if ours == was {
        &now
    } else if now == was || ours == now {
        &ours
    } else {
        return Err("the drafts disagree on clip order or membership");
    };
    let positions: HashMap<_, _> = order
        .iter()
        .enumerate()
        .map(|(at, source)| (source.as_str(), at))
        .collect();
    if was.len() != positions.len()
        || was
            .iter()
            .any(|source| !positions.contains_key(source.as_str()))
    {
        return Err(CHANGED);
    }
    for timeline in [mine, base, theirs] {
        let clips = timeline["tracks"][0]["clips"]
            .as_array_mut()
            .expect("checked single track");
        clips.sort_by_key(|clip| positions[clip["clip"].as_str().expect("checked source")]);
    }
    Ok(kept_order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn by_source(read: &graph::Mention<'_>) -> String {
        read.spelled(&graph::name_key(read.name))
    }

    fn cut(sources: &[&str]) -> Value {
        let clips: Vec<_> = sources
            .iter()
            .map(|s| json!({"clip": format!("<{s}>")}))
            .collect();
        json!({"tracks": [{"clips": clips}]})
    }

    #[test]
    fn distinct_pins_follow_their_move_in_either_order() {
        let original = cut(&["crosscurrent.1", "crosscurrent.2"]);
        let moved = cut(&["crosscurrent.2", "crosscurrent.1"]);
        let mut trimmed = original.clone();
        trimmed["tracks"][0]["clips"][0]["out"] = json!(348);
        let mut expected = moved.clone();
        expected["tracks"][0]["clips"][1]["out"] = json!(348);
        for move_first in [true, false] {
            let mut base = original.clone();
            let (mut mine, mut theirs) = if move_first {
                (trimmed.clone(), moved.clone())
            } else {
                (moved.clone(), trimmed.clone())
            };
            assert_eq!(
                align(&mut mine, &mut base, &mut theirs, by_source),
                Ok(move_first)
            );
            assert_eq!(base, moved);
            let (saved, draft) = if move_first {
                (theirs, mine)
            } else {
                (mine, theirs)
            };
            assert_eq!(saved, moved);
            assert_eq!(draft, expected);
        }
    }

    #[test]
    fn ambiguous_edits_leave_both_versions_intact_in_either_order() {
        for (original, changed) in [
            (cut(&["a.1", "a.1", "b"]), cut(&["b", "a.1", "a.1"])),
            (
                cut(&["Shot_A.1", "shot-a.1", "b"]),
                cut(&["b", "Shot_A.1", "shot-a.1"]),
            ),
            (cut(&["a", "b"]), cut(&["a", "new", "b"])),
            (cut(&["a", "b"]), cut(&["a"])),
            (cut(&["a", "b"]), cut(&["a", "new"])),
            (cut(&["a", "b"]), Value::Null),
        ] {
            let mut trim = original.clone();
            trim["tracks"][0]["clips"][0]["out"] = json!(348);
            for (draft, project) in [(&trim, &changed), (&changed, &trim)] {
                let (mut mine, mut base, mut theirs) =
                    (draft.clone(), original.clone(), project.clone());
                assert!(align(&mut mine, &mut base, &mut theirs, by_source).is_err());
                assert_eq!((&mine, &base, &theirs), (draft, &original, project));
            }
        }
    }

    #[test]
    fn competing_reorders_need_a_decision() {
        let mut base = cut(&["a", "b", "c"]);
        let mut mine = cut(&["b", "a", "c"]);
        let mut theirs = cut(&["c", "a", "b"]);
        assert!(align(&mut mine, &mut base, &mut theirs, by_source).is_err());
    }
}
