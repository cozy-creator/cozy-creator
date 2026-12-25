//! Raws are pinned independently of their original boxes. Generated sheets are ordinary versions.
use super::{Doc, Lock, Value, folder, written::Boxed};
use std::collections::BTreeSet;

fn digests(character: Option<&Value>) -> impl Iterator<Item = &str> {
    let items = |field: &str| character.and_then(|value| value.get(field)?.as_array()).into_iter().flatten();
    let raws = items("rawPins").filter_map(|pin| pin["sha256"].as_str());
    let takes = items("looks").flat_map(|look| look["takes"].as_array().into_iter().flatten());
    // A Look copied with its Character can still select these sheets, even without a local version row.
    let sheets = takes.flat_map(|take| {
        [&take["face"], &take["body"]].into_iter()
            .chain(take["sources"].as_array().into_iter().flatten())
            .filter_map(Value::as_str)
    });
    raws.chain(sheets).filter(|id| folder::valid_sha256(id))
}

pub(super) fn of_box(held: &Boxed) -> BTreeSet<String> {
    digests(held.get("character")).map(str::to_owned).collect()
}

pub(super) fn retain(doc: &Doc, lock: &Lock, kept: &mut BTreeSet<String>) {
    let references = doc.assets.iter().flat_map(|asset| digests(asset.inputs.get("character")));
    kept.extend(references.filter(|id| lock.files.contains_key(*id)).map(str::to_owned));
}
