//! Files pinned by composite nodes may have no ordinary asset version of their own.
//! Keep every candidate, including unapproved ones. Only typed media slots are roots.
use super::{Doc, Lock, Value, folder, written::Boxed};
use std::collections::BTreeSet;

fn items<'a>(object: &'a Value, field: &str) -> impl Iterator<Item = &'a Value> {
    object.get(field).and_then(Value::as_array).into_iter().flatten()
}

fn visit(character: Option<&Value>, board: Option<&Value>, mut pin: impl FnMut(String)) {
    let mut add = |value: &Value| {
        let Some(id) = value.as_str() else { return };
        // Never interpret captions, partial hashes or paths as files.
        let hex = id.strip_prefix("sha256:").unwrap_or(id);
        if hex.len() == 64 {
            let digest = format!("sha256:{hex}");
            if folder::valid_sha256(&digest) {
                pin(digest);
            }
        }
    };
    if let Some(character) = character {
        for raw in items(character, "rawPins") {
            add(&raw["sha256"]);
        }
        for take in items(character, "looks").flat_map(|look| items(look, "takes")) {
            add(&take["identity"]);
            add(&take["face"]);
            add(&take["body"]);
            for source in items(take, "sources") {
                add(source);
            }
            for view in items(take, "evidence") {
                add(&view["source"]);
                add(&view["digest"]);
            }
        }
    }
    if let Some(board) = board {
        for panel in items(board, "shots").flat_map(|shot| items(shot, "panels")) {
            add(&panel["sha256"]);
        }
    }
}

pub(super) fn of_box(held: &Boxed) -> BTreeSet<String> {
    let mut media = BTreeSet::new();
    if held.get("tool").and_then(Value::as_str).is_none_or(|s| s.trim().is_empty()) {
        visit(held.get("character"), held.get("storyboard"), |id| {
            media.insert(id);
        });
    }
    media
}

pub(super) fn retain(doc: &Doc, lock: &Lock, kept: &mut BTreeSet<String>) {
    for asset in doc.assets.iter().filter(|asset| asset.tool.is_none()) {
        visit(asset.inputs.get("character"), asset.inputs.get("storyboard"), |id| {
            if lock.files.contains_key(&id) {
                kept.insert(id);
            }
        });
    }
}
