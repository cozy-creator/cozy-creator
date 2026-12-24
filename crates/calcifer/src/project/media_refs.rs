//! Files pinned by composite nodes may have no ordinary asset version of their own.
//! Keep every candidate, including unapproved ones. Only typed media slots are roots.
use super::{Doc, Lock, Value};
use std::collections::BTreeSet;

fn items<'a>(object: &'a Value, field: &str) -> impl Iterator<Item = &'a Value> {
    object.get(field).and_then(Value::as_array).into_iter().flatten()
}

pub(super) fn retain(doc: &Doc, lock: &Lock, kept: &mut BTreeSet<String>) {
    let mut pin = |value: &Value| {
        let Some(raw) = value.as_str() else { return };
        let hex = raw.strip_prefix("sha256:").unwrap_or(raw);
        if hex.len() == 64 {
            // Never interpret captions, partial hashes or paths as files.
            if let Some((digest, _)) = lock.files.get_key_value(&format!("sha256:{hex}")) {
                kept.insert(digest.clone());
            }
        }
    };
    for asset in doc.assets.iter().filter(|asset| asset.tool.is_none()) {
        if let Some(character) = asset.inputs.get("character") {
            for take in items(character, "looks").flat_map(|look| items(look, "takes")) {
                pin(&take["face"]);
                pin(&take["body"]);
                for source in items(take, "sources") {
                    pin(source);
                }
            }
        }
        if let Some(board) = asset.inputs.get("storyboard") {
            for panel in items(board, "shots").flat_map(|shot| items(shot, "panels")) {
                pin(&panel["sha256"]);
            }
        }
    }
}
