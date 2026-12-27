//! What a newer Cozy wrote and this one doesn't know (cl-1692). A record is read as far as this Cozy knows it. Written again, it keeps the
//! rest as it was: what the stored record says and this Cozy, reading it and writing it back, wouldn't.
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use super::crdt::same_items;

/// `text` read as a `T`, without those of its fields that this Cozy can't read. None: it isn't even that.
pub(super) fn read<T: DeserializeOwned>(text: &str) -> Option<T> {
    if let Ok(whole) = serde_json::from_str(text) {
        return Some(whole);
    }
    let Ok(Value::Object(mut said)) = serde_json::from_str(text) else { return None };
    said.retain(|key, value| T::deserialize(&json!({ key: value })).is_ok());
    T::deserialize(Value::Object(said)).ok()
}

/// `now` as its record is written over `was`, the one stored.
pub(super) fn over<T: Serialize + DeserializeOwned>(was: Option<&str>, now: &T) -> String {
    let said = serde_json::to_string(now).expect("a project row serializes");
    let Some(was) = was.filter(|was| *was != said) else { return said };
    let Some(read) = read::<T>(was) else { return said };
    // Nearly always this Cozy wrote it, and there's nothing more in it.
    if serde_json::to_string(&read).is_ok_and(|read| read == was) {
        return said;
    }
    serde_json::from_str(was).map_or(said, |was| merged(&was, &read, now).to_string())
}

/// `now` with what `was` says and `read`, what this Cozy made of it, doesn't.
pub(super) fn merged<T: Serialize>(was: &Value, read: &T, now: &T) -> Value {
    let value = |it: &T| serde_json::to_value(it).expect("a project row serializes");
    let mut next = value(now);
    keep(was, &value(read), &mut next);
    next
}

/// Puts into `now` what `was` says and `known`, the same as this Cozy reads it, doesn't. What this Cozy took out stays out, what it changed
/// stays changed, and an item of a list keeps its own wherever it is by now.
pub(super) fn keep(was: &Value, known: &Value, now: &mut Value) {
    match (was, known, now) {
        (Value::Object(was), Value::Object(known), Value::Object(now)) => {
            for (key, was) in was {
                match (known.get(key), now.get_mut(key)) {
                    (Some(known), Some(now)) => keep(was, known, now),
                    (None, None) => drop(now.insert(key.clone(), was.clone())),
                    _ => {}
                }
            }
        }
        (Value::Array(was), Value::Array(known), Value::Array(now)) if was.len() == known.len() && was != known => {
            for (at, from) in same_items(known, now).into_iter().enumerate() {
                if let Some(from) = from {
                    keep(&was[from], &known[from], &mut now[at]);
                }
            }
        }
        // A word it doesn't know, read as the nearest it does.
        (was, known, now) if was != known && known == now => *now = was.clone(),
        _ => {}
    }
}
