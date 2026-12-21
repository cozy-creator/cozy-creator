//! One-time rewrite of Diffusers' request words in saved projects (xs-282), keeping what every box, take and queued render runs
//! with:
//! - Kandinsky-6's `guidance_scale` was its declared field, so its value ran. It becomes `guidance` in a box (its own value, or the
//!   one `defaults` gave it), in a take's recorded request and in a queued render's snapshot. A `guidance` beside it was never
//!   read: it goes, said in a warning.
//! - The other words (`num_inference_steps`, `guidance_scale`, `init_image`, `mask_image`, `inpaint_mask`) were aliases Calcifer
//!   never read from a box, so they go, said in a warning, rather than start counting now.
//!
//! Only a built-in function's fields change; `defaults` stay as written, for the other tools that read them. Boxes change in one
//! undoable history entry; takes and snapshots change in place. A take made from a box as it stood is restamped to the box's new
//! key, as nothing it runs with changed. Idempotent: a migrated project holds no old word.
use std::collections::{BTreeMap, HashMap};

use api::error::Error;
use serde_json::{Map, Value};

use super::box_tool;
use crate::project::{
    Doc,
    folder::{Folder, Lock, Version},
    graph::name_key,
    history,
    written::{Boxed, Written},
};

pub(super) const TAG: &str = "migration:request_vocab_v1";

/// Each Diffusers word and the Cozy fields it became: the first of them its function declares.
static RENAMED: [(&str, &[&str]); 5] = [
    ("num_inference_steps", &["steps"]),
    ("guidance_scale", &["guidance"]),
    ("init_image", &["image", "first_frame"]),
    ("mask_image", &["mask"]),
    ("inpaint_mask", &["mask"]),
];

/// Where the Diffusers word was the declared field itself, so its value is what ran.
static RAN: [(&str, &str, &str); 1] = [("_/kandinsky-6", "generate", "guidance_scale")];

/// A Diffusers word on a built-in function: the Cozy field it is, and whether its value ran.
struct Word {
    old: &'static str,
    new: &'static str,
    ran: bool,
}

/// The Diffusers words `tool`'s built-in function takes under a Cozy name: none for a custom package or a function without them.
fn words(tool: &str) -> Vec<Word> {
    let Ok(parsed) = api::target::Published::parse(api::calcifer::node::plain(tool.trim())) else {
        return Vec::new();
    };
    let Some(builtin) = api::builtins::find(&parsed.package) else {
        return Vec::new();
    };
    let Some(function) = parsed.function.as_deref().and_then(|name| builtin.spec.entrypoint(name)) else {
        return Vec::new();
    };
    let takes = |name: &str| function.fields.iter().any(|field| field.name == name);
    RENAMED
        .iter()
        .filter(|&&(old, _)| !takes(old))
        .filter_map(|&(old, news)| {
            let new = *news.iter().find(|name| takes(**name))?;
            Some(Word { old, new, ran: RAN.contains(&(builtin.package, function.name, old)) })
        })
        .collect()
}

/// `tool` as `lock.makes` keys a built-in's (`format::plain_tool`).
fn plain(tool: &str) -> &str {
    let path = tool.trim().split('@').next().unwrap_or_default();
    path.strip_prefix("_/").unwrap_or(path)
}

struct Boxes {
    after: Written,
    names: Vec<String>,
    warnings: Vec<String>,
}

/// `written`'s boxes, each running as it did; `makes` (`lock.makes`) says which `defaults` each box takes.
fn migrate_boxes(written: &Written, makes: &BTreeMap<String, String>) -> Boxes {
    let (top, _) = written.reading();
    let defaults = top.get("defaults").and_then(Value::as_object).cloned().unwrap_or_default();
    let mut after = written.clone();
    let (mut names, mut warnings) = (Vec::new(), Vec::new());
    for held in &mut after.boxes {
        let tool = box_tool(held).to_owned();
        let inherited = makes.get(plain(&tool)).and_then(|kind| defaults.get(kind)).and_then(Value::as_object);
        let before = held.fields.clone();
        for word in words(&tool) {
            migrate_box_word(held, &tool, &word, inherited, &mut warnings);
        }
        if held.fields != before {
            names.push(held.name.clone());
        }
    }
    Boxes { after, names, warnings }
}

fn migrate_box_word(held: &mut Boxed, tool: &str, word: &Word, inherited: Option<&Map<String, Value>>, said: &mut Vec<String>) {
    let (name, old, new) = (held.name.clone(), word.old, word.new);
    let own_new = held.get(new).cloned();
    let Some(at) = held.fields.iter().position(|(key, _)| key == old) else {
        // Kandinsky's `defaults` value ran: it's the box's own `guidance` now. A box that holds `guidance` already is left as is.
        if word.ran
            && own_new.is_none()
            && let Some(value) = inherited.and_then(|given| given.get(old)).filter(|value| !value.is_null())
        {
            said.push(format!("{name}: its `{old}` from `defaults` ({value}) is its own `{new}` now."));
            held.fields.push((new.to_owned(), value.clone()));
        }
        return;
    };
    let value = held.fields[at].1.clone();
    if !word.ran {
        held.fields.remove(at);
        if !value.is_null() {
            said.push(format!("{name}: {tool} never read its `{old}` ({value}), so it's gone. Set `{new}` to use it."));
        }
        return;
    }
    // What ran was `old`'s value, or none for an explicit null: `new` holds the same, where `old` was.
    if let Some(ignored) = own_new.filter(|held_new| !held_new.is_null() && *held_new != value) {
        said.push(format!("{name}: its `{new}` ({ignored}) was never read; it runs with its `{old}` ({value}), now `{new}`."));
    }
    held.fields.retain(|(key, _)| key != new);
    if let Some(at) = held.fields.iter().position(|(key, _)| key == old) {
        held.fields[at].0 = new.to_owned();
    }
}

/// A take's recorded request as it ran, by the tool that made it, else its box's; a value that goes is said in its warnings.
fn migrate_take(version: &mut Version, box_tool: &str) -> bool {
    let tool = version.tool.clone().unwrap_or_else(|| box_tool.to_owned());
    let Some(fields) = version.fields.as_mut() else {
        return false;
    };
    let mut moved = false;
    for Word { old, new, ran } in words(&tool) {
        let Some(value) = fields.remove(old) else { continue };
        moved = true;
        if value.is_null() {
            continue;
        }
        if !ran {
            version.warnings.push(format!("Its `{old}` ({value}) was not read."));
            continue;
        }
        if let Some(ignored) = fields.get(new).filter(|held| !held.is_null() && **held != value) {
            version.warnings.push(format!("Its `{new}` ({ignored}) was not read; it ran with `{old}` ({value}), now `{new}`."));
        }
        fields.insert(new.to_owned(), value);
    }
    moved
}

fn take_due(version: &Version, box_tool: &str) -> bool {
    let tool = version.tool.as_deref().unwrap_or(box_tool);
    version.fields.as_ref().is_some_and(|fields| words(tool).iter().any(|word| fields.contains_key(word.old)))
}

/// Each box's tool, by its name's key.
fn box_tools(written: &Written) -> HashMap<String, String> {
    written.boxes.iter().map(|held| (name_key(&held.name), box_tool(held).to_owned())).collect()
}

fn tool_of<'a>(tools: &'a HashMap<String, String>, name: &str) -> &'a str {
    tools.get(&name_key(name)).map_or("", String::as_str)
}

/// Each changed box's keys as it stood, by the keys it has now: unread, and with each Enhanced draft it holds. A version made
/// from the box as it stood runs the same now.
fn restamps(folder: &Folder, before: &Written, after: &Written, lock: &Lock, names: &[String]) -> Result<HashMap<String, String>, Error> {
    let (was, now) = (Doc::of(folder, before, lock)?, Doc::of(folder, after, lock)?);
    let (was_stand, now_stand) = (was.stand(lock), now.stand(lock));
    let mut keys = HashMap::new();
    for name in names {
        let (Some(i), Some(j)) = (was.find(name), now.find(name)) else { continue };
        for draft in std::iter::once(None).chain(was.assets[i].enhanced.values().map(Some)) {
            let old = was.key_with_enhanced(i, &was_stand[i].reads, draft);
            let new = now.key_with_enhanced(j, &now_stand[j].reads, draft);
            if old != new {
                keys.insert(old, new);
            }
        }
    }
    Ok(keys)
}

/// Each queued render's snapshot migrated on its own and kept under its new digest; with `repoint`, the render goes by it. Its
/// id and words stay. Whether one changed.
fn migrate_asks(folder: &Folder, makes: &BTreeMap<String, String>, repoint: bool) -> Result<bool, Error> {
    let walk = folder.walk_now()?;
    let mut moved: HashMap<String, String> = HashMap::new();
    for ask in walk.walk.asks.iter().filter(|ask| !ask.digest.is_empty()) {
        if moved.contains_key(&ask.digest) {
            continue;
        }
        let Ok(snapshot) = folder.asked(ask) else { continue };
        let migrated = migrate_boxes(&snapshot, makes);
        if migrated.names.is_empty() {
            continue;
        }
        if repoint {
            let (digest, json) = migrated.after.snapshot();
            folder.keep_snapshot(&digest, &json)?;
            moved.insert(ask.digest.clone(), digest);
        } else {
            return Ok(true);
        }
    }
    if moved.is_empty() {
        return Ok(false);
    }
    folder.update_walk(|walk| {
        for ask in &mut walk.walk.asks {
            if let Some(digest) = moved.get(&ask.digest) {
                ask.digest.clone_from(digest);
            }
        }
    })?;
    Ok(true)
}

/// Runs the migration when opening `folder`, in one act. Zero-op (no write lock, no commit, no history entry) where clean; the
/// boxes are left while its Undo is still active on the Redo stack.
pub(super) fn on_open(folder: &Folder) -> Result<Vec<String>, Error> {
    let makes = folder.reading_lock(|lock| lock.makes.clone())?;
    let tools = folder.reading_boxes(box_tools)?;
    let boxes_due = !history::has_active_undone_tag(folder, TAG)
        && folder.reading_boxes(|written| !migrate_boxes(written, &makes).names.is_empty())?;
    let takes_due = folder.reading_lock(|lock| {
        lock.assets.values().any(|held| {
            let tool = tool_of(&tools, &held.name);
            held.versions.iter().chain(&held.discarded).any(|version| take_due(version, tool))
        })
    })? || folder.walk_now()?.pending.values().any(|pending| take_due(&pending.version, tool_of(&tools, &pending.asset)));
    if !boxes_due && !takes_due && !migrate_asks(folder, &makes, false)? {
        return Ok(Vec::new());
    }
    let (entries, warnings) = folder.act(|| {
        let (mut entries, mut said, mut keys) = (None, Vec::new(), HashMap::new());
        if !history::has_active_undone_tag(folder, TAG) {
            let before = folder.written()?;
            let mut boxes = migrate_boxes(&before, &makes);
            if !boxes.names.is_empty() {
                boxes.after.in_stored_order();
                keys = restamps(folder, &before, &boxes.after, &folder.lock()?, &boxes.names)?;
                let names: Vec<&str> = boxes.names.iter().map(String::as_str).collect();
                let words = format!("Renamed Diffusers request fields on {}", history::listing(&names));
                entries = history::prepare_system_entry(folder, words, TAG, &before, &boxes.after)?;
                folder.replace_written(boxes.after)?;
                said = boxes.warnings;
            }
        }
        let restamp = |inputs: &mut String| {
            if let Some(new) = keys.get(inputs.as_str()) {
                inputs.clone_from(new);
            }
        };
        folder.update_lock(|lock| {
            for held in lock.assets.values_mut() {
                let tool = tool_of(&tools, &held.name);
                for version in held.versions.iter_mut().chain(&mut held.discarded) {
                    migrate_take(version, tool);
                    restamp(&mut version.inputs);
                }
                if let Some(tried) = held.tried.as_mut() {
                    restamp(&mut tried.inputs);
                }
                if let Some(inputs) = held.failed.as_mut().and_then(|failed| failed.inputs.as_mut()) {
                    restamp(inputs);
                }
            }
            for pending in lock.pending.values_mut() {
                migrate_take(&mut pending.version, tool_of(&tools, &pending.asset));
                restamp(&mut pending.version.inputs);
            }
        })?;
        migrate_asks(folder, &makes, true)?;
        Ok((entries, said))
    })?;
    history::committed(folder, entries);
    Ok(warnings)
}
