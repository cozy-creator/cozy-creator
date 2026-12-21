//! Preserve the inputs that ran before xs-282. Kandinsky-6/generate declared `guidance_scale`.
//! Other Diffusers words were ignored. The vocabulary stamp travels with the document and
//! frozen asks, unlike local SQLite metadata or the undo history (evicted after 200 edits).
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

const TAG: &str = "migration:request_vocab_v1";
const VOCAB: &str = "request_vocab";

impl Written {
    fn current_vocab(&self) -> bool {
        self.head.iter().any(|(name, _)| name == VOCAB)
    }

    // A failed migration can be retried on open. An unrelated edit must not mark it complete.
    pub(in crate::project) fn stamp_on_edit(&self, folder: &Folder) -> bool {
        !self.current_vocab() && matches!(due(folder), Ok(false))
    }

    /// New projects, the first edit of a previously clean legacy project, and a completed
    /// upgrade all use today's names. Never infer the meaning of a new take from its fields.
    pub(in crate::project) fn stamp_vocab(&mut self) {
        if !self.current_vocab() {
            self.head.push((VOCAB.to_owned(), Value::from(1)));
        }
    }
}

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
    let Ok(parsed) = api::target::Published::parse(api::calcifer::node::plain(tool.trim())) else { return Vec::new() };
    let Some(builtin) = api::builtins::find(&parsed.package) else { return Vec::new() };
    let Some(function) = parsed.function.as_deref().and_then(|name| builtin.spec.entrypoint(name)) else { return Vec::new() };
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

/// Keep shared defaults available to other tools without recording an inherited, retired
/// spelling on a new take. Leave the box's own fields and unrelated metadata intact.
pub(in crate::project) fn omit_inherited_aliases(asset: &crate::project::format::Asset, fields: &mut Map<String, Value>) {
    if RENAMED.iter().any(|(old, _)| fields.contains_key(*old)) {
        for word in words(&asset.target).into_iter().filter(|word| !asset.own.contains(word.old)) {
            fields.remove(word.old);
        }
    }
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
    let defaults = written.head.iter().find(|(key, _)| key == "defaults").and_then(|(_, value)| value.as_object());
    let mut after = written.clone();
    let (mut names, mut warnings) = (Vec::new(), Vec::new());
    for held in &mut after.boxes {
        let tool = box_tool(held).to_owned();
        let inherited = makes.get(plain(&tool)).filter(|kind| crate::project::format::KINDS.contains(&kind.as_str()))
            .and_then(|kind| defaults?.get(kind)).and_then(Value::as_object);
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
    let (name, old, new) = (&held.name, word.old, word.new);
    let at = held.fields.iter().position(|(key, _)| key == old);
    if !word.ran {
        if let Some(at) = at {
            let (_, value) = held.fields.remove(at);
            if !value.is_null() {
                said.push(format!("{name}: {tool} never read its `{old}` ({value}), so it's gone. Set `{new}` to use it."));
            }
        }
        return;
    }
    // Resolve the declared field independently of the ignored spelling. A written null
    // blocks inheritance. If there was no value, mask any now-live shared default too.
    let given = |key: &str| inherited.and_then(|fields| fields.get(key));
    let old_value = held.get(old).or_else(|| given(old)).cloned();
    let ignored = held.get(new).or_else(|| given(new));
    if old_value.is_none() && ignored.is_none() {
        return;
    }
    let value = old_value.unwrap_or(Value::Null);
    if at.is_none() && !value.is_null() {
        said.push(format!("{name}: its `{old}` from `defaults` ({value}) is its own `{new}` now."));
    }
    if let Some(ignored) = ignored.filter(|v| !v.is_null() && **v != value) {
        said.push(format!("{name}: its `{new}` ({ignored}) was never read. It runs with its `{old}` ({value}), now `{new}`."));
    }
    if at.is_some() {
        held.fields.retain(|(key, _)| key != new);
        if let Some((key, _)) = held.fields.iter_mut().find(|(key, _)| key == old) {
            *key = new.to_owned();
        }
    } else if let Some((_, current)) = held.fields.iter_mut().find(|(key, _)| key == new) {
        *current = value;
    } else {
        held.fields.push((new.to_owned(), value));
    }
}

/// Take fields were captured after defaults. A missing or null declared field means no value
/// ran, even if an ignored spelling was also saved.
fn migrate_take(version: &mut Version, box_tool: &str, keys: &Keys, name: &str, shared: Option<&Value>) {
    let matched = restamp(keys, name, &mut version.inputs);
    let tool = version.tool.as_deref().unwrap_or(box_tool);
    let Some(fields) = version.fields.as_mut() else { return };
    for Word { old, new, ran } in words(tool) {
        let value = fields.remove(old).filter(|value| !value.is_null());
        if !ran {
            if let Some(value) = value {
                version.warnings.push(format!("Its `{old}` ({value}) was not read."));
            }
            continue;
        }
        if let Some(ignored) = fields.remove(new).filter(|v| !v.is_null() && Some(v) != value.as_ref()) {
            version.warnings.push(format!("Its `{new}` ({ignored}) was not read."));
            // The same written fields could now mean a different request if the ignored
            // spelling becomes live and the old one was absent or supplied by defaults.
            if !matched && (value.is_none() || value.as_ref() == shared) {
                version.inputs.clear();
            }
        }
        if let Some(value) = value {
            fields.insert(new.to_owned(), value);
        }
    }
}

fn take_due(version: &Version, box_tool: &str) -> bool {
    let tool = version.tool.as_deref().unwrap_or(box_tool);
    version.fields.as_ref().is_some_and(|fields| words(tool).iter().any(|word| {
        fields.contains_key(word.old) || word.ran && fields.contains_key(word.new)
    }))
}

/// Each box's tool, by its name's key.
fn box_tools(written: &Written) -> HashMap<String, String> {
    written.boxes.iter().map(|held| (name_key(&held.name), box_tool(held).to_owned())).collect()
}

fn tool_of<'a>(tools: &'a HashMap<String, String>, name: &str) -> &'a str {
    tools.get(&name_key(name)).map_or("", String::as_str)
}

/// Keys are only comparable within an asset. Include frozen asks as well as the current
/// draft, since a pending take can have been requested before a later edit.
type Keys = HashMap<String, HashMap<String, String>>;

fn restamps(keys: &mut Keys, folder: &Folder, before: &Written, boxes: &Boxes, lock: &Lock) -> Result<(), Error> {
    let (was, now) = (Doc::of(folder, before, lock)?, Doc::of(folder, &boxes.after, lock)?);
    let (was_stand, now_stand) = (was.stand(lock), now.stand(lock));
    for name in &boxes.names {
        let (Some(i), Some(j)) = (was.find(name), now.find(name)) else { continue };
        let by_input = keys.entry(name_key(name)).or_default();
        let drafts = was.assets[i].enhanced.values().chain(was.assets[i].shown_enhanced_inlined.iter());
        for draft in std::iter::once(None).chain(drafts.map(Some)) {
            let old = was.key_with_enhanced(i, &was_stand[i].reads, draft);
            let new = now.key_with_enhanced(j, &now_stand[j].reads, draft);
            if old != new {
                by_input.insert(old, new);
            }
        }
    }
    Ok(())
}

fn restamp(keys: &Keys, name: &str, inputs: &mut String) -> bool {
    if let Some(new) = keys.get(&name_key(name)).and_then(|asset| asset.get(inputs.as_str())) {
        inputs.clone_from(new);
        return true;
    }
    false
}

/// Each queued render goes by its own migrated snapshot. Keep its id and frozen words.
fn migrate_asks(folder: &Folder, lock: &Lock, keys: &mut Keys) -> Result<(), Error> {
    let mut moved = HashMap::new();
    for ask in lock.walk.asks.iter().filter(|ask| !ask.digest.is_empty()) {
        if moved.contains_key(&ask.digest) {
            continue;
        }
        let snapshot = folder.asked(ask)?;
        if snapshot.current_vocab() {
            continue;
        }
        let mut boxes = migrate_boxes(&snapshot, &lock.makes);
        if boxes.names.is_empty() {
            continue;
        }
        boxes.after.stamp_vocab();
        restamps(keys, folder, &snapshot, &boxes, lock)?;
        let (digest, json) = boxes.after.snapshot();
        folder.keep_snapshot(&digest, &json)?;
        moved.insert(ask.digest.clone(), digest);
    }
    if !moved.is_empty() {
        folder.update_walk(|walk| {
            for ask in &mut walk.walk.asks {
                if let Some(digest) = moved.get(&ask.digest) {
                    ask.digest.clone_from(digest);
                }
            }
        })?;
        for digest in moved.keys() {
            folder.drop_snapshot(digest);
        }
    }
    Ok(())
}

fn due(folder: &Folder) -> Result<bool, Error> {
    if folder.reading_boxes(Written::current_vocab)? {
        return Ok(false);
    }
    let makes = folder.reading_lock(|lock| lock.makes.clone())?;
    if folder.reading_boxes(|written| !migrate_boxes(written, &makes).names.is_empty())? {
        return Ok(true);
    }
    let tools = folder.reading_boxes(box_tools)?;
    if folder.reading_lock(|lock| lock.assets.values().any(|held| {
        let tool = tool_of(&tools, &held.name);
        held.versions.iter().chain(&held.discarded).any(|version| take_due(version, tool))
    }))? {
        return Ok(true);
    }
    let walk = folder.walk_now()?;
    if walk.pending.values().any(|pending| take_due(&pending.version, tool_of(&tools, &pending.asset))) {
        return Ok(true);
    }
    for ask in walk.walk.asks.iter().filter(|ask| !ask.digest.is_empty()) {
        let snapshot = folder.asked(ask)?;
        if !snapshot.current_vocab() && !migrate_boxes(&snapshot, &makes).names.is_empty() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Commit the stamp, boxes, take fields, keys and queued asks in one act. The stamp survives
/// a box Undo. A clean project acquires it on its first actual edit, with no write on open.
pub(super) fn on_open(folder: &Folder) -> Result<Vec<String>, Error> {
    if !due(folder)? {
        return Ok(Vec::new());
    }
    let (entries, warnings) = folder.act(|| {
        let before = folder.written()?;
        if before.current_vocab() {
            return Ok((None, Vec::new()));
        }
        let lock = folder.lock()?;
        let tools = box_tools(&before);
        let shared = before.head.iter().find(|(k, _)| k == "defaults")
            .and_then(|(_, defaults)| defaults.get("video")?.get("guidance_scale"));
        let mut keys = Keys::new();
        let mut boxes = migrate_boxes(&before, &lock.makes);
        boxes.after.stamp_vocab();
        let mut entries = None;
        if !boxes.names.is_empty() {
            boxes.after.in_stored_order();
            restamps(&mut keys, folder, &before, &boxes, &lock)?;
            let names: Vec<&str> = boxes.names.iter().map(String::as_str).collect();
            let words = format!("Renamed Diffusers request fields on {}", history::listing(&names));
            entries = history::prepare_system_entry(folder, words, TAG, &before, &boxes.after)?;
        }
        migrate_asks(folder, &lock, &mut keys)?;
        folder.replace_written(boxes.after)?;
        folder.update_lock(|lock| {
            for held in lock.assets.values_mut() {
                let tool = tool_of(&tools, &held.name);
                for version in held.versions.iter_mut().chain(&mut held.discarded) {
                    migrate_take(version, tool, &keys, &held.name, shared);
                }
                if let Some(tried) = held.tried.as_mut() {
                    restamp(&keys, &held.name, &mut tried.inputs);
                }
                if let Some(inputs) = held.failed.as_mut().and_then(|failed| failed.inputs.as_mut()) {
                    restamp(&keys, &held.name, inputs);
                }
            }
            for pending in lock.pending.values_mut() {
                migrate_take(&mut pending.version, tool_of(&tools, &pending.asset), &keys, &pending.asset, shared);
            }
        })?;
        Ok((entries, boxes.warnings))
    })?;
    history::committed(folder, entries);
    Ok(warnings)
}
