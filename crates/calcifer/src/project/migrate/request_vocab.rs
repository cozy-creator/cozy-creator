//! Preserve the inputs that ran before each renaming step (xs-282). Step 1 drops Diffusers' words:
//! Kandinsky-6/generate declared `guidance_scale`; the others were ignored. Step 2 makes re-noising
//! an existing picture or latent `denoise`, as `strength` is a LoRA's weight (Paul, 2026-12-21).
//! Step 3 splits H3's `audio`, which some builds of 2026-12-25 had, into its two switches (cr-611).
//! Step 4 calls H3's quickest `quality` `fast`, which was `draft` (xs-222).
//! Step 5 has a box name its model instead of one of its functions (cl-1912).
//! The stamp counts the steps a document is written after. It travels with the document and
//! frozen asks, unlike local SQLite metadata or the undo history (evicted after 200 edits).
use std::collections::{BTreeMap, HashMap};

use api::error::Error;
use serde_json::{Map, Value};

use super::box_tool;
use crate::project::{
    Doc, folder::{Folder, Lock, Version}, graph::name_key, history,
    written::{Boxed, Written},
};

const TAG: &str = "migration:request_vocab_v1";
const VOCAB: &str = "request_vocab";
const CURRENT: u64 = 5;

impl Written {
    /// How many renaming steps its fields are written after: 0 before xs-282.
    pub(in crate::project) fn vocab(&self) -> u64 {
        self.head.iter().find(|(name, _)| name == VOCAB).map_or(0, |(_, step)| step.as_u64().unwrap_or(1))
    }

    pub(in crate::project) fn current_vocab(&self) -> bool {
        self.vocab() >= CURRENT
    }

    // A failed migration can be retried on open. An unrelated edit must not mark it complete.
    pub(in crate::project) fn stamp_on_edit(&self, folder: &Folder) -> bool {
        !self.current_vocab() && matches!(due(folder), Ok(false))
    }

    /// A new take must keep its meaning even after undo, history eviction or sync.
    pub(in crate::project) fn stamp_vocab(&mut self) {
        match self.head.iter_mut().find(|(name, _)| name == VOCAB) {
            Some((_, step)) => *step = Value::from(CURRENT),
            None => self.head.push((VOCAB.to_owned(), Value::from(CURRENT))),
        }
    }
}

/// Each renamed word: the step that renamed it, and the fields it became (the first its function declares).
static RENAMED: [(u64, &str, &[&str]); 6] = [
    (1, "num_inference_steps", &["steps"]),
    (1, "guidance_scale", &["guidance"]),
    (1, "init_image", &["image", "first_frame"]),
    (1, "mask_image", &["mask"]),
    (1, "inpaint_mask", &["mask"]),
    (2, "strength", &["denoise"]),
];

/// Where the old word was the declared field itself, so its value ran. Elsewhere it was an alias the binder never read.
static RAN: [(&str, &str, &str); 2] = [
    ("_/minimax-h3", "regenerate_shot", "strength"),
    ("_/minimax-h3", "upscale", "strength"),
];

/// The two switches that H3's `audio` is now: whether it hears its source's sound, and whether it makes new.
fn audio_switches(tool: &str, after: u64, audio: Option<&Value>) -> Option<[(&'static str, Value); 2]> {
    if after >= 3 || !matches!(plain(tool), "minimax-h3/generate" | "minimax-h3/edit") {
        return None;
    }
    let (hears, makes) = match audio?.as_str()? {
        "original" => (true, false),
        "generate" => (false, true),
        "mute" => (false, false),
        _ => return None,
    };
    Some([("hear_source_audio", hears.into()), ("generate_audio", makes.into())])
}

/// What H3's `quality` is called now, where it was renamed.
fn quality_now(tool: &str, after: u64, quality: Option<&Value>) -> Option<Value> {
    (after < 4 && plain(tool).starts_with("minimax-h3/") && quality? == "draft").then(|| "fast".into())
}

/// The same in the project's `defaults`. True where it was renamed.
fn default_quality_renamed(written: &mut Written, after: u64) -> bool {
    let defaults = written.head.iter_mut().find(|(key, _)| key == "defaults").filter(|_| after < 4);
    match defaults.and_then(|(_, kinds)| kinds.get_mut("video")?.get_mut("quality")) {
        Some(quality) if *quality == "draft" => { *quality = "fast".into(); true }
        _ => false,
    }
}

struct Word {
    step: u64,
    old: &'static str,
    new: &'static str,
    ran: bool,
    output: &'static str,
}

/// The words renamed after step `after` that `tool`'s built-in function takes under their new name: none for a custom package
/// or a function without them.
fn words(tool: &str, after: u64) -> Vec<Word> {
    let Ok(parsed) = api::target::Published::parse(api::calcifer::node::plain(tool.trim())) else { return Vec::new() };
    let Some(builtin) = api::builtins::find(&parsed.package) else { return Vec::new() };
    let Some(function) = parsed.function.as_deref().and_then(|name| builtin.spec.entrypoint(name)) else { return Vec::new() };
    let takes = |name: &str| function.fields.iter().any(|field| field.name == name);
    RENAMED
        .iter()
        .filter(|&&(step, old, _)| step > after && !takes(old))
        .filter_map(|&(step, old, news)| {
            let new = *news.iter().find(|name| takes(**name))?;
            Some(Word { step, old, new, output: function.output.as_str(), ran: RAN.contains(&(builtin.package, function.name, old)) })
        })
        .collect()
}

/// The latest step whose declared word (or its new name) `inputs` hold on `tool`: identical words can ask for a different
/// value across it. Namespace only the built-in keys whose meaning could actually change.
pub(in crate::project) fn meaning_step(tool: &str, inputs: &Map<String, Value>) -> Option<u64> {
    let held = |word: &&Word| word.ran && (inputs.contains_key(word.old) || inputs.contains_key(word.new));
    words(tool, 0).iter().filter(held).map(|word| word.step).max()
}

/// Keep shared defaults available to other tools without recording an inherited, retired
/// spelling on a new take. Leave the box's own fields and unrelated metadata intact.
pub(in crate::project) fn omit_inherited_aliases(asset: &crate::project::format::Asset, fields: &mut Map<String, Value>) {
    if RENAMED.iter().any(|(_, old, _)| fields.contains_key(*old)) {
        for word in words(&asset.target, 0).into_iter().filter(|word| !asset.own.contains(word.old)) {
            fields.remove(word.old);
        }
    }
}

/// `tool` as `lock.makes` keys a built-in's (`format::plain_tool`).
fn plain(tool: &str) -> &str {
    let path = tool.trim().split('@').next().unwrap_or_default();
    path.strip_prefix("_/").unwrap_or(path)
}

/// The built-in model whose boxes' words lead to the function `tool` names.
pub(in crate::project) fn model_of(tool: &str) -> Option<&str> {
    let (package, function) = plain(tool).rsplit_once('/')?;
    api::workflow::Workflows::builtin(package)?.leads(function).then_some(package)
}

struct Boxes {
    after: Written,
    names: Vec<String>,
    /// Its `defaults` changed too.
    defaults: bool,
    warnings: Vec<String>,
}

impl Boxes {
    fn changed(&self) -> bool {
        self.defaults || !self.names.is_empty()
    }
}

fn migrate_boxes(written: &Written, makes: &BTreeMap<String, String>) -> Boxes {
    let defaults = written.head.iter().find(|(key, _)| key == "defaults").and_then(|(_, value)| value.as_object());
    let (mut after, step) = (written.clone(), written.vocab());
    let default_quality = default_quality_renamed(&mut after, step);
    let (mut names, mut warnings) = (Vec::new(), Vec::new());
    for held in &mut after.boxes {
        let tool = box_tool(held).to_owned();
        let mut needs_stamp = false;
        for word in words(&tool, step) {
            // A never-rendered box has no lock entry until its first package lookup.
            let kind = makes.get(plain(&tool)).map_or(word.output, String::as_str);
            let inherited = defaults.and_then(|d| d.get(kind)).and_then(Value::as_object);
            needs_stamp |= held.get(word.old).is_some();
            migrate_box_word(held, &tool, &word, inherited, &mut warnings);
            needs_stamp |= word.ran && held.get(word.new).is_some();
        }
        if let Some(switches) = audio_switches(&tool, step, held.get("audio")) {
            held.set("audio", Value::Null);
            // One of the two set since was set while the other showed its default.
            if switches.iter().all(|(switch, _)| held.get(switch).is_none()) {
                switches.into_iter().for_each(|(switch, on)| held.set(switch, on));
            }
            needs_stamp = true;
        }
        if let Some(quality) = quality_now(&tool, step, held.get("quality")) {
            held.set("quality", quality);
            needs_stamp = true;
        }
        needs_stamp |= default_quality && held.get("quality").is_none() && makes.get(plain(&tool)).is_some_and(|kind| kind == "video");
        if step < 5 && let Some(model) = model_of(&tool) {
            held.set("tool", model.into());
            needs_stamp = true;
        }
        if needs_stamp { names.push(held.name.clone()); }
    }
    Boxes { after, names, defaults: default_quality, warnings }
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
    if old_value.is_none() && ignored.is_none() { return; }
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
fn migrate_take(version: &mut Version, box_tool: &str, keys: &Keys, name: &str, step: u64) {
    restamp(keys, name, &mut version.inputs);
    let tool = version.tool.as_deref().unwrap_or(box_tool);
    let Some(fields) = version.fields.as_mut() else { return };
    for Word { old, new, ran, .. } in words(tool, step) {
        let value = fields.remove(old).filter(|value| !value.is_null());
        if !ran {
            if let Some(value) = value { version.warnings.push(format!("Its `{old}` ({value}) was not read.")); }
            continue;
        }
        if let Some(ignored) = fields.remove(new).filter(|v| !v.is_null() && Some(v) != value.as_ref()) {
            version.warnings.push(format!("Its `{new}` ({ignored}) was not read."));
        }
        if let Some(value) = value { fields.insert(new.to_owned(), value); }
    }
    if let Some(switches) = audio_switches(tool, step, fields.get("audio")) {
        fields.remove("audio");
        if switches.iter().all(|(switch, _)| !fields.contains_key(*switch)) {
            fields.extend(switches.map(|(switch, on)| (switch.to_owned(), on)));
        }
    }
    if let Some(quality) = quality_now(tool, step, fields.get("quality")) {
        fields.insert("quality".to_owned(), quality);
    }
}

fn take_due(version: &Version, box_tool: &str, step: u64) -> bool {
    let tool = version.tool.as_deref().unwrap_or(box_tool);
    version.fields.as_ref().is_some_and(|fields| words(tool, step).iter().any(|word| {
        fields.contains_key(word.old) || word.ran && fields.contains_key(word.new)
    }) || audio_switches(tool, step, fields.get("audio")).is_some() || quality_now(tool, step, fields.get("quality")).is_some())
}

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

fn restamp(keys: &Keys, name: &str, inputs: &mut String) {
    if let Some(new) = keys.get(&name_key(name)).and_then(|asset| asset.get(inputs.as_str())) { inputs.clone_from(new); }
}

/// Each queued render goes by its own migrated snapshot. Keep its id and frozen words.
fn migrate_asks(folder: &Folder, lock: &Lock, keys: &mut Keys) -> Result<(), Error> {
    let mut moved = HashMap::new();
    for ask in lock.walk.asks.iter().filter(|ask| !ask.digest.is_empty()) {
        if moved.contains_key(&ask.digest) { continue; }
        let snapshot = folder.asked(ask)?;
        if snapshot.current_vocab() { continue; }
        let mut boxes = migrate_boxes(&snapshot, &lock.makes);
        if !boxes.changed() { continue; }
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
    let step = folder.reading_boxes(Written::vocab)?;
    if step >= CURRENT { return Ok(false); }
    let makes = folder.reading_lock(|lock| lock.makes.clone())?;
    if folder.reading_boxes(|written| migrate_boxes(written, &makes).changed())? { return Ok(true); }
    let tools = folder.reading_boxes(box_tools)?;
    if folder.reading_lock(|lock| lock.assets.values().any(|held| {
        let tool = tool_of(&tools, &held.name);
        held.versions.iter().chain(&held.discarded).any(|version| take_due(version, tool, step))
    }))? {
        return Ok(true);
    }
    let walk = folder.walk_now()?;
    if walk.pending.values().any(|pending| take_due(&pending.version, tool_of(&tools, &pending.asset), step)) {
        return Ok(true);
    }
    for ask in walk.walk.asks.iter().filter(|ask| !ask.digest.is_empty()) {
        let snapshot = folder.asked(ask)?;
        if !snapshot.current_vocab() && migrate_boxes(&snapshot, &makes).changed() { return Ok(true); }
    }
    Ok(false)
}

/// Commit the stamp, boxes, take fields, keys and queued asks in one act. The stamp survives
/// a box Undo. A clean project acquires it on its first actual edit, with no write on open.
pub(super) fn on_open(folder: &Folder) -> Result<Vec<String>, Error> {
    if !due(folder)? { return Ok(Vec::new()); }
    let (entries, warnings) = folder.act(|| {
        let before = folder.written()?;
        if before.current_vocab() { return Ok((None, Vec::new())); }
        let step = before.vocab();
        let lock = folder.lock()?;
        let tools = box_tools(&before);
        let mut keys = Keys::new();
        let mut boxes = migrate_boxes(&before, &lock.makes);
        boxes.after.stamp_vocab();
        let mut entries = None;
        if !boxes.names.is_empty() {
            boxes.after.in_stored_order();
            restamps(&mut keys, folder, &before, &boxes, &lock)?;
            let names: Vec<&str> = boxes.names.iter().map(String::as_str).collect();
            let words = format!("Renamed request fields on {}", history::listing(&names));
            entries = history::prepare_system_entry(folder, words, TAG, &before, &boxes.after)?;
        }
        migrate_asks(folder, &lock, &mut keys)?;
        folder.replace_written(boxes.after)?;
        folder.update_lock(|lock| {
            for held in lock.assets.values_mut() {
                let tool = tool_of(&tools, &held.name);
                for version in held.versions.iter_mut().chain(&mut held.discarded) {
                    migrate_take(version, tool, &keys, &held.name, step);
                }
                if let Some(tried) = held.tried.as_mut() {
                    restamp(&keys, &held.name, &mut tried.inputs);
                }
                if let Some(inputs) = held.failed.as_mut().and_then(|failed| failed.inputs.as_mut()) {
                    restamp(&keys, &held.name, inputs);
                }
            }
            for pending in lock.pending.values_mut() {
                migrate_take(&mut pending.version, tool_of(&tools, &pending.asset), &keys, &pending.asset, step);
            }
        })?;
        Ok((entries, boxes.warnings))
    })?;
    history::committed(folder, entries);
    Ok(warnings)
}
