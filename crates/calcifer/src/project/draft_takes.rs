//! A box's drafts: what its next takes would be made of. They are the box's own field `drafts`, `{open?, kept: {<id>: draft}}`, so a sync, a rename,
//! Undo and the project's encryption have them with it. The open one is what the box itself says now; its own `fields` are from when it was last left.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use api::{
    calcifer::{AskedDraft, project::{AssetPatch, Draft, DraftPatch, DraftPatched, Drafts, Typed, With}},
    error::{Error, Kind},
};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
};
use rusqlite::{Connection, OptionalExtension as _, params};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{
    Folder, Project, assets,
    crdt::{Prose, split_field_path},
    edits::{Merged, merged},
    folder::Lock,
    format::{ASSET_TYPE, DRAFTS, ENHANCED, EnhancedPrompt, NODE_KIND, PROMPT, SELECTED_VERSION, SELECTED_VERSION_ID, STARRED, SCENE, VIDEO_TIMELINE, digest, end_trimmed},
    unseen::{id_of, key_of},
    written::{Boxed, TOOL, Written},
};
use crate::{
    api::{Api, Refusal, parse},
    store,
};

/// When each box's drafts last changed here (`Drafts::rev`), by box id.
pub(super) type Revs = BTreeMap<String, u64>;

pub(super) const OPEN: &str = "open";
pub(super) const KEPT: &str = "kept";
/// What a draft said when a take was made of it that is there by now.
const SAID: &str = "made_said";
/// That take.
const MADE: &str = "made";
/// What a box holds whichever draft is open.
pub(super) const OF_BOX: [&str; 12] = [NODE_KIND, ASSET_TYPE, "description", "character", VIDEO_TIMELINE, SCENE, STARRED, "approved", SELECTED_VERSION, SELECTED_VERSION_ID, "face_identity", DRAFTS];

/// Newer than any before it, a restart's too: by it a page tells which of two answers came later.
pub(super) fn rev() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let next = |last: u64| last.max(super::now_ms() as u64 - 1) + 1;
    LAST.try_update(Ordering::SeqCst, Ordering::SeqCst, |last| Some(next(last))).map_or(0, next)
}

/// Its drafts, newest first. One that can't be read is left out, and stays kept.
pub(super) fn list(held: &Boxed) -> Vec<Draft> {
    let open = open_of(held);
    let read = |(id, kept): (&String, &Value)| match serde_json::from_value::<Draft>(kept.clone()) {
        Ok(draft) => {
            let active = open == Some(id);
            let still = || if active { let (tool, fields) = said(held); says(tool.as_deref(), &fields) } else { says(draft.tool.as_deref(), &draft.fields) };
            let made = draft.made.clone().filter(|_| kept.get(SAID).and_then(Value::as_str).is_some_and(|said| said == still()));
            Some(Draft { id: id.clone(), active, made, ..draft })
        }
        Err(error) => {
            tracing::warn!(draft = %id, "a box's draft can't be read, so it isn't shown: {}", super::unparsed(&error));
            None
        }
    };
    let mut drafts: Vec<Draft> = kept(held).into_iter().flatten().filter_map(read).collect();
    drafts.sort_by(|a, b| (b.at_ms, b.number, &b.id).cmp(&(a.at_ms, a.number, &a.id)));
    drafts
}

/// Its drafts as a page reads them: an Edit's tracks as its timeline.
fn shown(held: &Boxed) -> Vec<Draft> {
    let mut drafts = list(held);
    for fields in drafts.iter_mut().map(|draft| &mut draft.fields).filter(|fields| fields.contains_key("tracks")) {
        let timeline = super::tools::on_the_wire(fields, "timeline");
        fields.remove("tracks");
        fields.insert("timeline".to_owned(), timeline);
    }
    drafts
}

/// `fields` as a box keeps them: a timeline as its tracks, and none that's empty. One that isn't right stays as it's written, and is refused where it's opened.
fn as_kept(mut fields: Map<String, Value>) -> Map<String, Value> {
    if let Some((written, _)) = fields.contains_key("timeline").then(|| super::tools::in_the_file(&fields).ok()).flatten() { fields = written; }
    fields.retain(|_, value| !value.is_null());
    fields
}

/// The drafts of a row whose box holds `held`, once it was `prev`: None where it has none and had none.
pub(super) fn row(held: &Boxed, prev: Option<&Drafts>, written: Option<u64>, read_at: u64) -> Option<Drafts> {
    let takes = shown(held);
    if takes.is_empty() && prev.is_none() && written.is_none() {
        return None;
    }
    let rev = prev.filter(|prev| prev.takes == takes).map_or(read_at, |prev| prev.rev);
    Some(Drafts { rev: rev.max(written.unwrap_or_default()), takes })
}

fn kept(held: &Boxed) -> Option<&Map<String, Value>> {
    held.get(DRAFTS)?.get(KEPT)?.as_object()
}

pub(super) fn open_of(held: &Boxed) -> Option<&String> {
    let Some(Value::String(open)) = held.get(DRAFTS)?.get(OPEN) else { return None };
    kept(held)?.get_key_value(open).map(|(id, _)| id)
}

fn is_open(held: &Boxed, id: &str) -> bool {
    open_of(held).is_some_and(|open| open == id)
}

/// `held`'s drafts as `change` leaves them; with none left, nothing of them stays.
fn changed(held: &mut Boxed, change: impl FnOnce(&mut Option<String>, &mut Map<String, Value>)) {
    let (mut open, mut drafts) = (open_of(held).cloned(), kept(held).cloned().unwrap_or_default());
    change(&mut open, &mut drafts);
    let open = open.filter(|open| drafts.contains_key(open));
    held.set(DRAFTS, match (drafts.is_empty(), open) {
        (true, _) => Value::Null,
        (_, Some(open)) => json!({ OPEN: open, KEPT: drafts }),
        (_, None) => json!({ KEPT: drafts }),
    });
}

/// `draft` as a box keeps it: its id and whether it's open are said beside it.
fn stored(draft: &Draft) -> Value {
    let mut said = serde_json::to_value(draft).expect("a draft is JSON");
    let fields = said.as_object_mut().expect("a draft's fields");
    ["id", "active", MADE].map(|field| fields.remove(field));
    fields.retain(|_, value| !value.is_null());
    said
}

fn put_in(held: &mut Boxed, draft: &Draft) {
    changed(held, |_, drafts| {
        let mut said = stored(&Draft { fields: as_kept(draft.fields.clone()), ..draft.clone() });
        for part in [MADE, SAID] {
            if let Some(made) = drafts.get(&draft.id).and_then(|was| was.get(part)) { said[part] = made.clone(); }
        }
        drafts.insert(draft.id.clone(), said);
    });
}

/// The draft that a take is made of, and what it said then (`says`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Drafted {
    pub(crate) id: String,
    pub(crate) said: String,
}

/// `take`'s draft as its run keeps it, to be asked again of the same. Box `i` of `doc`, the render's own copy, says that one.
pub(super) fn asked_of(doc: &super::Doc, i: usize, take: Option<&super::folder::Take>) -> Option<Box<AskedDraft>> {
    let draft = take?.draft.as_ref()?.id.clone();
    Some(Box::new(AskedDraft { box_id: doc.assets[i].id.clone(), draft, with: With { tool: doc.target(i), fields: doc.authoring_fields(i), of: None } }))
}

/// The one box in `names`, in `written`, a render's or an estimate's own copy of the project, says what its draft `id` does.
pub(super) fn ask(written: &mut Written, names: &[String], id: &str) -> Result<Drafted, Error> {
    let [name] = names else { return Err(Error::new(Kind::Usage, "draft_alone", "A draft is of one box, so name one.")) };
    let held = written.get(name).ok_or_else(|| gone(name))?;
    if is_open(held, id) {
        let (tool, fields) = said(held);
        return Ok(Drafted { id: id.to_owned(), said: says(tool.as_deref(), &fields) });
    }
    let draft = list(held).into_iter().find(|draft| draft.id == id).ok_or_else(|| unknown(name))?;
    load(written, name, id)?;
    Ok(Drafted { id: id.to_owned(), said: says(draft.tool.as_deref(), &draft.fields) })
}

/// What the making of a plan goes by, to be stopped or taken over: draft `id`'s, open or not. None: the open one's, else that of the box's own words.
pub(super) fn slot(held: &Boxed, id: Option<&str>) -> String {
    match id.or(open_of(held).map(String::as_str)) {
        Some(id) => slot_of(&id_of(held), id),
        None => id_of(held),
    }
}

pub(super) fn slot_of(box_id: &str, draft: &str) -> String {
    format!("{box_id}/{draft}")
}

/// All that a plan of draft `id` can be made by, or of what the box says, to be stopped: while it's open the box's own, too, which is older than the
/// draft where its words only then became one.
pub(super) fn slots_of(held: &Boxed, id: Option<&str>) -> Vec<String> {
    let its = id.is_some_and(|id| !is_open(held, id));
    let mut slots = vec![slot(held, id)];
    if !its && slots[0] != id_of(held) { slots.push(id_of(held)); }
    slots
}

/// All that a plan of box `held` can be made by now: its own words', and each of its drafts'.
pub(super) fn slots(held: &Boxed) -> Vec<String> {
    kept(held).into_iter().flat_map(Map::keys).map(|id| slot(held, Some(id))).chain([id_of(held)]).collect()
}

/// What `drafted` was rewritten to for `model` is kept with it, unless it says something else by now. Whether it was.
pub(super) fn keep_rewrite(folder: &Folder, name: &str, drafted: &Drafted, model: &str, basis: Option<&str>, rewrite: EnhancedPrompt) -> Result<bool, Error> {
    folder.act(|| {
        let draft = folder.reading_boxes(|written| {
            let held = written.get(name)?;
            let draft = list(held).into_iter().find(|draft| draft.id == drafted.id)?;
            Some((draft.active, draft))
        })?;
        let Some((open, mut draft)) = draft else { return Ok(false) };
        if open {
            return super::vlm_routes::persist_enhanced_prompt(folder, name, model, basis, rewrite);
        }
        if says(draft.tool.as_deref(), &draft.fields) != drafted.said {
            return Ok(false);
        }
        match draft.fields.entry(ENHANCED).or_insert_with(|| json!({})) {
            Value::Object(kept) => drop(kept.insert(model.to_owned(), rewrite.to_value())),
            kept => *kept = json!({ model: rewrite.to_value() }),
        }
        folder.edit(|written| {
            put_in(written.get_mut(name)?, &draft);
            Ok(true)
        })
    })
}

/// What take `take` is made of a draft of, as its ask says while it's there.
pub(super) fn of_take(folder: &Folder, take: &str) -> Result<Option<Drafted>, Error> {
    Ok(folder.walk_now()?.walk.asks.iter().flat_map(|ask| &ask.takes).find(|asked| asked.key == take).and_then(|asked| asked.draft.clone()))
}

/// Take `take` of box `name` is there, made of `drafted`. In the act that lists it.
pub(super) fn landed(folder: &Folder, name: &str, take: &str, drafted: &Drafted) -> Result<(), Error> {
    folder.edit(|written| {
        if let Ok(held) = written.get_mut(name) {
            changed(held, |_, drafts| if let Some(Value::Object(draft)) = drafts.get_mut(&drafted.id) {
                draft.insert(MADE.to_owned(), json!(take));
                draft.insert(SAID.to_owned(), json!(drafted.said));
            });
        }
        Ok(())
    })?;
    settled(folder, Some(take))
}

/// Each draft that a take was made of goes once it isn't open and none of its takes is on its way, unless it says something else by now. The open one
/// stays until it's left: what's changed or typed in the box goes on being its.
pub(super) fn settle(folder: &Folder) -> Result<(), Error> {
    settled(folder, None)
}

/// [`settle`], where take `there` is there, though it's still in its ask.
fn settled(folder: &Folder, there: Option<&str>) -> Result<(), Error> {
    let done = |held: &Boxed, going: &BTreeSet<String>| -> Vec<String> {
        let made = |(id, draft): (&String, &Value)| {
            let made = draft.get(SAID)?.as_str()?;
            let draft: Draft = serde_json::from_value(draft.clone()).ok()?;
            (!is_open(held, id) && !going.contains(id) && says(draft.tool.as_deref(), &draft.fields) == made).then(|| id.clone())
        };
        kept(held).into_iter().flatten().filter_map(made).collect()
    };
    if !folder.reading_boxes(|written| written.boxes.iter().filter_map(kept).flat_map(Map::values).any(|draft| draft.get(MADE).is_some()))? {
        return Ok(());
    }
    let walk = folder.walk_now()?;
    let takes = walk.walk.asks.iter().flat_map(|ask| &ask.takes).chain(walk.pending.values().filter_map(|pending| pending.take.as_deref()));
    let going: BTreeSet<String> = takes.filter(|take| Some(take.key.as_str()) != there).filter_map(|take| Some(take.draft.as_ref()?.id.clone())).collect();
    if !folder.reading_boxes(|written| written.boxes.iter().any(|held| !done(held, &going).is_empty()))? {
        return Ok(());
    }
    folder.edit(|written| {
        for held in &mut written.boxes {
            let done = done(held, &going);
            if !done.is_empty() {
                changed(held, |_, drafts| drafts.retain(|id, _| !done.contains(id)));
            }
        }
        Ok(())
    })
}

/// The number that the next draft of `held` has: a take's, as it becomes one.
fn next_number(held: &Boxed, lock: &Lock) -> u32 {
    let last = lock.asset(&held.name).map_or(0, super::folder::Asset::last_number);
    list(held).iter().map(|draft| draft.number).fold(last, u32::max) + 1
}

/// What a machine wrote beside a draft since is no change of it: `drafts` without that.
fn bare(drafts: &Value) -> Value {
    let mut bare = drafts.clone();
    bare.get_mut(KEPT).and_then(Value::as_object_mut).into_iter().flat_map(Map::values_mut).for_each(by_hand);
    bare
}

/// One draft without that.
pub(super) fn by_hand(draft: &mut Value) {
    let Some(draft) = draft.as_object_mut() else { return };
    [MADE, SAID].map(|part| draft.remove(part));
    draft.get_mut("fields").and_then(Value::as_object_mut).map(|fields| fields.remove(ENHANCED));
}

/// A box's drafts `now` with the step from `found` to `wanted` taken, as `crdt::taken_back`: but a draft goes whole, or stays whole if somebody
/// wrote in it since.
pub(super) fn taken_back(prose: &Prose, found: &Value, wanted: &Value, now: &Value) -> Value {
    let mut back = super::crdt::taken_back(prose, DRAFTS, &bare(found), &bare(wanted), &bare(now));
    let of = |drafts: &Value, id: &str| drafts.get(KEPT).and_then(|kept| kept.get(id)).cloned();
    let (was, is) = (bare(found), bare(now));
    for (id, held) in now.get(KEPT).and_then(Value::as_object).into_iter().flatten() {
        let changed_since = of(&was, id).is_some_and(|was| of(&is, id) != Some(was));
        if changed_since && of(wanted, id).is_none() {
            if !back.is_object() { back = json!({ KEPT: {} }); }
            back[KEPT][id] = held.clone();
        } else if let Some(draft) = back.get_mut(KEPT).and_then(|kept| kept.get_mut(id)) {
            if let Some(rewrites) = held.get("fields").and_then(|fields| fields.get(ENHANCED)) { draft["fields"][ENHANCED] = rewrites.clone(); }
            for part in [MADE, SAID] { if let Some(made) = held.get(part) { draft[part] = made.clone(); } }
        }
    }
    // One that comes back has its rewrite with it.
    for (id, draft) in back.get_mut(KEPT).and_then(Value::as_object_mut).into_iter().flatten().filter(|(id, _)| of(now, id).is_none()) {
        if let Some(whole) = of(wanted, id) { *draft = whole; }
    }
    match back.get(KEPT).and_then(Value::as_object).is_some_and(|kept| !kept.is_empty()) {
        true => back,
        false => Value::Null,
    }
}

#[derive(Default)]
pub(super) struct InItsDraft {
    /// Which stay, as they were changed since.
    pub(super) stayed: Vec<String>,
    /// Which go under another name now: a draft's words as its box's, or the other way round.
    pub(super) elsewhere: BTreeSet<String>,
    /// All that was changed is still as the step left it, wherever it is now.
    pub(super) whole: bool,
}

/// A step's `fields` of the box `held`, each as it was before and after, as they're to go now: what was changed in a draft goes back in that one, field by
/// field, whichever is open by now. `draft` was open then: its words are among the box's own `fields`.
pub(super) fn in_its_draft(prose: &Prose, held: &Boxed, fields: &mut BTreeMap<String, (Value, Value)>, draft: &mut Option<String>, back: bool) -> InItsDraft {
    // Opening one goes back whole, with the words that came with it.
    if fields.get(DRAFTS).is_some_and(|(before, after)| before.get(OPEN) != after.get(OPEN)) {
        return Default::default();
    }
    let turn = |(one, other): (Value, Value)| if back { (other, one) } else { (one, other) };
    let open = open_of(held);
    let mut own: BTreeMap<String, Vec<(String, Value, Value)>> = BTreeMap::new();
    if let Some(then) = draft.as_ref().filter(|then| open != Some(*then)) {
        let its: Vec<String> = fields.keys().filter(|field| !OF_BOX.contains(&field.as_str())).cloned().collect();
        let its = its.into_iter().filter_map(|field| { let (found, wanted) = turn(fields.remove(&field)?); Some((field, found, wanted)) }).collect();
        own.insert(then.clone(), its);
    }
    let mut elsewhere: BTreeSet<String> = own.values().flatten().map(|(field, ..)| field.clone()).collect();
    let of = |drafts: &Value, id: &str| drafts.get(KEPT).and_then(|kept| kept.get(id)?.as_object().cloned());
    let drafts = held.get(DRAFTS).cloned().unwrap_or_default();
    let mut is = drafts.clone();
    let mut whole = true;
    if let Some((found, mut wanted)) = fields.remove(DRAFTS).map(turn) {
        let (was, would) = (bare(&found), bare(&wanted));
        let ids: Vec<String> = was.get(KEPT).and_then(Value::as_object).into_iter().flat_map(Map::keys).cloned().collect();
        for id in ids {
            // The one that was open: its words were the box's own, and its copy here is older (`leave`).
            if found.get(OPEN).and_then(Value::as_str) == Some(id.as_str()) {
                if wanted[KEPT].get(&id).is_some() { wanted[KEPT][&id] = found[KEPT][&id].clone(); }
                continue;
            }
            let (Some(one), Some(other)) = (of(&was, &id), of(&would, &id)) else {
                whole &= of(&was, &id) == of(&bare(&drafts), &id);
                continue;
            };
            let said = |draft: &Map<String, Value>, field: &str| match field { TOOL => draft.get(TOOL).cloned(), _ => draft.get("fields").and_then(|fields| fields.get(field)).cloned() }.unwrap_or_default();
            let names: BTreeSet<&str> = [&one, &other].into_iter().filter_map(|draft| draft.get("fields")?.as_object()).flat_map(Map::keys).map(String::as_str).chain([TOOL]).collect();
            let its = names.into_iter().map(|field| (field.to_owned(), said(&one, field), said(&other, field))).filter(|(_, one, other)| one != other);
            own.entry(id.clone()).or_default().extend(its);
            // What's left is which drafts there are.
            wanted[KEPT][&id] = found[KEPT][&id].clone();
        }
        elsewhere.insert(DRAFTS.to_owned());
        if bare(&found) != bare(&wanted) { is = taken_back(prose, &found, &wanted, &drafts); }
    }
    let mut stayed = vec![];
    let mut goes = |field: &str, found: &Value, wanted: &Value, now: &Value| {
        whole &= now == found;
        if now == found { wanted.clone() } else { super::crdt::taken_back(prose, field, found, wanted, now) }
    };
    for (id, changes) in own {
        for (field, found, wanted) in changes {
            if open == Some(&id) {
                let now = held.get(&field).cloned().unwrap_or_default();
                let to = goes(&field, &found, &wanted, &now);
                if to == now { stayed.push(field) } else {
                    fields.insert(field, turn((now, to)));
                    *draft = Some(id.clone());
                }
                continue;
            }
            let its = match is.get_mut(KEPT).and_then(|kept| kept.get_mut(&id)) {
                Some(kept) if field == TOOL => Some(kept),
                Some(kept) => kept.get_mut("fields"),
                None => None,
            };
            let Some(Value::Object(its)) = its else { stayed.push(field); continue };
            let now = its.get(&field).cloned().unwrap_or_default();
            match goes(&field, &found, &wanted, &now) {
                to if to == now => stayed.push(field),
                Value::Null => drop(its.remove(&field)),
                to => drop(its.insert(field, to)),
            }
        }
    }
    if is != drafts { fields.insert(DRAFTS.to_owned(), turn((drafts, is))); }
    if fields.is_empty() && stayed.is_empty() && elsewhere.contains(DRAFTS) { stayed.push(DRAFTS.to_owned()); }
    if !stayed.is_empty() { elsewhere.retain(|field| field != DRAFTS && !stayed.contains(field)); }
    let whole = whole && stayed.is_empty();
    InItsDraft { stayed, elsewhere, whole }
}

/// What a draft's words and settings come to, whatever was rewritten of them since.
fn says(tool: Option<&str>, fields: &Map<String, Value>) -> String {
    let mut fields = as_kept(fields.clone());
    fields.retain(|field, _| field != ENHANCED && !OF_BOX.contains(&field.as_str()));
    fields.values_mut().for_each(end_trimmed);
    digest(&json!([tool, fields]))
}

/// Whether somebody wrote on in the box `held` since a step that opened another draft of it: `fields`, each as the step `found` it and wants it. The
/// open draft's words are the box's own, so taking the step back would mix two drafts, or lose one: then all of it stays.
pub(super) fn typed_on(held: &Boxed, fields: &BTreeMap<String, (Value, Value)>, back: bool) -> bool {
    let Some((before, after)) = fields.get(DRAFTS) else { return false };
    let (found, wanted) = if back { (after, before) } else { (before, after) };
    if found.get(OPEN) == wanted.get(OPEN) {
        return false;
    }
    // Deleted or closed since: the box is all that still has its words.
    if found.get(OPEN).and_then(Value::as_str) != open_of(held).map(String::as_str) {
        return true;
    }
    // The box is to say what the draft does that's open then. That can have been written on since, or be gone.
    if let Some(id) = wanted.get(OPEN).and_then(Value::as_str) {
        let (mut tool, mut to) = said(held);
        for (field, (before, after)) in fields.iter().filter(|(field, _)| !OF_BOX.contains(&field.as_str())) {
            let value = if back { before } else { after }.clone();
            match field.as_str() {
                TOOL => tool = value.as_str().map(str::to_owned),
                _ => drop(to.insert(field.clone(), value)),
            }
        }
        match list(held).into_iter().find(|draft| draft.id == id) {
            Some(draft) if says(draft.tool.as_deref(), &draft.fields) != says(tool.as_deref(), &to) => return true,
            None if found.get(KEPT).and_then(|kept| kept.get(id)).is_some() => return true,
            _ => {}
        }
    }
    let own = |field: &str| !OF_BOX.contains(&field) && field != ENHANCED;
    let changed = |(field, (before, after)): (&String, &(Value, Value))| own(field) && held.get(field).unwrap_or(&Value::Null) != if back { after } else { before };
    let as_opened = found.get(OPEN).and_then(Value::as_str).filter(|_| back).and_then(|open| serde_json::from_value::<Draft>(found.get(KEPT)?.get(open)?.clone()).ok());
    let (tool, now) = said(held);
    fields.iter().any(changed) || as_opened.is_some_and(|draft| says(draft.tool.as_deref(), &draft.fields) != says(tool.as_deref(), &now))
}

/// What a draft of the box would be made of, as the box says it.
fn said(held: &Boxed) -> (Option<String>, Map<String, Value>) {
    let mut fields = held.map();
    let tool = fields.remove(TOOL).and_then(|tool| tool.as_str().map(str::to_owned));
    fields.retain(|field, _| !OF_BOX.contains(&field.as_str()));
    (tool, fields)
}

/// What the box says goes into its open draft. With none open, it becomes one, if it has words and no take was made of just that.
fn leave(held: &mut Boxed, lock: &Lock) {
    let (tool, fields) = said(held);
    let open = list(held).into_iter().find(|draft| draft.active);
    let draft = match open {
        Some(open) => Draft { tool, fields, ..open },
        None => {
            if fields.get(PROMPT).and_then(Value::as_str).is_none_or(|words| words.trim().is_empty()) {
                return;
            }
            // A take says its function whole, `org/package/function@release`.
            let of = tool.as_deref().unwrap_or_default();
            let with = |by: &str| api::calcifer::tool::is_auto(of) || by.split('@').next().is_some_and(|by| by == of || by.strip_suffix(of).is_some_and(|org| org.ends_with('/')));
            let mine = says(None, &fields);
            let same = |take: &super::folder::Version| take.tool.as_deref().is_none_or(with) && take.fields.as_ref().is_some_and(|fields| says(None, fields) == mine);
            if lock.asset(&held.name).is_some_and(|asset| asset.versions.iter().any(same)) {
                return;
            }
            Draft { id: new_id(), number: next_number(held, lock), at_ms: super::now_ms(), tool, fields, ..Draft::default() }
        }
    };
    let id = draft.id.clone();
    put_in(held, &draft);
    changed(held, |open, _| *open = Some(id));
}

/// The box says from now what its draft `id` does.
fn load(written: &mut Written, name: &str, id: &str) -> Result<(), Error> {
    let held = written.get_mut(name)?;
    let Some(draft) = list(held).into_iter().find(|draft| draft.id == id) else { return Err(unknown(name)) };
    held.fields.retain(|(field, _)| OF_BOX.contains(&field.as_str()));
    changed(held, |open, _| *open = Some(id.to_owned()));
    if let Some(tool) = &draft.tool {
        held.set(TOOL, json!(tool));
    }
    let fields = draft.fields.into_iter().filter(|(field, _)| !OF_BOX.contains(&field.as_str())).collect();
    written.set(name, &fields).map(drop)
}

fn unknown(name: &str) -> Error {
    Error::new(Kind::NotFound, "draft_unknown", format!("{name} has no such draft."))
}

fn new_id() -> String {
    super::new_key().replacen("project", "draft", 1)
}

/// Whether `id` can be one: it's a step in the path of a draft's words.
fn is_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
}

fn invalid() -> Error {
    Error::new(Kind::Validation, "draft_invalid", "A draft's id has up to 64 letters, digits, - and _.")
}

/// `change` made to box `name` in one act.
fn act<R>(project: &Project, name: &str, change: impl FnOnce(&mut Written, &Lock) -> Result<R, Error>) -> Result<R, Error> {
    let folder = &project.folder;
    folder.act(|| {
        let lock = folder.lock()?;
        let (done, id) = folder.edit(|written| {
            let done = change(written, &lock)?;
            Ok((done, id_of(written.get_mut(name)?)))
        })?;
        acted(project, id)?;
        Ok(done)
    })
}

/// What follows any change of the drafts of the box `id`.
fn acted(project: &Project, id: String) -> Result<(), Error> {
    settle(&project.folder)?;
    // Numbered once it's committed: a read meanwhile, or a refused act, has the drafts as they were.
    let revs = project.draft_revs.clone();
    project.folder.then(move |_| drop(revs.lock().expect("drafts lock").insert(id, rev())));
    Ok(())
}

/// Box `name`'s drafts, written before this. The number first: what's read after it is no older than that says.
fn told(project: &Project, name: &str) -> Result<Drafts, Error> {
    let id = project.folder.reading_boxes(|written| written.get(name).map(id_of))?.ok_or_else(|| gone(name))?;
    let rev = project.draft_revs.lock().expect("drafts lock").get(&id).copied().unwrap_or_default();
    let takes = project.folder.reading_boxes(|written| written.get(name).map(shown))?.ok_or_else(|| gone(name))?;
    Ok(Drafts { rev, takes })
}

/// A draft to write: a new one, or `id` anew.
#[allow(dead_code)] // The assistant's tools write by it (cl-1925).
#[derive(Clone, Debug, Default)]
pub(super) struct DraftWrite {
    pub name: String,
    pub id: Option<String>,
    pub tool: Option<String>,
    pub fields: Map<String, Value>,
    /// The assistant's answer that wrote it. None: a person did.
    pub from: Option<String>,
    /// The box says this one from now. What it said before stays a draft.
    pub open: bool,
}

/// Every one of `writes` or, if one is refused, none: one act, one step of Undo. Each draft's id and number. Their plans are made from here.
#[allow(dead_code)] // As `DraftWrite`.
pub(super) fn write(api: &Arc<Api>, project: &Arc<Project>, writes: &[DraftWrite]) -> Result<Vec<(String, u32)>, Error> {
    writes.iter().map(|write| write.name.as_str()).map(|name| project.folder.reading_boxes(|written| written.get(name).map(drop))?.ok_or_else(|| gone(name))).collect::<Result<Vec<()>, _>>()?;
    let ids: Vec<(String, u32)> = project.folder.act(|| writes.iter().map(|write| act(project, &write.name, |written, lock| written_in(written, lock, write))).collect::<Result<_, Error>>())?;
    let drafts: Vec<(String, String)> = writes.iter().zip(&ids).map(|(write, (id, _))| (write.name.clone(), id.clone())).collect();
    let (api, its) = (api.clone(), project.clone());
    project.folder.then(move |_| drafts.iter().for_each(|(name, draft)| super::vlm_routes::plan_ahead(&api, &its, name, draft)));
    Ok(ids)
}

fn gone(name: &str) -> Error {
    Error::new(Kind::NotFound, "asset_unknown", format!("There's no box called {name} in this project."))
}

fn written_in(written: &mut Written, lock: &Lock, write: &DraftWrite) -> Result<(String, u32), Error> {
    let held = written.get_mut(&write.name)?;
    if write.id.as_deref().is_some_and(|id| !is_id(id)) {
        return Err(invalid());
    }
    let was = write.id.as_ref().and_then(|id| list(held).into_iter().find(|draft| draft.id == *id));
    // Its number comes after that of what the box says so far.
    if !was.as_ref().is_some_and(|was| was.active) {
        leave(held, lock);
    }
    let draft = Draft {
        id: write.id.clone().unwrap_or_else(new_id),
        number: was.as_ref().map_or_else(|| next_number(held, lock), |was| was.number),
        at_ms: was.as_ref().map_or_else(super::now_ms, |was| was.at_ms),
        active: false,
        from: write.from.clone(),
        made: None,
        tool: write.tool.clone(),
        fields: write.fields.clone(),
    };
    put_in(held, &draft);
    if write.open || is_open(held, &draft.id) {
        load(written, &write.name, &draft.id)?;
    }
    Ok((draft.id, draft.number))
}

/// `PUT /v1/projects/{id}/assets/{name}/drafts/{draft}`: this draft of the box, whole. An active one makes the box's others inactive.
pub(super) async fn put(State(api): State<Arc<Api>>, Path((id, name, draft)): Path<(String, String, String)>, body: Result<Bytes, BytesRejection>) -> Result<Json<Drafts>, Refusal> {
    let asked: Draft = parse(&body?)?;
    if !is_id(&draft) {
        return Err(Refusal(invalid()));
    }
    let _view = api.projects.store(&api, &id).await.map_err(Refusal)?;
    let project = api.projects.get(&api, &id)?;
    project.require_view().map_err(Refusal)?;
    let stale = act(&project, &name, |written, lock| {
        let held = written.get_mut(&name)?;
        let was = list(held).into_iter().find(|was| was.id == draft);
        // An open one says what its box does.
        let said_so_far = was.as_ref().map(|was| if is_open(held, &draft) { said(held) } else { (was.tool.clone(), was.fields.clone()) });
        let anew = said_so_far.is_some_and(|(tool, fields)| says(tool.as_deref(), &fields) != says(asked.tool.as_deref(), &asked.fields));
        let at_ms = was.as_ref().map(|was| was.at_ms).or(Some(asked.at_ms).filter(|at| *at > 0)).unwrap_or_else(super::now_ms);
        let number = Some(asked.number).filter(|number| *number > 0).or(was.as_ref().map(|was| was.number)).unwrap_or_else(|| next_number(held, lock));
        let from = asked.from.clone().or(was.and_then(|was| was.from));
        put_in(held, &Draft { id: draft.clone(), number, at_ms, from, ..asked.clone() });
        changed(held, |open, _| match (asked.active, open.as_ref() == Some(&draft)) {
            (true, _) => *open = Some(draft.clone()),
            (false, true) => *open = None,
            _ => {}
        });
        Ok(anew.then(|| slots_of(held, Some(&draft))))
    }).map_err(Refusal)?;
    stale.iter().flatten().for_each(|slot| drop(api.enhancer.cancel_box(&project.id, slot)));
    Ok(Json(told(&project, &name).map_err(Refusal)?))
}

/// `PATCH /v1/projects/{id}/assets/{name}/drafts/{draft}`: what it names of this draft, open or not, and with `active` the box says this one from now,
/// or none. What the box said stays in the draft it was.
pub(super) async fn patch(State(api): State<Arc<Api>>, Path((id, name, draft)): Path<(String, String, String)>, body: Result<Bytes, BytesRejection>) -> Result<Json<DraftPatched>, Refusal> {
    let asked: DraftPatch = parse(&body?)?;
    let _view = api.projects.store(&api, &id).await.map_err(Refusal)?;
    let project = api.projects.get(&api, &id)?;
    project.require_view().map_err(Refusal)?;
    let folder = &project.folder;
    let own = AssetPatch { fields: asked.fields.clone(), tool: asked.tool.clone(), made_on: asked.made_on.clone(), after: asked.after.clone(), typed: asked.typed.clone() };
    let words = !own.fields.is_empty() || own.tool.is_some() || own.typed.is_some();
    // What each field written came to, whole, and the heads it's at: what the page types on next.
    let paths = own.typed.iter().flat_map(|typed| typed.fields.keys().map(|path| path.split('.').next().unwrap_or(path).to_owned()));
    let fields: BTreeSet<String> = own.fields.keys().cloned().chain(paths).collect();
    let came = |written: &Written| -> BTreeMap<String, Value> {
        let held = written.get(&name).map(|held| match is_open(held, &draft) {
            true => held.map(),
            false => list(held).into_iter().find(|one| one.id == draft).map(|one| one.fields).unwrap_or_default(),
        }).unwrap_or_default();
        fields.iter().map(|field| (field.clone(), super::tools::on_the_wire(&held, field))).collect()
    };
    let (etag, was, warnings) = loop {
        let was_open = folder.reading_boxes(|written| written.get(&name).map(|held| is_open(held, &draft))).map_err(Refusal)?.ok_or_else(|| Refusal(gone(&name)))?;
        let ready = match was_open && words {
            true => Some(assets::ready_patch(&api, folder, &name, &own).await.map_err(Refusal)?),
            false => None,
        };
        let done = folder.act(|| {
            // Another one was opened meanwhile.
            if folder.reading_boxes(|written| written.get(&name).map(|held| is_open(held, &draft)))? != Some(was_open) {
                return Ok(None);
            }
            let was = tag(folder, &name, &draft)?;
            let mut warnings = vec![];
            match &ready {
                Some(ready) => {
                    let held = folder.reading_boxes(|written| written.get(&name).cloned())?.ok_or_else(|| gone(&name))?;
                    let (own, beside) = made_while_closed(folder, &held, &draft, &own)?;
                    warnings = assets::patched(folder, &name, &own, ready)?.warnings;
                    if let Some(beside) = beside {
                        folder.edit(|written| { put_beside(written.get_mut(&name)?, beside); Ok(()) })?;
                    }
                }
                None if !was_open => {
                    let held = folder.reading_boxes(|written| written.get(&name).cloned())?.ok_or_else(|| gone(&name))?;
                    let mut away = list(&held).into_iter().find(|away| away.id == draft).ok_or_else(|| unknown(&name))?;
                    away.fields = as_kept(away.fields);
                    let own = onto(folder, &held, &away, &own)?;
                    let then = match (&own.typed, folder.document()?) {
                        (Some(typed), Some(document)) => match own_then(&document, &held, &draft, &typed.heads)? {
                            // Open where they were typed, its words were the box's own.
                            Then::Open => document.fields_at(&held.id, &typed.heads)?.filter(|_| document.open_draft_at(&held.id, &typed.heads).as_ref() == Some(&draft)),
                            Then::Kept(_) => None,
                            Then::New => Some(Value::Object(away.fields.clone())),
                        },
                        _ => None,
                    };
                    write_away(folder, &name, away, &own, then.as_ref())?;
                }
                None => {}
            }
            match asked.active {
                Some(true) if !was_open => act(&project, &name, |written, lock| {
                    leave(written.get_mut(&name)?, lock);
                    load(written, &name, &draft)
                })?,
                Some(false) if was_open => act(&project, &name, |written, lock| {
                    let held = written.get_mut(&name)?;
                    leave(held, lock);
                    changed(held, |open, _| *open = None);
                    Ok(())
                })?,
                _ => acted(&project, folder.reading_boxes(|written| written.get(&name).map(id_of))?.ok_or_else(|| gone(&name))?)?,
            }
            let etag = tag(folder, &name, &draft)?;
            // Its answer is kept with it, in its transaction (cl-885): one that's said again is no newer than any.
            let (takes, fields) = folder.reading_boxes(|written| (written.get(&name).map(shown).unwrap_or_default(), came(written)))?;
            let said = DraftPatched { drafts: Drafts { rev: 0, takes }, etag: etag.clone(), was: was.clone(), warnings: warnings.clone(), fields, heads: vec![] };
            super::keyed::answering_at(axum::http::StatusCode::OK, move |_, heads| DraftPatched { heads: heads.to_vec(), ..said.clone() });
            Ok(Some((etag, was, warnings)))
        });
        if let Some(done) = done.map_err(Refusal)? {
            break done;
        }
    };
    let drafts = told(&project, &name).map_err(Refusal)?;
    let (fields, heads) = folder.reading_document(|written, heads| (came(written), heads)).map_err(Refusal)?;
    // A plan of what it said before isn't made to its end. One that's only opened or closed goes on, but for that of words that were the box's alone.
    let stale = folder.reading_boxes(|written| written.get(&name).map(|held| {
        words.then(|| slots_of(held, Some(&draft))).into_iter().flatten().chain(asked.active.is_some().then(|| id_of(held))).collect::<Vec<_>>()
    })).map_err(Refusal)?;
    stale.iter().flatten().for_each(|slot| drop(api.enhancer.cancel_box(&project.id, slot)));
    Ok(Json(DraftPatched { drafts, etag, was, warnings, fields, heads }))
}

/// What draft `id` of box `name` says, in short: what the box does while it's open. Nothing if it isn't there, as one that's left after its take.
fn tag(folder: &Folder, name: &str, id: &str) -> Result<String, Error> {
    Ok(folder.reading_boxes(|written| {
        let held = written.get(name)?;
        let draft = list(held).into_iter().find(|draft| draft.id == id)?;
        Some(if draft.active { held.etag() } else { format!("\"{}\"", digest(&json!([draft.tool, draft.fields]))) })
    })?.unwrap_or_default())
}

/// Where a draft was when something was written in it.
enum Then {
    /// Open, so its fields were the box's own. Also where there's nothing older to look at.
    Open,
    /// Not open: what it said.
    Kept(Value),
    /// Not there yet: what the box said then was another's.
    New,
}

/// Draft `id` of the box `held` at `heads`.
fn own_then(document: &super::crdt::Document, held: &Boxed, id: &str, heads: &[String]) -> Result<Then, Error> {
    if document.open_draft_at(&held.id, heads).as_deref() == Some(id) {
        return Ok(Then::Open);
    }
    let Some(then) = document.fields_at(&held.id, heads)? else { return Ok(Then::Open) };
    let own = then[DRAFTS][KEPT].get(id).and_then(|kept| kept.get("fields")?.as_object().cloned());
    Ok(own.map_or(Then::New, |own| Then::Kept(Value::Object(as_kept(own)))))
}

/// `asked` with each field that says what it was made on put onto what `draft` of box `held` says now, as `assets::patched` does of a box's.
fn onto(folder: &Folder, held: &Boxed, draft: &Draft, asked: &AssetPatch) -> Result<AssetPatch, Error> {
    let mut asked = asked.clone();
    let (made_on, after) = (std::mem::take(&mut asked.made_on), asked.after.take());
    let Some(document) = folder.document()?.filter(|_| !made_on.is_empty()) else { return Ok(asked) };
    let done = match after {
        Some(after) if folder.keyed(&after.key)?.is_some() => after.fields,
        _ => Map::new(),
    };
    let tool = draft.tool.as_ref().map(|tool| json!(tool));
    let prose = folder.prose(tool.as_ref());
    for (field, heads) in &made_on {
        let Some(wanted) = asked.fields.get(field) else { continue };
        let found = match done.get(field) {
            Some(said) => said.clone(),
            None => {
                let then = match own_then(&document, held, &draft.id, heads)? {
                    Then::Open => document.fields_at(&held.id, heads)?.filter(|_| document.open_draft_at(&held.id, heads).as_ref() == Some(&draft.id)),
                    Then::Kept(own) => Some(own),
                    Then::New => None,
                };
                let Some(Value::Object(then)) = then else { continue };
                super::tools::on_the_wire(&then, field)
            }
        };
        let now = super::tools::on_the_wire(&draft.fields, field);
        if found != now {
            let merged = super::crdt::saved_over(&prose, field, &found, wanted, &now);
            asked.fields.insert(field.clone(), merged);
        }
    }
    Ok(asked)
}

/// `asked` of draft `id`, which box `held` says now: what of it was made or typed where the draft wasn't open yet is put onto the draft's own words and
/// settings of then, each field whole. And the draft as it was, if it was written anew meanwhile.
fn made_while_closed(folder: &Folder, held: &Boxed, id: &str, asked: &AssetPatch) -> Result<(AssetPatch, Option<Draft>), Error> {
    let mut asked = asked.clone();
    let (Some(document), Some(draft)) = (folder.document()?, list(held).into_iter().find(|draft| draft.id == id)) else { return Ok((asked, None)) };
    let (tool, fields) = said(held);
    let mut draft = Draft { tool, fields, ..draft };
    let mut closed = AssetPatch { fields: Map::new(), tool: None, made_on: BTreeMap::new(), after: asked.after.clone(), typed: None };
    for (field, heads) in std::mem::take(&mut asked.made_on) {
        if matches!(own_then(&document, held, id, &heads)?, Then::Open) {
            asked.made_on.insert(field, heads);
        } else if let Some(value) = asked.fields.remove(&field) {
            closed.fields.insert(field.clone(), value);
            closed.made_on.insert(field, heads);
        }
    }
    asked.fields.extend(onto(folder, held, &draft, &closed)?.fields);
    let then = match asked.typed.as_ref().map(|typed| own_then(&document, held, id, &typed.heads)).transpose()? {
        None | Some(Then::Open) => return Ok((asked, None)),
        Some(Then::Kept(then)) => then,
        Some(Then::New) => Value::Object(draft.fields.clone()),
    };
    let typed = asked.typed.take().expect("typed on that");
    let beside = type_in(folder, held, &mut draft, &typed, Some(&then))?;
    for path in typed.fields.keys() {
        let field = split_field_path(path)[0];
        if let Some(value) = draft.fields.get(field) { asked.fields.insert(field.to_owned(), value.clone()); }
    }
    Ok((asked, beside))
}

/// `beside` is one more draft of the box.
fn put_beside(held: &mut Boxed, beside: Draft) {
    let number = list(held).iter().map(|draft| draft.number).max().unwrap_or_default() + 1;
    put_in(held, &Draft { id: new_id(), number, at_ms: super::now_ms(), active: false, ..beside });
}

/// `asked` written to `draft` of box `name`, which isn't the open one. Its words were typed on `then`, or else on the draft's own.
fn write_away(folder: &Folder, name: &str, mut draft: Draft, asked: &AssetPatch, then: Option<&Value>) -> Result<(), Error> {
    let written = folder.written()?;
    let held = written.get(name).ok_or_else(|| gone(name))?;
    if let Some(tool) = &asked.tool {
        draft.tool = Some(tool.clone()).filter(|tool| !tool.is_empty());
    }
    // A timeline that isn't right is refused, as the box refuses it.
    for (field, value) in super::tools::in_the_file(&asked.fields)?.0 {
        // One that wasn't right stayed as it was written (`as_kept`).
        if field == "tracks" { draft.fields.remove("timeline"); }
        match value.is_null() {
            true => drop(draft.fields.remove(&field)),
            false => drop(draft.fields.insert(field, value)),
        }
    }
    let mut beside = None;
    if let Some(typed) = &asked.typed {
        beside = type_in(folder, held, &mut draft, typed, then)?;
    }
    folder.edit(|written| {
        let held = written.get_mut(name)?;
        put_in(held, &draft);
        if let Some(beside) = beside { put_beside(held, beside); }
        Ok(())
    })
}

/// Words typed on an older project merge with what's been written in this draft since, by character, as the open one's do (`assets::patched`): typed on
/// the fields `then`, or else on the draft's own of then. The draft as it was, if it was written anew meanwhile and so was this.
fn type_in(folder: &Folder, held: &Boxed, draft: &mut Draft, typed: &Typed, then: Option<&Value>) -> Result<Option<Draft>, Error> {
    let document = folder.document()?.ok_or_else(|| Error::new(Kind::Validation, "project_crdt", "This project's document is missing."))?;
    let at = [DRAFTS, KEPT, draft.id.as_str(), "fields"];
    let mut beside = None;
    for (path, splices) in &typed.fields {
        let to = typed.to.get(path).map(String::as_str);
        if let Some(then) = then {
            let steps = split_field_path(path);
            let was = steps.iter().try_fold(then, |at, step| step_in(at, step)).and_then(Value::as_str).unwrap_or_default();
            let mut fields = Value::Object(std::mem::take(&mut draft.fields));
            let now = steps.iter().try_fold(&fields, |at, step| step_in(at, step)).and_then(Value::as_str).unwrap_or_default().to_owned();
            if to != Some(now.as_str()) {
                let mine = super::crdt::spliced(was, splices);
                let words = match merged(was, &mine, &now) {
                    Merged::One => mine,
                    Merged::Other => now,
                    Merged::Letters => super::crdt::merged_words(was, &now, splices)?,
                    Merged::Two { .. } => {
                        beside.get_or_insert_with(|| Draft { fields: fields.as_object().cloned().unwrap_or_default(), ..draft.clone() });
                        mine
                    }
                };
                let leaf = match steps[..] {
                    [field] => Some(&mut fields[field]),
                    _ => steps.iter().try_fold(&mut fields, |at, step| match at {
                        Value::Array(items) => items.get_mut(step.parse::<usize>().ok()?),
                        at => at.get_mut(*step),
                    }),
                };
                *leaf.ok_or_else(|| moved(held, path))? = words.into();
            }
            if let Value::Object(fields) = fields { draft.fields = fields; }
            continue;
        }
        let Some(super::crdt::Typed { place, words, lost, .. }) = document.typed(&held.id, &format!("{}.{path}", at.join(".")), &typed.heads, splices, to)? else { continue };
        lost.into_iter().try_for_each(|lost| folder.keep_beside(lost))?;
        let mut leaf = None;
        if let Some((field, rest)) = place[at.len()..].split_first() {
            leaf = rest.iter().try_fold(draft.fields.entry(field.clone()).or_insert(Value::Null), |at, step| match at {
                Value::Array(items) => items.get_mut(step.parse::<usize>().ok()?),
                Value::Object(map) => map.get_mut(step),
                _ => None,
            });
        }
        let Some(leaf) = leaf else {
            return Err(moved(held, path));
        };
        *leaf = Value::String(words);
    }
    Ok(beside)
}

fn step_in<'a>(at: &'a Value, step: &str) -> Option<&'a Value> {
    match at {
        Value::Array(items) => items.get(step.parse::<usize>().ok()?),
        at => at.get(step),
    }
}

fn moved(held: &Boxed, path: &str) -> Error {
    Error::new(Kind::Conflict, "words_moved", format!("{} no longer has {path}.", held.name)).remedy("Reload the box and try again.")
}

/// `DELETE /v1/projects/{id}/assets/{name}/drafts/{draft}`: gone, or never there.
pub(super) async fn delete(State(api): State<Arc<Api>>, Path((id, name, draft)): Path<(String, String, String)>) -> Result<Json<Drafts>, Refusal> {
    let _view = api.projects.store(&api, &id).await.map_err(Refusal)?;
    let project = api.projects.get(&api, &id)?;
    project.require_view().map_err(Refusal)?;
    let slot = act(&project, &name, |written, _| {
        let held = written.get_mut(&name)?;
        changed(held, |_, drafts| drop(drafts.remove(&draft)));
        Ok(slot(held, Some(&draft)))
    }).map_err(Refusal)?;
    api.enhancer.cancel_box(&project.id, &slot);
    Ok(Json(told(&project, &name).map_err(Refusal)?))
}

/// The drafts that an earlier Cozy kept beside the project, on this computer alone, go into their boxes, and what kept them goes. Those of a box that's
/// deleted go with it.
pub(super) fn move_in(folder: &Folder) -> Result<(), Error> {
    let unavailable = |_| Error::new(Kind::Unavailable, "project_drafts", "Cozy couldn't read or save this project's drafts.");
    let Some((rows, unread)) = folder.journal_read(|conn| beside(conn)).map_err(unavailable)? else { return Ok(()) };
    if !rows.is_empty() {
        // Nobody's edit, though the project can be opened by a request that makes one: an Undo would take them out.
        super::history::unnoted(|| folder.act(|| folder.edit(|written| {
            for held in &mut written.boxes {
                let id = key_of(&held.id, &held.name);
                for (.., draft) in rows.iter().filter(|(of, ..)| *of == id) {
                    if kept(held).is_some_and(|kept| kept.contains_key(&draft.id)) {
                        continue;
                    }
                    put_in(held, draft);
                    if draft.active {
                        changed(held, |open, _| *open = Some(draft.id.clone()));
                    }
                }
            }
            Ok(())
        })))?;
    }
    folder.journal_write(|tx| {
        if unread == 0 {
            return tx.execute_batch("DROP TABLE project_drafts").map_err(Into::into);
        }
        // What this Cozy can't read stays.
        for (of, id, _) in &rows {
            tx.execute("DELETE FROM project_drafts WHERE box = ?1 AND id = ?2", params![of, id])?;
        }
        Ok(())
    }).map_err(unavailable)
}

/// Each draft that's kept beside the project, with its box and the id it has there, and how many can't be read. None: nothing keeps any there.
#[allow(clippy::type_complexity)]
fn beside(conn: &Connection) -> store::Result<Option<(Vec<(String, String, Draft)>, usize)>> {
    let there = conn.query_row("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1", params!["project_drafts"], |_| Ok(())).optional()?;
    if there.is_none() {
        return Ok(None);
    }
    let mut statement = conn.prepare("SELECT box, id, number, at_ms, active, record FROM project_drafts")?;
    let mut read = statement.query([])?;
    let (mut found, mut unread) = (vec![], 0);
    while let Some(row) = read.next()? {
        let id: String = row.get(1)?;
        let Ok((tool, mut fields)) = serde_json::from_str::<(Option<String>, Map<String, Value>)>(&row.get::<_, String>(5)?) else {
            tracing::warn!(draft = %id, "a box's draft can't be read, so it's left where it is");
            unread += 1;
            continue;
        };
        super::video_timeline::upgrade_fields_map(&mut fields);
        let own = if is_id(&id) { id.clone() } else { new_id() };
        found.push((row.get(0)?, id, Draft { id: own, number: row.get(2)?, at_ms: row.get(3)?, active: row.get(4)?, from: None, made: None, tool, fields }));
    }
    Ok(Some((found, unread)))
}

#[cfg(test)]
#[path = "draft_takes_tests.rs"]
mod tests;
