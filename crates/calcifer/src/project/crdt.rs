//! The canonical logical project document. SQLite only commits its Automerge snapshot/change bytes
//! atomically with local execution bookkeeping and disposable query projections. Media stays outside.
use std::{
    cell::OnceCell,
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::{Arc, OnceLock},
};

use api::{builtins, calcifer::tool::{FieldType, ToolField}, error::{Error, Kind}};
use automerge::{
    ActorId, AutoCommit, ChangeHash, ObjId, ObjType, PatchAction, Prop, ROOT, ReadDoc, ScalarValue, Value as AmValue, ValueRef, transaction::Transactable,
};
use serde::{Deserialize as _, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use crate::packages_store::PackagesStore;
use super::{
    character::{from_the_document, in_the_document, listed, paired, unpaired},
    db::{CardRow, DirectorTurnRow, OpRow, Stored},
    edits::{Merged, alone, edits, merged},
    folder::{self, Asset, File, Lock, TOMBSTONE, Version},
    format::{self, SELECTED_VERSION, SELECTED_VERSION_ID},
    graph::{mention, mention_moved, mentions_in, name_key, strip_role},
    written::{Boxed, Written, rename_field_mentions},
};

#[path = "two_drafts.rs"]
mod two_drafts;
#[path = "two_texts.rs"]
mod two_texts;
#[path = "two_tools.rs"]
mod two_tools;
pub(super) use two_texts::{Lost, with_lost};

pub(super) const FORMAT: i64 = 1;

#[derive(Clone, Debug)]
pub(super) struct Document {
    pub(super) doc: AutoCommit,
    projection: Arc<Projection>,
    beside: Arc<OnceLock<Vec<Beside>>>,
    /// Where it stands: what a typed edit was made on (`typed`).
    heads: Arc<Vec<ChangeHash>>,
    /// The installed packages, whose tools say which of their fields are prose; none where only Cozy's own are known.
    pub(super) packages: Option<Arc<PackagesStore>>,
    /// How much was added to it since it was written whole, as it was read from its file; 0 once an edit had the chance to (`db::commit`).
    pub(super) added: i64,
}

/// A single value that a merge took, and what the others were: where, what stands, and those that say something else.
#[derive(Clone, Debug)]
struct Beside {
    path: String,
    stands: String,
    others: BTreeSet<String>,
}

/// What typed words come to: where they are now, what's there then, and the text they took the place of.
#[derive(Debug, PartialEq)]
pub(super) struct Typed {
    pub place: Vec<String>,
    pub words: String,
    /// It's another text than what's there by now.
    pub another: bool,
    /// The texts to keep beside it.
    pub lost: Vec<Lost>,
}

/// One splice of a box's words, in Unicode code points: `delete` of them at `at`, then `insert`.
pub(super) type Splice = api::calcifer::project::Splice;

// The selected native view shares unchanged roots and records across a write.
// Only the native document is persisted.
type Projection = BTreeMap<String, Group>;
type Records = BTreeMap<String, Arc<Value>>;

#[derive(Clone, Debug, PartialEq)]
enum Group {
    Value(Arc<Value>),
    Records(Arc<Records>),
}

fn record_namespace(key: &str) -> bool {
    matches!(key, "boxes" | "assets" | "files" | "canvas" | "history" | "runs" | "director_chat")
}

impl Group {
    fn from_value(key: &str, value: Value) -> Self {
        match value {
            Value::Object(rows) if record_namespace(key) => {
                Self::Records(Arc::new(rows.into_iter().map(|(id, row)| (id, Arc::new(row))).collect()))
            }
            value => Self::Value(Arc::new(value)),
        }
    }
}

fn root_value<'a>(projection: &'a Projection, key: &str) -> Option<&'a Value> {
    match projection.get(key) {
        Some(Group::Value(value)) => Some(value),
        _ => None,
    }
}

fn root_records<'a>(projection: &'a Projection, key: &str) -> Option<&'a Records> {
    match projection.get(key) {
        Some(Group::Records(records)) => Some(records),
        _ => None,
    }
}

fn record_entries<'a>(projection: &'a Projection, key: &str) -> impl Iterator<Item = (&'a String, &'a Value)> {
    root_records(projection, key).into_iter().flatten().map(|(id, row)| (id, row.as_ref()))
}

fn set_value(projection: &mut Projection, key: &str, value: Value) {
    if root_value(projection, key) != Some(&value) {
        projection.insert(key.to_owned(), Group::Value(Arc::new(value)));
    }
}

fn records_mut<'a>(projection: &'a mut Projection, key: &str) -> &'a mut Records {
    let group = projection.entry(key.to_owned()).or_insert_with(|| Group::Records(Arc::default()));
    if !matches!(group, Group::Records(_)) {
        *group = Group::Records(Arc::default());
    }
    let Group::Records(records) = group else { unreachable!("record namespace") };
    Arc::make_mut(records)
}

fn invalid(detail: impl std::fmt::Display) -> Error {
    Error::new(Kind::Validation, "project_crdt", detail.to_string())
}

/// Every loaded local replica begins a fresh writer session. Existing actors and causal history
/// stay in the document, but a copied/restored snapshot can never resume an old actor's counters.
fn actor(_at: &Path) -> ActorId {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).expect("the OS has randomness");
    ActorId::from(bytes.as_slice())
}

/// Materialize native winners and inspect conflicts in the same sequential walk. Only
/// conflicting properties need get_all; their alternative objects are still all inspected.
fn materialize(doc: &AutoCommit, object: &ObjId, value: AmValue<'_>, path: &str, mut found: Option<&mut Vec<Beside>>) -> Result<Value, Error> {
    match value {
        AmValue::Object(ObjType::Map | ObjType::Table) => {
            read_map(doc, object, path, found, |_, child, value, at, nested| {
                materialize(doc, child, value, at, nested)
            }).map(Value::Object)
        }
        AmValue::Object(ObjType::List) => doc.list_range(object, ..).map(|item| {
            let child = (item.conflict || matches!(item.value, ValueRef::Object(_))).then(|| item.id());
            if item.conflict && let Some(found) = found.as_deref_mut() {
                conflict_at(doc, object, Prop::Seq(item.index), path, child.as_ref(), true, found);
            }
            let at = child.as_ref().map(|_| beneath(path, &item.index.to_string())).unwrap_or_default();
            let nested = if item.conflict { None } else { found.as_deref_mut() };
            materialize(doc, child.as_ref().unwrap_or(object), item.value.into_value(), &at, nested)
        }).collect::<Result<Vec<_>, Error>>().map(Value::Array),
        AmValue::Object(ObjType::Text) => doc.text(object).map(Value::String).map_err(invalid),
        AmValue::Scalar(value) => serde_json::to_value(value).map_err(invalid),
    }
}

/// `materialize`, as it stood at `heads`.
fn said_at(doc: &AutoCommit, object: &ObjId, value: AmValue<'_>, heads: &[ChangeHash]) -> Result<Value, Error> {
    match value {
        AmValue::Object(ObjType::Map | ObjType::Table) => doc.map_range_at(object, .., heads)
            .map(|item| Ok((item.key.to_string(), said_at(doc, &item.id(), item.value.into_value(), heads)?))).collect::<Result<_, Error>>().map(Value::Object),
        AmValue::Object(ObjType::List) => doc.list_range_at(object, .., heads).map(|item| said_at(doc, &item.id(), item.value.into_value(), heads)).collect::<Result<_, Error>>().map(Value::Array),
        AmValue::Object(ObjType::Text) => doc.text_at(object, heads).map(Value::String).map_err(invalid),
        AmValue::Scalar(value) => serde_json::to_value(value).map_err(invalid),
    }
}

/// Visit selected map values in native order and inspect every retained alternative.
fn read_map<T, M: FromIterator<(String, T)>>(
    doc: &AutoCommit,
    object: &ObjId,
    path: &str,
    mut found: Option<&mut Vec<Beside>>,
    mut read: impl FnMut(&str, &ObjId, AmValue<'_>, &str, Option<&mut Vec<Beside>>) -> Result<T, Error>,
) -> Result<M, Error> {
    doc.map_range(object, ..).map(|item| {
        let child = (item.conflict || matches!(item.value, ValueRef::Object(_))).then(|| item.id());
        let key = item.key.into_owned();
        if item.conflict && let Some(found) = found.as_deref_mut() {
            conflict_at(doc, object, Prop::Map(key.clone()), path, child.as_ref(), true, found);
        }
        let at = child.as_ref().map(|_| beneath(path, &key)).unwrap_or_default();
        let nested = if item.conflict { None } else { found.as_deref_mut() };
        let value = read(&key, child.as_ref().unwrap_or(object), item.value.into_value(), &at, nested)?;
        Ok((key, value))
    }).collect()
}

fn project(doc: &AutoCommit, found: &mut Vec<Beside>) -> Result<Projection, Error> {
    read_map(doc, &ROOT, "", Some(found), |key, object, value, path, found| {
        if record_namespace(key) && matches!(value, AmValue::Object(ObjType::Map | ObjType::Table)) {
            let rows = read_map(doc, object, path, found, |_, child, value, at, nested| {
                materialize(doc, child, value, at, nested).map(Arc::new)
            })?;
            Ok(Group::Records(Arc::new(rows)))
        } else {
            materialize(doc, object, value, path, found).map(|value| Group::from_value(key, value))
        }
    })
}

fn beneath(path: &str, label: &str) -> String {
    if path.is_empty() { label.to_owned() } else { format!("{path}/{label}") }
}

fn conflicts_under(doc: &AutoCommit, object: &ObjId, path: &str, found: &mut Vec<Beside>) {
    match doc.object_type(object) {
        Ok(ObjType::Map | ObjType::Table) => {
            for item in doc.map_range(object, ..) {
                let child = (item.conflict || matches!(item.value, ValueRef::Object(_))).then(|| item.id());
                if item.conflict || child.is_some() {
                    conflict_at(doc, object, Prop::Map(item.key.into_owned()), path, child.as_ref(), item.conflict, found);
                }
            }
        }
        Ok(ObjType::List) => {
            for item in doc.list_range(object, ..) {
                let child = (item.conflict || matches!(item.value, ValueRef::Object(_))).then(|| item.id());
                if item.conflict || child.is_some() {
                    conflict_at(doc, object, Prop::Seq(item.index), path, child.as_ref(), item.conflict, found);
                }
            }
        }
        _ => {}
    }
}

fn conflict_at(doc: &AutoCommit, object: &ObjId, property: Prop, path: &str, child: Option<&ObjId>, conflict: bool, found: &mut Vec<Beside>) {
    let label = match &property { Prop::Map(key) => key.clone(), Prop::Seq(index) => index.to_string() };
    let at = beneath(path, &label);
    if !conflict {
        if let Some(child) = child { conflicts_under(doc, child, &at, found); }
        return;
    }
    let (Ok(values), Ok(Some(stands))) = (doc.get_all(object, property.clone()), doc.get(object, property)) else { return };
    let said = |(value, child): &(AmValue<'_>, ObjId)| match materialize(doc, child, value.clone(), "", None) {
        Ok(Value::String(words)) => words,
        Ok(value) => value.to_string(),
        Err(error) => error.message.clone(),
    };
    // A change puts the others of a single value aside. Those of a text, a list or a map stay whatever becomes of it, so they'd be told of for good.
    if matches!(stands.0, AmValue::Scalar(_)) {
        let stands = said(&stands);
        let others = values.iter().map(said).filter(|other| *other != stands).collect();
        found.push(Beside { path: at.clone(), stands, others });
    }
    for (value, child) in values {
        if matches!(value, AmValue::Object(_)) { conflicts_under(doc, &child, &at, found); }
    }
}

fn head_ids(heads: &[ChangeHash]) -> BTreeSet<ChangeHash> {
    heads.iter().copied().collect()
}

pub(super) fn head_set(heads: &str) -> Result<BTreeSet<ChangeHash>, Error> {
    let heads: Vec<String> = serde_json::from_str(heads).map_err(invalid)?;
    heads.into_iter().map(|head| head.parse().map_err(invalid)).collect()
}

fn load_native(bytes: &[u8], heads: &str) -> Result<AutoCommit, Error> {
    // The pinned loader rejects a partial trailing chunk. A complete older prefix is
    // syntactically valid, so also require the transaction's expected native heads.
    let mut doc = AutoCommit::load(bytes).map_err(invalid)?;
    if doc.get_heads().into_iter().collect::<BTreeSet<_>>() != head_set(heads)? {
        return Err(invalid("the native project stream does not match its committed heads"));
    }
    Ok(doc)
}

pub(super) fn identity_bytes(bytes: &[u8], heads: &str) -> Option<(String, String)> {
    let doc = load_native(bytes, heads).ok()?;
    let (_, identity) = doc.get(ROOT, "identity").ok()??;
    let (id, _) = doc.get(&identity, "id").ok()??;
    let name = doc
        .get(&identity, "name")
        .ok()
        .flatten()
        .and_then(|(name, _)| name.as_str().map(str::to_owned))
        .unwrap_or_default();
    Some((id.as_str()?.to_owned(), name))
}

impl Document {
    pub(super) fn load(bytes: &[u8], heads: &str, at: &Path) -> Result<Self, Error> {
        let mut doc = load_native(bytes, heads)?.with_actor(actor(at));
        let heads = Arc::new(doc.get_heads());
        let mut found = Vec::new();
        let projection = project(&doc, &mut found)?;
        if root_value(&projection, "schema").and_then(Value::as_u64) != Some(FORMAT as u64) {
            return Err(invalid(
                "unsupported logical project schema; update cozy before opening this project",
            ));
        }
        Ok(Self {
            doc,
            projection: Arc::new(projection),
            beside: Arc::new(OnceLock::from(found)),
            heads,
            packages: None,
            added: 0,
        })
    }

    pub(super) fn new(at: &Path) -> Self {
        Self {
            doc: AutoCommit::new().with_actor(actor(at)),
            projection: Arc::default(),
            beside: Arc::new(OnceLock::new()),
            heads: Arc::default(),
            packages: None,
            added: 0,
        }
    }

    /// Wraps a decoded/reconstructed [`AutoCommit`] document as a validated local replica.
    pub(super) fn from_automerge(doc: AutoCommit, at: &Path) -> Result<Self, Error> {
        let mut doc = doc.with_actor(actor(at));
        let heads = Arc::new(doc.get_heads());
        let mut found = Vec::new();
        let projection = project(&doc, &mut found)?;
        if root_value(&projection, "schema").and_then(Value::as_u64) != Some(FORMAT as u64) {
            return Err(invalid(
                "unsupported logical project schema; update cozy before opening this project",
            ));
        }
        Ok(Self {
            doc,
            projection: Arc::new(projection),
            beside: Arc::new(OnceLock::from(found)),
            heads,
            packages: None,
            added: 0,
        })
    }

    /// Merges raw Automerge snapshot/delta chunks into this document via [`AutoCommit::load_incremental`].
    /// Returns `true` if the document's heads moved.
    pub(super) fn merge_incremental(&mut self, chunks: &[Vec<u8>]) -> Result<bool, Error> {
        let before: BTreeSet<ChangeHash> = self.doc.get_heads().into_iter().collect();
        for chunk in chunks {
            if !chunk.is_empty() {
                self.doc.load_incremental(chunk).map_err(invalid)?;
            }
        }
        let after: BTreeSet<ChangeHash> = self.doc.get_heads().into_iter().collect();
        if after == before {
            return Ok(false);
        }
        self.read_again()?;
        Ok(true)
    }

    fn read_again(&mut self) -> Result<(), Error> {
        let mut found = Vec::new();
        let projection = project(&self.doc, &mut found)?;
        if root_value(&projection, "schema").and_then(Value::as_u64) != Some(FORMAT as u64) {
            return Err(invalid(
                "unsupported logical project schema; update cozy before opening this project",
            ));
        }
        self.heads = Arc::new(self.doc.get_heads());
        self.projection = Arc::new(projection);
        self.beside = Arc::new(OnceLock::from(found));
        Ok(())
    }

    /// Each box's name, by its id.
    pub(super) fn names(&self) -> Names {
        names_in(&self.projection)
    }

    /// Boxes two computers gave one name parted, and what names a box still the box's it was written for. Of the boxes with one name, that of the
    /// lowest id keeps it, and each other takes a free one (`one_2`). What a name meant is read off the project as each computer had it, `sides`
    /// being the heads their changes merged from, so every computer that merges them makes the same of it. What each box parted here was called; none, if nothing changed.
    pub(super) fn settle_names(&mut self, sides: &[ChangeHash]) -> Result<Option<Names>, Error> {
        let mut names = self.names();
        // As the project's reader compares them.
        let read = |name: &str| name_key(&format::read_as(name));
        // Gone ones count, so that one brought back finds its name.
        let mut taken: BTreeSet<String> = ["boxes", "assets"].into_iter()
            .flat_map(|key| record_entries(&self.projection, key)).map(|(_, row)| read(&text(row, "name"))).collect();
        let (mut held, mut parted) = (BTreeSet::new(), Names::new());
        for (id, name) in &mut names {
            if !held.insert(read(name)) {
                let is = format::free_of(|name| taken.contains(&read(name)), &Lock::default(), &format::read_as(name));
                taken.insert(read(&is));
                parted.insert(id.clone(), std::mem::replace(name, is));
            }
        }
        if parted.is_empty() && !self.named_apart(&names, sides)? {
            return Ok(None);
        }
        let mut sides = sides.to_vec();
        sides.sort_unstable();
        let sides = sides.iter().map(|head| Side::of(&self.doc.fork_at(&[*head]).map_err(invalid)?, &names)).collect::<Result<Vec<_>, _>>()?;
        let next = settled(&self.projection, &sides, &names);
        if next == *self.projection {
            return Ok(None);
        }
        self.write_alike(next)?;
        Ok(Some(parted))
    }

    /// Puts a space between words that ran together in a merge of `sides` (`joined`), and only that: a letter put in anew would lose its place
    /// to what others write beside it. After `settle_names`, which knows two names of one box that ran together. Whether there were any.
    fn part_words(&mut self, sides: &[ChangeHash]) -> Result<bool, Error> {
        let Some((_, boxes)) = self.doc.get(ROOT, "boxes").map_err(invalid)?.filter(|_| sides.len() > 1) else { return Ok(false) };
        let sides: Vec<_> = sides.iter().map(|side| vec![*side]).collect();
        let found = joined(&mut self.doc, &boxes, &sides)?;
        if found.is_empty() {
            return Ok(false);
        }
        let leaves: String = found.iter().map(|(text, at)| format!("{text} {at} ")).collect();
        self.alike(&leaves, |held| {
            for (text, at) in found.iter().rev() {
                held.doc.splice_text(text, *at, 0, " ").map_err(invalid)?;
            }
            held.doc.commit();
            held.read_again()
        })?;
        Ok(true)
    }

    /// Whether any of `sides` has a box's name from another edit than the rest.
    fn named_apart(&self, names: &Names, sides: &[ChangeHash]) -> Result<bool, Error> {
        let Some((_, boxes)) = self.doc.get(ROOT, "boxes").map_err(invalid)? else { return Ok(false) };
        for id in names.keys().filter(|_| sides.len() > 1) {
            let Some((_, row)) = self.doc.get(&boxes, id.as_str()).map_err(invalid)? else { continue };
            let mut first = None;
            for side in sides {
                let Some((_, by)) = self.doc.get_at(&row, "name", std::slice::from_ref(side)).map_err(invalid)? else { continue };
                if *first.get_or_insert_with(|| by.clone()) != by {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// `next`, which follows from the document alone (`alike`).
    fn write_alike(&mut self, next: Projection) -> Result<(), Error> {
        let mut leaves = String::new();
        for key in next.keys() {
            root_value(&next, key).into_iter().for_each(|value| leaves.push_str(&value.to_string()));
            record_entries(&next, key).for_each(|(id, row)| leaves.push_str(&format!("{id}{row}")));
        }
        self.alike(&leaves, |held| held.update_projection(next))
    }

    /// Writes what follows from the document alone. Computers that merge the same changes at once each write it, as one and the same change, which
    /// the document holds once: as two, each would put its `_2` into the same words. So its writer is named by the build, where it starts from
    /// and what it `leaves`.
    fn alike(&mut self, leaves: &str, write: impl FnOnce(&mut Self) -> Result<(), Error>) -> Result<(), Error> {
        let mut writer = Sha256::new_with_prefix(api::commit());
        let mut heads = self.doc.get_heads();
        heads.sort_unstable();
        heads.iter().for_each(|head| writer.update(head));
        writer.update(leaves);
        let own = self.doc.get_actor().clone();
        self.doc.set_actor(ActorId::from(writer.finalize().as_slice()));
        write(self)?;
        self.doc.set_actor(own);
        Ok(())
    }

    /// Whether this document already contains the canonical `ROOT["assets"]` CRDT namespace.
    pub(super) fn has_assets_namespace(&self) -> bool {
        self.projection.contains_key("assets")
    }

    /// Projects canonical take/discard/purge metadata from `ROOT["assets"]` into `Lock.assets`,
    /// overlaying host-local fields (`tried`, `failed`, `Version.run`, and local-only remnants)
    /// from `local_assets`.
    pub(super) fn project_assets(
        &self,
        local_assets: &BTreeMap<String, Asset>,
    ) -> Result<BTreeMap<String, Asset>, Error> {
        project_assets_from_doc(&self.doc, &self.projection, local_assets)
    }

    /// Imports legacy SQLite `lock_assets` snapshots (from a pre-`ROOT["assets"]` local DB or
    /// legacy v1 sync envelopes) into `ROOT["assets"]` in a single Automerge commit.
    ///
    /// When `only_missing` is `true`, only asset/version IDs absent from `ROOT["assets"]` are
    /// added (preserving canonical CRDT state already present in `self`).
    pub(super) fn import_legacy_assets(
        &mut self,
        sources: &[&BTreeMap<String, Asset>],
        files: &BTreeMap<String, File>,
        only_missing: bool,
    ) -> Result<bool, Error> {
        let mut next = (*self.projection).clone();
        let boxes_by_name: BTreeMap<String, String> = record_entries(&next, "boxes")
            .filter(|(_, row)| present(row))
            .map(|(id, row)| (name_key(&text(row, "name")), id.clone()))
            .collect();
        let assets = records_mut(&mut next, "assets");
        let mut changed = !self.projection.contains_key("assets");

        for source in sources {
            for (key, asset) in *source {
                if !has_canonical_content(asset) {
                    continue;
                }
                let is_tombstone = key.contains(TOMBSTONE) || asset.deleted_ms.is_some();
                let asset_id = if !asset.id.is_empty() {
                    asset.id.clone()
                } else if !is_tombstone {
                    boxes_by_name
                        .get(&name_key(&asset.name))
                        .or_else(|| boxes_by_name.get(key))
                        .cloned()
                        .unwrap_or_else(super::new_key)
                } else {
                    super::new_key()
                };

                let existing_row = assets.get(&asset_id).map(|v| (**v).clone());
                let mut row_map = existing_row
                    .as_ref()
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                let existing_versions = row_map
                    .get("versions")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();

                if !only_missing || existing_row.is_none() {
                    row_map.insert("present".into(), Value::Bool(true));
                    if !asset.name.is_empty() || !row_map.contains_key("name") {
                        row_map.insert("name".into(), Value::String(asset.name.clone()));
                    }
                    if !asset.kind.is_empty() || !row_map.contains_key("kind") {
                        row_map.insert("kind".into(), Value::String(asset.kind.clone()));
                    }
                    row_map.insert("deleted_ms".into(), json!(asset.deleted_ms));
                    row_map.insert("held".into(), json!(asset.held));
                    put_media(&mut row_map, asset);
                    if key.contains(TOMBSTONE) && asset.deleted_ms.is_none() {
                        row_map.insert("tombstone".into(), Value::Bool(true));
                    } else {
                        row_map.remove("tombstone");
                    }
                }

                let mut versions_map = existing_versions;
                for (version, is_discarded) in asset
                    .versions
                    .iter()
                    .chain(&asset.films)
                    .map(|v| (v, false))
                    .chain(asset.discarded.iter().map(|v| (v, true)))
                {
                    let vid = if !version.id.is_empty() {
                        version.id.clone()
                    } else {
                        super::new_key()
                    };
                    if only_missing && versions_map.contains_key(&vid) {
                        continue;
                    }
                    let existing_v = versions_map.get(&vid);
                    let claimed = version.original_number.unwrap_or(version.number).max(1);
                    let original_number = existing_v
                        .and_then(|v| v.get("original_number").and_then(Value::as_u64))
                        .map(|n| (n as u32).max(1).min(claimed))
                        .unwrap_or(claimed);
                    let full_text = asset.text_of(version.number).map(str::to_owned);
                    let vdoc = version_doc_value(
                        version,
                        &vid,
                        original_number,
                        is_discarded,
                        false,
                        full_text,
                        files,
                        existing_v,
                    );
                    if existing_v != Some(&vdoc) {
                        versions_map.insert(vid, vdoc);
                        changed = true;
                    }
                }
                row_map.insert("versions".into(), Value::Object(versions_map));
                let new_row = Value::Object(row_map);
                if existing_row.as_ref() != Some(&new_row) {
                    assets.insert(asset_id, Arc::new(new_row));
                    changed = true;
                }
            }
        }

        if changed {
            self.update_projection(next)?;
        }
        Ok(changed)
    }

    /// Coalesces container-level Automerge map conflicts under `ROOT["assets"]` (which can arise
    /// if two offline peers concurrently add the very first take to a take-less box or
    /// concurrently migrate a legacy pre-`ROOT["assets"]` database) without losing any takes.
    pub(super) fn coalesce_asset_conflicts(&mut self) -> Result<bool, Error> {
        if !has_asset_container_conflict(&self.doc) {
            return Ok(false);
        }
        let merged_records = merged_asset_records_from_doc(&self.doc)?;
        let mut next = (*self.projection).clone();
        next.insert("assets".into(), Group::Records(Arc::new(merged_records)));
        self.write_alike(next)?;
        Ok(true)
    }

    /// A selected take is also pinned by immutable version ID and content hash. If merging
    /// offline histories moved its display number, persist the corrected selection in the
    /// document too.
    pub(super) fn reconcile_take_pins(&mut self, lock: &mut super::folder::Lock) -> Result<bool, Error> {
        let mut next = (*self.projection).clone();
        let boxes = records_mut(&mut next, "boxes");
        let mut changed = false;
        // When the document does not yet hold `ROOT["assets"]`, normalize non-tombstone
        // asset display keys safely (never re-keying tombstones onto live box keys).
        if !self.projection.contains_key("assets") {
            let mut tombstones = Vec::new();
            let mut present_assets = Vec::new();
            let mut other_assets = Vec::new();
            for (key, mut asset) in std::mem::take(&mut lock.assets) {
                if key.contains(TOMBSTONE) {
                    tombstones.push((key, asset));
                } else if let Some(row) = boxes.get(&asset.id).filter(|row| present(row)) {
                    let name = text(row, "name");
                    if !name.is_empty() {
                        asset.name = name;
                    }
                    let desired = name_key(&asset.name);
                    let preferred = if desired.is_empty() {
                        super::db::base_display_key(&key, &asset.id).to_owned()
                    } else {
                        desired
                    };
                    present_assets.push((preferred, asset));
                } else {
                    let preferred = super::db::base_display_key(&key, &asset.id).to_owned();
                    other_assets.push((preferred, asset));
                }
            }
            present_assets.sort_by(|(_, a), (_, b)| a.id.cmp(&b.id));
            other_assets.sort_by(|(_, a), (_, b)| a.id.cmp(&b.id));
            for (key, asset) in tombstones {
                super::db::insert_asset_entry(&mut lock.assets, key, asset);
            }
            for (key, asset) in present_assets {
                super::db::insert_asset_entry(&mut lock.assets, key, asset);
            }
            for (key, asset) in other_assets {
                super::db::insert_asset_entry(&mut lock.assets, key, asset);
            }
        }
        for (key, asset) in &lock.assets {
            if key.contains(TOMBSTONE) {
                continue;
            }
            let Some(row) = boxes.get_mut(&asset.id).filter(|row| present(row)) else { continue };
            let fields = &row["fields"];
            if let Some(selected_id) = fields[SELECTED_VERSION_ID].as_str().filter(|id| !id.is_empty()) {
                if let Some(take) = asset.on_record().find(|v| v.id == selected_id)
                    && fields[SELECTED_VERSION].as_u64() != Some(u64::from(take.number))
                {
                    Arc::make_mut(row)["fields"][SELECTED_VERSION] = json!(take.number);
                    changed = true;
                }
                continue;
            }
            let Some(number) = fields[SELECTED_VERSION].as_u64() else { continue };
            let Some(pin) = fields["approved"].as_str().filter(|p| !p.is_empty()) else { continue };
            let matching: Vec<_> = asset.own_takes()
                .filter(|v| v.main().is_some_and(|sha| folder::hex_of(sha).starts_with(pin)))
                .collect();
            let Some(take) = matching.first() else { continue };
            if matching.iter().any(|other| u64::from(other.number) == number) { continue; }
            if matching.len() > 1 {
                return Err(Error::conflict("vault_take_pin", "Several synced takes match a moved approval. Select the intended take before syncing."));
            }
            let row_mut = Arc::make_mut(row);
            row_mut["fields"][SELECTED_VERSION] = json!(take.number);
            if !take.id.is_empty() {
                row_mut["fields"][SELECTED_VERSION_ID] = json!(take.id);
                if let Some(order) = row_mut.get_mut("field_order").and_then(Value::as_array_mut)
                    && !order.iter().any(|k| k.as_str() == Some(SELECTED_VERSION_ID))
                {
                    order.push(json!(SELECTED_VERSION_ID));
                }
            }
            changed = true;
        }
        if changed { self.update_projection(next)?; }
        Ok(changed)
    }

    /// Whether it has each change `other` has.
    pub(super) fn has_all_of(&mut self, other: &Self) -> bool { other.heads.iter().all(|head| self.doc.get_change_by_hash(head).is_some()) }

    /// Total number of Automerge changes in this document's causal history.
    pub(super) fn change_count(&mut self) -> u64 {
        self.doc.get_changes_meta(&[]).len() as u64
    }

    /// The complete initial state of a freshly created or migrated document.
    pub(super) fn initialize(&mut self, value: Value) -> Result<(), Error> {
        let Value::Object(fields) = value else {
            return Err(invalid("logical project root is not a map"));
        };
        self.update_projection(fields.into_iter().map(|(key, value)| {
            let group = Group::from_value(&key, value);
            (key, group)
        }).collect())
    }

    pub(super) fn update_stored(&mut self, before: &Stored, after: &Stored, ops: &[OpRow]) -> Result<(), Error> {
        let projection = changed_projection(before, after, ops, &self.projection, self.identity());
        self.update_projection(projection)
    }

    /// `rows` into the document as they stand here: a Cozy before cl-1873 had two rows of one box, and wrote the emptied one over what the box has. That one
    /// gave the box's numbers anew, so where a take here has the number of one gone for good, the gone one gets another: `<box.1>` stays what it is. And
    /// each take gets its own time, if that's before the save that wrote it as gone.
    pub(super) fn mend_rows(&mut self, rows: &BTreeMap<String, Asset>, files: &BTreeMap<String, File>) -> Result<(), Error> {
        // From before it had any: all of its rows go in as they stand.
        if !self.has_assets_namespace() {
            return Ok(());
        }
        let mut next = (*self.projection).clone();
        let assets = records_mut(&mut next, "assets");
        for (key, held) in rows {
            let has = |number: u64| held.on_record().any(|take| u64::from(take.number) == number);
            let mut was = assets.get(&held.id).map(|row| (**row).clone());
            if let Some(versions) = was.as_mut().and_then(|row| row.get_mut("versions")?.as_object_mut()) {
                let number = |version: &Value| version["original_number"].as_u64().unwrap_or(0);
                let mut last = versions.values().map(number).max().unwrap_or(0).max(held.last_number().into());
                for (id, version) in versions.iter_mut() {
                    match held.on_record().find(|take| take.id == *id) {
                        Some(take) => version["created_at_ms"] = json!(version["created_at_ms"].as_i64().into_iter().chain(take.created_at_ms).min()),
                        None if has(number(version)) => {
                            last += 1;
                            version["original_number"] = json!(last);
                        }
                        _ => {}
                    }
                }
            }
            let row = asset_doc_value(key, held, files, was.as_ref());
            assets.insert(held.id.clone(), Arc::new(row));
        }
        self.update_projection(next)
    }

    /// Mirror node-scoped Director Chat turns under `ROOT["director_chat"][box_id]` (`cl-1846`).
    pub(super) fn update_director_turns(
        &mut self,
        upserts: &[DirectorTurnRow],
        gone_boxes: &[String],
        gone_ids: &[(String, String)],
    ) -> Result<(), Error> {
        let mut next = (*self.projection).clone();
        let threads = records_mut(&mut next, "director_chat");
        for box_id in gone_boxes {
            if let Some(entry) = threads.get_mut(box_id) {
                let row = Arc::make_mut(entry);
                row["present"] = Value::Bool(false);
                row["turns"] = json!({});
            }
        }
        for (box_id, turn_id) in gone_ids {
            if let Some(entry) = threads.get_mut(box_id)
                && let Some(turns) = Arc::make_mut(entry).get_mut("turns").and_then(Value::as_object_mut)
                && let Some(turn_val) = turns.get_mut(turn_id)
            {
                turn_val["present"] = Value::Bool(false);
            }
        }
        for turn in upserts {
            let entry = threads
                .entry(turn.box_id.clone())
                .or_insert_with(|| Arc::new(json!({ "present": true, "turns": {} })));
            let obj = Arc::make_mut(entry);
            obj["present"] = Value::Bool(true);
            if !obj.get("turns").is_some_and(Value::is_object) {
                obj["turns"] = json!({});
            }
            if let Some(turns) = obj.get_mut("turns").and_then(Value::as_object_mut) {
                turns.insert(
                    turn.turn_id.clone(),
                    json!({
                        "present": true,
                        "ord": turn.ord,
                        "after_id": turn.after_id,
                        "record": turn.record,
                    }),
                );
            }
        }
        self.update_projection(next)
    }

    /// Project all live Director Chat turns from `ROOT["director_chat"]`, ordered by `(box_id, ord, turn_id)`.
    pub(super) fn director_turns(&self) -> Result<Vec<DirectorTurnRow>, Error> {
        let mut out = Vec::new();
        for (box_id, thread) in record_entries(&self.projection, "director_chat").filter(|(_, row)| present(row)) {
            let Some(turns) = thread.get("turns").and_then(Value::as_object) else { continue };
            for (turn_id, entry) in turns {
                if !present(entry) {
                    continue;
                }
                let Some(record) = entry.get("record").and_then(Value::as_str) else { continue };
                let ord = entry.get("ord").and_then(Value::as_i64).unwrap_or(0);
                let after_id = entry.get("after_id").and_then(Value::as_str).map(str::to_owned);
                out.push(DirectorTurnRow {
                    box_id: box_id.clone(),
                    turn_id: turn_id.clone(),
                    ord,
                    after_id,
                    record: record.to_owned(),
                });
            }
        }
        out.sort_by(|a, b| a.box_id.cmp(&b.box_id).then(a.ord.cmp(&b.ord)).then(a.turn_id.cmp(&b.turn_id)));
        Ok(out)
    }

    fn update_projection(&mut self, projection: Projection) -> Result<(), Error> {
        let known_empty = self.beside.get().is_some_and(Vec::is_empty);
        reconcile_projection(&mut self.doc, &self.projection, &projection, self.packages.as_deref())?;
        self.doc.commit();
        self.heads = Arc::new(self.doc.get_heads());
        self.projection = Arc::new(projection);
        // A local observing mutation cannot introduce concurrency. Imported snapshots seed
        // this cache during materialization; existing alternatives invalidate it on mutation.
        let beside = OnceLock::new();
        if known_empty {
            let _ = beside.set(Vec::new());
        }
        self.beside = Arc::new(beside);
        Ok(())
    }

    /// Whether `other` stands where it does and says the same, alternatives included.
    pub(super) fn says_the_same(&self, other: &Self) -> bool {
        head_ids(&self.heads) == head_ids(&other.heads) && self.projection == other.projection && self.conflicts() == other.conflicts()
    }

    /// Whether it has all that was written up to `heads`.
    pub(super) fn has(&mut self, heads: &[String]) -> bool {
        heads.iter().all(|head| head.parse().is_ok_and(|head| self.doc.get_change_meta_by_hash(&head).is_some()))
    }

    /// Its heads, as a read names them.
    pub(super) fn heads(&self) -> Vec<String> {
        self.heads.iter().map(ToString::to_string).collect()
    }

    /// What the words at `path` of box `id` (a field, or nested words in one: `shots.1.prompt`) say once `splices`, made on them as the
    /// document stood at `heads`, merge with all written since: by character, as Automerge merges text, so two people typing in one
    /// prompt keep both (cl-904). Words that weren't text then, or have been put whole since, merge from what they said then; if they're two
    /// texts by now, as a sync brings another one, what's typed stands, and what stood is kept beside it (cl-1574). With them, where they are now: a row may have moved since,
    /// and words whose row is gone are refused, never dropped. None: they say `to` already.
    pub(super) fn typed(&self, id: &str, path: &str, heads: &[String], splices: &[Splice], to: Option<&str>) -> Result<Option<Typed>, Error> {
        let steps: Vec<String> = split_field_path(path).into_iter().map(str::to_owned).collect();
        let heads = heads.iter().map(|head| head.parse::<ChangeHash>().map_err(invalid)).collect::<Result<Vec<_>, _>>()?;
        // Typed on the project as it stands, as one person typing is: nothing to merge, and nothing copied.
        if heads.iter().collect::<BTreeSet<_>>() == self.heads.iter().collect::<BTreeSet<_>>() {
            let now = self.projected_words(id, &steps);
            if to == Some(now.as_str()) { return Ok(None); }
            let words = spliced(&now, splices);
            return Ok(Some(Typed { place: steps, words, another: false, lost: vec![] }));
        }
        let mut now = self.doc.clone();
        let mut then = now.fork_at(&heads).map_err(|_| {
            Error::new(Kind::Conflict, "project_heads_unknown", "This edit was made on a version of the project Cozy doesn't have.").remedy("Reload the project and try again.")
        })?;
        let place = place_now(&now, &then, id, &steps)
            .ok_or_else(|| Error::new(Kind::Conflict, "words_moved", format!("The row that {path} was in is gone.")).remedy("Copy the words before you reload the box."))?;
        let current = words_of(&now, id, &place)?;
        if to == Some(current.as_str()) { return Ok(None); }
        let said = words_of(&then, id, &steps)?;
        let typed = spliced(&said, splices);
        let text = node_at(&then, id, &steps).filter(|was| matches!(was.0, AmValue::Object(ObjType::Text)) && node_at(&now, id, &place).is_some_and(|held| held.1 == was.1));
        let (words, another) = match (merged(&said, &typed, &current), text) {
            (Merged::One, _) => (typed, false),
            (Merged::Other, _) => (current.clone(), false),
            (_, Some((_, text))) => {
                for splice in splices {
                    splice_in(&mut then, &text, splice)?;
                }
                (together(now, then, &text)?, false)
            }
            (Merged::Letters, None) => (merged_words(&said, &current, splices)?, false),
            // A sync brought another text: what's typed is the newest, and what the person sees.
            (Merged::Two { .. }, None) => (typed, true),
        };
        // As the box will have it, by which the others are told of. Not of the one this was typed on.
        let mut stands = Value::from(words.as_str());
        format::end_trimmed(&mut stands);
        let stands = stands.as_str().unwrap_or_default().to_owned();
        let beside = self.lost_since(id, &place[0], &current, &heads);
        let lost = another.then_some(current).into_iter().chain(beside).filter(|text| *text != said && *text != stands);
        let lost = lost.map(|text| Lost { id: id.to_owned(), field: place[0].clone(), text, stands: stands.clone() }).collect();
        Ok(Some(Typed { place, words, another, lost }))
    }

    /// The fields of box `id` as the document stood at `heads`: what a save made there was made from. None: it stands there still, or has no such
    /// heads or no such box then. Read in place, since a fork writes the whole history again.
    pub(super) fn fields_at(&self, id: &str, heads: &[String]) -> Result<Option<Value>, Error> {
        let Ok(heads) = heads.iter().map(|head| head.parse::<ChangeHash>()).collect::<Result<Vec<_>, _>>() else { return Ok(None) };
        if heads.iter().collect::<BTreeSet<_>>() == self.heads.iter().collect::<BTreeSet<_>>() {
            return Ok(None);
        }
        let mut at = ROOT;
        for step in ["boxes", id, "fields"] {
            let Some((AmValue::Object(ObjType::Map), found)) = self.doc.get_at(&at, step, &heads).map_err(invalid)? else { return Ok(None) };
            at = found;
        }
        let Value::Object(fields) = said_at(&self.doc, &at, AmValue::Object(ObjType::Map), &heads)? else { return Ok(None) };
        Ok(Some(fields.into_iter().map(|(key, value)| (key.clone(), read_field(&key, value))).collect::<Map<_, _>>().into()))
    }

    /// The words at `path` of box `id`, as the projection holds them: "" for none or for what isn't words.
    fn projected_words(&self, id: &str, steps: &[String]) -> String {
        let Some(Group::Records(boxes)) = self.projection.get("boxes") else { return String::new() };
        let found = boxes.get(id).and_then(|held| steps.iter().try_fold(held.get("fields")?, |at, step| match at {
            Value::Array(items) => items.get(step.parse::<usize>().ok()?),
            _ => at.get(step),
        }));
        found.and_then(Value::as_str).unwrap_or_default().to_owned()
    }

    /// What a person is told of the values a merge didn't take, once each: which one stands, and what the others were.
    pub(super) fn conflicts(&self) -> Vec<String> {
        let beside = self.beside.get_or_init(|| {
            let mut found = Vec::new();
            conflicts_under(&self.doc, &ROOT, "", &mut found);
            found
        });
        let mut told = BTreeSet::new();
        let names = self.names();
        let lost = self.lost().into_iter().filter_map(|Lost { id, field, text, .. }| {
            Some(format!("Two texts were written for `{field}` of {} at once. One stands, and the other was: {text} (This goes once it's changed.)", names.get(&id)?))
        });
        beside.iter().filter_map(|held| self.told(held)).chain(lost).chain(self.apart_told(&names)).filter(|said| told.insert(said.clone())).collect()
    }

    /// Only what a person set, and can set again: a box's field or name. Not of a box that is gone.
    fn told(&self, Beside { path, stands, others }: &Beside) -> Option<String> {
        if others.is_empty() {
            return None;
        }
        let was = others.iter().map(String::as_str).collect::<Vec<_>>().join(" and ");
        let name = |id: &str| root_records(&self.projection, "boxes")?.get(id).filter(|held| present(held)).map(|held| text(held, "name"));
        match path.split('/').collect::<Vec<_>>()[..] {
            ["boxes", id, "name"] => Some(format!("More than one computer renamed {} before they synced. Another called it {was}.", name(id)?)),
            // Which draft is open and how one was set: nothing there for a person to do.
            ["boxes", _, "fields", format::DRAFTS, ..] => None,
            ["boxes", id, "fields", field] => Some(format!("More than one computer set `{field}` of {} before they synced. It's {stands} now, and was {was} on another. This goes once it's changed.", name(id)?)),
            ["boxes", id, "fields", field, .., part] => Some(format!("More than one computer set {} of {} before they synced. It's {stands} now, and was {was} on another. This goes once it's changed.", if part.parse::<usize>().is_ok() { format!("`{field}`") } else { format!("`{part}` in `{field}`") }, name(id)?)),
            _ => None,
        }
    }

    /// The files (`sha256:…`) that only what's gone for good had, once `chunks` are merged in: takes, and boxes that named them themselves. A copy's log
    /// and other computers may still name them.
    pub(super) fn purged_files(&self, chunks: &[Vec<u8>]) -> Result<BTreeSet<String>, Error> {
        let mut merged = self.clone();
        merged.merge_incremental(chunks)?;
        merged.purged_among(|_| true)
    }

    /// Those of them that are `asked` for. A project is read with each change, so this looks through it where it stands and copies nothing.
    pub(super) fn purged_among(&self, asked: impl Fn(&String) -> bool) -> Result<BTreeSet<String>, Error> {
        // A moment that a chat was shown goes with the film it's from, so that's looked for too.
        let moments = self.moments_shown(&asked);
        let only = asked;
        let asked = |file: &String| only(file) || moments.iter().any(|(_, film)| film == file);
        let (mut purged, mut media, mut used) = (BTreeSet::new(), BTreeSet::new(), Vec::new());
        // What chats saw: those that are gone, and the others.
        let (mut saw, mut seen) = (BTreeSet::new(), Vec::new());
        for (key, group) in self.projection.iter().filter(|(key, _)| !matches!(key.as_str(), "history" | "director_chat")) {
            let records = match group {
                Group::Records(records) => records,
                Group::Value(value) => {
                    used.push(&**value);
                    continue;
                }
            };
            for record in records.values() {
                if present(record) {
                    let own = record.as_object().into_iter().flatten().filter(|(field, _)| key != "assets" || !matches!(field.as_str(), "versions" | PURGED_MEDIA));
                    used.extend(own.map(|(_, value)| value));
                }
                if key == "assets" { media.extend(files_in(record, PURGED_MEDIA).into_iter().filter(&asked)); }
                for version in object(record, "versions").filter(|_| key == "assets").into_iter().flat_map(Map::values) {
                    match version["purged"].as_bool() {
                        Some(true) => {
                            let of = if version["turn"].is_object() { &mut saw } else { &mut purged };
                            of.extend(object(version, "file_exts").into_iter().flat_map(Map::keys).filter(|file| asked(file)).cloned());
                            purged.extend(object(version, "files").into_iter().flat_map(Map::values).filter_map(Value::as_str).map(str::to_owned).filter(&asked));
                        }
                        // What it was asked with (`request`) needs no file to be there, and what a chat saw goes with the box or take it's from.
                        _ => {
                            let chats = version["turn"].is_object();
                            if chats { seen.push(&version["turn"]); }
                            let holds = |field: &str| field != "request" && !(chats && ["turn", "file_exts"].contains(&field));
                            version.as_object().into_iter().flatten().filter(|(field, _)| holds(field)).for_each(|(_, value)| used.push(value));
                        }
                    }
                }
            }
        }
        let named = named_in_values(&seen, &saw);
        purged.extend(saw.into_iter().filter(|file| !named.contains(super::folder::prefix_of(file))));
        let named = named_in_values(&used, purged.iter().chain(&media));
        purged.retain(|file| !named.contains(super::folder::prefix_of(file)));
        media.retain(|file| !named.contains(super::folder::prefix_of(file)));
        if !media.is_empty() {
            purged.extend(self.unnamed_by_edits(media)?);
        }
        let with_it: BTreeSet<String> = moments.iter().filter(|(_, film)| purged.contains(film)).map(|(moment, _)| moment.clone()).collect();
        let named = named_in_values(&used, &with_it);
        purged.extend(with_it.into_iter().filter(|moment| !named.contains(super::folder::prefix_of(moment))));
        purged.retain(|file| only(file));
        Ok(purged)
    }

    /// The moments that chats were shown, of those `asked` for, each with its film (`Looked::of`).
    fn moments_shown(&self, asked: &impl Fn(&String) -> bool) -> BTreeSet<(String, String)> {
        let text = |file: &Value, field: &str| file[field].as_str().map(str::to_owned);
        let chats = record_entries(&self.projection, "assets").filter_map(|(_, row)| object(row, "versions")).flat_map(Map::values).filter_map(|version| version["turn"]["did"].as_object());
        chats.flat_map(Map::values).filter_map(|did| Some((text(&did["file"], "sha256")?, text(&did["file"], "of")?))).filter(|(moment, _)| asked(moment)).collect()
    }

    /// The files that `takes`, by their ids, have now or had before: a picture kept with one stays its file when another takes its place.
    pub(super) fn ever_had(&self, takes: &BTreeSet<&str>) -> BTreeSet<String> {
        let versions = record_entries(&self.projection, "assets").filter_map(|(_, row)| object(row, "versions")).flatten();
        versions.filter(|(id, _)| takes.contains(id.as_str())).filter_map(|(_, version)| object(version, "file_exts")).flat_map(Map::keys).cloned().collect()
    }

    /// Those of `files` that no edit names, but for the edits of boxes gone for good: Undo in any other puts such a file back. None while one can't be read.
    fn unnamed_by_edits(&self, mut files: BTreeSet<String>) -> Result<BTreeSet<String>, Error> {
        let there = |id: &str| root_records(&self.projection, "boxes").and_then(|boxes| boxes.get(id)).is_some_and(|row| present(row));
        let emptied = |row: &Value| !row["deleted_ms"].is_null() && row["held"].is_null() && files_in(row, "held_media").is_empty()
            && object(row, "versions").is_none_or(|versions| versions.values().all(|version| version["purged"].as_bool().unwrap_or(false)));
        let gone: Vec<_> = record_entries(&self.projection, "assets").filter(|(id, row)| !there(id) && (!present(row) || emptied(row))).map(|(id, row)| super::history::Its::of_box(id, &text(row, "name"))).collect();
        let rows = ops_in(&self.projection)?;
        let whole = rows.len() == record_entries(&self.projection, "history").filter(|(_, row)| present(row)).count();
        match super::history::named_in(rows, &written_of(&self.projection), &gone).filter(|_| whole) {
            Some(named) => files.retain(|file| !named.has(file)),
            None => files.clear(),
        }
        Ok(files)
    }

    #[cfg(test)]
    pub(super) fn record_in(&self, namespace: &str, id: &str) -> Option<Value> {
        root_records(&self.projection, namespace)?.get(id).map(|record| (**record).clone())
    }

    /// The name and the fields of box `id`, also of one that is deleted.
    pub(super) fn record_of(&self, id: &str) -> Option<(String, Map<String, Value>)> {
        let held = root_records(&self.projection, "boxes")?.get(id)?;
        Some((text(held, "name"), object(held, "fields")?.iter().map(|(key, value)| (key.clone(), read_field(key, value.clone()))).collect()))
    }

    pub(super) fn identity(&self) -> Option<(String, String)> {
        let identity = root_value(&self.projection, "identity")?;
        Some((
            identity.get("id")?.as_str()?.to_owned(),
            identity.get("name")?.as_str().unwrap_or_default().to_owned(),
        ))
    }

    pub(super) fn set_identity(&mut self, id: &str, name: &str) -> Result<(), Error> {
        let mut projection = (*self.projection).clone();
        set_named(&mut projection, id, name);
        self.update_projection(projection)
    }

    pub(super) fn ops(&self) -> Result<Vec<OpRow>, Error> {
        ops_in(&self.projection)
    }

    /// Whether [`Self::ops`] leaves out a row of the history that only a newer Cozy can read.
    pub(super) fn ops_unread(&self) -> bool {
        record_entries(&self.projection, "history").any(|(_, record)| present(record) && decode::<OpRow>(&record["record"]).is_err())
    }

    /// The heads `rev` (`api::calcifer::node::rev_of`) stands for: these, or those right after one change of its history.
    pub(super) fn heads_of(&self, rev: &str) -> Option<Vec<String>> {
        let now = self.heads();
        if api::calcifer::node::rev_of(&now) == rev {
            return Some(now);
        }
        let mut doc = self.doc.clone();
        let found: Vec<String> = doc.get_changes_meta(&[]).into_iter().map(|change| change.hash.to_string())
            .filter(|hash| api::calcifer::node::rev_of(std::slice::from_ref(hash)) == rev).collect();
        match found.as_slice() {
            [one] => Some(vec![one.clone()]),
            _ => None,
        }
    }

    /// The project's boxes as they stood at `heads`.
    pub(super) fn written_at(&self, heads: &[String]) -> Result<Written, Error> {
        let heads = heads.iter().map(|head| head.parse::<ChangeHash>().map_err(invalid)).collect::<Result<Vec<_>, _>>()?;
        let then = self.doc.clone().fork_at(&heads).map_err(invalid)?;
        let mut found = Vec::new();
        Ok(written_of(&project(&then, &mut found)?))
    }

    pub(super) fn written(&self) -> Written {
        written_of(&self.projection)
    }

    pub(super) fn into_stored(self: Arc<Self>) -> Result<Stored, Error> {
        let written = written_of(&self.projection);
        let mut canvas = BTreeMap::new();
        for (_, record) in record_entries(&self.projection, "canvas").filter(|(_, record)| present(record)) {
            // Without a place that this Cozy can read, it's laid out as a new one is.
            canvas.extend(decode::<CardRow>(&record["record"]).ok().map(|row| (text(record, "key"), row)));
        }
        Ok(Stored {
            written: Arc::new(written),
            canvas: Arc::new(canvas),
            crdt: Some(self),
            ..Default::default()
        })
    }
}

/// Box names: by box id, or what each is called now by the key of what it was.
pub(super) type Names = BTreeMap<String, String>;

fn names_in(projection: &Projection) -> Names {
    record_entries(projection, "boxes").filter(|(_, row)| present(row)).map(|(id, row)| (id.clone(), text(row, "name"))).collect()
}

/// What each box that was called as `was` says is called now, by the key of its name then.
fn called(was: &Names, now: &Names) -> Names {
    let mut called = Names::new();
    for (id, was) in was {
        if let Some(is) = now.get(id) {
            called.entry(name_key(was)).or_insert_with(|| is.clone());
        }
    }
    called
}

/// The project as one computer had it before a merge.
struct Side {
    projection: Projection,
    /// What each box it had is called now, by the key of its name there.
    called: Names,
    /// Its history's changes, by entry, where they say another name now.
    history: BTreeMap<String, String>,
}

impl Side {
    fn of(doc: &AutoCommit, names: &Names) -> Result<Self, Error> {
        let projection = project(doc, &mut Vec::new())?;
        let called = called(&names_in(&projection), names);
        let history = super::history::renamed_in(ops_in(&projection)?, called.clone());
        Ok(Self { projection, called, history })
    }

    fn at(&self, space: &str, id: &str, path: &[&str]) -> Option<&Value> {
        path.iter().try_fold(root_records(&self.projection, space)?.get(id)?.as_ref(), |at, key| at.get(key))
    }

    /// `said`, a mention or a bare name as this side meant it, by its box's name now. None: it stands.
    fn now(&self, said: &str) -> Option<String> {
        let read = mention(said)?;
        let (key, whole) = (name_key(read.name), name_key(strip_role(said).1));
        // A name from before they couldn't hold a `.` is all of it, not a take of another box.
        if whole != key && let Some(is) = self.called.get(&whole) {
            return (name_key(is) != whole).then(|| format!("{}{is}", read.written_prefix()));
        }
        self.called.get(&key).filter(|is| name_key(is) != key).and_then(|is| mention_moved(said, &key, is))
    }
}

/// `merged` with each box called what `names` says, and what names one following the box it meant on the side that wrote it.
fn settled(merged: &Projection, sides: &[Side], names: &Names) -> Projection {
    let held: BTreeSet<String> = names.values().map(|name| name_key(name)).collect();
    // `said` in the merged words, by what each side says `there`.
    let moved = |said: &str, there: &dyn Fn(&Side) -> Vec<String>| -> Option<String> {
        let there: Vec<(&Side, Vec<String>)> = sides.iter().map(|side| (side, there(side))).collect();
        let says: Vec<_> = there.iter().filter(|(_, words)| words.iter().any(|word| word == said)).map(|(side, _)| side.now(said)).collect();
        if !says.is_empty() {
            // One that several say stays with the box that keeps the name.
            return says.into_iter().collect::<Option<Vec<_>>>()?.into_iter().next();
        }
        if mention(said).is_none_or(|read| held.contains(&name_key(read.name))) {
            return None;
        }
        // Said by none, and no box's: two renames of one mention, written into each other (`<one_2_2>`).
        let words = there.iter().flat_map(|(side, words)| words.iter().map(move |word| (side, word)));
        let (side, word) = words.filter(|(_, word)| said.starts_with(word.as_str())).max_by_key(|(_, word)| word.len())?;
        Some(side.now(word).unwrap_or_else(|| word.clone()))
    };
    let mentions = |key: &str, value: &mut Value, there: &dyn Fn(&Side) -> Option<&Value>| {
        rename_field_mentions(key, value, &|said| moved(said, &|side| there(side).map(mentions_in).unwrap_or_default()));
    };
    let bare = |value: Option<&mut Value>, there: &dyn Fn(&Side) -> Vec<String>| {
        if let Some(value) = value && let Some(is) = value.as_str().and_then(|name| moved(name, there)) {
            *value = is.into();
        }
    };
    let mut next = merged.clone();
    if let Some(mut head) = root_value(merged, "head").and_then(Value::as_object).cloned() {
        head.iter_mut().for_each(|(key, value)| mentions(key, value, &|side| root_value(&side.projection, "head")?.get(key)));
        set_value(&mut next, "head", Value::Object(head));
    }
    for space in ["boxes", "canvas", "assets", "history"] {
        if root_records(merged, space).is_none() {
            continue;
        }
        for (id, held) in records_mut(&mut next, space).iter_mut().filter(|(_, row)| present(row)) {
            let mut row = (**held).clone();
            match space {
                "boxes" => {
                    row["name"] = names[id].clone().into();
                    for (key, value) in row.get_mut("fields").and_then(Value::as_object_mut).into_iter().flatten() {
                        let was = read_field(key, value.clone());
                        let mut is = was.clone();
                        mentions(key, &mut is, &|side| side.at("boxes", id, &["fields", key]));
                        // A Character's pins go with the new names of its photos.
                        if is != was { *value = if key == "character" { in_the_document(&is) } else { is }; }
                    }
                }
                "canvas" => {
                    if let Some(name) = names.get(id).filter(|name| text(&row, "key") != name_key(name)) {
                        row["key"] = name_key(name).into();
                        row["record"]["name"] = name.clone().into();
                    }
                }
                // What each take was made with, which the next one starts from.
                "assets" => {
                    for (take, saved) in row.get_mut("versions").and_then(Value::as_object_mut).into_iter().flatten() {
                        for (key, value) in saved.get_mut("fields").and_then(Value::as_object_mut).into_iter().flatten() {
                            mentions(key, value, &|side| side.at("assets", id, &["versions", take, "fields", key]));
                        }
                        for key in ["clips", "pickup"] {
                            if let Some(value) = saved.get_mut(key) {
                                mentions(key, value, &|side| side.at("assets", id, &["versions", take, key]));
                            }
                        }
                        let pieces = |side: &Side| {
                            let left = side.at("assets", id, &["versions", take, "without"]).and_then(Value::as_array);
                            left.into_iter().flatten().map(|left| text(left, "piece")).collect()
                        };
                        for left in saved.get_mut("without").and_then(Value::as_array_mut).into_iter().flatten() {
                            bare(left.get_mut("piece"), &pieces);
                        }
                    }
                }
                _ => {
                    let changes = ["record", "changes"];
                    let says = sides.iter().filter(|side| side.at("history", id, &changes) == Some(&row["record"]["changes"]));
                    let says = says.map(|side| side.history.get(id)).collect::<Option<Vec<_>>>();
                    if let Some(is) = says.and_then(|says| says.into_iter().next()) {
                        row["record"]["changes"] = is.clone().into();
                    }
                }
            }
            if row != **held {
                *held = Arc::new(row);
            }
        }
    }
    next
}

/// The history `projection` holds, oldest first.
fn ops_in(projection: &Projection) -> Result<Vec<OpRow>, Error> {
    let mut rows = Vec::new();
    for (uid, record) in record_entries(projection, "history").filter(|(_, record)| present(record)) {
        let Ok(mut row) = decode::<OpRow>(&record["record"]) else { continue };
        row.uid.clone_from(uid);
        rows.push(row);
    }
    rows.sort_by(|a, b| (a.id, a.at_ms, &a.uid).cmp(&(b.id, b.at_ms, &b.uid)));
    Ok(rows)
}

/// The boxes and head sections `projection` holds, in their order.
fn written_of(projection: &Projection) -> Written {
    let head = ordered(root_value(projection, "head_order"), root_value(projection, "head").and_then(Value::as_object))
        .into_iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let mut boxes = Vec::new();
    for (id, record) in record_entries(projection, "boxes").filter(|(_, record)| present(record)) {
        boxes.push((record["order"].as_u64().unwrap_or_default(), box_in(id, record)));
    }
    boxes.sort_by(|(a, first), (b, second)| (a, &first.id).cmp(&(b, &second.id)));
    Written { head, boxes: boxes.into_iter().map(|(_, held)| held).collect() }
}

fn box_in(id: &str, record: &Value) -> Boxed {
    let fields = ordered(record.get("field_order"), object(record, "fields")).into_iter().map(|(key, value)| (key.clone(), read_field(key, value.clone()))).collect();
    Boxed { id: id.to_owned(), name: text(record, "name"), fields, at: None }
}

/// What this Cozy knows of a box's record. What's in its fields goes with them (`Boxed`), known or not.
const BOX: [&str; 5] = ["present", "name", "order", "fields", "field_order"];

fn only(record: &Value, known: &[&str]) -> Value {
    record.as_object().into_iter().flatten().filter(|(key, _)| known.contains(&key.as_str())).map(|(key, value)| (key.clone(), value.clone())).collect::<Map<_, _>>().into()
}

fn box_record(order: usize, held: &Boxed) -> Value {
    json!({ "present": true, "name": held.name, "order": order, "fields": fields_of(held), "field_order": keys_of(&held.fields) })
}

/// `next`, written in the place of `was`, with what `was` says that this Cozy doesn't know (`unknown`): `read` is `was` as this one writes it.
fn over(was: Option<&Value>, read: impl FnOnce(&Value) -> Option<Value>, mut next: Value) -> Value {
    if let Some(was) = was.filter(|was| **was != next)
        && let Some(mut known) = read(was)
    {
        // One brought back was put aside.
        if let Some(there) = was.get("present") { known["present"] = there.clone(); }
        super::unknown::keep(was, &known, &mut next);
    }
    next
}

/// A canvas or history record, which holds a `T`.
fn over_record<T: Serialize + serde::de::DeserializeOwned>(was: Option<&Value>, next: Value) -> Value {
    over(was, |was| {
        let mut known = json!({ "record": encoded(&decode::<T>(&was["record"]).ok()?) });
        if let Some(key) = was.get("key") { known["key"] = key.clone(); }
        Some(known)
    }, next)
}

fn decode<T: serde::de::DeserializeOwned>(value: &Value) -> Result<T, Error> {
    T::deserialize(value).map_err(|error| invalid(super::unparsed(&error)))
}
fn encoded<T: Serialize>(value: &T) -> Value {
    serde_json::to_value(value).expect("a logical project value serializes")
}
fn object<'a>(value: &'a Value, key: &str) -> Option<&'a Map<String, Value>> {
    value.get(key).and_then(Value::as_object)
}
fn text(value: &Value, key: &str) -> String {
    value.get(key).and_then(Value::as_str).unwrap_or_default().to_owned()
}
fn present(value: &Value) -> bool {
    value.get("present").and_then(Value::as_bool).unwrap_or(true)
}
/// `values` as `order` lists them, the rest after. A merge can list a key twice: each side added it.
fn ordered<'a>(order: Option<&Value>, values: Option<&'a Map<String, Value>>) -> Vec<(&'a String, &'a Value)> {
    let Some(values) = values else { return Vec::new() };
    let mut listed = BTreeSet::new();
    let mut rows: Vec<_> = order
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter_map(|key| values.get_key_value(key))
        .filter(|(key, _)| listed.insert(key.as_str()))
        .collect();
    rows.extend(values.iter().filter(|(key, _)| !listed.contains(key.as_str())));
    rows
}
/// A box's fields as the document keeps them.
fn fields_of(held: &Boxed) -> Value {
    held.fields.iter().map(|(key, value)| (key.clone(), if key == "character" { in_the_document(value) } else { value.clone() })).collect::<Map<_, _>>().into()
}
/// Field `key` of a box, read from the document.
fn read_field(key: &str, value: Value) -> Value {
    if key == "character" { from_the_document(value) } else { value }
}
fn map_of(values: &[(String, Value)]) -> Value {
    Value::Object(values.iter().cloned().collect())
}
fn keys_of(values: &[(String, Value)]) -> Value {
    encoded(&values.iter().map(|(key, _)| key).collect::<Vec<_>>())
}
fn tombstoned(previous: &Value, field: &str) -> Map<String, Value> {
    let mut all = object(previous, field).cloned().unwrap_or_default();
    for value in all.values_mut() {
        value["present"] = Value::Bool(false);
    }
    all
}

/// Assign identities once, preserving them across renames, export/import, undo, and discard/restore.
pub(super) fn identify(before: &Stored, after: &mut Stored) {
    if after.written.boxes.iter().any(|held| held.id.is_empty()) {
        let previous: BTreeMap<_, _> = before
            .written
            .boxes
            .iter()
            .map(|held| (name_key(&held.name), held.id.clone()))
            .collect();
        for held in &mut Arc::make_mut(&mut after.written).boxes {
            if held.id.is_empty() {
                held.id = previous
                    .get(&name_key(&held.name))
                    .filter(|id| !id.is_empty())
                    .cloned()
                    .unwrap_or_else(super::new_key);
            }
        }
    }
    if after.lock.runs.iter().any(|row| row.id.is_empty()) {
        for row in &mut Arc::make_mut(&mut after.lock).runs {
            if row.id.is_empty() { row.id = super::new_key(); }
        }
    }
    if !after
        .lock
        .assets
        .values()
        .any(|held| held.id.is_empty() || held.on_record().any(|version| version.id.is_empty()))
    {
        return one_row_for_each_box(after);
    }
    let named: BTreeMap<_, _> = after
        .written
        .boxes
        .iter()
        .map(|held| (name_key(&held.name), held.id.clone()))
        .collect();
    for (key, held) in &mut Arc::make_mut(&mut after.lock).assets {
        if held.id.is_empty() {
            held.id = before
                .lock
                .assets
                .get(key)
                .map(|old| old.id.clone())
                .filter(|id| !id.is_empty())
                .or_else(|| named.get(key).cloned())
                .unwrap_or_else(super::new_key);
        }
        let known: BTreeMap<_, _> = before
            .lock
            .assets
            .values()
            .filter(|old| old.id == held.id)
            .flat_map(|old| old.on_record())
            .map(|version| (version.number, version.id.clone()))
            .collect();
        for version in held.versions.iter_mut().chain(&mut held.discarded).chain(&mut held.films) {
            if version.id.is_empty() {
                version.id = known
                    .get(&version.number)
                    .filter(|id| !id.is_empty())
                    .cloned()
                    .unwrap_or_else(super::new_key);
            }
        }
    }
    one_row_for_each_box(after);
}

fn one_row_for_each_box(after: &mut Stored) {
    let others = second_rows(&after.lock.assets, &after.written);
    if !others.is_empty() {
        part_rows(&mut Arc::make_mut(&mut after.lock).assets, others);
    }
}

/// The document has one record for each box, so what it made has to be in one row: that of the box that's there, else of the last time it was deleted. The
/// keys of the others: Undo can bring a box back whose time was over, and that row, set aside, isn't the box's any more.
pub(super) fn second_rows(assets: &BTreeMap<String, Asset>, written: &Written) -> Vec<String> {
    let aside = |key: &str| key.contains(TOMBSTONE);
    let mut its: BTreeMap<&str, Vec<(&String, &Asset)>> = BTreeMap::new();
    for (key, held) in assets.iter().filter(|(key, held)| aside(key) && !held.id.is_empty()) {
        its.entry(&held.id).or_default().push((key, held));
    }
    if its.is_empty() {
        return vec![];
    }
    let there: BTreeSet<&str> = written.boxes.iter().map(|held| held.id.as_str()).filter(|id| its.contains_key(id)).collect();
    for (key, held) in assets.iter().filter(|(key, held)| !aside(key) && there.contains(held.id.as_str())) {
        its.entry(&held.id).or_default().push((key, held));
    }
    its.into_values().flat_map(|mut rows| {
        rows.sort_by_key(|(key, held)| (!aside(key), held.deleted_ms));
        rows.pop();
        rows.into_iter().map(|(key, _)| key.clone())
    }).collect()
}

/// `others` ([`second_rows`]) no rows of their boxes any more: an emptied one goes, and one the purge hasn't got to yet is a row of its own from here on.
/// These, and the rows that stay their boxes'.
pub(super) fn part_rows(assets: &mut BTreeMap<String, Asset>, others: Vec<String>) -> BTreeMap<String, Asset> {
    let (mut ids, mut rows) = (BTreeSet::new(), BTreeMap::new());
    for key in others {
        let Some(held) = assets.get_mut(&key) else { continue };
        ids.insert(held.id.clone());
        if held.holds() {
            held.id = super::new_key();
            rows.insert(key, held.clone());
        } else {
            assets.remove(&key);
        }
    }
    rows.extend(assets.iter().filter(|(_, held)| ids.contains(&held.id)).map(|(key, held)| (key.clone(), held.clone())));
    rows
}

pub(super) fn identify_history(stored: &Stored, ops: &mut [OpRow]) {
    let mut ids: BTreeMap<String, String> = stored
        .written
        .boxes
        .iter()
        .map(|held| (name_key(&held.name), held.id.clone()))
        .collect();
    for op in ops.iter_mut().rev() {
        if op.uid.is_empty() {
            op.uid = super::new_key();
        }
        let Ok(mut changes) = serde_json::from_str::<Value>(&op.changes) else {
            continue;
        };
        let Some(changes_array) = changes.as_array_mut() else { continue };
        for change in changes_array.iter_mut().rev() {
            if change["kind"] == "renamed" {
                let (from, to) = (text(change, "from"), text(change, "to"));
                let id = ids.remove(&name_key(&to)).unwrap_or_else(super::new_key);
                ids.insert(name_key(&from), id);
                continue;
            }
            if change["kind"] != "asset" {
                continue;
            }
            let name = text(change, "name");
            let key = name_key(&name);
            let id = ["after", "before"]
                .into_iter()
                .find_map(|side| change.get(side)?.get("id")?.as_str().filter(|id| !id.is_empty()).map(str::to_owned))
                .or_else(|| ids.get(&key).cloned())
                .unwrap_or_else(super::new_key);
            for side in ["before", "after"] {
                if let Some(body) = change.get_mut(side).and_then(Value::as_object_mut) {
                    body.insert("id".into(), id.clone().into());
                }
            }
            if change["before"].is_null() && !change["after"].is_null() {
                ids.remove(&key);
            } else {
                ids.insert(key, id);
            }
        }
        op.changes = changes.to_string();
    }
}

/// Form the logical state. Retain explicit entity/version/history tombstones rather than losing
/// a concurrent child's bytes when a parent disappears from the materialized view.
pub(super) fn value(stored: &Stored, ops: &[OpRow], previous: &Value, identity: Option<(String, String)>) -> Value {
    let mut boxes = tombstoned(previous, "boxes");
    for (index, held) in stored.written.boxes.iter().enumerate() {
        boxes.insert(held.id.clone(), box_record(index, held));
    }
    let identities: BTreeMap<_, _> = stored
        .written
        .boxes
        .iter()
        .map(|held| (name_key(&held.name), held.id.clone()))
        .chain(stored.lock.assets.iter().map(|(key, held)| (key.clone(), held.id.clone())))
        .collect();
    let mut canvas = tombstoned(previous, "canvas");
    for (key, row) in stored.canvas.iter() {
        let id = identities
            .get(key)
            .cloned()
            .or_else(|| {
                canvas
                    .iter()
                    .find(|(_, record)| text(record, "key") == *key)
                    .map(|(id, _)| id.clone())
            })
            .unwrap_or_else(super::new_key);
        canvas.insert(id, json!({ "present": true, "key": key, "record": row }));
    }
    let mut history = tombstoned(previous, "history");
    for row in ops {
        // Display numbers can collide after an offline merge. Only the immutable global
        // history identity chooses the map entry; loading carries this key back into OpRow.
        let id = if row.uid.is_empty() { super::new_key() } else { row.uid.clone() };
        let mut record = encoded(row);
        record["uid"] = id.clone().into();
        history.insert(id, json!({ "present": true, "record": record }));
    }
    let mut assets = tombstoned(previous, "assets");
    for (key, held) in &stored.lock.assets {
        if !has_canonical_content(held) || held.id.is_empty() {
            continue;
        }
        let prev = assets.get(&held.id);
        let doc_val = asset_doc_value(key, held, &stored.lock.files, prev);
        assets.insert(held.id.clone(), doc_val);
    }
    let (id, name) = identity.unwrap_or_else(|| (super::new_key(), String::new()));
    json!({ "schema": FORMAT, "identity": { "id": id, "name": name }, "head": map_of(&stored.written.head), "head_order": keys_of(&stored.written.head), "boxes": boxes, "assets": assets, "canvas": canvas, "history": history })
}

/// Share untouched roots and keep the encoded value of each unchanged record.
fn changed_projection(before: &Stored, after: &Stored, ops: &[OpRow], previous: &Projection, identity: Option<(String, String)>) -> Projection {
    let mut next = previous.clone();
    if !Arc::ptr_eq(&before.written, &after.written) {
        if before.written.head != after.written.head {
            set_value(&mut next, "head", map_of(&after.written.head));
            set_value(&mut next, "head_order", keys_of(&after.written.head));
        }
        let old: BTreeMap<_, _> = before.written.boxes.iter().map(|held| (held.id.as_str(), held)).collect();
        let boxes = records_mut(&mut next, "boxes");
        retire_records(boxes, after.written.boxes.iter().map(|held| held.id.as_str()), |_| true);
        for (index, held) in after.written.boxes.iter().enumerate() {
            let unchanged = old.get(held.id.as_str()).is_some_and(|old| *old == held)
                && boxes.get(&held.id).is_some_and(|row| present(row));
            if !unchanged {
                let next = over(boxes.get(&held.id).map(Arc::as_ref), |was| Some(only(was, &BOX)), box_record(index, held));
                boxes.insert(held.id.clone(), Arc::new(next));
            }
        }
    }
    let assets_missing = !previous.contains_key("assets");
    if assets_missing
        || (!Arc::ptr_eq(&before.lock, &after.lock) && canonical_assets_changed(&before.lock, &after.lock))
    {
        let assets = records_mut(&mut next, "assets");
        let mut live_ids = BTreeSet::new();
        for (key, held) in &after.lock.assets {
            if held.id.is_empty() {
                continue;
            }
            if !has_canonical_content(held) && !assets.contains_key(&held.id) {
                continue;
            }
            live_ids.insert(held.id.clone());
            let prev = assets.get(&held.id).map(Arc::as_ref);
            let encoded_asset = asset_doc_value(key, held, &after.lock.files, prev);
            if prev != Some(&encoded_asset) {
                assets.insert(held.id.clone(), Arc::new(encoded_asset));
            }
        }
        retire_asset_records(assets, live_ids.iter().map(String::as_str));
    }
    let identities = |stored: &Stored| -> BTreeMap<String, String> {
        stored.written.boxes.iter().map(|held| (name_key(&held.name), held.id.clone()))
            .chain(stored.lock.assets.iter().map(|(key, held)| (key.clone(), held.id.clone()))).collect()
    };
    let same_owners = || {
        let same_boxes = Arc::ptr_eq(&before.written, &after.written)
            || (before.written.boxes.len() == after.written.boxes.len()
                && before.written.boxes.iter().zip(&after.written.boxes)
                    .all(|(old, new)| old.id == new.id && old.name == new.name));
        let same_assets = Arc::ptr_eq(&before.lock, &after.lock)
            || (before.lock.assets.len() == after.lock.assets.len()
                && before.lock.assets.iter().zip(&after.lock.assets)
                    .all(|((old_key, old), (new_key, new))| old_key == new_key && old.id == new.id));
        same_boxes && same_assets
    };
    // Exact owner sequences imply the same normalized mapping. A rename or replacement
    // still needs the complete comparison even when the canvas Arc was retained.
    if !Arc::ptr_eq(&before.canvas, &after.canvas)
        || (!same_owners() && identities(before) != identities(after)) {
        let identities = identities(after);
        let canvas = records_mut(&mut next, "canvas");
        let mut live = BTreeSet::new();
        for (key, row) in after.canvas.iter() {
            let id = identities.get(key).cloned().or_else(|| canvas.iter().find(|(_, record)| text(record, "key") == *key).map(|(id, _)| id.clone())).unwrap_or_else(super::new_key);
            live.insert(id.clone());
            let next = over_record::<CardRow>(canvas.get(&id).map(Arc::as_ref), json!({"present":true,"key":key,"record":encoded(row)}));
            if canvas.get(&id).map(Arc::as_ref) != Some(&next) {
                canvas.insert(id, Arc::new(next));
            }
        }
        retire_records(canvas, live.iter().map(String::as_str), |row| decode::<CardRow>(&row["record"]).is_ok());
    }
    let history = records_mut(&mut next, "history");
    retire_records(history, ops.iter().map(|row| row.uid.as_str()), |row| decode::<OpRow>(&row["record"]).is_ok());
    for row in ops {
        let id = if row.uid.is_empty() { super::new_key() } else { row.uid.clone() };
        let mut record = encoded(row);
        record["uid"] = id.clone().into();
        let next = over_record::<OpRow>(history.get(&id).map(Arc::as_ref), json!({"present":true,"record":record}));
        if history.get(&id).map(Arc::as_ref) != Some(&next) {
            history.insert(id, Arc::new(next));
        }
    }
    // A peer can leave equal display orders even when this edit changed another
    // branch. Check every live order and copy only records needing normalization.
    normalize_orders(&mut next, "boxes", after.written.boxes.iter().map(|held| &held.id));
    let (id, name) = identity.unwrap_or_else(|| (super::new_key(), String::new()));
    set_value(&mut next, "schema", FORMAT.into());
    set_named(&mut next, &id, &name);
    next
}

fn set_named(projection: &mut Projection, id: &str, name: &str) {
    let named = over(root_value(projection, "identity").filter(|was| was["id"] == id), |was| Some(only(was, &["id", "name"])), json!({ "id": id, "name": name }));
    set_value(projection, "identity", named);
}

fn normalize_orders<'a>(projection: &mut Projection, key: &str, ids: impl Iterator<Item = &'a String>) {
    for (order, id) in ids.enumerate() {
        let value = root_records(projection, key).and_then(|rows| rows.get(id)).expect("current record");
        if value["order"].as_u64() != Some(order as u64) {
            let row = records_mut(projection, key).get_mut(id).expect("current record");
            Arc::make_mut(row)["order"] = json!(order);
        }
    }
}

/// Puts aside those not `live`. One that can't be `read` here isn't gone.
fn retire_records<'a>(records: &mut Records, live: impl Iterator<Item = &'a str>, read: impl Fn(&Value) -> bool) {
    let live: BTreeSet<_> = live.collect();
    for (_, row) in records.iter_mut().filter(|(id, row)| !live.contains(id.as_str()) && present(row) && read(row)) {
        Arc::make_mut(row)["present"] = false.into();
    }
}

fn reconcile_projection(doc: &mut AutoCommit, before: &Projection, after: &Projection, packages: Option<&PackagesStore>) -> Result<(), Error> {
    for key in before.keys().filter(|key| !after.contains_key(*key)) {
        doc.delete(ROOT, key.as_str()).map_err(invalid)?;
    }
    for (key, group) in after {
        match group {
            Group::Value(value) => {
                let previous = match before.get(key) {
                    Some(Group::Value(old)) => {
                        if Arc::ptr_eq(old, value) || old.as_ref() == value.as_ref() { continue; }
                        Some(old.as_ref())
                    }
                    _ => None,
                };
                put_changed(doc, &ROOT, Prop::Map(key.clone()), previous, value, false)?;
            }
            Group::Records(records) => {
                let old = match before.get(key) {
                    Some(Group::Records(old)) if Arc::ptr_eq(old, records) => continue,
                    Some(Group::Records(old)) => Some(old),
                    _ => None,
                };
                let root_conflict = key == "assets"
                    && doc.get_all(ROOT, key.as_str()).map_err(invalid)?.len() > 1;
                let object = match (!root_conflict)
                    .then(|| doc.get(ROOT, key.as_str()).map_err(invalid))
                    .transpose()?
                    .flatten()
                {
                    Some((AmValue::Object(ObjType::Map), object)) => object,
                    _ => {
                        // Keep an equal selected value in its original native shape.
                        if !root_conflict && old.is_some_and(|old| old.as_ref() == records.as_ref()) { continue; }
                        let object = doc.put_object(ROOT, key.as_str(), ObjType::Map).map_err(invalid)?;
                        for (id, value) in records.iter() {
                            put_record(doc, key, &object, id, None, value, packages)?;
                        }
                        continue;
                    }
                };
                if let Some(old) = old {
                    for id in old.keys().filter(|id| !records.contains_key(*id)) {
                        doc.delete(&object, id.as_str()).map_err(invalid)?;
                    }
                } else {
                    let keys: Vec<_> = doc.keys(&object).collect();
                    for id in keys.iter().filter(|id| !records.contains_key(*id)) {
                        doc.delete(&object, id.as_str()).map_err(invalid)?;
                    }
                }
                for (id, value) in records.iter() {
                    let previous = old.and_then(|rows| rows.get(id));
                    if previous.is_some_and(|row| Arc::ptr_eq(row, value) || row.as_ref() == value.as_ref()) {
                        continue;
                    }
                    put_record(doc, key, &object, id, previous.map(Arc::as_ref), value, packages)?;
                }
            }
        }
    }
    Ok(())
}

/// A record of `namespace`. A box's prose is Automerge text, each change to it a splice, so concurrent typing merges by character;
/// an asset diffs per `version_id` and per field so adding a take or toggling `discarded` is O(1); every other record is a value (cl-904, cl-1386).
fn put_record(doc: &mut AutoCommit, namespace: &str, records: &ObjId, id: &str, before: Option<&Value>, after: &Value, packages: Option<&PackagesStore>) -> Result<(), Error> {
    if namespace == "assets"
        && let Some(wanted) = after.as_object()
    {
        return put_asset_record(doc, records, id, before, wanted);
    }
    let (true, Some(wanted)) = (namespace == "boxes", after.as_object()) else {
        return put_changed(doc, records, Prop::Map(id.to_owned()), before, after, false);
    };
    let held = match doc.get(records, id).map_err(invalid)? {
        Some((AmValue::Object(ObjType::Map), held)) => held,
        _ => doc.put_object(records, id, ObjType::Map).map_err(invalid)?,
    };
    let keys: Vec<String> = doc.keys(&held).collect();
    for key in keys.iter().filter(|key| !wanted.contains_key(*key)) {
        doc.delete(&held, key.as_str()).map_err(invalid)?;
    }
    for (key, value) in wanted {
        let old = before.and_then(|before| before.get(key));
        match (key.as_str(), value.as_object()) {
            ("fields", Some(fields)) => {
                let (object, reused) = match doc.get(&held, "fields").map_err(invalid)? {
                    Some((AmValue::Object(ObjType::Map), object)) => (object, true),
                    _ => (doc.put_object(&held, "fields", ObjType::Map).map_err(invalid)?, false),
                };
                let keys: Vec<String> = doc.keys(&object).collect();
                for field in keys.iter().filter(|field| !fields.contains_key(*field)) {
                    doc.delete(&object, field.as_str()).map_err(invalid)?;
                }
                let prose = Prose::of(fields.get("tool"), packages);
                for (field, value) in fields {
                    let old = old.filter(|_| reused).and_then(|old| old.get(field));
                    put_node(doc, &object, Prop::Map(field.clone()), old, value, false, &prose)?;
                }
            }
            _ => put(doc, &held, Prop::Map(key.clone()), old, value, false)?,
        }
    }
    Ok(())
}

/// Which of a box's words merge by character: what a person writes. Any other string is a choice, a name or a hash, and half of each of two
/// makes neither (cl-1618).
pub(super) struct Prose<'a> {
    tool: Option<&'a str>,
    packages: Option<&'a PackagesStore>,
    marked: OnceCell<Option<BTreeSet<String>>>,
}

impl<'a> Prose<'a> {
    pub(super) fn of(tool: Option<&'a Value>, packages: Option<&'a PackagesStore>) -> Self {
        Self { tool: tool.and_then(Value::as_str), packages, marked: OnceCell::new() }
    }

    /// Whether `key` of a box's fields, at any depth, holds prose: Cozy's own words, and what the box's tool marks `prose`.
    pub(super) fn has(&self, key: &str) -> bool {
        OWN_PROSE.contains(&key) || self.marked().is_some_and(|marked| marked.contains(key))
    }

    /// Whether words that are text stay text: prose does, and so does what nothing here can tell, as another computer that has the tool may be
    /// typing in it. A sync writes names knowing the built-ins alone.
    fn keeps(&self, key: &str) -> bool {
        self.has(key) || self.tool.is_some() && self.marked().is_none() && !api::calcifer::tool::PLATFORM.contains(&key)
    }

    /// What the box's tool marks; None: it's not a tool known here.
    fn marked(&self) -> Option<&BTreeSet<String>> {
        fn marked(fields: &[ToolField], found: &mut BTreeSet<String>) {
            for field in fields {
                if is_prose(field) { found.insert(field.field.clone()); }
                marked(&field.members, found);
            }
        }
        self.marked.get_or_init(|| {
            let tool = self.tool.and_then(|tool| self.packages.and_then(|packages| packages.tool_of(tool)).or_else(|| builtins::tool_of(tool)))?;
            let mut found = BTreeSet::new();
            marked(&tool.fields, &mut found);
            Some(found)
        }).as_ref()
    }
}

/// What a person writes in what no tool describes (a box's description, a text card, a chat, an enhanced prompt), and a prompt, which a tool
/// published before the mark doesn't mark.
const OWN_PROSE: [&str; 5] = [format::PROMPT, format::NEGATIVE_PROMPT_FIELD, "description", format::TEXT, "thinking"];

pub(super) fn is_prose(field: &ToolField) -> bool {
    field.prose || field.ty == FieldType::Prompt || OWN_PROSE.contains(&field.field.as_str())
}

/// A box's field, or what's in it: prose, at any depth, is Automerge text, each change to it the edits that make it (`edits.rs`), and every other
/// value is put whole; the maps and lists holding them stay the same objects, so what's typed in one row merges with what's typed in another.
/// What a tool marks stays the kind it is, whoever writes: a splice in a text that another computer replaces is lost, and nothing says so.
fn put_node(doc: &mut AutoCommit, parent: &ObjId, prop: Prop, before: Option<&Value>, after: &Value, insert: bool, prose: &Prose) -> Result<(), Error> {
    let found = if insert { None } else { doc.get(parent, prop.clone()).map_err(invalid)? };
    let made = |doc: &mut AutoCommit, kind: ObjType| -> Result<ObjId, Error> {
        match (&prop, insert) {
            (Prop::Seq(index), true) => doc.insert_object(parent, *index, kind),
            _ => doc.put_object(parent, prop.clone(), kind),
        }
        .map_err(invalid)
    };
    match after {
        Value::String(words) if matches!(&prop, Prop::Map(key) if OWN_PROSE.contains(&key.as_str()) || before != Some(after) && match &found {
            Some((AmValue::Object(ObjType::Text), _)) => prose.keeps(key),
            Some(_) => false,
            None => prose.has(key),
        }) => {
            let Some((AmValue::Object(ObjType::Text), text)) = found else {
                let text = made(doc, ObjType::Text)?;
                return doc.splice_text(&text, 0, 0, words).map_err(invalid);
            };
            let held = doc.text(&text).map_err(invalid)?;
            if held == *words {
                return Ok(());
            }
            edits(&held, words).iter().try_for_each(|splice| splice_in(doc, &text, splice))
        }
        Value::Object(wanted) => {
            let (object, reused) = match found {
                Some((AmValue::Object(ObjType::Map), object)) => (object, true),
                _ => (made(doc, ObjType::Map)?, false),
            };
            let keys: Vec<String> = doc.keys(&object).collect();
            for key in keys.iter().filter(|key| !wanted.contains_key(*key)) {
                doc.delete(&object, key.as_str()).map_err(invalid)?;
            }
            for (key, value) in wanted {
                put_node(doc, &object, Prop::Map(key.clone()), before.filter(|_| reused).and_then(|before| before.get(key)), value, false, prose)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            let (list, reused) = match found {
                Some((AmValue::Object(ObjType::List), list)) => (list, true),
                _ => (made(doc, ObjType::List)?, false),
            };
            let held = match before.filter(|_| reused) {
                Some(Value::Array(held)) if held.len() == doc.length(&list) => held.clone(),
                _ => match materialize(doc, &list, AmValue::Object(ObjType::List), "", None)? {
                    Value::Array(held) => held,
                    _ => unreachable!("a list"),
                },
            };
            let pairs = same_items(&held, items);
            let (mut at, mut from) = (0, 0);
            for (index, value) in items.iter().enumerate() {
                let kept = pairs[index];
                for _ in from..kept.unwrap_or(from) {
                    doc.delete(&list, at).map_err(invalid)?;
                }
                put_node(doc, &list, Prop::Seq(at), kept.map(|kept| &held[kept]), value, kept.is_none(), prose)?;
                from = kept.map_or(from, |kept| kept + 1);
                at += 1;
            }
            for _ in from..held.len() {
                doc.delete(&list, at).map_err(invalid)?;
            }
            Ok(())
        }
        _ => put(doc, parent, prop, before.filter(|_| found.is_some()), after, insert),
    }
}

/// For each of `items`, the place in `held` of the one it was: an equal one, else, between two such, one it can have been made from.
pub(super) fn same_items(held: &[Value], items: &[Value]) -> Vec<Option<usize>> {
    let head = held.iter().zip(items).take_while(|(was, is)| was == is).count();
    let tail = held[head..].iter().rev().zip(items[head..].iter().rev()).take_while(|(was, is)| was == is).count();
    let (held_end, end) = (held.len() - tail, items.len() - tail);
    let mut found: Vec<_> = (0..items.len()).map(|at| if at < head { Some(at) } else { at.checked_sub(end).map(|at| held_end + at) }).collect();
    pair(&held[head..held_end], &items[head..end], head, &mut found[head..end], &|was, is| was == is);
    let (mut start, mut from) = (0, 0);
    for end in 0..=items.len() {
        let stop = if end == items.len() { held.len() } else { match found[end] { Some(stop) => stop, None => continue } };
        pair(&held[from..stop], &items[start..end], from, &mut found[start..end], &alike);
        (start, from) = (end + 1, stop + 1);
    }
    found
}

/// The longest run of pairs that are `same`, in the order of both; `held` begins at `from`.
fn pair(held: &[Value], items: &[Value], from: usize, found: &mut [Option<usize>], same: &dyn Fn(&Value, &Value) -> bool) {
    let mut longest = vec![vec![0usize; items.len() + 1]; held.len() + 1];
    for (was, is) in (0..held.len()).rev().flat_map(|was| (0..items.len()).rev().map(move |is| (was, is))) {
        longest[was][is] = if same(&held[was], &items[is]) { longest[was + 1][is + 1] + 1 } else { longest[was + 1][is].max(longest[was][is + 1]) };
    }
    let (mut was, mut is) = (0, 0);
    while was < held.len() && is < items.len() {
        if same(&held[was], &items[is]) {
            found[is] = Some(from + was);
            (was, is) = (was + 1, is + 1);
        } else if longest[was + 1][is] >= longest[was][is + 1] {
            was += 1;
        } else {
            is += 1;
        }
    }
}

/// Whether `is` can be `was` with a change in it. Another `id`, `ref` or `clip` is another item.
fn alike(was: &Value, is: &Value) -> bool {
    match (was, is) {
        (Value::Object(was), Value::Object(is)) => ["id", "ref", "clip"].iter().all(|key| was.get(*key) == is.get(*key)),
        _ => std::mem::discriminant(was) == std::mem::discriminant(is),
    }
}

/// `now` in `field` with the step from `found` to `wanted` taken where all is still as `found` has it: a whole text, an entry of a map, an item of a
/// list. What was changed since stays, and so does a text with something new inside it.
pub(super) fn taken_back(prose: &Prose, field: &str, found: &Value, wanted: &Value, now: &Value) -> Value {
    stepped(prose, field, found, wanted, now, false)
}

/// What `field` says once `wanted`, made from `found`, is saved over `now`: what was written since stays, and where both changed the same, `wanted`
/// stands, also in an item that was taken out since (cl-1684).
pub(super) fn saved_over(prose: &Prose, field: &str, found: &Value, wanted: &Value, now: &Value) -> Value {
    stepped(prose, field, &whole(found), &whole(wanted), &whole(now), true)
}

/// `step`, with a Character's photos and their pins, two lists in step, as pairs.
fn stepped(prose: &Prose, field: &str, found: &Value, wanted: &Value, now: &Value, wins: bool) -> Value {
    if field != "character" {
        return step(prose, field, found, wanted, now, wins);
    }
    listed(unpaired(step(prose, field, &paired(found), &paired(wanted), &paired(now), wins)))
}

/// `value` with each `1.0` in it as `1`: the page has one kind of number, and what differs only in that wasn't changed.
fn whole(value: &Value) -> Value {
    match value {
        Value::Number(number) => number.as_f64().filter(|is| number.is_f64() && is.fract() == 0.0 && is.abs() < (1u64 << 53) as f64).map_or_else(|| value.clone(), |is| json!(is as i64)),
        Value::Array(items) => items.iter().map(whole).collect(),
        Value::Object(fields) => fields.iter().map(|(key, value)| (key.clone(), whole(value))).collect::<Map<_, _>>().into(),
        _ => value.clone(),
    }
}

/// `same_items`, each with whether it was moved: what that leaves over is the same item by itself, or else by its `id`, `ref` or `clip`, if
/// either side has it over once. A plain value that differs is another item, so of two that each replaced one, both stay.
fn same_or_moved(held: &[Value], items: &[Value]) -> Vec<Option<(usize, bool)>> {
    let mut found: Vec<_> = same_items(held, items).into_iter().zip(items)
        .map(|(at, item)| at.filter(|&at| item.is_object() || item.is_array() || held[at] == *item).map(|at| (at, false))).collect();
    let name = |item: &Value| ["id", "ref", "clip"].map(|key| item.get(key).cloned());
    for like in [&(|a: &Value, b: &Value| a == b) as &dyn Fn(&Value, &Value) -> bool, &|a, b| name(a).iter().any(Option::is_some) && name(a) == name(b)] {
        let was: Vec<_> = (0..held.len()).filter(|at| !found.iter().flatten().any(|(was, _)| was == at)).collect();
        let is: Vec<_> = (0..items.len()).filter(|&at| found[at].is_none()).collect();
        for &at in &is {
            let mut same = was.iter().filter(|&&was| like(&held[was], &items[at]));
            if let (Some(&was), None) = (same.next(), same.next()) && is.iter().filter(|&&is| like(&held[was], &items[is])).count() == 1 {
                found[at] = Some((was, true));
            }
        }
    }
    found
}

/// `taken_back`, or with `wins`, `saved_over`: what this step changed goes even where it was changed since.
fn step(prose: &Prose, field: &str, found: &Value, wanted: &Value, now: &Value, wins: bool) -> Value {
    let fits = |value: &Value| value.is_null() || alike(value, now);
    let items = |value: &Value| value.as_array().cloned().unwrap_or_default();
    let named = |item: &Value| item.get("id").or(item.get("ref")).is_some();
    match (now, found, wanted) {
        _ if now == found => wanted.clone(),
        _ if wanted == found => now.clone(),
        // Cleared since: what's added to it is all there is.
        (Value::Null, ..) if wins && (found.is_array() && wanted.is_array()) => step(prose, field, found, wanted, &Value::Array(vec![]), wins),
        (Value::String(text), Value::String(mine), Value::String(was)) if wins && prose.has(field) => {
            merged_words(mine, text, &edits(mine, was)).map_or_else(|_| wanted.clone(), Value::String)
        }
        (Value::String(text), Value::String(mine), Value::String(was)) if prose.has(field) => {
            // In a field that was empty before, another computer can have written the same words. And it can have put back what both took out.
            let unsure = was.is_empty() || text.find(mine) != text.rfind(mine) || was.contains(mine) && text.contains(was);
            if unsure { now.clone() } else { text.replace(mine, was).into() }
        }
        (Value::Object(held), ..) if fits(found) && fits(wanted) => {
            let mut is = held.clone();
            for key in [found, wanted].into_iter().filter_map(Value::as_object).flat_map(serde_json::Map::keys) {
                let at = |of: &Value| of.get(key).cloned().unwrap_or_default();
                match step(prose, key, &at(found), &at(wanted), &at(now), wins) {
                    Value::Null => is.remove(key),
                    value => is.insert(key.clone(), value),
                };
            }
            // Where a clip begins and ends is one value: of two people, each can have set one end past the other's.
            let ends = |of: &Value| ["in", "out", "frames"].map(|key| (key, of.get(key).cloned().unwrap_or_default()));
            if wins && held.contains_key("clip") && ends(found) != ends(wanted) {
                for (key, value) in ends(wanted) {
                    if value.is_null() { is.remove(key); } else { is.insert(key.to_owned(), value); }
                }
            }
            if wins && wanted.is_null() && is.is_empty() { Value::Null } else { is.into() }
        }
        (Value::Array(held), ..) if fits(found) && fits(wanted) => {
            let (emptied, found, wanted) = (wanted.is_null(), items(found), items(wanted));
            let same = |held: &[Value], items: &[Value]| match wins {
                true => same_or_moved(held, items),
                false => same_items(held, items).into_iter().map(|at| at.map(|at| (at, false))).collect(),
            };
            let (made, there) = (same(&wanted, &found), same(&found, held));
            let mut is: Vec<(Option<usize>, Value)> = vec![];
            // What this step moved goes where it put it, as it is now.
            let mut moved = BTreeMap::new();
            for (item, mine) in held.iter().zip(&there) {
                match *mine {
                    Some((mine, _)) if wins || found[mine] == *item => if let Some((was, goes)) = made[mine] {
                        let item = step(prose, "", &found[mine], &wanted[was], item, wins);
                        if goes { moved.insert(was, item); } else { is.push((Some(was), item)); }
                    },
                    mine => is.push((mine.and_then(|(mine, _)| made[mine]).map(|(was, _)| was), item.clone())),
                }
            }
            for (at, item) in wanted.iter().enumerate() {
                let item = match (moved.remove(&at), made.iter().position(|is| is.is_some_and(|(is, _)| is == at))) {
                    (Some(item), _) => item,
                    // Changed here, and taken out since: the change keeps it.
                    (None, Some(was)) => if wins && !there.iter().flatten().any(|(is, _)| *is == was) && found[was] != *item { item.clone() } else { continue },
                    (None, None) => match is.iter_mut().find(|(was, held)| was.is_none() && (held == item || named(item) && alike(held, item))) {
                        // Added by both.
                        Some(both) => {
                            if wins { *both = (Some(at), step(prose, "", &Value::Null, item, &both.1, wins)); }
                            continue;
                        }
                        None => item.clone(),
                    },
                };
                let after = is.iter().enumerate().filter_map(|(n, (was, _))| was.filter(|was| *was < at).map(|was| (was, n))).max().map_or(0, |(_, n)| n + 1);
                is.insert(after, (Some(at), item));
            }
            if wins && emptied && is.is_empty() { return Value::Null; }
            is.into_iter().map(|(_, item)| item).collect()
        }
        _ if wins => wanted.clone(),
        _ => now.clone(),
    }
}

/// What `splices` make of `text`.
pub(super) fn spliced(text: &str, splices: &[Splice]) -> String {
    let mut words: Vec<char> = text.chars().collect();
    for splice in splices {
        let at = (splice.at as usize).min(words.len());
        let delete = (splice.delete as usize).min(words.len() - at);
        words.splice(at..at + delete, splice.insert.chars()).for_each(drop);
    }
    words.into_iter().collect()
}

/// `theirs` and `splices`, both made on `base`, as one.
pub(super) fn merged_words(base: &str, theirs: &str, splices: &[Splice]) -> Result<String, Error> {
    let mut ours = AutoCommit::new();
    let text = ours.put_object(ROOT, "words", ObjType::Text).map_err(invalid)?;
    ours.splice_text(&text, 0, 0, base).map_err(invalid)?;
    let mut other = ours.fork();
    for splice in edits(base, theirs) {
        splice_in(&mut other, &text, &splice)?;
    }
    for splice in splices {
        splice_in(&mut ours, &text, splice)?;
    }
    together(ours, other, &text)
}

/// Splits a dotted box-field path into traversal steps.
///
/// For `enhanced.<model_key>.<field>` paths (e.g. `enhanced.flux.3-klein/image.prompt` or
/// `enhanced.ltx-2.5/generate@org/v1.5.negative_prompt`), `<model_key>` itself may contain dots,
/// so we split on the first `.` and the last `.` to keep the model key intact.
pub(super) fn split_field_path(path: &str) -> Vec<&str> {
    if let Some(rest) = path.strip_prefix("enhanced.") {
        if let Some((model_key, leaf)) = rest.rsplit_once('.')
            && !model_key.is_empty()
            && !leaf.is_empty()
        {
            return vec!["enhanced", model_key, leaf];
        }
        return vec!["enhanced", rest];
    }
    path.split('.').collect()
}

/// What's at `steps` in box `id`'s fields: a field, then the keys and list indexes in it.
fn node_at(doc: &AutoCommit, id: &str, steps: &[String]) -> Option<(AmValue<'static>, ObjId)> {
    let get = |parent: &ObjId, prop: Prop| doc.get(parent, prop).ok().flatten().map(|(value, id)| (value.to_owned(), id));
    let mut found = (AmValue::Object(ObjType::Map), ROOT);
    for step in ["boxes", id, "fields"].into_iter().chain(steps.iter().map(String::as_str)) {
        let prop = match found.0 {
            AmValue::Object(ObjType::List) => Prop::Seq(step.parse().ok()?),
            AmValue::Object(ObjType::Map) => Prop::Map(step.to_owned()),
            _ => return None,
        };
        found = get(&found.1, prop)?;
    }
    Some(found)
}

/// Where the words at `steps` of box `id` in `then` are in `now`, by the row or map that holds them. None: it's gone. Outside a list a name
/// is all there is to go by.
fn place_now(now: &AutoCommit, then: &AutoCommit, id: &str, steps: &[String]) -> Option<Vec<String>> {
    let (_, held) = steps.split_last()?;
    let mut place = steps.to_vec();
    if !held.iter().any(|step| step.parse::<usize>().is_ok()) {
        return Some(place);
    }
    for at in 0..held.len() {
        let was = node_at(then, id, &steps[..=at])?.1;
        match node_at(now, id, &place[..at])? {
            (AmValue::Object(ObjType::List), list) => place[at] = now.list_range(&list, ..).find(|item| item.id() == was)?.index.to_string(),
            _ if node_at(now, id, &place[..=at])?.1 == was => {}
            _ => return None,
        }
    }
    Some(place)
}

/// What the words at `steps` of box `id` say, text or a plain value; nothing is "".
fn words_of(doc: &AutoCommit, id: &str, steps: &[String]) -> Result<String, Error> {
    Ok(match node_at(doc, id, steps) {
        Some((AmValue::Object(ObjType::Text), text)) => doc.text(&text).map_err(invalid)?,
        Some((value, _)) => value.into_string().unwrap_or_default(),
        None => String::new(),
    })
}

/// What `text` says as `one` and `other` merge.
pub(super) fn together(mut one: AutoCommit, mut other: AutoCommit, text: &ObjId) -> Result<String, Error> {
    let sides = [one.get_heads(), other.get_heads()];
    one.merge(&mut other).map_err(invalid)?;
    for (text, at) in joined(&mut one, text, &sides)?.iter().rev() {
        one.splice_text(text, *at, 0, " ").map_err(invalid)?;
    }
    one.text(text).map_err(invalid)
}

/// Where in the texts in `object`, after a merge of `sides`, a space is missing between two words that ran together: one ended and the next began
/// there on every side that had them, a sign only after a space. That happens if one side puts a word where another takes out what stood between,
/// or both write in an empty text.
fn joined(doc: &mut AutoCommit, object: &ObjId, sides: &[Vec<ChangeHash>]) -> Result<Vec<(ObjId, usize)>, Error> {
    let heads = doc.get_heads();
    // What each side says in a text, and for each letter there now, its place in that. Only of texts that no side has as they are.
    let mut texts: BTreeMap<ObjId, Vec<(Vec<char>, Vec<Option<usize>>)>> = BTreeMap::new();
    for (nth, side) in sides.iter().enumerate() {
        for patch in doc.diff_obj(object, side, &heads, true).map_err(invalid)? {
            if !matches!(doc.object_type(&patch.obj), Ok(ObjType::Text)) {
                continue;
            }
            let on = texts.entry(patch.obj.clone()).or_default();
            if on.len() == nth {
                let was: Vec<char> = doc.text_at(&patch.obj, side).map_err(invalid)?.chars().collect();
                let places = (0..was.len()).map(Some).collect();
                on.push((was, places));
            }
            let Some((_, places)) = on.get_mut(nth) else { continue };
            match patch.action {
                PatchAction::SpliceText { index, value, .. } => drop(places.splice(index..index, value.make_string().chars().map(|_| None))),
                PatchAction::DeleteSeq { index, length } => drop(places.drain(index..index + length)),
                _ => {}
            }
        }
    }
    let mut found = vec![];
    for (text, on) in texts.into_iter().filter(|(_, on)| on.len() == sides.len()) {
        let now: Vec<char> = doc.text(&text).map_err(invalid)?.chars().collect();
        found.extend((1..now.len()).filter(|&at| {
            let (last, next) = (now[at - 1], now[at]);
            let ends = |after: &char| !after.is_alphanumeric();
            let starts = |before: &char| if next.is_alphanumeric() { !before.is_alphanumeric() } else { before.is_whitespace() };
            ![last, next].iter().any(|letter| letter.is_whitespace() || alone(*letter))
                && [at - 1, at].iter().all(|at| on.iter().any(|(_, places)| places[*at].is_some()))
                && on.iter().all(|(was, places)| {
                    places[at - 1].is_none_or(|end| was.get(end + 1).is_none_or(ends))
                        && places[at].is_none_or(|start| start.checked_sub(1).is_none_or(|before| starts(&was[before])))
                })
        }).map(|at| (text.clone(), at)));
    }
    Ok(found)
}

/// `splice` on `text`, held to what's there.
fn splice_in(doc: &mut AutoCommit, text: &ObjId, splice: &Splice) -> Result<(), Error> {
    let length = doc.length(text);
    let at = (splice.at as usize).min(length);
    let delete = (splice.delete as usize).min(length - at);
    doc.splice_text(text, at, delete as isize, &splice.insert).map_err(invalid)
}

fn reconcile_map(doc: &mut AutoCommit, object: &ObjId, before: &Value, after: &Value, reused: bool) -> Result<(), Error> {
    let Some(wanted) = after.as_object() else {
        return Err(invalid("logical project root is not a map"));
    };
    let old = before.as_object();
    if reused && let Some(old) = old {
        // The old JSON map is the selected native view of this very object. Sort only
        // removed keys to keep native map deletion order without cloning every key.
        let mut removed: Vec<_> = old.keys().filter(|key| !wanted.contains_key(*key)).collect();
        removed.sort_unstable();
        for key in removed {
            doc.delete(object, key.as_str()).map_err(invalid)?;
        }
        for (key, value) in wanted {
            let previous = old.get(key);
            if previous != Some(value) {
                put_changed(doc, object, Prop::Map(key.clone()), previous, value, false)?;
            }
        }
    } else {
        let keys: Vec<String> = doc.keys(object).collect();
        for key in keys.iter().filter(|key| !wanted.contains_key(*key)) {
            doc.delete(object, key.as_str()).map_err(invalid)?;
        }
        for (key, value) in wanted {
            put(doc, object, Prop::Map(key.clone()), old.and_then(|old| old.get(key)), value, false)?;
        }
    }
    Ok(())
}

fn put(doc: &mut AutoCommit, parent: &ObjId, prop: Prop, before: Option<&Value>, after: &Value, insert: bool) -> Result<(), Error> {
    if before == Some(after) && !insert {
        return Ok(());
    }
    put_changed(doc, parent, prop, before, after, insert)
}

fn put_changed(doc: &mut AutoCommit, parent: &ObjId, prop: Prop, before: Option<&Value>, after: &Value, insert: bool) -> Result<(), Error> {
    match after {
        Value::Object(_) | Value::Array(_) => {
            let kind = if after.is_object() { ObjType::Map } else { ObjType::List };
            let (held, reused) = if insert {
                let Prop::Seq(index) = prop else {
                    return Err(invalid("map insertion requested for a list"));
                };
                (doc.insert_object(parent, index, kind).map_err(invalid)?, false)
            } else {
                match doc.get(parent, prop.clone()).map_err(invalid)? {
                    Some((AmValue::Object(found), held)) if found == kind => (held, true),
                    _ => (doc.put_object(parent, prop.clone(), kind).map_err(invalid)?, false),
                }
            };
            let before = if reused { before } else { None };
            if after.is_object() {
                reconcile_map(doc, &held, before.unwrap_or(&Value::Null), after, reused)?;
            } else {
                let values = after.as_array().expect("array");
                let old = before.and_then(Value::as_array);
                let length = doc.length(&held);
                for (index, value) in values.iter().enumerate() {
                    put(
                        doc,
                        &held,
                        Prop::Seq(index),
                        old.and_then(|old| old.get(index)),
                        value,
                        index >= length,
                    )?;
                }
                for index in (values.len()..length).rev() {
                    doc.delete(&held, index).map_err(invalid)?;
                }
            }
        }
        _ => {
            let scalar = match after {
                Value::Null => ScalarValue::Null,
                Value::Bool(value) => ScalarValue::Boolean(*value),
                Value::String(value) => ScalarValue::Str(value.clone().into()),
                Value::Number(value) if value.is_u64() => ScalarValue::Uint(value.as_u64().expect("unsigned")),
                Value::Number(value) if value.is_i64() => ScalarValue::Int(value.as_i64().expect("signed")),
                Value::Number(value) => ScalarValue::F64(value.as_f64().expect("float")),
                _ => unreachable!("scalar"),
            };
            if insert {
                let Prop::Seq(index) = prop else {
                    return Err(invalid("map insertion requested for a scalar"));
                };
                doc.insert(parent, index, scalar).map_err(invalid)?;
            } else {
                doc.put(parent, prop, scalar).map_err(invalid)?;
            }
        }
    }
    Ok(())
}

/// Whether `asset` carries canonical project state that belongs in Automerge `ROOT["assets"]`
/// (as opposed to host-local-only `tried`/`failed`/`numbered` remnants).
pub(super) fn has_canonical_content(asset: &Asset) -> bool {
    !asset.versions.is_empty()
        || !asset.discarded.is_empty()
        || !asset.films.is_empty()
        || asset.deleted_ms.is_some()
        || asset.held.is_some()
        || !asset.held_media.is_empty()
        || !asset.unread.is_empty()
}

/// Canonical fingerprint of one version excluding host-local `run` and delta-compression layout.
fn canonical_version_sig(asset: &Asset, version: &Version, discarded: bool) -> Value {
    json!({
        "id": version.id,
        "number": version.number,
        "original_number": version.original_number.unwrap_or(version.number),
        "discarded": discarded,
        "inputs": version.inputs,
        "files": version.files,
        "metadata": version.metadata,
        "seed": version.seed,
        "imported": version.imported,
        "seams": version.seams,
        "shot": version.shot,
        "of_shot": version.of_shot,
        "upscale_of": version.upscale_of,
        "run_id": version.run_id,
        "execution_ms": version.execution_ms,
        "tool": version.tool,
        "pickup": version.pickup,
        "turn": version.turn,
        "clips": version.clips,
        "fps": version.fps.to_bits(),
        "without": version.without,
        "warnings": version.warnings,
        "text": asset.text_of(version.number),
        "fields": version.fields,
        "with": version.with,
        "routed": version.routed,
        "inferred_params": version.inferred_params,
        "selected_references": version.selected_references,
        "omitted_references": version.omitted_references,
        "request": version.request,
        "failure": version.failure,
    })
}

fn canonical_asset_sig(key: &str, asset: &Asset) -> Value {
    let mut versions: Vec<(String, Value)> = asset
        .versions
        .iter()
        .chain(&asset.films)
        .map(|v| (v.id.clone(), canonical_version_sig(asset, v, false)))
        .chain(
            asset
                .discarded
                .iter()
                .map(|v| (v.id.clone(), canonical_version_sig(asset, v, true))),
        )
        .collect();
    versions.sort_by(|(a, _), (b, _)| a.cmp(b));
    json!({
        "id": asset.id,
        "name": asset.name,
        "kind": asset.kind,
        "tombstone": key.contains(TOMBSTONE) || asset.deleted_ms.is_some(),
        "deleted_ms": asset.deleted_ms,
        "held": asset.held,
        "held_media": asset.held_media,
        "versions": versions,
        "unread": asset.unread.iter().map(|unread| &unread.id).collect::<BTreeSet<_>>(),
    })
}

fn canonical_assets_map(assets: &BTreeMap<String, Asset>) -> BTreeMap<String, Value> {
    assets
        .iter()
        .filter(|(_, asset)| has_canonical_content(asset))
        .map(|(key, asset)| {
            let id = if asset.id.is_empty() { key.clone() } else { asset.id.clone() };
            (id, canonical_asset_sig(key, asset))
        })
        .collect()
}

/// Whether `before` and `after` differ in any canonical asset/version field that belongs in
/// Automerge `ROOT["assets"]`. Pure host-local mutations (`tried`, `failed`, `numbered`,
/// `Version.run`, non-canonical remnants) return `false`.
pub(super) fn canonical_assets_changed(before: &Lock, after: &Lock) -> bool {
    canonical_assets_map(&before.assets) != canonical_assets_map(&after.assets)
}

/// Compares SQLite `lock_assets`/`versions` against the canonical `ROOT["assets"]` projection
/// for `db::integrity`, ignoring host-local fields (`tried`, `failed`, `numbered`, `Version.run`,
/// and non-canonical local-only remnants).
pub(super) fn canonical_assets_differ(
    sql_assets: &BTreeMap<String, Asset>,
    projected_assets: &BTreeMap<String, Asset>,
) -> Vec<String> {
    let sql_map = canonical_assets_map(sql_assets);
    let doc_map = canonical_assets_map(projected_assets);
    if sql_map == doc_map {
        return Vec::new();
    }
    let mut found = Vec::new();
    for (id, sql_val) in &sql_map {
        match doc_map.get(id) {
            None => found.push(format!("assets[{id}]: present in rows, absent in document")),
            Some(doc_val) if doc_val != sql_val => {
                found.push(format!("assets[{id}]: rows {sql_val} | document {doc_val}"));
            }
            Some(_) => {}
        }
    }
    for id in doc_map.keys().filter(|id| !sql_map.contains_key(*id)) {
        found.push(format!("assets[{id}]: absent in rows, present in document"));
    }
    found
}

fn bare_ext_of(file: &File) -> Option<String> {
    let raw = if !file.ext.is_empty() {
        file.ext.trim_start_matches('.')
    } else {
        Path::new(&file.path).extension().and_then(|e| e.to_str()).unwrap_or("")
    };
    let ext = raw.to_ascii_lowercase();
    (!ext.is_empty() && ext.len() <= 16 && ext.bytes().all(|b| b.is_ascii_alphanumeric()))
        .then_some(ext)
}

/// A version's record, with what the stored one, `existing`, says that this Cozy doesn't know.
#[allow(clippy::too_many_arguments)]
fn version_doc_value(
    version: &Version,
    vid: &str,
    original_number: u32,
    discarded: bool,
    purged: bool,
    full_text: Option<String>,
    lock_files: &BTreeMap<String, File>,
    existing: Option<&Value>,
) -> Value {
    let next = known_version(version, vid, original_number, discarded, purged, full_text, lock_files, existing);
    over(existing, |was| {
        let (read, set) = (decode_version_doc(was, vid, None).ok()?, |key: &str| was[key].as_bool().unwrap_or(false));
        let number = was["original_number"].as_u64().map_or(original_number, |number| number as u32);
        Some(known_version(&read, vid, number, set("discarded"), set("purged"), read.text.clone(), &BTreeMap::new(), Some(was)))
    }, next)
}

#[allow(clippy::too_many_arguments)]
fn known_version(
    version: &Version,
    vid: &str,
    original_number: u32,
    discarded: bool,
    purged: bool,
    full_text: Option<String>,
    lock_files: &BTreeMap<String, File>,
    existing: Option<&Value>,
) -> Value {
    let created_at_ms = existing
        .and_then(|old| old.get("created_at_ms").and_then(Value::as_i64))
        .or(version.created_at_ms)
        .unwrap_or_else(super::now_ms);
    let mut file_exts = existing
        .and_then(|old| old.get("file_exts").and_then(Value::as_object))
        .cloned()
        .unwrap_or_default();
    for sha in version.kept() {
        if let Some(file) = lock_files.get(sha)
            && let Some(ext) = bare_ext_of(file)
        {
            file_exts.insert(sha.clone(), Value::String(ext));
        }
    }
    // Pre-create an empty inner map for every output key in `files` so concurrent edits
    // to distinct metadata keys on the same output share one Automerge Map ObjId.
    let mut metadata = Map::new();
    for output in version.files.keys() {
        metadata.insert(output.clone(), Value::Object(Map::new()));
    }
    for (output, entries) in &version.metadata {
        metadata.insert(output.clone(), Value::Object(entries.clone()));
    }
    let mut map = Map::new();
    map.insert("id".into(), Value::String(vid.to_owned()));
    map.insert("original_number".into(), json!(original_number.max(1)));
    map.insert("created_at_ms".into(), json!(created_at_ms));
    map.insert("files".into(), encoded(&version.files));
    map.insert("file_exts".into(), Value::Object(file_exts));
    map.insert("inputs".into(), Value::String(version.inputs.clone()));
    map.insert("seed".into(), json!(version.seed));
    map.insert("imported".into(), Value::Bool(version.imported));
    map.insert("seams".into(), encoded(&version.seams));
    if version.shot.is_some() {
        map.insert("shot".into(), encoded(&version.shot));
    }
    if version.of_shot.is_some() {
        map.insert("of_shot".into(), encoded(&version.of_shot));
    }
    if version.upscale_of.is_some() {
        map.insert("upscale_of".into(), encoded(&version.upscale_of));
    }
    map.insert("run_id".into(), encoded(&version.run_id));
    map.insert("execution_ms".into(), json!(version.execution_ms));
    map.insert("tool".into(), encoded(&version.tool));
    map.insert("pickup".into(), encoded(&version.pickup));
    if let Some(turn) = &version.turn {
        map.insert("turn".into(), encoded(turn));
    }
    map.insert("clips".into(), encoded(&version.clips));
    map.insert("fps".into(), json!(version.fps));
    map.insert("without".into(), encoded(&version.without));
    map.insert("warnings".into(), encoded(&version.warnings));
    map.insert("text".into(), encoded(&full_text));
    map.insert("fields".into(), encoded(&version.fields));
    if version.with.is_some() {
        map.insert("with".into(), encoded(&version.with));
    }
    map.insert("routed".into(), encoded(&version.routed));
    if !version.inferred_params.is_empty() {
        map.insert("inferred_params".into(), encoded(&version.inferred_params));
    }
    if !version.selected_references.is_empty() {
        map.insert("selected_references".into(), encoded(&version.selected_references));
    }
    if !version.omitted_references.is_empty() {
        map.insert("omitted_references".into(), encoded(&version.omitted_references));
    }
    if version.request.is_some() {
        map.insert("request".into(), encoded(&version.request));
    }
    map.insert("failure".into(), encoded(&version.failure));
    map.insert("discarded".into(), Value::Bool(discarded));
    map.insert("purged".into(), Value::Bool(purged));
    map.insert("metadata".into(), Value::Object(metadata));
    Value::Object(map)
}

fn asset_doc_value(
    key: &str,
    asset: &Asset,
    lock_files: &BTreeMap<String, File>,
    previous: Option<&Value>,
) -> Value {
    let prev_versions = previous.and_then(|old| object(old, "versions"));
    let mut versions = Map::new();
    let mut live_vids = BTreeSet::new();

    for (version, is_discarded) in asset
        .versions
        .iter()
        .chain(&asset.films)
        .map(|v| (v, false))
        .chain(asset.discarded.iter().map(|v| (v, true)))
    {
        if version.id.is_empty() {
            continue;
        }
        live_vids.insert(version.id.clone());
        let old_v = prev_versions.and_then(|map| map.get(&version.id));
        let original_number = old_v
            .and_then(|v| v.get("original_number").and_then(Value::as_u64))
            .map(|n| (n as u32).max(1))
            .unwrap_or_else(|| version.original_number.unwrap_or(version.number).max(1));
        let full_text = asset.text_of(version.number).map(str::to_owned);
        let vdoc = version_doc_value(
            version,
            &version.id,
            original_number,
            is_discarded,
            false,
            full_text,
            lock_files,
            old_v,
        );
        versions.insert(version.id.clone(), vdoc);
    }

    // Any version previously present in Automerge that is no longer in `versions`/`discarded`
    // stays as a monotone `purged: true` tombstone retaining its `original_number` so display
    // numbers are never reused.
    if let Some(prev_versions) = prev_versions {
        for (old_vid, old_v) in prev_versions {
            if live_vids.contains(old_vid) {
                continue;
            }
            let mut tomb = old_v.clone();
            // One this Cozy can't read isn't gone while its box has it.
            if let Some(obj) = tomb.as_object_mut().filter(|_| !asset.unread.iter().any(|unread| unread.id == *old_vid)) {
                obj.insert("purged".into(), Value::Bool(true));
            }
            versions.insert(old_vid.clone(), tomb);
        }
    }

    let mut map = Map::new();
    map.insert("present".into(), Value::Bool(true));
    map.insert("name".into(), Value::String(asset.name.clone()));
    map.insert("kind".into(), Value::String(asset.kind.clone()));
    map.insert("deleted_ms".into(), json!(asset.deleted_ms));
    map.insert("held".into(), json!(asset.held));
    put_media(&mut map, asset);
    if let Some(previous) = previous {
        let own = files_in(previous, "held_media").into_iter().chain(previous["held"].as_str().map(str::to_owned));
        let held = own.filter(|file| asset.deleted_ms.is_some() && !asset.held_media.contains(file) && asset.held.as_ref() != Some(file));
        put_purged(&mut map, files_in(previous, PURGED_MEDIA).into_iter().chain(held).collect());
    }
    if key.contains(TOMBSTONE) && asset.deleted_ms.is_none() {
        map.insert("tombstone".into(), Value::Bool(true));
    }
    map.insert("versions".into(), Value::Object(versions));
    over(previous, |was| Some(only(was, &ASSET)), Value::Object(map))
}

/// Those of `files` that `values` name, by their hash's prefix, as a box's `approved` has no more of it.
fn named_in_values<'a>(values: &[&Value], files: impl IntoIterator<Item = &'a String>) -> BTreeSet<String> {
    let files: BTreeSet<&str> = files.into_iter().map(|file| super::folder::prefix_of(file)).collect();
    let mut named = BTreeSet::new();
    if files.is_empty() { return named; }
    let begins: BTreeSet<u8> = files.iter().filter_map(|file| file.bytes().next()).collect();
    let begins: [bool; 256] = std::array::from_fn(|byte| begins.contains(&(byte as u8)));
    let mut look = |text: &str| hex_runs(text, super::folder::PREFIX, &mut |at| {
        if begins[usize::from(at.as_bytes()[0])] && let Some(file) = files.get(at) { named.insert((*file).to_owned()); }
    });
    values.iter().for_each(|value| each_text(value, &mut look));
    named
}

/// Each word in `value`, and each name of a field.
fn each_text(value: &Value, look: &mut impl FnMut(&str)) {
    match value {
        Value::String(text) => look(text),
        Value::Array(items) => items.iter().for_each(|item| each_text(item, look)),
        Value::Object(fields) => fields.iter().for_each(|(field, value)| {
            look(field);
            each_text(value, look);
        }),
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// Each stretch of `wide` hex digits in `text`. What has none is passed over about `wide` letters at a time.
fn hex_runs(text: &str, wide: usize, found: &mut impl FnMut(&str)) {
    let (bytes, mut from) = (text.as_bytes(), 0);
    while from + wide <= bytes.len() {
        if let Some(other) = (from..from + wide).rev().find(|at| !bytes[*at].is_ascii_hexdigit()) {
            from = other + 1;
            continue;
        }
        let mut end = from + wide;
        found(&text[from..end]);
        while end < bytes.len() && bytes[end].is_ascii_hexdigit() {
            end += 1;
            found(&text[end - wide..end]);
        }
        from = end + 1;
    }
}

/// What this Cozy knows of an asset's record. Its versions are records of their own.
const ASSET: [&str; 9] = ["present", "name", "kind", "deleted_ms", "held", "held_media", PURGED_MEDIA, "tombstone", "versions"];
/// The files that a box named itself and that went for good with it (`held_media` until then), as its `purged` versions are kept. They only ever get more,
/// and count for nothing while anything names them.
const PURGED_MEDIA: &str = "purged_media";

fn put_purged(record: &mut Map<String, Value>, files: BTreeSet<String>) {
    if !files.is_empty() { record.insert(PURGED_MEDIA.into(), json!(files)); }
}

fn files_in(record: &Value, field: &str) -> BTreeSet<String> {
    record.get(field).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).filter(|file| super::folder::valid_sha256(file)).map(str::to_owned).collect()
}

// Keep legacy rows unchanged unless a deleted node pins several project files.
fn put_media(map: &mut Map<String, Value>, asset: &Asset) {
    if asset.held_media.is_empty() {
        map.remove("held_media");
    } else {
        map.insert("held_media".into(), json!(asset.held_media));
    }
}

fn retire_asset_records<'a>(records: &mut Records, live: impl Iterator<Item = &'a str>) {
    let live: BTreeSet<_> = live.collect();
    for (id, row) in records.iter_mut() {
        if live.contains(id.as_str()) {
            continue;
        }
        let needs_retire = present(row)
            || !row["deleted_ms"].is_null()
            || !row["held"].is_null()
            || !row["held_media"].is_null()
            || object(row, "versions").is_some_and(|versions| {
                versions.values().any(|v| !v["purged"].as_bool().unwrap_or(false))
            });
        if !needs_retire {
            continue;
        }
        let row_mut = Arc::make_mut(row);
        row_mut["present"] = Value::Bool(false);
        row_mut["deleted_ms"] = Value::Null;
        let showed = row_mut["held"].take().as_str().map(str::to_owned);
        let purged = files_in(row_mut, PURGED_MEDIA).into_iter().chain(files_in(row_mut, "held_media")).chain(showed).collect();
        let map = row_mut.as_object_mut().expect("asset map");
        map.remove("held_media");
        put_purged(map, purged);
        if let Some(versions) = row_mut.get_mut("versions").and_then(Value::as_object_mut) {
            for v in versions.values_mut() {
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("purged".into(), Value::Bool(true));
                }
            }
        }
    }
}

/// Incremental per-`asset_id`, per-`version_id`, and per-field Automerge writer for `ROOT["assets"]`.
/// Unchanged versions are skipped completely so adding a take or toggling `discarded` is O(1).
fn put_asset_record(
    doc: &mut AutoCommit,
    records: &ObjId,
    id: &str,
    before: Option<&Value>,
    after: &Map<String, Value>,
) -> Result<(), Error> {
    let conflict = doc.get_all(records, id).map_err(invalid)?.len() > 1;
    let (held, reused) = match (!conflict)
        .then(|| doc.get(records, id).map_err(invalid))
        .transpose()?
        .flatten()
    {
        Some((AmValue::Object(ObjType::Map), held)) => (held, true),
        _ => (doc.put_object(records, id, ObjType::Map).map_err(invalid)?, false),
    };
    let old_asset = before.filter(|_| reused).and_then(Value::as_object);
    if let Some(old_map) = old_asset {
        for key in old_map.keys().filter(|key| !after.contains_key(*key)) {
            doc.delete(&held, key.as_str()).map_err(invalid)?;
        }
    } else {
        let keys: Vec<String> = doc.keys(&held).collect();
        for key in keys.iter().filter(|key| !after.contains_key(*key)) {
            doc.delete(&held, key.as_str()).map_err(invalid)?;
        }
    }
    for (key, value) in after {
        let old_val = old_asset.and_then(|m| m.get(key));
        if old_val == Some(value) {
            continue;
        }
        if key == "versions"
            && let Some(wanted_versions) = value.as_object()
        {
            let v_conflict = reused && doc.get_all(&held, "versions").map_err(invalid)?.len() > 1;
            let (versions_obj, v_reused) = match (reused && !v_conflict)
                .then(|| doc.get(&held, "versions").map_err(invalid))
                .transpose()?
                .flatten()
            {
                Some((AmValue::Object(ObjType::Map), obj)) => (obj, true),
                _ => (doc.put_object(&held, "versions", ObjType::Map).map_err(invalid)?, false),
            };
            let old_versions = old_val.filter(|_| v_reused).and_then(Value::as_object);
            if let Some(old_vmap) = old_versions {
                for vid in old_vmap.keys().filter(|vid| !wanted_versions.contains_key(*vid)) {
                    doc.delete(&versions_obj, vid.as_str()).map_err(invalid)?;
                }
            } else if v_reused {
                let keys: Vec<String> = doc.keys(&versions_obj).collect();
                for vid in keys.iter().filter(|vid| !wanted_versions.contains_key(*vid)) {
                    doc.delete(&versions_obj, vid.as_str()).map_err(invalid)?;
                }
            }
            for (vid, v_val) in wanted_versions {
                let old_v = old_versions.and_then(|m| m.get(vid));
                if old_v == Some(v_val) {
                    continue;
                }
                put_version_record(doc, &versions_obj, vid, old_v, v_val)?;
            }
        } else {
            put_changed(doc, &held, Prop::Map(key.clone()), old_val, value, false)?;
        }
    }
    Ok(())
}

fn put_version_record(
    doc: &mut AutoCommit,
    versions: &ObjId,
    vid: &str,
    before: Option<&Value>,
    after: &Value,
) -> Result<(), Error> {
    let Some(wanted) = after.as_object() else {
        return put_changed(doc, versions, Prop::Map(vid.to_owned()), before, after, false);
    };
    let conflict = doc.get_all(versions, vid).map_err(invalid)?.len() > 1;
    let (ver_obj, reused) = match (!conflict)
        .then(|| doc.get(versions, vid).map_err(invalid))
        .transpose()?
        .flatten()
    {
        Some((AmValue::Object(ObjType::Map), obj)) => (obj, true),
        _ => (doc.put_object(versions, vid, ObjType::Map).map_err(invalid)?, false),
    };
    let old_map = before.filter(|_| reused).and_then(Value::as_object);
    if let Some(old_map) = old_map {
        for key in old_map.keys().filter(|key| !wanted.contains_key(*key)) {
            doc.delete(&ver_obj, key.as_str()).map_err(invalid)?;
        }
    } else {
        let keys: Vec<String> = doc.keys(&ver_obj).collect();
        for key in keys.iter().filter(|key| !wanted.contains_key(*key)) {
            doc.delete(&ver_obj, key.as_str()).map_err(invalid)?;
        }
    }
    for (key, value) in wanted {
        let old_val = old_map.and_then(|m| m.get(key));
        if old_val == Some(value) {
            continue;
        }
        put_changed(doc, &ver_obj, Prop::Map(key.clone()), old_val, value, false)?;
    }
    Ok(())
}

struct RawVersionDoc {
    id: String,
    original_number: u32,
    discarded: bool,
    purged: bool,
    raw: Value,
}

struct RawAssetDoc {
    id: String,
    present: bool,
    name: String,
    kind: String,
    deleted_ms: Option<i64>,
    held: Option<String>,
    held_media: BTreeSet<String>,
    purged_media: BTreeSet<String>,
    tombstone: bool,
    versions: BTreeMap<String, RawVersionDoc>,
    /// The record that won, for what this Cozy doesn't know of it.
    won: Value,
}

fn map_objs_at(doc: &AutoCommit, parent: &ObjId, key: &str) -> Vec<ObjId> {
    doc.get_all(parent, key)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|(val, obj)| matches!(val, AmValue::Object(ObjType::Map | ObjType::Table)).then_some(obj))
        .collect()
}

fn has_asset_container_conflict(doc: &AutoCommit) -> bool {
    let assets_objs = map_objs_at(doc, &ROOT, "assets");
    if assets_objs.len() > 1 {
        return true;
    }
    for assets_obj in &assets_objs {
        let keys: Vec<String> = doc.keys(assets_obj).collect();
        for asset_id in keys {
            let asset_objs = map_objs_at(doc, assets_obj, &asset_id);
            if asset_objs.len() > 1 {
                return true;
            }
            for asset_obj in &asset_objs {
                let versions_objs = map_objs_at(doc, asset_obj, "versions");
                if versions_objs.len() > 1 {
                    return true;
                }
                for versions_obj in &versions_objs {
                    let vids: Vec<String> = doc.keys(versions_obj).collect();
                    for vid in vids {
                        let ver_objs = map_objs_at(doc, versions_obj, &vid);
                        if ver_objs.len() > 1 {
                            return true;
                        }
                        for ver_obj in &ver_objs {
                            let meta_objs = map_objs_at(doc, ver_obj, "metadata");
                            if meta_objs.len() > 1 {
                                return true;
                            }
                            for meta_obj in &meta_objs {
                                let outputs: Vec<String> = doc.keys(meta_obj).collect();
                                for out in outputs {
                                    if map_objs_at(doc, meta_obj, &out).len() > 1 {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

/// Reads `ROOT["assets"]` directly from the Automerge document via `get_all` so add-wins
/// monotone `purged` tombstones and any concurrently created maps are unioned losslessly.
fn read_raw_assets_from_doc(doc: &AutoCommit) -> Result<BTreeMap<String, RawAssetDoc>, Error> {
    let assets_objs = map_objs_at(doc, &ROOT, "assets");
    let mut asset_ids = BTreeSet::new();
    for obj in &assets_objs {
        asset_ids.extend(doc.keys(obj));
    }
    let mut out = BTreeMap::new();
    for asset_id in asset_ids {
        let mut asset_objs = Vec::new();
        for assets_obj in &assets_objs {
            asset_objs.extend(map_objs_at(doc, assets_obj, &asset_id));
        }
        if asset_objs.is_empty() {
            continue;
        }
        let mut materialized_assets = Vec::with_capacity(asset_objs.len());
        for obj in &asset_objs {
            materialized_assets.push(materialize(doc, obj, AmValue::Object(ObjType::Map), "", None)?);
        }
        // `get_all` returns alternatives in deterministic OpId order; the last entry matches `doc.get` winner.
        let winner = materialized_assets.last().expect("non-empty");
        let is_present = if materialized_assets.len() > 1 {
            materialized_assets.iter().any(present)
        } else {
            present(winner)
        };
        let name = materialized_assets
            .iter()
            .rev()
            .map(|v| text(v, "name"))
            .find(|s| !s.is_empty())
            .unwrap_or_default();
        let kind = materialized_assets
            .iter()
            .rev()
            .map(|v| text(v, "kind"))
            .find(|s| !s.is_empty())
            .unwrap_or_default();
        let deleted_ms = materialized_assets
            .iter()
            .rev()
            .find_map(|v| v.get("deleted_ms").and_then(Value::as_i64));
        let held = materialized_assets
            .iter()
            .rev()
            .find_map(|v| v.get("held").and_then(Value::as_str).map(str::to_owned));
        let held_media = materialized_assets.iter().flat_map(|v| files_in(v, "held_media")).collect();
        let purged_media = materialized_assets.iter().flat_map(|v| files_in(v, PURGED_MEDIA)).collect();
        let tombstone = materialized_assets
            .iter()
            .any(|v| v.get("tombstone").and_then(Value::as_bool).unwrap_or(false));

        let mut versions_objs = Vec::new();
        for obj in &asset_objs {
            versions_objs.extend(map_objs_at(doc, obj, "versions"));
        }
        let mut vids = BTreeSet::new();
        for obj in &versions_objs {
            vids.extend(doc.keys(obj));
        }

        let mut versions = BTreeMap::new();
        for vid in vids {
            let mut ver_objs = Vec::new();
            for versions_obj in &versions_objs {
                ver_objs.extend(map_objs_at(doc, versions_obj, &vid));
            }
            if ver_objs.is_empty() {
                continue;
            }
            // Add-wins monotone tombstone: if ANY concurrent alternative is `true`, stays `true`.
            let purged = ver_objs.iter().any(|ver_obj| {
                doc.get_all(ver_obj, "purged")
                    .ok()
                    .into_iter()
                    .flatten()
                    .any(|(val, _)| {
                        matches!(val, AmValue::Scalar(s) if matches!(s.as_ref(), ScalarValue::Boolean(true)))
                    })
            });
            let mut mat_vers = Vec::with_capacity(ver_objs.len());
            for obj in &ver_objs {
                mat_vers.push(materialize(doc, obj, AmValue::Object(ObjType::Map), "", None)?);
            }
            let original_number = mat_vers
                .iter()
                .filter_map(|v| v.get("original_number").and_then(Value::as_u64))
                .map(|n| (n as u32).max(1))
                .min()
                .unwrap_or(1);
            let mut raw = mat_vers.pop().expect("non-empty");
            let discarded = raw.get("discarded").and_then(Value::as_bool).unwrap_or(false);

            // Union nested `metadata` maps across all concurrent `ver_obj` / `metadata` / `output` objects
            // so concurrent edits to distinct keys always converge cleanly.
            let mut merged_meta: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
            for ver_obj in &ver_objs {
                for meta_obj in map_objs_at(doc, ver_obj, "metadata") {
                    let outputs: Vec<String> = doc.keys(&meta_obj).collect();
                    for output in outputs {
                        let entry = merged_meta.entry(output.clone()).or_default();
                        for out_obj in map_objs_at(doc, &meta_obj, &output) {
                            if let Value::Object(map) =
                                materialize(doc, &out_obj, AmValue::Object(ObjType::Map), "", None)?
                            {
                                for (k, v) in map {
                                    entry.insert(k, v);
                                }
                            }
                        }
                    }
                }
            }
            if let Some(obj) = raw.as_object_mut() {
                obj.insert("id".into(), Value::String(vid.clone()));
                obj.insert("original_number".into(), json!(original_number));
                obj.insert("purged".into(), Value::Bool(purged));
                obj.insert(
                    "metadata".into(),
                    Value::Object(
                        merged_meta
                            .into_iter()
                            .map(|(k, v)| (k, Value::Object(v)))
                            .collect(),
                    ),
                );
            }
            versions.insert(
                vid.clone(),
                RawVersionDoc {
                    id: vid,
                    original_number,
                    discarded,
                    purged,
                    raw,
                },
            );
        }

        out.insert(
            asset_id.clone(),
            RawAssetDoc {
                id: asset_id,
                present: is_present,
                name,
                kind,
                deleted_ms,
                held,
                held_media,
                purged_media,
                tombstone,
                versions,
                won: materialized_assets.pop().unwrap_or_default(),
            },
        );
    }
    Ok(out)
}

fn merged_asset_records_from_doc(doc: &AutoCommit) -> Result<Records, Error> {
    let raw_assets = read_raw_assets_from_doc(doc)?;
    let mut records = Records::new();
    for (id, asset) in raw_assets {
        let mut versions = Map::new();
        for (vid, v) in asset.versions {
            versions.insert(vid, v.raw);
        }
        let mut map = Map::new();
        map.insert("present".into(), Value::Bool(asset.present));
        map.insert("name".into(), Value::String(asset.name));
        map.insert("kind".into(), Value::String(asset.kind));
        map.insert("deleted_ms".into(), json!(asset.deleted_ms));
        map.insert("held".into(), json!(asset.held));
        if !asset.held_media.is_empty() {
            map.insert("held_media".into(), json!(asset.held_media));
        }
        put_purged(&mut map, asset.purged_media);
        if asset.tombstone && asset.deleted_ms.is_none() {
            map.insert("tombstone".into(), Value::Bool(true));
        }
        map.insert("versions".into(), Value::Object(versions));
        records.insert(id, Arc::new(over(Some(&asset.won), |was| Some(only(was, &ASSET)), Value::Object(map))));
    }
    Ok(records)
}

/// A version by its record in the document: read as its row is (`Version`), or one that can't be read there would be shown until it's saved.
/// Its number is worked out of all of them, and its run is this computer's.
fn decode_version_doc(raw: &Value, id: &str, local_run: Option<u64>) -> Result<Version, Error> {
    let said = raw.as_object().into_iter().flatten().filter(|(key, value)| !value.is_null() && !matches!(key.as_str(), "id" | "number" | "original_number" | "run"));
    let said = serde::de::value::MapDeserializer::<_, serde_json::Error>::new(said.map(|(key, value)| (key.as_str(), value)));
    let mut version = Version::deserialize(said).map_err(|error| invalid(super::unparsed(&error)))?;
    version.metadata.retain(|_, said| !said.is_empty());
    (version.id, version.run) = (id.to_owned(), local_run);
    Ok(version)
}

/// Pure, deterministic display number allocation across all replicas and merge orders.
/// Purged versions still participate in the walk so their display numbers are never reused.
fn project_asset_numbers(
    mut entries: Vec<RawVersionDoc>,
    local_runs: &BTreeMap<String, u64>,
) -> Result<(Vec<Version>, Vec<Version>, u32, Vec<folder::Unread>), Error> {
    entries.sort_by(|a, b| (a.original_number, &a.id).cmp(&(b.original_number, &b.id)));
    let (mut prev, mut own) = (0u32, 0u32);
    let mut last_text: Option<String> = None;
    let mut versions = Vec::new();
    let mut discarded = Vec::new();
    let mut unread = Vec::new();
    for entry in entries {
        let claimed = entry.original_number.max(1);
        let assigned = claimed.max(
            prev.checked_add(1)
                .ok_or_else(|| Error::conflict("vault_take_number", "No free take number."))?,
        );
        prev = assigned;
        // The films of a box's shots and its takes' upscales count on their own.
        if assigned <= folder::FILMS { own = assigned; }
        if entry.purged {
            continue;
        }
        // One that a newer Cozy wrote and this one can't read has its number all the same.
        let Ok(mut take) = decode_version_doc(&entry.raw, &entry.id, local_runs.get(&entry.id).copied()) else {
            unread.push(folder::Unread::of(entry.id, assigned, entry.discarded, entry.raw.to_string()));
            continue;
        };
        take.number = assigned;
        take.original_number = (claimed != assigned).then_some(claimed);
        let full_text = take.text.take().filter(|_| !take.is_beside());
        take.text = full_text.clone().filter(|t| Some(t) != last_text.as_ref());
        last_text = full_text.or(last_text);
        if entry.discarded {
            discarded.push(take);
        } else {
            versions.push(take);
        }
    }
    Ok((versions, discarded, own, unread))
}

fn project_assets_from_doc(
    doc: &AutoCommit,
    projection: &Projection,
    local_assets: &BTreeMap<String, Asset>,
) -> Result<BTreeMap<String, Asset>, Error> {
    let raw_assets = read_raw_assets_from_doc(doc)?;
    let boxes = root_records(projection, "boxes");

    // Index host-local state by immutable `asset.id` so local-only `tried`, `failed`,
    // `numbered`, and `Version.run` survive projection intact.
    let local_by_id: BTreeMap<&str, &Asset> = local_assets
        .values()
        .filter(|asset| !asset.id.is_empty())
        .map(|asset| (asset.id.as_str(), asset))
        .collect();

    let mut tombstones: Vec<(String, Asset)> = Vec::new();
    let mut live_assets: Vec<(String, Asset)> = Vec::new();
    let mut other_assets: Vec<(String, Asset)> = Vec::new();

    for (asset_id, raw) in raw_assets {
        if !raw.present {
            continue;
        }
        let local = local_by_id.get(asset_id.as_str()).copied();
        let local_runs: BTreeMap<String, u64> = local
            .into_iter()
            .flat_map(Asset::on_record)
            .filter_map(|v| Some((v.id.clone(), v.run?)))
            .collect();
        let entries: Vec<RawVersionDoc> = raw.versions.into_values().collect();
        let (versions, discarded, numbered, unread) = project_asset_numbers(entries, &local_runs)?;

        let (films, versions) = versions.into_iter().partition(|version| version.is_beside());
        let mut asset = Asset {
            id: asset_id.clone(),
            name: raw.name,
            kind: raw.kind,
            versions,
            numbered: local.map_or(numbered, |l| numbered.max(l.numbered)),
            discarded,
            films,
            tried: local.and_then(|l| l.tried.clone()),
            failed: local.and_then(|l| l.failed.clone()),
            upscales_failed: local.map(|l| l.upscales_failed.clone()).unwrap_or_default(),
            deleted_ms: raw.deleted_ms,
            held: raw.held,
            held_media: raw.held_media,
            unread,
        };

        if asset.deleted_ms.is_some() || raw.tombstone {
            let base = name_key(&asset.name);
            let base = if base.is_empty() { asset.id.clone() } else { base };
            tombstones.push((format!("{base}{TOMBSTONE}1"), asset));
        } else if let Some(row) = boxes.and_then(|rows| rows.get(&asset.id)).filter(|row| present(row)) {
            let live_name = text(row, "name");
            if !live_name.is_empty() {
                asset.name = live_name;
            }
            let desired = name_key(&asset.name);
            let preferred = if desired.is_empty() { asset.id.clone() } else { desired };
            live_assets.push((preferred, asset));
        } else {
            let desired = name_key(&asset.name);
            let preferred = if desired.is_empty() { asset.id.clone() } else { desired };
            other_assets.push((preferred, asset));
        }
    }

    // Preserve pure local-only remnant assets (no canonical content, not in `ROOT["assets"]`).
    let projected_ids: BTreeSet<String> = tombstones
        .iter()
        .chain(&live_assets)
        .chain(&other_assets)
        .map(|(_, a)| a.id.clone())
        .collect();
    let mut remnants = Vec::new();
    for (key, local) in local_assets {
        if has_canonical_content(local) {
            continue;
        }
        if !local.id.is_empty() && projected_ids.contains(&local.id) {
            continue;
        }
        // The numbers a box gave go with it, whatever name the merge gives it (cl-1573).
        let name = boxes.and_then(|rows| rows.get(&local.id)).filter(|row| present(row)).map(|row| text(row, "name"));
        remnants.push(match name.filter(|name| !name.is_empty()) {
            Some(name) => (name_key(&name), Asset { name, ..local.clone() }),
            None => (key.clone(), local.clone()),
        });
    }

    tombstones.sort_by(|(_, a), (_, b)| a.id.cmp(&b.id));
    live_assets.sort_by(|(_, a), (_, b)| a.id.cmp(&b.id));
    other_assets.sort_by(|(_, a), (_, b)| a.id.cmp(&b.id));

    let mut result = BTreeMap::new();
    for (key, asset) in tombstones {
        super::db::insert_asset_entry(&mut result, key, asset);
    }
    for (key, asset) in live_assets {
        super::db::insert_asset_entry(&mut result, key, asset);
    }
    for (key, asset) in other_assets {
        super::db::insert_asset_entry(&mut result, key, asset);
    }
    for (key, asset) in remnants {
        if !result.contains_key(&key) {
            result.insert(key, asset);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Passing over what has no hash finds what looking at each letter does.
    #[test]
    fn hex_runs_are_all_found() {
        let hash = "0123456789abcdef".repeat(4);
        for text in [String::new(), "decade".into(), "abcdefabcdef".into(), "abcdefabcde".into(), format!("sha256:{hash}"), format!("ü{hash}é {hash}"), format!("a faded façade {}x{hash}.png", &hash[..13]), hash.clone()] {
            let mut found = vec![];
            hex_runs(&text, 12, &mut |at| found.push(at.to_owned()));
            let each = text.split(|c: char| !c.is_ascii_hexdigit()).flat_map(|run| (12..=run.len()).map(|end| run[end - 12..end].to_owned()));
            assert_eq!(found, each.collect::<Vec<_>>(), "{text}");
        }
    }

    #[test]
    fn split_field_path_preserves_dot_containing_enhanced_model_keys() {
        assert_eq!(
            split_field_path("enhanced.flux.3-klein/image.prompt"),
            vec!["enhanced", "flux.3-klein/image", "prompt"]
        );
        assert_eq!(
            split_field_path("enhanced.ltx-2.5/generate@org/model.v1.5.negative_prompt"),
            vec!["enhanced", "ltx-2.5/generate@org/model.v1.5", "negative_prompt"]
        );
        assert_eq!(
            split_field_path("enhanced.sdxl/image.prompt"),
            vec!["enhanced", "sdxl/image", "prompt"]
        );
        assert_eq!(
            split_field_path("sections.0.description"),
            vec!["sections", "0", "description"]
        );
        assert_eq!(split_field_path("prompt"), vec!["prompt"]);
    }

    #[test]
    fn typed_merges_dot_containing_enhanced_model_key_in_automerge_text() {
        let dir = tempfile::tempdir().unwrap();
        let make_stored = |prompt: &str, neg: &str| Stored {
            written: Arc::new(Written {
                head: vec![],
                boxes: vec![Boxed {
                    id: "shot-id".into(),
                    name: "shot".into(),
                    fields: vec![
                        ("tool".into(), json!("flux.3-klein/image")),
                        ("prompt".into(), json!("a fox")),
                        (
                            "enhanced".into(),
                            json!({
                                "flux.3-klein/image": {
                                    "prompt": prompt,
                                    "negative_prompt": neg
                                }
                            }),
                        ),
                    ],
                    at: None,
                }],
            }),
            ..Default::default()
        };

        let stored_v1 = make_stored("a red fox in snow", "blurry");
        let mut doc = Document::new(dir.path());
        doc.initialize(value(
            &stored_v1,
            &[],
            &Value::Null,
            Some(("proj-1".into(), "Test".into())),
        ))
        .unwrap();
        let heads_v1 = doc.heads();

        // Fast path (current heads): splice on dot-containing model_key path.
        let fast = doc
            .typed(
                "shot-id",
                "enhanced.flux.3-klein/image.prompt",
                &heads_v1,
                &[Splice { at: 2, delete: 3, insert: "silver".into() }],
                None,
            )
            .unwrap()
            .unwrap().words;
        assert_eq!(fast, "a silver fox in snow");

        // Concurrent merge path (stale heads): peer appends " at dusk" while local replaces "red" -> "silver".
        let stored_v2 = make_stored("a red fox in snow at dusk", "blurry, lowres");
        doc.update_stored(&stored_v1, &stored_v2, &[]).unwrap();

        let merged_pos = doc
            .typed(
                "shot-id",
                "enhanced.flux.3-klein/image.prompt",
                &heads_v1,
                &[Splice { at: 2, delete: 3, insert: "silver".into() }],
                None,
            )
            .unwrap()
            .unwrap().words;
        assert_eq!(merged_pos, "a silver fox in snow at dusk");

        let merged_neg = doc
            .typed(
                "shot-id",
                "enhanced.flux.3-klein/image.negative_prompt",
                &heads_v1,
                &[Splice { at: 0, delete: 0, insert: "watermark, ".into() }],
                None,
            )
            .unwrap()
            .unwrap().words;
        assert_eq!(merged_neg, "watermark, blurry, lowres");
    }

    /// A choice that was text when words were typed in it, and has been put whole since, has both what was typed and what was put.
    #[test]
    fn typed_words_on_text_put_whole_since() {
        let dir = tempfile::tempdir().unwrap();
        let said = |words: &str| Stored {
            written: Arc::new(Written {
                head: vec![],
                boxes: vec![Boxed { id: "shot-id".into(), name: "shot".into(), fields: vec![("story".into(), json!(words))], at: None }],
            }),
            ..Default::default()
        };
        let mut doc = Document::new(dir.path());
        doc.initialize(value(&said("one two three"), &[], &Value::Null, Some(("proj-1".into(), "Test".into())))).unwrap();
        let fields = ["boxes", "shot-id", "fields"].iter().fold(ROOT, |at, key| doc.doc.get(&at, *key).unwrap().unwrap().1);
        let text = doc.doc.put_object(&fields, "story", ObjType::Text).unwrap();
        doc.doc.splice_text(&text, 0, 0, "one two three").unwrap();
        doc.doc.commit();
        let mut doc = Document::from_automerge(doc.doc, dir.path()).unwrap();
        let heads = doc.heads();
        doc.update_stored(&said("one two three"), &said("one two three four"), &[]).unwrap();
        let words = doc.typed("shot-id", "story", &heads, &[Splice { at: 0, delete: 0, insert: "zero ".into() }], Some("zero one two three")).unwrap().unwrap().words;
        assert_eq!(words, "zero one two three four");
    }

    /// Earlier builds kept every word of a box as text. Such a project opens as it is, a choice in it is whole from its next change on, and a
    /// computer that still runs such a build can't cut it any more.
    #[test]
    fn a_choice_from_an_earlier_build() {
        let dir = tempfile::tempdir().unwrap();
        let said = |ratio: &str| Stored {
            written: Arc::new(Written {
                head: vec![],
                boxes: vec![Boxed { id: "shot-id".into(), name: "shot".into(), fields: vec![("aspect_ratio".into(), json!(ratio))], at: None }],
            }),
            ..Default::default()
        };
        let fields = |doc: &AutoCommit| ["boxes", "shot-id", "fields"].iter().fold(ROOT, |at, key| doc.get(&at, *key).unwrap().unwrap().1);
        let as_text = |doc: &mut AutoCommit, words: &str| {
            let fields = fields(doc);
            let text = match doc.get(&fields, "aspect_ratio").unwrap() {
                Some((AmValue::Object(ObjType::Text), text)) => text,
                _ => doc.put_object(&fields, "aspect_ratio", ObjType::Text).unwrap(),
            };
            let held = doc.text(&text).unwrap();
            edits(&held, words).iter().for_each(|splice| splice_in(doc, &text, splice).unwrap());
            doc.commit();
        };
        let reads = |doc: &Document| written_of(&doc.projection).boxes[0].get("aspect_ratio").cloned().unwrap();
        let mut first = Document::new(dir.path());
        first.initialize(value(&said("16:9"), &[], &Value::Null, Some(("proj-1".into(), "Test".into())))).unwrap();
        as_text(&mut first.doc, "16:9");
        let mut first = Document::from_automerge(first.doc, dir.path()).unwrap();
        assert_eq!(reads(&first), "16:9");
        for other_is_earlier in [false, true] {
            let mut one = Document::from_automerge(first.doc.fork(), dir.path()).unwrap();
            let mut other = Document::from_automerge(first.doc.fork(), dir.path()).unwrap();
            one.update_stored(&said("16:9"), &said("4:3"), &[]).unwrap();
            if other_is_earlier {
                as_text(&mut other.doc, "1:1");
            } else {
                other.update_stored(&said("16:9"), &said("1:1"), &[]).unwrap();
            }
            let (of_one, of_other) = (one.doc.save(), other.doc.save());
            one.merge_incremental(&[of_other]).unwrap();
            other.merge_incremental(&[of_one]).unwrap();
            assert_eq!(reads(&one), reads(&other));
            assert!([json!("4:3"), json!("1:1")].contains(&reads(&one)), "{}", reads(&one));
            as_text(&mut other.doc, "9:16");
            one.merge_incremental(&[other.doc.save()]).unwrap();
            assert_eq!(reads(&one), "9:16");
        }
    }

    /// Earlier builds kept a Character's pins as a second list. Such a project reads as before, one whose lists aren't in step has no pins, and
    /// its next change puts them by photo.
    #[test]
    fn a_character_from_an_earlier_build() {
        let dir = tempfile::tempdir().unwrap();
        let said = |character: Value| Stored {
            written: Arc::new(Written { head: vec![], boxes: vec![Boxed { id: "hero-id".into(), name: "hero".into(), fields: vec![("character".into(), listed(character))], at: None }] }),
            ..Default::default()
        };
        let pin = |of: &str| json!({"sha256": of});
        let looks = json!([{"id": "default"}]);
        for (pins, right) in [
            (json!([pin("a"), null]), json!({"raws": ["<n1.1>", "<n2>"], "rawPins": [pin("a"), null], "looks": looks})),
            (json!([null, null]), json!({"raws": ["<n1.1>", "<n2>"], "looks": looks})),
            (json!([pin("a"), null, null]), json!({"raws": ["<n1.1>", "<n2>"], "looks": looks})),
        ] {
            let mut doc = Document::new(dir.path());
            doc.initialize(value(&said(json!({"raws": ["<n1.1>", "<n2>"], "looks": looks})), &[], &Value::Null, Some(("proj-1".into(), "Test".into())))).unwrap();
            let at = |doc: &AutoCommit| ["boxes", "hero-id", "fields", "character"].iter().fold(ROOT, |at, key| doc.get(&at, *key).unwrap().unwrap().1);
            let character = at(&doc.doc);
            doc.doc.delete(&character, "pins").unwrap();
            put(&mut doc.doc, &character, Prop::Map("rawPins".into()), None, &pins, false).unwrap();
            doc.doc.commit();
            let mut doc = Document::from_automerge(doc.doc, dir.path()).unwrap();
            let reads = |doc: &Document| written_of(&doc.projection).boxes[0].get("character").cloned().unwrap();
            assert_eq!(reads(&doc), right);
            let mut next = right.clone();
            next["looks"][0]["name"] = json!("Default");
            doc.update_stored(&said(right), &said(next.clone()), &[]).unwrap();
            let doc = Document::from_automerge(doc.doc, dir.path()).unwrap();
            assert_eq!(reads(&doc), next);
            assert_eq!(doc.doc.keys(at(&doc.doc)).collect::<Vec<_>>(), ["looks", "pins", "raws"]);
        }
    }
}
