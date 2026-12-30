//! What a sync makes of a box whose settings two computers changed apart (cl-1738). A value that only one of them changed is that one's. Where the
//! two gave the box different tools, the settings go with the tool that stands, and what the other side had is told of.
use std::rc::Rc;

use api::calcifer::{node::plain, tool::PLATFORM};
use serde::Deserialize;

use super::two_texts::Pairs;
use super::*;

/// What the side had whose tool didn't stand: an entry of its own at the root of the document.
const APART: &str = "apart:";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Apart {
    /// Its box, by id.
    id: String,
    /// The fields, the tool among them, as that side had them, where the box says something else.
    other: Map<String, Value>,
    /// What the box says there. It's told of as long as it does.
    stands: Map<String, Value>,
}

impl Apart {
    fn key(&self) -> String {
        let mut key = Sha256::new();
        for part in [&self.id[..], &serde_json::to_string(&self.other).expect("settings")] {
            key.update((part.len() as u64).to_le_bytes());
            key.update(part);
        }
        format!("{APART}{}", &hex::encode(key.finalize())[..32])
    }

    fn row(&self) -> Value {
        serde_json::to_string(self).expect("settings").into()
    }

    /// Only what isn't in `fields`, and what's there in its place.
    fn beside(self, fields: &Map<String, Value>) -> Option<Self> {
        let is = |field: &str| fields.get(field).cloned().unwrap_or_default();
        let other: Map<String, Value> = self.other.into_iter().filter_map(|(field, value)| Some((field.clone(), missing(&value, &is(&field))?))).collect();
        let stands = other.keys().map(|field| (field.clone(), is(field))).collect();
        (!other.is_empty()).then_some(Self { id: self.id, other, stands })
    }

    fn holds(&self, fields: &Map<String, Value>) -> bool {
        self.stands.iter().all(|(field, value)| fields.get(field).unwrap_or(&Value::Null) == value)
    }
}

/// What of `value` isn't in `is`: of a list, its items.
fn missing(value: &Value, is: &Value) -> Option<Value> {
    match (value, is) {
        (Value::Null, _) => None,
        (Value::Array(items), Value::Array(there)) => {
            let left: Vec<Value> = items.iter().filter(|item| !there.contains(item)).cloned().collect();
            (!left.is_empty()).then(|| left.into())
        }
        _ => (value != is).then(|| value.clone()),
    }
}

/// A value as a person is told of it.
fn said(value: &Value) -> String {
    match value {
        Value::String(value) => value.clone(),
        Value::Array(items) => items.iter().map(said).collect::<Vec<_>>().join(", "),
        Value::Object(fields) => match (fields.get("ref").and_then(Value::as_str), fields.get("strength").and_then(Value::as_f64)) {
            (Some(name), Some(strength)) => format!("{name} ({strength})"),
            (Some(name), None) => name.to_owned(),
            _ => value.to_string(),
        },
        _ => value.to_string(),
    }
}

/// How a box's fields are set right after a merge.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Put {
    /// A single value.
    Value(ObjId, Prop, Value),
    /// A list or a map as a new one, whatever there is: an item put back in a list would be there twice, if two computers did it apart. With the
    /// box's tool, which says what in it is prose.
    Anew(ObjId, String, Value, Option<String>),
    Gone(ObjId, Prop),
    /// A single value that more than one side set anew, and what each said: it's left as it is and told of, if the merge says one of these.
    Left(ObjId, Prop, Vec<Value>),
}

impl Put {
    /// Where it is.
    fn place(&self) -> String {
        match self {
            Put::Value(parent, prop, _) | Put::Gone(parent, prop) | Put::Left(parent, prop, _) => format!("{parent} {prop}"),
            Put::Anew(parent, key, ..) => format!("{parent} {key}"),
        }
    }

    /// What the field says with it. None: that isn't decided.
    fn value(&self) -> Option<Value> {
        match self {
            Put::Value(.., value) | Put::Anew(_, _, value, _) => Some(value.clone()),
            Put::Gone(..) => Some(Value::Null),
            Put::Left(..) => None,
        }
    }

    /// All of it, the same on every computer.
    pub(super) fn leaves(&self) -> String {
        match self {
            Put::Value(.., value) => format!("{} is {value}", self.place()),
            Put::Anew(_, _, value, _) => format!("{} is anew {value}", self.place()),
            Put::Gone(..) => format!("{} is gone", self.place()),
            Put::Left(..) => String::new(),
        }
    }
}

/// What is put, in its order, and where each is.
#[derive(Default)]
struct Puts {
    all: Vec<Option<Put>>,
    at: BTreeMap<String, usize>,
}

impl Puts {
    fn get(&self, place: &str) -> Option<&Put> {
        self.all[*self.at.get(place)?].as_ref()
    }

    /// In the place of what was put there before.
    fn set(&mut self, put: Put) {
        let last = self.all.len();
        match *self.at.entry(put.place()).or_insert(last) {
            at if at == last => self.all.push(Some(put)),
            at => self.all[at] = Some(put),
        }
    }

    fn drop(&mut self, place: &str) {
        if let Some(at) = self.at.get(place) { self.all[*at] = None }
    }
}

/// The box's own fields, which no tool brings: these stay by themselves.
fn of_box(field: &str) -> bool {
    field == "character" || PLATFORM.contains(&field) && !["tool", "node_kind", "lora", "models"].contains(&field)
}

/// A state of the document: its heads, the box's fields there, and what its boxes are called now.
pub(super) struct At {
    heads: Vec<ChangeHash>,
    pub(super) fields: Option<ObjId>,
    called: Rc<Side>,
}

/// What was looked up already: where two states parted (`pair`), and what the boxes of a state are called now, by its heads.
pub(super) struct Seen<'a> {
    pub pairs: Pairs,
    pub called: BTreeMap<Vec<ChangeHash>, Rc<Side>>,
    pub boxes: &'a ObjId,
    pub names: &'a Names,
}

type Held = Option<(AmValue<'static>, ObjId)>;

impl Document {
    pub(super) fn at(&self, seen: &mut Seen<'_>, id: &str, heads: &[ChangeHash]) -> At {
        let called = seen.called.entry(heads.to_vec()).or_insert_with(|| Rc::new(self.called_at(seen.boxes, heads, seen.names))).clone();
        At { heads: heads.to_vec(), fields: self.fields_at_heads(seen.boxes, id, heads), called }
    }

    /// Box `id` where `one` and `other` parted, and as each has it. None: only one changed it since, or has it.
    fn parted_at(&mut self, seen: &mut Seen<'_>, id: &str, one: &[ChangeHash], other: &[ChangeHash]) -> Result<Option<[At; 3]>, Error> {
        let (parted, both) = self.pair(&mut seen.pairs, seen.boxes, seen.names, one, other)?;
        if !both.contains(id) {
            return Ok(None);
        }
        let parted = parted.clone();
        let states = [&parted[..], one, other].map(|heads| self.at(seen, id, heads));
        Ok(Some(states).filter(|[_, one, other]| one.fields.is_some() && other.fields.is_some()))
    }

    /// How the settings of the boxes that `sides` changed apart are set right, and what the sides had whose tool doesn't stand, by its key.
    /// In those `opened`, only what's the box's whichever draft is open (`settle_drafts`).
    pub(super) fn settle_settings(&mut self, seen: &mut Seen<'_>, sides: &[ChangeHash], opened: &BTreeSet<String>) -> Result<(Vec<Put>, BTreeMap<String, Apart>), Error> {
        // What's told of already stays so where a side goes on without knowing.
        let kept = self.apart_unknown(seen, sides)?;
        let (mut all, mut apart) = (vec![], kept.clone());
        let mut ids = BTreeSet::new();
        for nth in 1..sides.len() {
            ids.extend(self.pair(&mut seen.pairs, seen.boxes, seen.names, &sides[..nth], &sides[nth..=nth])?.1.iter().cloned());
        }
        for id in &ids {
            let Some(now) = self.fields_at_heads(seen.boxes, id, &self.heads) else { continue };
            let is = materialize(&self.doc, &now, AmValue::Object(ObjType::Map), "", None)?;
            let tool = is.get("tool").cloned();
            let stands = |side: &ChangeHash| {
                let heads = std::slice::from_ref(side);
                let own = self.fields_at_heads(seen.boxes, id, heads).and_then(|fields| said_in(&self.doc, &fields, "tool", heads));
                name_of(own.as_ref()) == name_of(tool.as_ref())
            };
            let (with, without): (Vec<ChangeHash>, Vec<ChangeHash>) = sides.iter().copied().partition(stands);
            let mut puts = Puts::default();
            // What no tool brings goes by the values alone, and so does all between the sides that have the tool that stands. More than two go in
            // pairs: each with what's decided of those before it.
            let (own, brought): (fn(&str) -> bool, fn(&str) -> bool) = match opened.contains(id) {
                true => (|key| of_box(key) && key != format::DRAFTS, |_| false),
                false => (of_box, |key| !of_box(key)),
            };
            for (sides, takes) in [(sides, own), (&with[..], brought)] {
                for nth in 1..sides.len() {
                    let Some([was, one, other]) = self.parted_at(seen, id, &sides[..nth], &sides[nth..=nth])? else { continue };
                    let look = Settings { doc: &self.doc, was: &was, one: &one, other: &other, prose: Prose::of(tool.as_ref(), self.packages.as_deref()) };
                    let had = look.map(&now, [&was, &one, &other].map(|at| at.fields.clone()), false, takes, &mut puts)?;
                    let had = Apart { id: id.clone(), other: had, stands: Map::new() };
                    apart.insert(had.key(), had);
                }
            }
            let mut others = Puts::default();
            for side in without.iter().filter(|_| !with.is_empty() && !opened.contains(id)) {
                let Some([was, own, other]) = self.parted_at(seen, id, &with, std::slice::from_ref(side))? else { continue };
                let look = Settings { doc: &self.doc, was: &was, one: &own, other: &other, prose: Prose::of(tool.as_ref(), self.packages.as_deref()) };
                let (found, had, went_on) = look.of_two_tools(&now, &kept, id, &puts)?;
                // One with nothing in it is taken out (`apart_rows`).
                went_on.into_iter().for_each(|key| _ = apart.entry(key).and_modify(|apart| apart.other.clear()));
                apart.insert(had.key(), had);
                for put in found.all.into_iter().flatten() {
                    let place = put.place();
                    match others.get(&place) {
                        // Two sides want different values there.
                        Some(held) if *held != put => match look.as_it_stands(&put)? {
                            Some(put) => others.set(put),
                            None => others.drop(&place),
                        },
                        _ => others.set(put),
                    }
                }
            }
            for put in others.all.into_iter().flatten() {
                if puts.get(&put.place()).is_none() { puts.set(put) }
            }
            for put in puts.all.into_iter().flatten() {
                let Put::Left(parent, prop, values) = put else {
                    all.push(put);
                    continue;
                };
                let is = self.doc.get(&parent, prop.clone()).map_err(invalid)?.map(|(value, id)| materialize(&self.doc, &id, value, "", None)).transpose()?.unwrap_or_default();
                if values.contains(&is) {
                    continue;
                }
                // The merge says what another side has, or what stood before. The sides that set one of these can have met already: what stood
                // there then still does.
                let key = prop.to_string();
                let says = |heads: &[ChangeHash]| said_in(&self.doc, &parent, &key, heads);
                let own: Vec<ChangeHash> = sides.iter().copied().filter(|side| says(std::slice::from_ref(side)).is_some_and(|value| values.contains(&value))).collect();
                let stood = says(&own);
                let mut values: Vec<Value> = values.into_iter().filter(|value| !value.is_null()).collect();
                if values.is_empty() {
                    continue;
                }
                let value = values.remove(values.iter().position(|value| Some(value) == stood.as_ref()).unwrap_or(0));
                for value in values.into_iter().filter(|_| parent == now) {
                    let had = Apart { id: id.clone(), other: Map::from_iter([(key.clone(), value)]), stands: Map::new() };
                    apart.insert(had.key(), had);
                }
                all.push(Put::Value(parent, prop, value));
            }
        }
        Ok((all, apart))
    }

    pub(super) fn put_right(&mut self, puts: &[Put]) -> Result<(), Error> {
        let packages = self.packages.clone();
        for put in puts {
            match put {
                Put::Value(parent, prop, value) => put_changed(&mut self.doc, parent, prop.clone(), None, value, false)?,
                Put::Gone(parent, prop) => self.doc.delete(parent, prop.clone()).map_err(invalid)?,
                Put::Left(..) => {}
                Put::Anew(parent, key, value, tool) => {
                    if self.doc.get(parent, key.as_str()).map_err(invalid)?.is_some() {
                        self.doc.delete(parent, key.as_str()).map_err(invalid)?;
                    }
                    let tool = tool.clone().map(Value::from);
                    put_node(&mut self.doc, parent, Prop::Map(key.clone()), None, value, false, &Prose::of(tool.as_ref(), packages.as_deref()))?;
                }
            }
        }
        Ok(())
    }

    /// The rows for `found`, by what the boxes say in the end, and which have nothing to tell any more.
    pub(super) fn apart_rows(&self, found: BTreeMap<String, Apart>) -> (BTreeMap<String, Value>, BTreeSet<String>) {
        let fields = |id: &str| root_records(&self.projection, "boxes").and_then(|boxes| boxes.get(id)).filter(|held| present(held)).and_then(|held| object(held, "fields"));
        let (mut rows, mut gone) = (BTreeMap::new(), BTreeSet::new());
        for (key, apart) in found {
            match fields(&apart.id).and_then(|fields| apart.beside(fields)) {
                Some(apart) => _ = rows.insert(key, apart.row()),
                None => _ = gone.insert(key),
            }
        }
        (rows, gone)
    }

    /// Those that one of `sides` tells of and another doesn't have, so that it can have changed the box without knowing.
    fn apart_unknown(&self, seen: &mut Seen<'_>, sides: &[ChangeHash]) -> Result<BTreeMap<String, Apart>, Error> {
        let mut found = BTreeMap::new();
        for (key, apart) in self.apart_all() {
            let (has, not): (Vec<ChangeHash>, Vec<ChangeHash>) = sides.iter().copied().partition(|side| self.doc.get_at(ROOT, key.as_str(), std::slice::from_ref(side)).is_ok_and(|held| held.is_some()));
            for side in has.iter().filter(|_| !not.is_empty()) {
                if apart.holds(&all(&self.doc, &self.at(seen, &apart.id, std::slice::from_ref(side)))?) {
                    found.insert(key.clone(), apart);
                    break;
                }
            }
        }
        Ok(found)
    }

    fn apart_all(&self) -> Vec<(String, Apart)> {
        let rows = self.projection.keys().filter(|key| key.starts_with(APART));
        rows.filter_map(|key| Some((key.clone(), serde_json::from_str(root_value(&self.projection, key)?.as_str()?).ok()?))).collect()
    }

    /// What a person is told of the settings that didn't stand.
    pub(super) fn apart_told(&self, names: &Names) -> Vec<String> {
        let fields = |id: &str| root_records(&self.projection, "boxes").and_then(|boxes| boxes.get(id)).filter(|held| present(held)).and_then(|held| object(held, "fields"));
        let told = self.apart_all().into_iter().filter_map(|(_, apart)| {
            let is = fields(&apart.id).filter(|fields| apart.holds(fields))?;
            let mut other: Vec<String> = apart.other.get("tool").map(|tool| format!("`{}`", said(tool))).into_iter().collect();
            other.extend(apart.other.iter().filter(|(field, _)| *field != "tool").map(|(field, value)| format!("`{field}` {}", said(value))));
            let tool = is.get("tool").map_or_else(|| "no model".to_owned(), |tool| format!("`{}`", said(tool)));
            Some(format!("Two computers changed the model or the settings of {} before they synced. It has {tool} and what goes with it now. The other had {}. (This goes once one of these is changed.)", names.get(&apart.id)?, other.join(", ")))
        });
        told.collect()
    }
}

/// A tool without its release, and a model for each function its words lead to; none counts as one.
fn name_of(tool: Option<&Value>) -> &str {
    let named = tool.and_then(Value::as_str).unwrap_or_default();
    crate::project::migrate::request_vocab::model_of(named).unwrap_or_else(|| plain(named))
}

pub(super) fn said_in(doc: &AutoCommit, parent: &ObjId, key: &str, heads: &[ChangeHash]) -> Option<Value> {
    let (value, id) = doc.get_at(parent, key, heads).ok()??;
    said_at(doc, &id, value, heads).ok()
}

/// All fields at `at`, each mention as that side meant it.
pub(super) fn all(doc: &AutoCommit, at: &At) -> Result<Map<String, Value>, Error> {
    let Some(fields) = &at.fields else { return Ok(Map::new()) };
    let Value::Object(mut all) = said_at(doc, fields, AmValue::Object(ObjType::Map), &at.heads)? else { return Ok(Map::new()) };
    all.iter_mut().for_each(|(field, value)| rename_field_mentions(field, value, &|said| at.called.now(said)));
    Ok(all)
}

/// One box as two sides have it, and where they parted. If they have different tools, it's `one`'s that stands.
struct Settings<'a> {
    doc: &'a AutoCommit,
    was: &'a At,
    one: &'a At,
    other: &'a At,
    /// What the tool that stands marks.
    prose: Prose<'a>,
}

impl Settings<'_> {
    /// What `one`, whose tool stands, makes of box `id`, whose fields are at `now` in the merge: which fields it has says which its tool takes. And
    /// what `other` had, and which of `kept` that takes the place of. `decided`: what the sides with that tool made of it already.
    fn of_two_tools(&self, now: &ObjId, kept: &BTreeMap<String, Apart>, id: &str, decided: &Puts) -> Result<(Puts, Apart, Vec<String>), Error> {
        let [before, mut its, others] = [all(self.doc, self.was)?, all(self.doc, self.one)?, all(self.doc, self.other)?];
        let settled = |key: &str| decided.get(&format!("{now} {}", Prop::Map(key.to_owned()))).and_then(Put::value);
        for key in self.doc.keys(now).chain(its.keys().cloned().collect::<Vec<_>>()).collect::<BTreeSet<_>>() {
            match settled(&key) {
                Some(Value::Null) => _ = its.remove(&key),
                Some(value) => _ = its.insert(key, value),
                None => {}
            }
        }
        // With another tool of its own, the other side says nothing for this one.
        let both = name_of(before.get("tool")) != name_of(others.get("tool"));
        let mut puts = Puts::default();
        for key in self.doc.keys(now).chain(its.keys().cloned()).collect::<BTreeSet<_>>() {
            let held = self.held_now(now, &key)?;
            // Words go by their own rule (`settle_boxes`), where the tool has the field.
            if key == format::ENHANCED || of_box(&key) || settled(&key).is_some() || its.contains_key(&key) && self.is_prose(&key, &held) {
                continue;
            }
            let given = |fields: &Map<String, Value>| fields.get(&key).filter(|value| !value.is_null()).cloned();
            let (value, changed) = (given(&its), given(&its) != given(&before));
            let Some(value) = value else {
                // One that the change of tool took out. One that neither had is the other's.
                if held.is_some() && (both || changed) {
                    puts.set(Put::Gone(now.clone(), Prop::Map(key)));
                }
                continue;
            };
            let whole = !(value.is_object() || value.is_array()) || ["lora", "models"].contains(&&key[..]);
            if ["tool", "node_kind"].contains(&&key[..]) || whole && (both || changed) || both && given(&others).is_none() {
                self.as_one(now, &key, &held, &value, &mut puts)?;
            } else {
                self.field(now, &key, &held, &[self.was, self.one, self.other].map(|at| self.child(at, &key)), true, &mut puts)?;
            }
        }
        let changed = |(field, value): &(&String, &Value)| {
            !of_box(field) && *field != "node_kind" && before.get(*field) != Some(*value) && !(its.contains_key(*field) && self.is_prose(field, &self.child(self.one, field)))
        };
        let mut other: Map<String, Value> = others.iter().filter(changed).map(|(field, value)| (field.clone(), value.clone())).collect();
        // One that lost before and went on, not knowing of it: this is what it has by now.
        let had = |(field, value): (&String, &Value)| missing(value, before.get(field).unwrap_or(&Value::Null)).is_none();
        let went_on: Vec<_> = kept.iter().filter(|(_, lost)| lost.id == id && lost.other.iter().all(had)).collect();
        for field in went_on.iter().flat_map(|(_, lost)| lost.other.keys()) {
            other.extend(others.get(field).map(|value| (field.clone(), value.clone())));
        }
        Ok((puts, Apart { id: id.to_owned(), other, stands: Map::new() }, went_on.into_iter().map(|(key, _)| key.clone()).collect()))
    }

    /// What `one` has where `put` puts something. None: it has no such place, or the merge has the same there.
    fn as_it_stands(&self, put: &Put) -> Result<Option<Put>, Error> {
        let (Put::Value(parent, Prop::Map(key), _) | Put::Gone(parent, Prop::Map(key)) | Put::Anew(parent, key, ..)) = put else { return Ok(None) };
        let value = self.value(1, key, &self.held(Some(parent), &Prop::Map(key.clone()), 1)?)?;
        let mut puts = Puts::default();
        self.put(parent, key, &self.held_now(parent, key)?, value, &mut puts)?;
        Ok(puts.all.pop().flatten())
    }

    fn is_prose(&self, key: &str, held: &Held) -> bool {
        self.prose.has(key) || matches!(held, Some((AmValue::Object(ObjType::Text), _))) && self.prose.keeps(key)
    }

    fn at(&self, side: usize) -> &At {
        [self.was, self.one, self.other][side]
    }

    fn child(&self, at: &At, key: &str) -> Held {
        self.doc.get_at(at.fields.as_ref()?, key, &at.heads).ok()?.map(|(value, id)| (value.to_owned(), id))
    }

    fn value(&self, side: usize, field: &str, held: &Held) -> Result<Value, Error> {
        let Some((value, id)) = held else { return Ok(Value::Null) };
        let mut value = said_at(self.doc, id, value.clone(), &self.at(side).heads)?;
        rename_field_mentions(field, &mut value, &|said| self.at(side).called.now(said));
        Ok(value)
    }

    fn held(&self, parent: Option<&ObjId>, prop: &Prop, side: usize) -> Result<Held, Error> {
        let Some(parent) = parent else { return Ok(None) };
        Ok(self.doc.get_at(parent, prop.clone(), &self.at(side).heads).map_err(invalid)?.map(|(value, id)| (value.to_owned(), id)))
    }

    fn held_now(&self, now: &ObjId, key: &str) -> Result<Held, Error> {
        Ok(self.doc.get(now, key).map_err(invalid)?.map(|(value, id)| (value.to_owned(), id)))
    }

    /// Goes through a map as it's now and as the three have it. `stands`: `one`'s value does where both changed it. Gives what one side made of a
    /// list that didn't stand (`field`), by its key.
    fn map(&self, now: &ObjId, sides: [Option<ObjId>; 3], stands: bool, takes: fn(&str) -> bool, puts: &mut Puts) -> Result<Map<String, Value>, Error> {
        let mut keys: BTreeSet<String> = self.doc.keys(now).collect();
        for (side, map) in sides.iter().enumerate().skip(1) {
            keys.extend(map.iter().flat_map(|map| self.doc.keys_at(map, &self.at(side).heads)));
        }
        let mut lost = Map::new();
        for key in keys.into_iter().filter(|key| takes(key) && !OWN_PROSE.contains(&&key[..]) && key != format::ENHANCED) {
            let prop = Prop::Map(key.clone());
            let each = [self.held(sides[0].as_ref(), &prop, 0)?, self.held(sides[1].as_ref(), &prop, 1)?, self.held(sides[2].as_ref(), &prop, 2)?];
            let other = self.field(now, &key, &self.held_now(now, &key)?, &each, stands, puts)?;
            lost.extend(other.map(|other| (key, other)));
        }
        Ok(lost)
    }

    /// The same in a list or a map that is one object on both sides, and so is each row that's in both.
    fn inside(&self, kind: ObjType, now: &ObjId, sides: &[Held; 3], stands: bool, puts: &mut Puts) -> Result<(), Error> {
        let there = |side: usize| sides[side].as_ref().filter(|(value, id)| matches!(value, AmValue::Object(found) if *found == kind) && id == now).map(|(_, id)| id.clone());
        let ids = [0, 1, 2].map(there);
        if kind == ObjType::Map {
            self.map(now, ids, stands, |_| true, puts)?;
        } else if kind == ObjType::List {
            let rows = [0, 1, 2].map(|side| ids[side].iter().flat_map(|list| self.doc.list_range_at(list, .., &self.at(side).heads)).map(|item| item.id().to_string()).collect::<BTreeSet<_>>());
            for item in self.doc.list_range(now, ..).collect::<Vec<_>>() {
                let row = item.id();
                let there = [0, 1, 2].map(|side| rows[side].contains(&row.to_string()).then(|| row.clone()));
                if matches!(item.value, ValueRef::Object(ObjType::Map)) && there[1].is_some() && there[2].is_some() {
                    self.map(&row, there, stands, |_| true, puts)?;
                }
            }
        }
        Ok(())
    }

    /// One field: the one's who alone changed it. Where both did, a single value is left as the merge has it, or is `one`'s if that `stands`. A list
    /// or a map merges by items as long as it's one object. If one side has another, as it was put anew or taken out, what's changed in the old one
    /// is in none that anybody sees. So it goes by what the sides say then, and where both changed it, by what the two changes make of it. Gives
    /// what the other side made of it in that case. What's in `puts` already is what was decided of the sides that `one` is. Text has a rule of its
    /// own.
    fn field(&self, now: &ObjId, key: &str, held: &Held, sides: &[Held; 3], stands: bool, puts: &mut Puts) -> Result<Option<Value>, Error> {
        let any = |of: fn(&AmValue<'static>) -> bool| held.iter().chain(sides.iter().flatten()).any(|(value, _)| of(value));
        let single = !any(|value| matches!(value, AmValue::Object(_)));
        let decided = puts.get(&format!("{now} {}", Prop::Map(key.to_owned()))).cloned();
        if any(|value| matches!(value, AmValue::Object(ObjType::Text))) {
            return Ok(None);
        }
        if let Some(Put::Left(parent, prop, mut values)) = decided {
            let (was, other) = (self.value(0, key, &sides[0])?, self.value(2, key, &sides[2])?);
            if single && other != was && !values.contains(&other) {
                values.push(other);
                puts.set(Put::Left(parent, prop, values));
            }
            return Ok(None);
        }
        let object = |held: &Held| held.as_ref().and_then(|(value, id)| match value {
            AmValue::Object(kind) => Some((*kind, id.clone())),
            _ => None,
        });
        if decided.is_none() && let Some((kind, id)) = object(held) && [1, 2].iter().all(|side| object(&sides[*side]).is_some_and(|(_, own)| own == id)) {
            self.inside(kind, &id, sides, stands, puts)?;
            return Ok(None);
        }
        // Of two Characters, or two cuts made where there was none, one stands: together they're neither.
        if !single && (of_box(key) || key == "tracks" && sides[0].is_none()) {
            return Ok(None);
        }
        let decided = decided.and_then(|put| put.value());
        let settled = decided.is_some();
        let (was, other) = (self.value(0, key, &sides[0])?, self.value(2, key, &sides[2])?);
        let one = decided.map_or_else(|| self.value(1, key, &sides[1]), Ok)?;
        let mut lost = None;
        let wanted = match () {
            // As it was decided. And two values from before are told of until somebody changes it.
            _ if other == was && (settled || single && one == was) => return Ok(None),
            _ if one == other || other == was => one,
            _ if one == was => other,
            _ if single && !stands => {
                puts.set(Put::Left(now.clone(), Prop::Map(key.to_owned()), vec![one, other]));
                return Ok(None);
            }
            _ if single => one,
            _ => {
                let first = stands || object(held).is_none() || object(held) == object(&sides[1]);
                let (mine, others) = if first { (one, other) } else { (other, one) };
                lost = missing(&others, &was);
                saved_over(&self.prose, key, &was, &mine, &others)
            }
        };
        self.put(now, key, held, wanted, puts)?;
        Ok(lost)
    }

    /// Puts `wanted` in `now`, if the merge says another there, or has another beside it.
    fn put(&self, now: &ObjId, key: &str, held: &Held, wanted: Value, puts: &mut Puts) -> Result<(), Error> {
        let prop = Prop::Map(key.to_owned());
        let same = match held {
            Some((value, id)) => materialize(self.doc, id, value.clone(), "", None)? == wanted && !self.several(now, &prop, &wanted)?,
            None => wanted.is_null(),
        };
        if same {
            puts.drop(&format!("{now} {prop}"));
        } else if wanted.is_null() {
            // A field that was taken out is no field with nothing in it.
            puts.set(Put::Gone(now.clone(), prop));
        } else {
            puts.set(self.anew(now, key, wanted));
        }
        Ok(())
    }

    fn anew(&self, now: &ObjId, key: &str, value: Value) -> Put {
        match value {
            Value::Array(_) | Value::Object(_) => Put::Anew(now.clone(), key.to_owned(), value, self.prose.tool.map(str::to_owned)),
            value => Put::Value(now.clone(), Prop::Map(key.to_owned()), value),
        }
    }

    /// Whether the merge holds another value than `value` beside it.
    fn several(&self, parent: &ObjId, prop: &Prop, value: &Value) -> Result<bool, Error> {
        for (held, id) in self.doc.get_all(parent, prop.clone()).map_err(invalid)? {
            if materialize(self.doc, &id, held, "", None)? != *value { return Ok(true) }
        }
        Ok(false)
    }

    /// `key` in `now` as `one` has it: `value`.
    fn as_one(&self, now: &ObjId, key: &str, held: &Held, value: &Value, puts: &mut Puts) -> Result<(), Error> {
        let mut within = vec![];
        let same = match (held, self.child(self.one, key)) {
            (Some(held), Some(own)) => self.same_as(now, Prop::Map(key.to_owned()), held, &own, value, &mut within)?,
            _ => false,
        };
        if !same { within = vec![self.anew(now, key, value.clone())] }
        within.into_iter().for_each(|put| puts.set(put));
        Ok(())
    }

    /// What makes `held` say `value`, as `one` has it in `side`, by taking out and putting back values alone. False: it needs more.
    fn same_as(&self, parent: &ObjId, prop: Prop, held: &(AmValue<'static>, ObjId), side: &(AmValue<'static>, ObjId), value: &Value, puts: &mut Vec<Put>) -> Result<bool, Error> {
        match (&held.0, &side.0) {
            (AmValue::Object(ObjType::Map), AmValue::Object(ObjType::Map)) if held.1 == side.1 => {
                let Some(fields) = value.as_object() else { return Ok(false) };
                for key in self.doc.keys(&held.1).filter(|key| !fields.contains_key(key)).collect::<Vec<_>>() {
                    puts.push(Put::Gone(held.1.clone(), Prop::Map(key)));
                }
                for (key, value) in fields {
                    let is = self.doc.get(&held.1, key.as_str()).map_err(invalid)?.map(|(value, id)| (value.to_owned(), id));
                    let was = self.doc.get_at(&held.1, key.as_str(), &self.one.heads).map_err(invalid)?.map(|(value, id)| (value.to_owned(), id));
                    let (Some(is), Some(was)) = (is, was) else {
                        if value.is_object() || value.is_array() { return Ok(false) }
                        puts.push(Put::Value(held.1.clone(), Prop::Map(key.clone()), value.clone()));
                        continue;
                    };
                    if !self.same_as(&held.1, Prop::Map(key.clone()), &is, &was, value, puts)? { return Ok(false) }
                }
                Ok(true)
            }
            (AmValue::Object(ObjType::List), AmValue::Object(ObjType::List)) if held.1 == side.1 => {
                let Some(items) = value.as_array() else { return Ok(false) };
                let mine: Vec<(ObjId, AmValue<'static>)> = self.doc.list_range_at(&side.1, .., &self.one.heads).map(|item| (item.id(), item.value.into_value().to_owned())).collect();
                let there: Vec<(ObjId, AmValue<'static>)> = self.doc.list_range(&held.1, ..).map(|item| (item.id(), item.value.into_value().to_owned())).collect();
                if !mine.iter().all(|(id, _)| there.iter().any(|(is, _)| is == id)) {
                    return Ok(false);
                }
                for (index, (id, is)) in there.iter().enumerate() {
                    if let Some(at) = mine.iter().position(|(own, _)| own == id) && matches!(is, AmValue::Object(_)) {
                        let (own, was) = &mine[at];
                        if !self.same_as(&held.1, Prop::Seq(index), &(is.clone(), id.clone()), &(was.clone(), own.clone()), &items[at], puts)? { return Ok(false) }
                    }
                }
                // From the end, so that each place is still the one it was.
                for (index, _) in there.iter().enumerate().rev().filter(|(_, (id, _))| !mine.iter().any(|(own, _)| own == id)) {
                    puts.push(Put::Gone(held.1.clone(), Prop::Seq(index)));
                }
                Ok(true)
            }
            (AmValue::Object(_), _) | (_, AmValue::Object(_)) if value.is_object() || value.is_array() => Ok(false),
            _ => {
                let is = materialize(self.doc, &held.1, held.0.clone(), "", None)?;
                if is != *value || self.several(parent, &prop, value)? {
                    puts.push(Put::Value(parent.clone(), prop, value.clone()));
                }
                Ok(true)
            }
        }
    }
}
