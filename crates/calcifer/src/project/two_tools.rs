//! What a sync makes of a box whose settings two computers changed apart (cl-1738). A value that only one of them changed is that one's. Where the
//! two gave the box different tools, the settings go with the tool that stands, and what the other side had is told of.
use api::calcifer::{node::plain, tool::PLATFORM};
use serde::Deserialize;

use super::*;

/// What the side had whose tool didn't stand: an entry of its own at the root of the document.
const APART: &str = "apart:";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Apart {
    /// Its box, by id.
    id: String,
    /// The fields, the tool among them, as that side had them, where the box says something else.
    pub other: Map<String, Value>,
    /// What the box says there. It's told of as long as it does.
    stands: Map<String, Value>,
}

impl Apart {
    pub(super) fn key(&self) -> String {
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
        Value::Object(fields) => fields.get("ref").and_then(Value::as_str).map_or_else(|| value.to_string(), str::to_owned),
        _ => value.to_string(),
    }
}

/// How a box's fields are set right after a merge.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Put {
    /// A single value.
    Value(ObjId, Prop, Value),
    /// A list or a map as a new one, whatever there is: an item put back in a list would be there twice, if two computers did it apart.
    Anew(ObjId, String, Value),
    Gone(ObjId, Prop),
}

impl Put {
    /// Where it is.
    pub(super) fn place(&self) -> String {
        match self {
            Put::Value(parent, prop, _) | Put::Gone(parent, prop) => format!("{parent} {prop}"),
            Put::Anew(parent, key, _) => format!("{parent} {key}"),
        }
    }

    /// All of it, the same on every computer.
    pub(super) fn leaves(&self) -> String {
        match self {
            Put::Value(.., value) => format!("{} is {value}", self.place()),
            Put::Anew(.., value) => format!("{} is anew {value}", self.place()),
            Put::Gone(..) => format!("{} is gone", self.place()),
        }
    }
}

/// The box's own fields, which no tool brings: these stay by themselves.
fn of_box(field: &str) -> bool {
    field == "character" || PLATFORM.contains(&field) && !["tool", "node_kind", "lora", "models"].contains(&field)
}

/// A state of the document: its heads, the box's fields there, and what its boxes are called now.
pub(super) struct At<'a> {
    pub heads: &'a [ChangeHash],
    pub fields: Option<ObjId>,
    pub called: &'a Side,
}

type Held = Option<(AmValue<'static>, ObjId)>;

impl Document {
    /// Sets right what `one` and `other` made of box `id`'s settings since `was`, and says what the side had whose tool doesn't stand, and which of
    /// `kept` that takes the place of. `now`: the box's fields, as the merge has them.
    pub(super) fn settings_of_both(&self, id: &str, now: &ObjId, was: &At<'_>, one: &At<'_>, other: &At<'_>, kept: &BTreeMap<String, Apart>) -> Result<(Vec<Put>, Option<Apart>, Vec<String>), Error> {
        let (Some(_), Some(_)) = (&one.fields, &other.fields) else { return Ok((vec![], None, vec![])) };
        let look = Settings { doc: &self.doc, was, one, other };
        let [before, mine, theirs] = [was, one, other].map(|at| look.all(at));
        let (before, mine, theirs) = (before?, mine?, theirs?);
        let tool = |fields: &Map<String, Value>| fields.get("tool").and_then(Value::as_str).map(|tool| plain(tool).to_owned()).unwrap_or_default();
        let is = materialize(&self.doc, now, AmValue::Object(ObjType::Map), "", None)?;
        let stands = is.as_object().map(tool).unwrap_or_default();
        let (one_tool, other_tool) = (tool(&mine), tool(&theirs));
        let mut puts = vec![];
        if one_tool == other_tool {
            look.map(now, [was.fields.clone(), one.fields.clone(), other.fields.clone()], None, &mut puts)?;
            return Ok((puts, None, vec![]));
        }
        // The side whose tool stands: which fields it has says which its tool takes.
        let (own, its, others) = if one_tool == stands { (one, &mine, &theirs) } else { (other, &theirs, &mine) };
        let both = tool(&before) != tool(its) && tool(&before) != tool(others);
        let prose = Prose::of(its.get("tool"), self.packages.as_deref());
        let keys: BTreeSet<String> = self.doc.keys(now).chain(its.keys().cloned()).collect();
        for key in keys {
            let held = self.doc.get(now, key.as_str()).map_err(invalid)?.map(|(value, id)| (value.to_owned(), id));
            // Words go by their own rule (`settle_boxes`), where the tool has the field.
            if key == format::ENHANCED || its.contains_key(&key) && look.is_prose(&prose, &key, &held) {
                continue;
            }
            if of_box(&key) {
                look.single_of(now, &key, &held, [was.fields.as_ref(), one.fields.as_ref(), other.fields.as_ref()], None, &mut puts)?;
                continue;
            }
            let Some(value) = its.get(&key).filter(|value| !value.is_null()) else {
                if held.is_some() {
                    puts.push(Put::Gone(now.clone(), Prop::Map(key)));
                }
                continue;
            };
            let changed = before.get(&key) != Some(value);
            let wholly = ["tool", "node_kind"].contains(&&key[..]) || (both || changed) && ["lora", "models"].contains(&&key[..]);
            let side = self.doc.get_at(own.fields.as_ref().expect("fields"), key.as_str(), own.heads).map_err(invalid)?.map(|(value, id)| (value.to_owned(), id));
            let container = value.is_object() || value.is_array();
            if held.is_none() || !container && (both || changed) || wholly {
                look.as_side(now, &key, &held, &side, value, own.heads, &mut puts)?;
            } else if container {
                // It merges by items, and in them each value goes by itself; where both changed one, it's the one of the tool that stands.
                let sides = [was, one, other].map(|at| look.child(at, &key));
                look.inside(&held, sides, Some(own.heads), &mut puts)?;
            } else {
                look.single_of(now, &key, &held, [was.fields.as_ref(), one.fields.as_ref(), other.fields.as_ref()], None, &mut puts)?;
            }
        }
        let changed = |(field, value): &(&String, &Value)| {
            !of_box(field) && *field != "node_kind" && before.get(*field) != Some(*value) && !(its.contains_key(*field) && look.is_prose(&prose, field, &look.child(own, field)))
        };
        let mut other: Map<String, Value> = others.iter().filter(changed).map(|(field, value)| (field.clone(), value.clone())).collect();
        // One that lost before and went on, not knowing of it: this is what it has by now.
        let had = |(field, value): (&String, &Value)| missing(value, before.get(field).unwrap_or(&Value::Null)).is_none();
        let went_on: Vec<_> = kept.iter().filter(|(_, lost)| lost.id == id && lost.other.iter().all(had)).collect();
        for field in went_on.iter().flat_map(|(_, lost)| lost.other.keys()) {
            other.extend(others.get(field).map(|value| (field.clone(), value.clone())));
        }
        Ok((puts, Some(Apart { id: id.to_owned(), other, stands: Map::new() }), went_on.into_iter().map(|(key, _)| key.clone()).collect()))
    }

    pub(super) fn put_right(&mut self, puts: &[Put]) -> Result<(), Error> {
        for put in puts {
            match put {
                Put::Value(parent, prop, value) => put_changed(&mut self.doc, parent, prop.clone(), None, value, false)?,
                Put::Gone(parent, prop) => self.doc.delete(parent, prop.clone()).map_err(invalid)?,
                Put::Anew(parent, key, value) => {
                    if self.doc.get(parent, key.as_str()).map_err(invalid)?.is_some() {
                        self.doc.delete(parent, key.as_str()).map_err(invalid)?;
                    }
                    let prose = Prose::of(None, None);
                    put_node(&mut self.doc, parent, Prop::Map(key.clone()), None, value, false, &prose)?;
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
    pub(super) fn apart_unknown(&self, boxes: &ObjId, sides: &[ChangeHash], called: &[Side]) -> Result<BTreeMap<String, Apart>, Error> {
        let mut found = BTreeMap::new();
        for (key, apart) in self.apart_all() {
            let has: Vec<bool> = sides.iter().map(|side| self.doc.get_at(ROOT, key.as_str(), std::slice::from_ref(side)).is_ok_and(|held| held.is_some())).collect();
            if has.iter().all(|has| *has) {
                continue;
            }
            for nth in (0..sides.len()).filter(|nth| has[*nth]) {
                let heads = std::slice::from_ref(&sides[nth]);
                let at = At { heads, fields: self.fields_at_heads(boxes, &apart.id, heads), called: &called[nth] };
                if apart.holds(&Settings { doc: &self.doc, was: &at, one: &at, other: &at }.all(&at)?) {
                    found.insert(key.clone(), apart.clone());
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

struct Settings<'a> {
    doc: &'a AutoCommit,
    was: &'a At<'a>,
    one: &'a At<'a>,
    other: &'a At<'a>,
}

impl Settings<'_> {
    /// All fields at `at`, each mention as that side meant it.
    fn all(&self, at: &At<'_>) -> Result<Map<String, Value>, Error> {
        let Some(fields) = &at.fields else { return Ok(Map::new()) };
        let Value::Object(mut all) = said_at(self.doc, fields, AmValue::Object(ObjType::Map), at.heads)? else { return Ok(Map::new()) };
        all.iter_mut().for_each(|(field, value)| rename_field_mentions(field, value, &|said| at.called.now(said)));
        Ok(all)
    }

    fn is_prose(&self, prose: &Prose, key: &str, held: &Held) -> bool {
        prose.has(key) || matches!(held, Some((AmValue::Object(ObjType::Text), _))) && prose.keeps(key)
    }

    fn at(&self, side: usize) -> &At<'_> {
        [self.was, self.one, self.other][side]
    }

    fn child(&self, at: &At<'_>, key: &str) -> Held {
        self.doc.get_at(at.fields.as_ref()?, key, at.heads).ok()?.map(|(value, id)| (value.to_owned(), id))
    }

    fn value(&self, side: usize, field: &str, held: &Held) -> Result<Value, Error> {
        let Some((value, id)) = held else { return Ok(Value::Null) };
        let mut value = said_at(self.doc, id, value.clone(), self.at(side).heads)?;
        rename_field_mentions(field, &mut value, &|said| self.at(side).called.now(said));
        Ok(value)
    }

    fn held(&self, parent: Option<&ObjId>, prop: &Prop, side: usize) -> Result<Held, Error> {
        let Some(parent) = parent else { return Ok(None) };
        Ok(self.doc.get_at(parent, prop.clone(), self.at(side).heads).map_err(invalid)?.map(|(value, id)| (value.to_owned(), id)))
    }

    /// Goes through a map as it's now and as the three have it. `stands`: the heads of the side whose tool stands, if they have different ones.
    fn map(&self, now: &ObjId, sides: [Option<ObjId>; 3], stands: Option<&[ChangeHash]>, puts: &mut Vec<Put>) -> Result<(), Error> {
        let mut keys: BTreeSet<String> = self.doc.keys(now).collect();
        for (side, map) in sides.iter().enumerate().skip(1) {
            keys.extend(map.iter().flat_map(|map| self.doc.keys_at(map, self.at(side).heads)));
        }
        for key in keys {
            let held = self.doc.get(now, key.as_str()).map_err(invalid)?.map(|(value, id)| (value.to_owned(), id));
            let prop = Prop::Map(key.clone());
            let each = [self.held(sides[0].as_ref(), &prop, 0)?, self.held(sides[1].as_ref(), &prop, 1)?, self.held(sides[2].as_ref(), &prop, 2)?];
            let text = held.iter().chain(each.iter().flatten()).any(|(value, _)| matches!(value, AmValue::Object(ObjType::Text)));
            if text || OWN_PROSE.contains(&&key[..]) || key == format::ENHANCED {
                continue;
            }
            if matches!(held, Some((AmValue::Object(_), _))) {
                self.inside(&held, each, stands, puts)?;
            } else {
                self.single_of(now, &key, &held, [sides[0].as_ref(), sides[1].as_ref(), sides[2].as_ref()], stands, puts)?;
            }
        }
        Ok(())
    }

    /// The same in a list or a map that all have: a row is the same one where it's the same object.
    fn inside(&self, held: &Held, sides: [Held; 3], stands: Option<&[ChangeHash]>, puts: &mut Vec<Put>) -> Result<(), Error> {
        let Some((AmValue::Object(kind), now)) = held else { return Ok(()) };
        let same = |held: &Held| matches!(held, Some((AmValue::Object(found), _)) if found == kind);
        if !same(&sides[1]) || !same(&sides[2]) {
            return Ok(());
        }
        let ids = sides.map(|held| held.map(|(_, id)| id));
        match kind {
            ObjType::Map => self.map(now, ids, stands, puts),
            ObjType::List => {
                let rows = [0, 1, 2].map(|side| ids[side].iter().flat_map(|list| self.doc.list_range_at(list, .., self.at(side).heads)).map(|item| item.id().to_string()).collect::<BTreeSet<_>>());
                for item in self.doc.list_range(now, ..).collect::<Vec<_>>() {
                    let row = item.id();
                    let there = [0, 1, 2].map(|side| rows[side].contains(&row.to_string()).then(|| row.clone()));
                    if matches!(item.value, ValueRef::Object(ObjType::Map)) && there[1].is_some() && there[2].is_some() {
                        self.map(&row, there, stands, puts)?;
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// A single value: the one's who alone changed it. Where both did, it's left as the merge has it, or is that of the side at `stands`.
    fn single_of(&self, now: &ObjId, key: &str, held: &Held, sides: [Option<&ObjId>; 3], stands: Option<&[ChangeHash]>, puts: &mut Vec<Put>) -> Result<(), Error> {
        let prop = Prop::Map(key.to_owned());
        let mut each = vec![];
        for (side, parent) in sides.into_iter().enumerate() {
            each.push(self.value(side, key, &self.held(parent, &prop, side)?)?);
        }
        let [was, one, other] = &each[..] else { unreachable!("three") };
        if each.iter().any(|value| value.is_object() || value.is_array()) {
            return Ok(());
        }
        let wanted = match () {
            // Two values from before are told of until somebody changes it.
            _ if one == was && other == was => return Ok(()),
            _ if one == other || other == was => one,
            _ if one == was => other,
            _ => match stands {
                Some(heads) if heads == self.one.heads => one,
                Some(_) => other,
                None => return Ok(()),
            },
        };
        let is = match held {
            Some((value, id)) => materialize(self.doc, id, value.clone(), "", None)?,
            None => Value::Null,
        };
        let two = self.several(now, &prop, wanted)?;
        match wanted {
            _ if is == *wanted && !two => {}
            Value::Null if held.is_none() => {}
            // A field that was taken out is no field with nothing in it.
            Value::Null => puts.push(Put::Gone(now.clone(), prop)),
            wanted => puts.push(Put::Value(now.clone(), prop, wanted.clone())),
        }
        Ok(())
    }

    /// Whether the merge holds another value than `value` beside it.
    fn several(&self, parent: &ObjId, prop: &Prop, value: &Value) -> Result<bool, Error> {
        for (held, id) in self.doc.get_all(parent, prop.clone()).map_err(invalid)? {
            if materialize(self.doc, &id, held, "", None)? != *value { return Ok(true) }
        }
        Ok(false)
    }

    /// `key` in `now` as the side at `heads` has it: `value`.
    #[allow(clippy::too_many_arguments)]
    fn as_side(&self, now: &ObjId, key: &str, held: &Held, side: &Held, value: &Value, heads: &[ChangeHash], puts: &mut Vec<Put>) -> Result<(), Error> {
        let mut within = vec![];
        if let (Some(held), Some(side)) = (held, side) && self.same_as(now, Prop::Map(key.to_owned()), held, side, value, heads, &mut within)? {
            puts.append(&mut within);
        } else if value.is_object() || value.is_array() {
            puts.push(Put::Anew(now.clone(), key.to_owned(), value.clone()));
        } else {
            puts.push(Put::Value(now.clone(), Prop::Map(key.to_owned()), value.clone()));
        }
        Ok(())
    }

    /// What makes `held` say `value`, as the side at `heads` has it in `side`, by taking out and putting back values alone. False: it needs more.
    #[allow(clippy::too_many_arguments)]
    fn same_as(&self, parent: &ObjId, prop: Prop, held: &(AmValue<'static>, ObjId), side: &(AmValue<'static>, ObjId), value: &Value, heads: &[ChangeHash], puts: &mut Vec<Put>) -> Result<bool, Error> {
        match (&held.0, &side.0) {
            (AmValue::Object(ObjType::Map), AmValue::Object(ObjType::Map)) if held.1 == side.1 => {
                let Some(fields) = value.as_object() else { return Ok(false) };
                for key in self.doc.keys(&held.1).filter(|key| !fields.contains_key(key)).collect::<Vec<_>>() {
                    puts.push(Put::Gone(held.1.clone(), Prop::Map(key)));
                }
                for (key, value) in fields {
                    let is = self.doc.get(&held.1, key.as_str()).map_err(invalid)?.map(|(value, id)| (value.to_owned(), id));
                    let was = self.doc.get_at(&held.1, key.as_str(), heads).map_err(invalid)?.map(|(value, id)| (value.to_owned(), id));
                    let (Some(is), Some(was)) = (is, was) else {
                        if value.is_object() || value.is_array() { return Ok(false) }
                        puts.push(Put::Value(held.1.clone(), Prop::Map(key.clone()), value.clone()));
                        continue;
                    };
                    if !self.same_as(&held.1, Prop::Map(key.clone()), &is, &was, value, heads, puts)? { return Ok(false) }
                }
                Ok(true)
            }
            (AmValue::Object(ObjType::List), AmValue::Object(ObjType::List)) if held.1 == side.1 => {
                let Some(items) = value.as_array() else { return Ok(false) };
                let mine: Vec<(ObjId, AmValue<'static>)> = self.doc.list_range_at(&side.1, .., heads).map(|item| (item.id(), item.value.into_value().to_owned())).collect();
                let there: Vec<(ObjId, AmValue<'static>)> = self.doc.list_range(&held.1, ..).map(|item| (item.id(), item.value.into_value().to_owned())).collect();
                if !mine.iter().all(|(id, _)| there.iter().any(|(is, _)| is == id)) {
                    return Ok(false);
                }
                for (index, (id, is)) in there.iter().enumerate() {
                    if let Some(at) = mine.iter().position(|(own, _)| own == id) && matches!(is, AmValue::Object(_)) {
                        let (own, was) = &mine[at];
                        if !self.same_as(&held.1, Prop::Seq(index), &(is.clone(), id.clone()), &(was.clone(), own.clone()), &items[at], heads, puts)? { return Ok(false) }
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
