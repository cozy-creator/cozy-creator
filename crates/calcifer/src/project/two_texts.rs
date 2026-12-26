//! A text that two computers each wrote anew before they synced (cl-1574). One of the two stands whole, the same on every computer; the other is
//! kept beside it, so that the project's warnings name it and Undo brings it.
use api::calcifer::node::plain;
use serde::Deserialize;

use super::super::{edits::{Merged, anew, merged}, written::text_renamed};
use super::two_tools::{Apart, At, Put};
use super::*;

/// A text that didn't stand has an entry of its own at the root of the document, which a build that doesn't know it carries along.
const BESIDE: &str = "beside:";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(in crate::project) struct Lost {
    /// Its box, by id.
    pub id: String,
    /// The box's field that it was in.
    pub field: String,
    pub text: String,
    /// What stands in its place. It's told of as long as the field says this, so nobody has to take the entry out.
    pub stands: String,
}

impl Lost {
    fn key(&self) -> String {
        key_of(&self.id, &self.field, &self.text)
    }

    fn row(&self) -> Value {
        serde_json::to_string(self).expect("words").into()
    }
}

fn key_of(id: &str, field: &str, text: &str) -> String {
    let mut key = Sha256::new();
    for part in [id, field, text] {
        key.update((part.len() as u64).to_le_bytes());
        key.update(part);
    }
    format!("{BESIDE}{}", &hex::encode(key.finalize())[..32])
}

/// Where two sides parted, and the boxes that both changed since, by their heads.
type Pairs = BTreeMap<(Vec<ChangeHash>, Vec<ChangeHash>), (Vec<ChangeHash>, BTreeSet<String>)>;

/// A box, by id, and the keys to a text in its fields.
type Place = (String, Vec<String>);

/// One text as both sides have it.
struct Both {
    /// Where it is in its box: a field, or a key in one.
    steps: Vec<String>,
    /// The map it's in now.
    parent: ObjId,
    was: String,
    one: String,
    other: String,
    /// Not one text object on both sides, so the merge has put nothing of the two together.
    apart: bool,
    /// One side has no such field any more; whether it's the other one.
    gone: Option<bool>,
}

impl Both {
    /// A person wrote it. An enhanced prompt and a chat's thoughts are a model's.
    fn written(&self) -> bool {
        self.steps[0] != format::ENHANCED && self.steps.last().is_some_and(|key| key != "thinking")
    }

    fn becomes(&self) -> Merged {
        match merged(&self.was, &self.one, &self.other) {
            Merged::Letters if !self.written() => Merged::Two { one: true, other: true },
            becomes => becomes,
        }
    }
}

impl Document {
    /// Decides each text that `sides` changed apart, where it's two texts now and not two changes of one, and which of a box's settings stand
    /// (`settings_of_both`). It goes by what the sides say at the place, not by how the merge put it together. The other words are parted
    /// (`part_words`). After `settle_names`. Whether it changed any.
    pub(in crate::project) fn settle_boxes(&mut self, sides: &[ChangeHash]) -> Result<bool, Error> {
        let mut sides = sides.to_vec();
        sides.sort_unstable();
        let Some(boxes) = self.doc.get(ROOT, "boxes").map_err(invalid)?.filter(|_| sides.len() > 1).map(|(_, boxes)| boxes) else { return Ok(false) };
        let (names, kept) = (self.names(), self.entries());
        // By box and place: the map it's in, and what it has to say.
        let mut stands: BTreeMap<Place, (ObjId, String)> = BTreeMap::new();
        // The texts that don't stand there, and those that one of them has become since.
        let (mut beside, mut gone): (BTreeMap<Place, (ObjId, BTreeSet<String>)>, BTreeSet<String>) = (BTreeMap::new(), BTreeSet::new());
        let mut pairs = Pairs::new();
        // More than two go in pairs: each with what's decided of those before it.
        for nth in 1..sides.len() {
            let (before, side) = (&sides[..nth], &sides[nth..=nth]);
            let (parted, mut both) = self.pair(&mut pairs, &boxes, &names, before, side)?;
            let knows = |lost: &Lost, heads: &[ChangeHash]| self.doc.get_at(ROOT, lost.key(), heads).is_ok_and(|held| held.is_some());
            // Also where all that one of them changed is what it tells of.
            both.extend(kept.iter().filter(|lost| names.contains_key(&lost.id) && knows(lost, before) != knows(lost, side)).map(|lost| lost.id.clone()));
            if both.is_empty() {
                continue;
            }
            let heads = [&parted[..], before, side];
            let called = heads.map(|heads| self.called_at(&boxes, heads, &names));
            for id in both {
                let mut texts = self.texts_of_both(&boxes, &id, heads)?;
                for text in &mut texts {
                    // Each side's mentions as it meant them: a sync can have given a box another name.
                    if text.steps[0] != format::ENHANCED {
                        for (words, called) in [&mut text.was, &mut text.one, &mut text.other].into_iter().zip(&called) {
                            *words = text_renamed(words, &|said| called.now(said));
                        }
                    }
                    if let Some((_, words)) = stands.get(&(id.clone(), text.steps.clone())) {
                        (text.one, text.apart) = (words.clone(), true);
                    }
                }
                let one_stands = one_stands(&texts);
                for text in texts {
                    let (becomes, written, place) = (text.becomes(), text.written(), (id.clone(), text.steps.clone()));
                    // One that lost before is told of beside what stands by now, if one side changed that and didn't know of the other.
                    for lost in kept.iter().filter(|lost| lost.id == id && lost.field == text.steps[0] && lost.text != text.was) {
                        if text.one == lost.stands && knows(lost, before) && !knows(lost, side) || text.other == lost.stands && knows(lost, side) && !knows(lost, before) {
                            beside.entry(place.clone()).or_insert_with(|| (text.parent.clone(), BTreeSet::new())).1.insert(lost.text.clone());
                        }
                    }
                    // Changed on one side only: the merge has it as it is there.
                    if !text.apart && (text.one == text.was || text.other == text.was) {
                        continue;
                    }
                    let Both { parent, was, one, other, apart, .. } = text;
                    let words = match becomes {
                        Merged::One => one,
                        Merged::Other => other,
                        Merged::Letters if apart => merged_words(&was, &one, &edits(&was, &other))?,
                        Merged::Letters => continue,
                        Merged::Two { .. } => {
                            let (words, text) = if one_stands { (one, other) } else { (other, one) };
                            if written {
                                // One that lost before and went on, not knowing of it: this is what it says by now.
                                gone.insert(key_of(&id, &place.1[0], &was));
                                beside.entry(place.clone()).or_insert_with(|| (parent.clone(), BTreeSet::new())).1.insert(text);
                            }
                            words
                        }
                    };
                    stands.insert(place, (parent, words));
                }
            }
        }
        let (settings, apart) = self.settle_settings(&mut pairs, &boxes, &names, &sides)?;
        let mut puts = vec![];
        for ((_, steps), (parent, words)) in stands {
            if self.words_in(&parent, &steps)? != words {
                puts.push((parent, steps.into_iter().next_back().expect("a place"), words));
            }
        }
        if !puts.is_empty() || !settings.is_empty() {
            let texts = puts.iter().map(|(parent, key, words)| (parent.to_string(), key, words)).collect::<Vec<_>>();
            let leaves = format!("{texts:?}{:?}", settings.iter().map(Put::leaves).collect::<Vec<_>>());
            self.alike(&leaves, |held| {
                // A text of its own, not the mixed one made right: letters put back in it would be new ones, and what another goes on typing on the
                // old ones would land beside them.
                for (parent, key, words) in &puts {
                    let text = held.doc.put_object(parent, key.as_str(), ObjType::Text).map_err(invalid)?;
                    held.doc.splice_text(&text, 0, 0, words).map_err(invalid)?;
                }
                held.put_right(&settings)?;
                held.doc.commit();
                held.read_again()
            })?;
        }
        let parted = self.part_words(&sides)?;
        // By what the texts say in the end.
        let mut rows = BTreeMap::new();
        for ((id, steps), (parent, texts)) in beside {
            let stands = self.words_in(&parent, &steps)?;
            for text in texts.into_iter().filter(|text| *text != stands) {
                let lost = Lost { id: id.clone(), field: steps[0].clone(), text, stands: stands.clone() };
                rows.insert(lost.key(), lost.row());
            }
        }
        let (apart, ended) = self.apart_rows(apart);
        rows.extend(apart);
        gone.extend(ended);
        gone.retain(|key| !rows.contains_key(key) && self.projection.contains_key(key));
        rows.retain(|key, row| root_value(&self.projection, key) != Some(row));
        if !gone.is_empty() || !rows.is_empty() {
            self.alike(&format!("{gone:?}{rows:?}"), |held| {
                for key in &gone {
                    held.doc.delete(ROOT, key.as_str()).map_err(invalid)?;
                }
                for (key, row) in &rows {
                    put_changed(&mut held.doc, &ROOT, Prop::Map(key.clone()), None, row, false)?;
                }
                held.doc.commit();
                held.read_again()
            })?;
        }
        Ok(parted || !puts.is_empty() || !settings.is_empty() || !gone.is_empty() || !rows.is_empty())
    }

    /// How the settings of the boxes that `sides` changed apart are set right, and what the sides had whose tool doesn't stand, by its key. One side
    /// has the tool that stands, and each other is measured against it.
    fn settle_settings(&mut self, pairs: &mut Pairs, boxes: &ObjId, names: &Names, sides: &[ChangeHash]) -> Result<(Vec<Put>, BTreeMap<String, Apart>), Error> {
        let called: Vec<Side> = sides.iter().map(|side| self.called_at(boxes, std::slice::from_ref(side), names)).collect();
        // What's told of already stays so where a side goes on without knowing.
        let kept = self.apart_unknown(boxes, sides, &called)?;
        let (mut puts, mut apart): (Vec<Option<Put>>, BTreeMap<String, Apart>) = (vec![], kept.clone());
        let (mut ids, mut called_then) = (BTreeSet::new(), BTreeMap::new());
        for second in 1..sides.len() {
            for first in 0..second {
                let (parted, both) = self.pair(pairs, boxes, names, &sides[first..=first], &sides[second..=second])?;
                called_then.insert((first, second), self.called_at(boxes, &parted, names));
                ids.extend(both);
            }
        }
        for id in &ids {
            let tool = |fields: Option<ObjId>, heads: &[ChangeHash]| {
                let (value, tool) = self.doc.get_at(fields?, "tool", heads).ok()??;
                said_at(&self.doc, &tool, value, heads).ok()?.as_str().map(|tool| plain(tool).to_owned())
            };
            let Some(now) = self.fields_at_heads(boxes, id, &self.heads) else { continue };
            let stands = tool(Some(now.clone()), &self.heads);
            let own = sides.iter().position(|side| tool(self.fields_at_heads(boxes, id, std::slice::from_ref(side)), std::slice::from_ref(side)) == stands).unwrap_or(0);
            let its = At { heads: &sides[own..=own], fields: self.fields_at_heads(boxes, id, &sides[own..=own]), called: &called[own] };
            // Where two sides want different values, it's that of the one whose tool stands.
            let mut at: BTreeMap<String, usize> = BTreeMap::new();
            for nth in (0..sides.len()).filter(|nth| *nth != own) {
                let (first, second) = (own.min(nth), own.max(nth));
                let (parted, both) = self.pair(pairs, boxes, names, &sides[first..=first], &sides[second..=second])?;
                if !both.contains(id) {
                    continue;
                }
                let state = |heads| self.fields_at_heads(boxes, id, heads);
                let was = At { heads: &parted, fields: state(&parted), called: &called_then[&(first, second)] };
                let [one, other] = [first, second].map(|side| At { heads: &sides[side..=side], fields: state(&sides[side..=side]), called: &called[side] });
                let (found, had, went_on) = self.settings_of_both(id, &now, &was, &one, &other, &kept)?;
                went_on.iter().for_each(|key| _ = apart.entry(key.clone()).and_modify(|apart| apart.other.clear()));
                apart.extend(had.map(|had| (had.key(), had)));
                for put in found {
                    let place = put.place();
                    match at.get(&place) {
                        None => {
                            at.insert(place, puts.len());
                            puts.push(Some(put));
                        }
                        Some(&nth) if puts[nth].as_ref() != Some(&put) => puts[nth] = self.put_as(&put, &its)?,
                        Some(_) => {}
                    }
                }
            }
        }
        Ok((puts.into_iter().flatten().collect(), apart))
    }

    /// Where two sides parted, and the boxes that both changed since.
    fn pair(&mut self, pairs: &mut Pairs, boxes: &ObjId, names: &Names, one: &[ChangeHash], other: &[ChangeHash]) -> Result<(Vec<ChangeHash>, BTreeSet<String>), Error> {
        let key = (one.to_vec(), other.to_vec());
        if !pairs.contains_key(&key) {
            let parted = self.parted(one, other);
            let changed = self.boxes_changed(boxes, &parted, one)?;
            let mut both = self.boxes_changed(boxes, &parted, other)?;
            both.retain(|id| changed.contains(id) && names.contains_key(id));
            pairs.insert(key.clone(), (parted, both));
        }
        Ok(pairs[&key].clone())
    }

    pub(super) fn fields_at_heads(&self, boxes: &ObjId, id: &str, heads: &[ChangeHash]) -> Option<ObjId> {
        let (_, held) = self.doc.get_at(boxes, id, heads).ok()??;
        self.doc.get_at(&held, "fields", heads).ok()?.map(|(_, fields)| fields)
    }

    /// The words at the end of `steps`, in the map `parent`.
    fn words_in(&self, parent: &ObjId, steps: &[String]) -> Result<String, Error> {
        let held = self.doc.get(parent, steps.last().expect("a place").as_str()).map_err(invalid)?;
        let words = held.map(|(value, child)| materialize(&self.doc, &child, value, "", None)).transpose()?;
        Ok(words.and_then(|words| words.as_str().map(str::to_owned)).unwrap_or_default())
    }

    /// Keeps `lost` beside what's written in its place.
    pub(in crate::project) fn keep_beside(&mut self, lost: &[Lost]) -> Result<(), Error> {
        let mut next = (*self.projection).clone();
        lost.iter().for_each(|lost| set_value(&mut next, &lost.key(), lost.row()));
        self.update_projection(next)
    }

    fn entries(&self) -> Vec<Lost> {
        let rows = self.projection.keys().filter(|key| key.starts_with(BESIDE)).filter_map(|key| root_value(&self.projection, key)?.as_str());
        rows.filter_map(|row| serde_json::from_str(row).ok()).collect()
    }

    /// The texts beside field `field` of box `id` that whoever wrote on it at `heads` can't have known of.
    pub(in crate::project) fn lost_since(&self, id: &str, field: &str, stands: &str, heads: &[ChangeHash]) -> Vec<String> {
        let there = self.entries().into_iter().filter(|lost| lost.id == id && lost.field == field && lost.stands == stands);
        there.filter(|lost| !self.doc.get_at(ROOT, lost.key(), heads).is_ok_and(|held| held.is_some())).map(|lost| lost.text).collect()
    }

    /// The texts that didn't stand, where what stands in their place still does.
    pub(in crate::project) fn lost(&self) -> Vec<Lost> {
        self.entries().into_iter().filter(|lost| {
            let held = root_records(&self.projection, "boxes").and_then(|boxes| boxes.get(&lost.id)).filter(|held| present(held));
            held.and_then(|held| held.get("fields")?.get(&lost.field)).is_some_and(|value| says(value, &lost.stands))
        }).collect()
    }

    /// Where `before` and `side` parted: the heads of all that both have.
    fn parted(&mut self, before: &[ChangeHash], side: &[ChangeHash]) -> Vec<ChangeHash> {
        let mut of_one = BTreeMap::new();
        for heads in [before, side] {
            of_one.extend(self.doc.get_changes_meta(heads).into_iter().map(|change| (change.hash, change.deps.to_vec())));
        }
        let both: BTreeSet<ChangeHash> = of_one.values().flatten().filter(|dep| !of_one.contains_key(*dep)).copied().collect();
        both.into_iter().collect()
    }

    /// The boxes that differ between two states, by id.
    fn boxes_changed(&mut self, boxes: &ObjId, from: &[ChangeHash], to: &[ChangeHash]) -> Result<BTreeSet<String>, Error> {
        let mut found = BTreeSet::new();
        for patch in self.doc.diff_obj(boxes, from, to, true).map_err(invalid)? {
            if let Some((_, Prop::Map(id))) = patch.path.into_iter().find(|(object, _)| object == boxes) {
                found.insert(id);
            }
        }
        Ok(found)
    }

    /// What the boxes of `heads` are called now.
    fn called_at(&self, boxes: &ObjId, heads: &[ChangeHash], names: &Names) -> Side {
        let was = names.keys().filter_map(|id| {
            let (_, held) = self.doc.get_at(boxes, id.as_str(), heads).ok()??;
            let (value, name) = self.doc.get_at(&held, "name", heads).ok()??;
            Some((id.clone(), said_at(&self.doc, &name, value, heads).ok()?.as_str()?.to_owned()))
        });
        Side { called: called(&was.collect(), names), projection: Projection::new(), history: BTreeMap::new() }
    }

    /// The texts of box `id` that both sides changed: `heads` are those where they parted, and each side's.
    fn texts_of_both(&self, boxes: &ObjId, id: &str, heads: [&[ChangeHash]; 3]) -> Result<Vec<Both>, Error> {
        let Some((_, held)) = self.doc.get(boxes, id).map_err(invalid)? else { return Ok(vec![]) };
        let Some((AmValue::Object(ObjType::Map), fields)) = self.doc.get(&held, "fields").map_err(invalid)? else { return Ok(vec![]) };
        let sides = heads.map(|heads| self.fields_at_heads(boxes, id, heads));
        let tools = [1, 2].map(|side| {
            let (value, id) = self.doc.get_at(sides[side].as_ref()?, "tool", heads[side]).ok()??;
            said_at(&self.doc, &id, value, heads[side]).ok()?.as_str().map(|tool| plain(tool).to_owned())
        });
        let tool = root_records(&self.projection, "boxes").and_then(|boxes| boxes.get(id)?.get("fields")?.get("tool"));
        let mut found = vec![];
        let look = Look { doc: &self.doc, prose: Prose::of(tool, self.packages.as_deref()), heads };
        look.map(&fields, sides, &mut vec![], &mut found)?;
        // A field that another tool took out is there if the tool that stands has it, and else goes (`settings_of_both`).
        if tools[0] != tools[1] {
            let one_stands = tools[0].as_deref() == tool.and_then(Value::as_str).map(plain);
            found.retain_mut(|text| {
                let Some(one_has) = text.gone.filter(|_| text.steps.len() == 1) else { return true };
                *if one_has { &mut text.other } else { &mut text.one } = text.was.clone();
                one_has == one_stands
            });
        }
        Ok(found)
    }
}

/// Goes through a box's fields as they are now, and as both sides and the state they parted from have them.
struct Look<'a> {
    doc: &'a AutoCommit,
    prose: Prose<'a>,
    heads: [&'a [ChangeHash]; 3],
}

impl Look<'_> {
    fn map(&self, now: &ObjId, sides: [Option<ObjId>; 3], steps: &mut Vec<String>, found: &mut Vec<Both>) -> Result<(), Error> {
        let mut keys = BTreeSet::new();
        for (side, heads) in sides.iter().zip(self.heads).skip(1) {
            keys.extend(side.iter().flat_map(|map| self.doc.keys_at(map, heads)));
        }
        for key in keys {
            let mut held = [None, None, None];
            for ((held, side), heads) in held.iter_mut().zip(&sides).zip(self.heads) {
                if let Some(side) = side {
                    *held = self.doc.get_at(side, key.as_str(), heads).map_err(invalid)?.map(|(value, id)| (value.to_owned(), id));
                }
            }
            steps.push(key.clone());
            let is = |held: &Option<(AmValue<'static>, ObjId)>, kind: ObjType| matches!(held, Some((AmValue::Object(found), _)) if *found == kind);
            let text = held.iter().any(|held| is(held, ObjType::Text));
            if self.prose.has(&key) || text && self.prose.keeps(&key) {
                let apart = !(is(&held[1], ObjType::Text) && is(&held[2], ObjType::Text)) || held[1].as_ref().map(|(_, id)| id) != held[2].as_ref().map(|(_, id)| id);
                let gone = (held[0].is_some() && held[1].is_some() != held[2].is_some()).then_some(held[1].is_some());
                let mut words = held.into_iter().zip(self.heads).map(|(held, heads)| match held {
                    Some((value, id)) => Ok(match said_at(self.doc, &id, value, heads)? {
                        Value::String(words) => Some(words),
                        Value::Null => Some(String::new()),
                        _ => None,
                    }),
                    None => Ok(Some(String::new())),
                }).collect::<Result<Option<Vec<_>>, Error>>()?.unwrap_or_default().into_iter();
                if let (Some(was), Some(one), Some(other)) = (words.next(), words.next(), words.next()) {
                    found.push(Both { steps: steps.clone(), parent: now.clone(), was, one, other, apart, gone });
                }
            } else if let Some((AmValue::Object(kind), child)) = self.doc.get(now, key.as_str()).map_err(invalid)?
                && is(&held[1], kind) && is(&held[2], kind)
            {
                let sides = held.map(|held| held.map(|(_, id)| id));
                match kind {
                    ObjType::Map => self.map(&child, sides, steps, found)?,
                    ObjType::List => self.list(&child, sides, steps, found)?,
                    _ => {}
                }
            }
            steps.pop();
        }
        Ok(())
    }

    /// A row is the same one where it's the same object.
    fn list(&self, now: &ObjId, sides: [Option<ObjId>; 3], steps: &mut Vec<String>, found: &mut Vec<Both>) -> Result<(), Error> {
        let rows: Vec<BTreeSet<String>> = sides.iter().zip(self.heads).map(|(side, heads)| {
            side.iter().flat_map(|list| self.doc.list_range_at(list, .., heads)).map(|item| item.id().to_string()).collect()
        }).collect();
        for item in self.doc.list_range(now, ..) {
            let row = item.id();
            let there = |side: usize| rows[side].contains(&row.to_string()).then(|| row.clone());
            if matches!(item.value, ValueRef::Object(ObjType::Map)) && there(1).is_some() && there(2).is_some() {
                steps.push(item.index.to_string());
                self.map(&row, [there(0), there(1), there(2)], steps, found)?;
                steps.pop();
            }
        }
        Ok(())
    }
}

/// Which side the texts of one box come from, where they are two: from the one that alone wrote one anew. If both did, it goes by the texts
/// themselves, all of them together, and never by the order of syncing. What nobody wrote goes with the prompt.
fn one_stands(texts: &[Both]) -> bool {
    let two = |written: bool| texts.iter().filter(move |text| text.written() == written && matches!(text.becomes(), Merged::Two { .. }));
    let alone = |one: bool| two(true).any(|text| matches!(text.becomes(), Merged::Two { one: of_one, other } if of_one != other && of_one == one));
    match (alone(true), alone(false)) {
        (true, false) => return true,
        (false, true) => return false,
        _ => {}
    }
    if two(true).next().is_none() && let Some(prompt) = texts.iter().find(|text| text.steps[..] == [format::PROMPT]) {
        match prompt.becomes() {
            Merged::One if prompt.one != prompt.other => return true,
            Merged::Other => return false,
            _ => {}
        }
    }
    let written = two(true).next().is_some();
    let hash = |words: fn(&Both) -> &str| {
        let mut hash = Sha256::new();
        for text in two(written) {
            hash.update((words(text).len() as u64).to_le_bytes());
            hash.update(words(text));
        }
        hash.finalize()
    };
    hash(|text| &text.one) <= hash(|text| &text.other)
}

/// Whether `value`, or anything in it, is `words`.
fn says(value: &Value, words: &str) -> bool {
    match value {
        Value::String(said) => said == words,
        Value::Array(items) => items.iter().any(|item| says(item, words)),
        Value::Object(fields) => fields.values().any(|field| says(field, words)),
        _ => false,
    }
}

/// `wanted`, what a step back would put for `found`, with the text that `lost` has where `found` says what it stood against. Not where the step only
/// changed that text.
pub(in crate::project) fn with_lost(found: &Value, wanted: &Value, lost: &Lost) -> Value {
    match (found, wanted) {
        // An empty field stands against no text: the step brings back what it emptied.
        (Value::String(stands), Value::String(was)) if !stands.is_empty() && *stands == lost.stands && anew(stands, was) => lost.text.clone().into(),
        (Value::Array(items), Value::Array(were)) if items.len() == were.len() => items.iter().zip(were).map(|(found, wanted)| with_lost(found, wanted, lost)).collect(),
        (Value::Object(fields), Value::Object(were)) => {
            were.iter().map(|(key, wanted)| (key.clone(), fields.get(key).map_or_else(|| wanted.clone(), |found| with_lost(found, wanted, lost)))).collect::<Map<_, _>>().into()
        }
        _ => wanted.clone(),
    }
}
