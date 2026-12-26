//! A text that two computers each wrote anew before they synced (cl-1574). One of the two stands whole, the same on every computer; the other is
//! kept beside it, so that the project's warnings name it and Undo brings it.
use serde::Deserialize;

use super::super::{edits::{Merged, merged}, written::text_renamed};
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
    /// One side has no such field any more.
    gone: bool,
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
    /// Decides each text that `sides` changed apart, where it's two texts now and not two changes of one. It goes by what the sides say at the
    /// place, not by how the merge put their letters together. After `settle_names`, before `part_words`. Whether it changed any.
    pub(in crate::project) fn settle_texts(&mut self, sides: &[ChangeHash]) -> Result<bool, Error> {
        let mut sides = sides.to_vec();
        sides.sort_unstable();
        let Some((_, boxes)) = self.doc.get(ROOT, "boxes").map_err(invalid)?.map(|(value, id)| (value.to_owned(), id)).filter(|_| sides.len() > 1) else {
            return Ok(false);
        };
        let names = self.names();
        // By box and place: the map it's in, and what it has to say.
        let mut stands: BTreeMap<(String, Vec<String>), (ObjId, String)> = BTreeMap::new();
        let (mut beside, mut gone) = (BTreeMap::new(), BTreeSet::new());
        // More than two go in pairs: each with what's decided of those before it.
        for nth in 1..sides.len() {
            let (before, side) = (&sides[..nth], &sides[nth..=nth]);
            let parted = self.parted(before, side);
            let changed = self.boxes_changed(&boxes, &parted, before)?;
            let mut both = self.boxes_changed(&boxes, &parted, side)?;
            both.retain(|id| changed.contains(id) && names.contains_key(id));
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
                    let (becomes, written) = (text.becomes(), text.written());
                    // Changed on one side only: the merge has it as it is there.
                    if !text.apart && (text.one == text.was || text.other == text.was) {
                        continue;
                    }
                    let Both { steps, parent, was, one, other, apart, .. } = text;
                    let words = match becomes {
                        Merged::One => one,
                        Merged::Other => other,
                        Merged::Letters if apart => merged_words(&was, &one, &edits(&was, &other))?,
                        Merged::Letters => continue,
                        Merged::Two { .. } => {
                            let (words, text) = if one_stands { (one, other) } else { (other, one) };
                            if written {
                                // One that lost before and went on, not knowing of it: this is what it says by now.
                                gone.insert(key_of(&id, &steps[0], &was));
                                let lost = Lost { id: id.clone(), field: steps[0].clone(), text, stands: words.clone() };
                                beside.insert(lost.key(), lost.row());
                            }
                            words
                        }
                    };
                    stands.insert((id.clone(), steps), (parent, words));
                }
            }
        }
        let mut puts = vec![];
        for ((_, steps), (parent, words)) in stands {
            let key = steps.into_iter().next_back().expect("a place");
            let now = match self.doc.get(&parent, key.as_str()).map_err(invalid)? {
                Some((value, child)) => said_now(&self.doc, &child, value)?,
                None => None,
            };
            if now.unwrap_or_default() != words {
                puts.push((parent, key, words));
            }
        }
        gone.retain(|key| !beside.contains_key(key) && self.projection.contains_key(key));
        beside.retain(|key, row| root_value(&self.projection, key) != Some(row));
        if puts.is_empty() && gone.is_empty() && beside.is_empty() {
            return Ok(false);
        }
        let leaves = format!("{:?}{gone:?}{beside:?}", puts.iter().map(|(parent, key, words)| (parent.to_string(), key, words)).collect::<Vec<_>>());
        self.alike(&leaves, |held| {
            // A text of its own, not the mixed one made right: letters put back in it would be new ones, and what another goes on typing on the old
            // ones would land beside them.
            for (parent, key, words) in &puts {
                let text = held.doc.put_object(parent, key.as_str(), ObjType::Text).map_err(invalid)?;
                held.doc.splice_text(&text, 0, 0, words).map_err(invalid)?;
            }
            for key in &gone {
                held.doc.delete(ROOT, key.as_str()).map_err(invalid)?;
            }
            for (key, row) in &beside {
                put_changed(&mut held.doc, &ROOT, Prop::Map(key.clone()), None, row, false)?;
            }
            held.doc.commit();
            held.read_again()
        })?;
        Ok(true)
    }

    /// Keeps `lost` beside what's written in its place.
    pub(in crate::project) fn keep_beside(&mut self, lost: &[Lost]) -> Result<(), Error> {
        let mut next = (*self.projection).clone();
        lost.iter().for_each(|lost| set_value(&mut next, &lost.key(), lost.row()));
        self.update_projection(next)
    }

    /// The texts that didn't stand, where what stands in their place still does.
    pub(in crate::project) fn lost(&self) -> Vec<Lost> {
        let entries = self.projection.iter().filter(|(key, _)| key.starts_with(BESIDE)).filter_map(|(key, _)| root_value(&self.projection, key)?.as_str());
        entries.filter_map(|said| serde_json::from_str::<Lost>(said).ok()).filter(|lost| {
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
        let at = |heads: &[ChangeHash]| {
            let (_, held) = self.doc.get_at(boxes, id, heads).ok()??;
            self.doc.get_at(&held, "fields", heads).ok()?.map(|(_, fields)| fields)
        };
        let sides = heads.map(at);
        let tools = [1, 2].map(|side| self.doc.get_at(sides[side].as_ref()?, "tool", heads[side]).ok()?.map(|(value, id)| said_at(&self.doc, &id, value, heads[side]).ok()));
        let tool = root_records(&self.projection, "boxes").and_then(|boxes| boxes.get(id)?.get("fields")?.get("tool"));
        let mut found = vec![];
        let look = Look { doc: &self.doc, prose: Prose::of(tool, self.packages.as_deref()), heads };
        look.map(&fields, sides, &mut vec![], &mut found)?;
        // A field that went with another tool stays gone.
        if tools[0] != tools[1] {
            found.retain(|text| text.steps.len() > 1 || !text.gone);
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
                let gone = held[0].is_some() && (held[1].is_none() || held[2].is_none());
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

/// `wanted`, what a step back would put for `found`, with the text that `lost` has where `found` says what it stood against.
pub(in crate::project) fn with_lost(found: &Value, wanted: &Value, lost: &Lost) -> Value {
    match (found, wanted) {
        (Value::String(stands), Value::String(was)) if stands != was && *stands == lost.stands => lost.text.clone().into(),
        (Value::Array(items), Value::Array(were)) if items.len() == were.len() => items.iter().zip(were).map(|(found, wanted)| with_lost(found, wanted, lost)).collect(),
        (Value::Object(fields), Value::Object(were)) => {
            were.iter().map(|(key, wanted)| (key.clone(), fields.get(key).map_or_else(|| wanted.clone(), |found| with_lost(found, wanted, lost)))).collect::<Map<_, _>>().into()
        }
        _ => wanted.clone(),
    }
}

fn said_now(doc: &AutoCommit, id: &ObjId, value: AmValue<'_>) -> Result<Option<String>, Error> {
    Ok(materialize(doc, id, value, "", None)?.as_str().map(str::to_owned))
}
