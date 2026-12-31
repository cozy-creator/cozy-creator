//! A box whose open draft two computers changed apart (cl-1924). The open one's words are the box's own fields, so where one computer opened another
//! draft, or both opened one, the merge has put words of two drafts into the same fields. What each side's box says is taken here as the draft's
//! that was open there; then each draft is put together by itself, and the box says the one that's open now. The same where the two sides keep their
//! drafts in two maps, each made without knowing of the other, of which the merge has one alone.
use super::super::{draft_takes::{self, KEPT, OF_BOX, OPEN}, edits::{Merged, anew as written_anew, merged}, format::PROMPT};
use super::two_tools::{Seen, all, said_in};
use super::*;

/// Each draft of a box by its id, with the tool and fields it has. By no id: what the box says while none is open.
type Its = BTreeMap<String, Value>;
const NONE: &str = "";

/// `draft` as a person left it, without what a machine wrote beside it since.
fn by_hand(draft: &Value) -> Value {
    let mut draft = draft.clone();
    draft_takes::by_hand(&mut draft);
    draft
}

fn words(draft: &Value) -> &str {
    draft["fields"][PROMPT].as_str().unwrap_or_default().trim()
}

/// Whether a person left both the same, whichever is which.
fn alike(one: &Value, other: &Value) -> bool {
    let (one, other) = (by_hand(one), by_hand(other));
    one["tool"] == other["tool"] && one["fields"] == other["fields"]
}

/// `draft` as one more of `its`, by an id that follows from what it says, so that every computer gives it the same.
fn apart(its: &mut Its, mut draft: Value) {
    if its.values().any(|held| alike(held, &draft)) {
        return;
    }
    let last = |field: &str| its.values().filter_map(|held| held[field].as_i64()).max().unwrap_or_default() + 1;
    let (number, at_ms) = (last("number"), last("at_ms"));
    (draft["number"], draft["at_ms"]) = (number.into(), at_ms.into());
    its.insert(format!("draft-{}", &format::digest(&json!([draft["tool"], draft["fields"]]))[..32]), draft);
}

impl Document {
    fn open_at(&self, boxes: &ObjId, id: &str, heads: &[ChangeHash]) -> Option<String> {
        let (_, drafts) = self.doc.get_at(self.fields_at_heads(boxes, id, heads)?, format::DRAFTS, heads).ok()??;
        let open = said_in(&self.doc, &drafts, OPEN, heads)?.as_str()?.to_owned();
        let (_, kept) = self.doc.get_at(&drafts, KEPT, heads).ok()??;
        self.doc.get_at(&kept, open.as_str(), heads).ok()?.map(|_| open)
    }

    /// The draft of box `id` that was open at `heads`, as a page has them. None: none was, or there are no such heads.
    pub(in crate::project) fn open_draft_at(&self, id: &str, heads: &[String]) -> Option<String> {
        let heads = heads.iter().map(|head| head.parse::<ChangeHash>().ok()).collect::<Option<Vec<_>>>()?;
        let (_, boxes) = self.doc.get(ROOT, "boxes").ok()??;
        self.open_at(&boxes, id, &heads)
    }

    /// Whether a draft that box `id` had at `then` is gone at one of `sides`: what another has written in it since is gone from the merge with it. Or each
    /// has made one by the same id since: the merge has one of them.
    fn out_or_twice(&self, boxes: &ObjId, id: &str, then: &[ChangeHash], sides: [&[ChangeHash]; 2]) -> bool {
        let its = |heads: &[ChangeHash]| -> BTreeSet<String> {
            let kept = || {
                let (_, drafts) = self.doc.get_at(self.fields_at_heads(boxes, id, heads)?, format::DRAFTS, heads).ok()??;
                Some(self.doc.get_at(&drafts, KEPT, heads).ok()??.1)
            };
            kept().map(|kept| self.doc.keys_at(&kept, heads).map(|id| id.to_string()).collect()).unwrap_or_default()
        };
        let was = its(then);
        let [one, other] = sides.map(its);
        !was.is_subset(&one) || !was.is_subset(&other) || one.intersection(&other).any(|id| !was.contains(id))
    }

    /// Whether the drafts of box `id` lie in one and the same map at `one` and `other`, as far as both have any.
    fn one_map(&self, boxes: &ObjId, id: &str, one: &[ChangeHash], other: &[ChangeHash]) -> bool {
        let map = |heads: &[ChangeHash]| -> Option<[Option<ObjId>; 2]> {
            let (_, drafts) = self.doc.get_at(self.fields_at_heads(boxes, id, heads)?, format::DRAFTS, heads).ok()??;
            let kept = self.doc.get_at(&drafts, KEPT, heads).ok()?.map(|(_, kept)| kept);
            Some([Some(drafts), kept])
        };
        match (map(one), map(other)) {
            (Some(one), Some(other)) => one == other,
            _ => true,
        }
    }

    /// The boxes in which one of `sides` opened another draft since they parted, or took one out, and another changed something. And those that have
    /// a draft twice, or in two maps.
    pub(super) fn opened_apart(&mut self, seen: &mut Seen<'_>, sides: &[ChangeHash]) -> Result<BTreeSet<String>, Error> {
        let (mut ids, mut found) = (BTreeSet::new(), BTreeSet::new());
        for nth in 1..sides.len() {
            let (before, side) = (&sides[..nth], &sides[nth..=nth]);
            let (parted, both) = self.pair(&mut seen.pairs, seen.boxes, seen.names, before, side)?.clone();
            ids.extend(both);
            found.extend(ids.iter().filter(|id| {
                let was = self.open_at(seen.boxes, id, &parted);
                was != self.open_at(seen.boxes, id, before) || was != self.open_at(seen.boxes, id, side) || !self.one_map(seen.boxes, id, before, side)
                    || self.out_or_twice(seen.boxes, id, &parted, [before, side])
            }).cloned());
        }
        Ok(found)
    }

    fn drafts_at(&self, seen: &mut Seen<'_>, id: &str, heads: &[ChangeHash]) -> Result<Option<Its>, Error> {
        let at = self.at(seen, id, heads);
        if at.fields.is_none() {
            return Ok(None);
        }
        let mut fields = all(&self.doc, &at)?;
        let mut its: Its = fields.get(format::DRAFTS).and_then(|drafts| drafts.get(KEPT)?.as_object().cloned()).into_iter().flatten().filter(|(_, draft)| draft.is_object()).collect();
        let open = self.open_at(seen.boxes, id, heads).filter(|open| its.contains_key(open)).unwrap_or_else(|| NONE.to_owned());
        fields.retain(|field, _| !OF_BOX.contains(&field.as_str()));
        let tool = fields.remove("tool");
        let draft = its.entry(open).or_insert_with(|| json!({}));
        draft["fields"] = fields.into();
        match tool {
            Some(tool) => draft["tool"] = tool,
            None => _ = draft.as_object_mut().map(|draft| draft.remove("tool")),
        }
        Ok(Some(its))
    }

    /// `now` with what `mine` made of `was`. A draft that one side took out and the other wrote on in, or opened (`opened`), stays. Where both wrote it anew, or gave it
    /// another model each, both stay, each a draft of its own. What a machine wrote in it alone brings none back.
    fn drafts_of_both(&self, was: &Its, mine: Its, mut now: Its, opened: &BTreeSet<String>) -> Result<Its, Error> {
        now.retain(|id, held| mine.contains_key(id) || was.get(id).map(by_hand) != Some(by_hand(held)) || opened.contains(id));
        for (id, mine) in mine {
            let base = was.get(&id);
            let Some(held) = now.get(&id).cloned() else {
                if base.map(by_hand) != Some(by_hand(&mine)) || opened.contains(&id) { now.insert(id, mine); }
                continue;
            };
            if base == Some(&mine) || held == mine {
                continue;
            }
            if base == Some(&held) {
                now.insert(id, mine);
                continue;
            }
            let base = base.cloned().unwrap_or_default();
            let becomes = merged(words(&base), words(&mine), words(&held));
            let tools = [&base, &mine, &held].map(|draft| &draft["tool"]);
            if matches!(becomes, Merged::Two { .. }) || tools[1] != tools[2] && tools[1] != tools[0] && tools[2] != tools[0] {
                apart(&mut now, mine);
                continue;
            }
            let prose = Prose::of(Some(tools[2]), self.packages.as_deref());
            let mut both = saved_over(&prose, format::DRAFTS, &base, &mine, &held);
            match becomes {
                Merged::One => both["fields"][PROMPT] = mine["fields"][PROMPT].clone(),
                Merged::Other => both["fields"][PROMPT] = held["fields"][PROMPT].clone(),
                _ => {}
            }
            now.insert(id, both);
        }
        Ok(now)
    }

    /// Puts the drafts of the boxes `opened` together. Whether it changed any.
    pub(super) fn settle_drafts(&mut self, seen: &mut Seen<'_>, sides: &[ChangeHash], opened: &BTreeSet<String>) -> Result<bool, Error> {
        let mut next = (*self.projection).clone();
        let mut anew: Vec<(String, String, Value)> = vec![];
        for id in opened {
            let Some(record) = root_records(&self.projection, "boxes").and_then(|boxes| boxes.get(id)).filter(|held| present(held)).map(|held| (**held).clone()) else { continue };
            let is = object(&record, "fields").cloned().unwrap_or_default();
            let mut its: Option<Its> = None;
            // What the box said with none open where a side that has one open now parted: it knew that, and left it as it does.
            let mut left = vec![];
            let mut newly = None;
            for nth in 0..sides.len() {
                let Some(mine) = self.drafts_at(seen, id, &sides[nth..=nth])? else { continue };
                its = Some(match its {
                    None => mine,
                    Some(now) => {
                        let parted = self.parted(&sides[..nth], &sides[nth..=nth]);
                        let was = self.drafts_at(seen, id, &parted)?.unwrap_or_default();
                        let open_then = self.open_at(seen.boxes, id, &parted);
                        // The same of the open one that a side has deleted, if that stays: its words are still the box's there.
                        if now.contains_key(NONE) != mine.contains_key(NONE) { left.extend([Some(NONE), open_then.as_deref()].into_iter().flatten().filter_map(|id| Some((id.to_owned(), was.get(id)?.clone())))); }
                        let opened = sides[..=nth].iter().filter_map(|side| self.open_at(seen.boxes, id, std::slice::from_ref(side))).filter(|open| Some(open) != open_then.as_ref()).collect();
                        newly = newly.max(BTreeSet::last(&opened).cloned());
                        // Or written on where it's open.
                        for (side, its) in [(&sides[..nth], &now), (&sides[nth..=nth], &mine)] {
                            let open = side.iter().filter_map(|side| self.open_at(seen.boxes, id, std::slice::from_ref(side))).max();
                            newly = newly.max(open.filter(|open| its.get(open).is_some_and(|draft| was.get(open).is_none_or(|was| !alike(was, draft)))));
                        }
                        self.drafts_of_both(&was, mine, now, &opened)?
                    }
                });
            }
            let Some(mut its) = its else { continue };
            let open = is.get(format::DRAFTS).and_then(|drafts| drafts.get(OPEN)?.as_str()).filter(|open| its.contains_key(*open)).map(str::to_owned);
            // One that a side has just opened or written on stays open, also where another took out its last one, and the merge knows of none.
            let open = open.or_else(|| newly.filter(|open| its.contains_key(open)));
            let none = its.remove(NONE);
            // With none open it goes on saying what it does.
            let as_it_is = || {
                let own: Map<String, Value> = is.iter().filter(|(field, _)| !OF_BOX.contains(&field.as_str()) && *field != "tool").map(|(field, value)| (field.clone(), value.clone())).collect();
                json!({ "tool": is.get("tool"), "fields": own })
            };
            let says = open.as_ref().map(|open| its[open].clone()).or_else(|| none.clone()).unwrap_or_else(as_it_is);
            // Written while none was open, where another computer has one open now.
            if let Some(none) = none.filter(|none| open.is_some() && !left.iter().any(|(id, left)| (id == NONE || its.get(id).is_some_and(|is| !written_anew(words(left), words(is)))) && alike(left, none)) && !words(none).is_empty()) {
                apart(&mut its, none);
            }
            let mut fields: Map<String, Value> = is.iter().filter(|(field, _)| OF_BOX.contains(&field.as_str()) && *field != format::DRAFTS).map(|(field, value)| (field.clone(), value.clone())).collect();
            fields.extend(says["fields"].as_object().into_iter().flatten().map(|(field, value)| (field.clone(), value.clone())));
            fields.extend(says.get("tool").filter(|tool| tool.is_string()).map(|tool| ("tool".to_owned(), tool.clone())));
            if !its.is_empty() {
                let mut drafts = json!({ KEPT: its });
                if let Some(open) = open { drafts[OPEN] = open.into(); }
                fields.insert(format::DRAFTS.to_owned(), drafts);
            }
            let changed = |field: &&String| is.get(*field).unwrap_or(&Value::Null) != fields.get(*field).unwrap_or(&Value::Null);
            anew.extend(is.keys().chain(fields.keys()).collect::<BTreeSet<_>>().into_iter().filter(changed).map(|field| (id.clone(), field.clone(), fields.get(field).cloned().unwrap_or_default())));
            let mut record = record;
            record["fields"] = fields.into();
            records_mut(&mut next, "boxes").insert(id.clone(), Arc::new(record));
        }
        if anew.is_empty() {
            return Ok(false);
        }
        let heads = self.doc.get_heads();
        let places: Vec<(ObjId, String)> = anew.iter().filter_map(|(id, field, _)| Some((self.fields_at_heads(seen.boxes, id, &heads)?, field.clone()))).collect();
        self.alike(&format!("{anew:?}"), |held| {
            // As texts of their own (`settle_boxes`).
            for (fields, field) in &places {
                if held.doc.get(fields, field.as_str()).map_err(invalid)?.is_some() { held.doc.delete(fields, field.as_str()).map_err(invalid)?; }
            }
            held.doc.commit();
            held.read_again()?;
            held.update_projection(next)
        })?;
        Ok(true)
    }
}
