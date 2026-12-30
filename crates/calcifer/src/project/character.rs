//! A Character render uses the same frozen box, project walk and durable take as any other render.
//! Only its input selection and its two-sheet result differ. No browser need be present at landing.
use super::{Error, Kind, Lock, Value, folder, format, graph, written::Written};
use api::calcifer::project::Runs;
use serde_json::{Map, json};

fn invalid(message: &str) -> Error {
    Error::new(Kind::Validation, "character_look", message)
}

fn named<'a>(items: &'a Value, id: &str) -> Result<&'a Value, Error> {
    let mut found = items.as_array().into_iter().flatten().filter(|item| item["id"] == id);
    found.next().filter(|_| found.next().is_none()).ok_or_else(|| invalid("Choose a saved Look and a single source take."))
}

fn valid_image_sha(lock: &Lock, sha: &str) -> bool {
    folder::valid_sha256(sha)
        && lock.files.get(sha).is_some_and(|file| (file.here || file.stays()) && file.media() == Some("image"))
}

fn image(lock: &Lock, value: &Value) -> Result<String, Error> {
    value
        .as_str()
        .filter(|id| valid_image_sha(lock, id))
        .map(str::to_owned)
        .ok_or_else(|| invalid("A reference is missing or is not a project image. Choose a saved image."))
}

fn raw_mention<'a>(raw: &'a str, written: &Written) -> Result<(&'a str, Option<u32>), Error> {
    let Some(inner) = raw.strip_prefix('<').and_then(|s| s.strip_suffix('>')) else {
        return Err(invalid(&format!("Raw reference {raw} is invalid. Choose a saved photo for each raw reference.")));
    };
    if written.get(inner).is_some() {
        return Ok((inner, None));
    }
    let Some(parsed) = graph::mention(inner) else {
        return Err(invalid(&format!("Raw reference {raw} is invalid. Choose a saved photo for each raw reference.")));
    };
    if !parsed.role.is_reference()
        || parsed.part.is_some()
        || parsed.span.is_some()
        || graph::name_key(parsed.name) == graph::SELF
    {
        return Err(invalid(&format!("Raw reference {raw} is invalid. Choose a saved photo for each raw reference.")));
    }
    Ok((parsed.name, parsed.version))
}

fn live_selected_image(source: &super::written::Boxed, lock: &Lock) -> Option<String> {
    if source.get("character").is_some_and(|v| !v.is_null()) {
        return None;
    }
    if let Some(approved) = format::approved_file(source.get("approved"), lock) {
        return Some(approved);
    }
    lock.asset(&format::read_as(&source.name))
        .and_then(folder::Asset::latest_succeeded)
        .and_then(folder::Version::main)
        .cloned()
}

fn live_version_image(source: &super::written::Boxed, number: u32, lock: &Lock) -> Option<String> {
    if source.get("character").is_some_and(|v| !v.is_null()) {
        return None;
    }
    let held = lock.asset(&format::read_as(&source.name));
    if held.is_some_and(|h| {
        h.discarded.iter().any(|v| v.number == number)
            || h.version(number).is_some_and(folder::Version::is_failed)
    }) {
        return None;
    }
    if let Some(version) = held.and_then(|h| h.version(number)).filter(|v| !v.is_failed()) {
        return version.main().cloned();
    }
    if number == 1 && held.is_none_or(|h| h.own_takes().all(folder::Version::is_failed)) {
        return format::approved_file(source.get("approved"), lock);
    }
    None
}

fn resolve_raw(
    written: &Written,
    lock: &Lock,
    character_name: &str,
    raw: &Value,
    pin: Option<&Value>,
) -> Result<String, Error> {
    let raw_str = raw.as_str().ok_or_else(|| invalid("Choose a saved photo for each raw reference."))?;
    let (target_name, version) = raw_mention(raw_str, written)?;
    if graph::name_key(target_name) == graph::name_key(character_name) {
        return Err(invalid(&format!("Raw reference {raw_str} cannot reference itself. Choose a saved photo for each raw reference.")));
    }
    match version {
        None => {
            // Unpinned `<Node>` always resolves live from the node's currently selected take;
            // never fall back to a stale `rawPins` digest.
            let source = written.get(target_name).ok_or_else(|| {
                invalid(&format!("Raw reference {raw_str} is missing. Choose a saved photo for each raw reference."))
            })?;
            let sha = live_selected_image(source, lock)
                .filter(|sha| valid_image_sha(lock, sha))
                .ok_or_else(|| {
                    invalid(&format!("Raw reference {raw_str} has no saved photo. Choose a saved photo for each raw reference."))
                })?;
            Ok(sha)
        }
        Some(number) => {
            // A pinned `<Node.N>` with a saved `rawPins[i]` digest stays authoritative over
            // any later node reusing that name; only resolve live when no saved pin exists.
            if let Some(pin) = pin {
                return pin["sha256"]
                    .as_str()
                    .filter(|sha| valid_image_sha(lock, sha))
                    .map(str::to_owned)
                    .ok_or_else(|| {
                        invalid(&format!("Raw reference {raw_str} is missing or is not a saved photo. Choose a saved photo for each raw reference."))
                    });
            }
            if let Some(sha) = written
                .get(target_name)
                .and_then(|source| live_version_image(source, number, lock))
            {
                if valid_image_sha(lock, &sha) {
                    return Ok(sha);
                }
                return Err(invalid(&format!("Raw reference {raw_str} is not a saved photo. Choose a saved photo for each raw reference.")));
            }
            Err(invalid(&format!("Raw reference {raw_str} is missing or has no saved photo. Choose a saved photo for each raw reference.")))
        }
    }
}

/// Like a chat question, rewrite only the render's own copy. Unpinned `<Node>` raw references
/// resolve live from that node's current selected take; pinned `<Node.N>` references stay locked
/// to their saved `rawPins` digest when present, or resolve live take `N` when no pin exists.
pub(super) fn snapshot(
    written: &mut Written, lock: &Lock, asked: &Runs, id: &str,
) -> Result<(), Error> {
    let [name] = asked.names.as_slice() else { return Err(invalid("Choose one Character.")) };
    if id.is_empty() || asked.n > 1 || asked.seeds.len() > 1 || asked.pickup.is_some()
        || asked.question.is_some() || !asked.returned.is_empty() || asked.approve
    {
        return Err(invalid("Prepare one Look at a time. Select another take on the Look itself."));
    }
    let character = written
        .get(name)
        .ok_or_else(|| Error::new(Kind::NotFound, "asset_unknown", format!("There's no box called {name} in this project.")))?
        .get("character")
        .ok_or_else(|| invalid("Choose a Character."))?
        .clone();
    let look = named(&character["looks"], id)?;
    let mut fields = vec![(format::NODE_KIND.into(), json!("image"))];
    if id == "default" {
        let raws = character["raws"]
            .as_array()
            .filter(|raws| !raws.is_empty())
            .ok_or_else(|| invalid("Choose a saved photo for each raw reference."))?;
        let pins = match character.get("rawPins").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let pins = v.as_array().filter(|pins| pins.len() == raws.len())
                    .ok_or_else(|| invalid("Each source needs its saved photo digest."))?;
                Some(pins)
            }
        };
        let images = raws
            .iter()
            .enumerate()
            .map(|(i, raw)| {
                let pin = pins.and_then(|p| p.get(i)).filter(|p| !p.is_null());
                resolve_raw(written, lock, name, raw, pin)
            })
            .collect::<Result<Vec<_>, _>>()?;
        fields.push(("tool".into(), json!("_/character/prepare")));
        fields.push(("images".into(), json!(images)));
        if let Some(text) = look["prompt"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
            fields.push(("instruction".into(), json!(text)));
        }
    } else {
        let source = look["sourceLookId"].as_str().ok_or_else(|| invalid("Choose a source Look."))?;
        let parent = named(&character["looks"], source)?;
        let from = look["fromTakeId"].as_str().or_else(|| parent["approved"].as_str())
            .ok_or_else(|| invalid("Select a source take first."))?;
        let take = named(&parent["takes"], from)?;
        let text = look["prompt"].as_str().map(str::trim).filter(|s| !s.is_empty())
            .ok_or_else(|| invalid("Describe the new Look."))?;
        fields.push(("tool".into(), json!("_/character/look")));
        fields.push(("face".into(), json!(image(lock, &take["face"])?)));
        fields.push(("body".into(), json!(image(lock, &take["body"])?)));
        fields.push(("instruction".into(), json!(text)));
    }
    written.get_mut(name)?.fields = fields;
    Ok(())
}

/// A Character as everything but the project's document has it: `rawPins` holds a pin for each photo, or isn't there if none has one. A list
/// that isn't in step with the photos doesn't say which is whose, so then none has: two computers that each took a photo out left one so
/// before the document kept the pins by photo (cl-1687).
pub(super) fn listed(mut character: Value) -> Value {
    let photos = character["raws"].as_array().map(Vec::len);
    if let Some(fields) = character.as_object_mut() && let Some(photos) = photos {
        fields.remove("pins");
        let pins = fields.get("rawPins").and_then(Value::as_array);
        if !pins.is_some_and(|pins| pins.len() == photos && pins.iter().any(|pin| !pin.is_null())) {
            fields.remove("rawPins");
        }
    }
    character
}

/// `listed`, from what the document holds: `pins` by photo, or the list of an earlier build.
pub(super) fn from_the_document(mut character: Value) -> Value {
    if let Some(Value::Object(pins)) = character.as_object_mut().and_then(|fields| fields.remove("pins")) {
        let raws = character["raws"].as_array().into_iter().flatten();
        character["rawPins"] = raws.map(|raw| raw.as_str().and_then(|raw| pins.get(raw)).cloned().unwrap_or_default()).collect();
    }
    listed(character)
}

/// `listed`, as the document keeps it: `pins` by photo, so that what two computers change of the photos can't leave the pins behind. Always
/// there, so that both write into the same one.
pub(super) fn in_the_document(character: &Value) -> Value {
    let mut character = listed(character.clone());
    if let Some(raws) = character["raws"].as_array().cloned() && let Some(fields) = character.as_object_mut() {
        let pins = fields.remove("rawPins").and_then(|pins| pins.as_array().cloned()).unwrap_or_default();
        let pins = raws.iter().zip(pins).filter(|(_, pin)| !pin.is_null()).filter_map(|(raw, pin)| Some((raw.as_str()?.to_owned(), pin)));
        fields.insert("pins".to_owned(), pins.collect::<serde_json::Map<_, _>>().into());
    }
    character
}

/// A Character with each photo and its pin as one item, `{ref, pin}`, so that a merge keeps them together. Without a pin for each photo, as
/// `cozy apply` writes it, none has one.
pub(super) fn paired(character: &Value) -> Value {
    let mut paired = character.clone();
    if let Some(raws) = character["raws"].as_array() && let Some(fields) = paired.as_object_mut() {
        let pins = character["rawPins"].as_array().filter(|pins| pins.len() == raws.len());
        fields.remove("rawPins");
        fields.insert("raws".to_owned(), raws.iter().enumerate().map(|(i, raw)| json!({"ref": raw, "pin": pins.map(|pins| &pins[i])})).collect());
    }
    paired
}

/// `paired`, back in two lists.
pub(super) fn unpaired(mut character: Value) -> Value {
    if character["rawPins"].is_null() && let Some(photos) = character["raws"].as_array().cloned() {
        let pins = photos.iter().map(|photo| photo.get("pin").cloned().unwrap_or_default()).collect();
        let raws = photos.into_iter().map(|photo| photo.get("ref").cloned().unwrap_or(photo)).collect();
        (character["raws"], character["rawPins"]) = (raws, pins);
    }
    character
}

/// What a chat reads of a Character: the boxes with its photos, and what somebody asked for.
pub(super) fn told(character: &Value) -> (Vec<&str>, &str) {
    let photos = character["raws"].as_array().into_iter().flatten().filter_map(Value::as_str).map(|raw| raw.trim_matches(['<', '>'])).collect();
    (photos, character["looks"][0]["prompt"].as_str().unwrap_or_default())
}

/// `held`, or a new Character, with these photos and what's asked for of the Default Look.
pub(super) fn asked(held: Option<&Value>, photos: Option<Vec<&str>>, instruction: Option<&str>) -> Value {
    let mut character = held.cloned().unwrap_or_else(|| json!({"raws": [], "looks": [{"id": "default", "name": "Default", "prompt": "", "takes": []}]}));
    if let Some(photos) = photos.filter(|photos| *photos != told(&character).0) {
        let old_raws = character["raws"].as_array().cloned().unwrap_or_default();
        let old_pins = character["rawPins"].as_array().cloned().unwrap_or_default();
        let raw_key = |raw: &str| graph::name_key(raw.trim_matches(['<', '>']));
        let mut pairs: Vec<Option<(String, Value)>> = old_raws
            .into_iter()
            .enumerate()
            .filter_map(|(i, raw)| {
                let raw = raw.as_str()?.to_owned();
                let pin = old_pins.get(i).cloned().unwrap_or(Value::Null);
                Some(Some((raw, pin)))
            })
            .collect();
        let mut new_raws = Vec::with_capacity(photos.len());
        let mut new_pins = Vec::with_capacity(photos.len());
        for photo in &photos {
            let key = graph::name_key(photo);
            let matched = pairs
                .iter_mut()
                .find(|entry| entry.as_ref().is_some_and(|(raw, _)| raw_key(raw) == key))
                .and_then(Option::take);
            match matched {
                Some((raw, pin)) => {
                    new_raws.push(Value::String(raw));
                    new_pins.push(pin);
                }
                None => {
                    new_raws.push(Value::String(format!("<{photo}>")));
                    new_pins.push(Value::Null);
                }
            }
        }
        character["raws"] = Value::Array(new_raws);
        character["rawPins"] = if new_pins.iter().all(Value::is_null) { Value::Null } else { Value::Array(new_pins) };
    }
    if let Some(instruction) = instruction {
        character["looks"][0]["prompt"] = json!(instruction);
    }
    character
}

/// Generated takes belong to the project. A client can select a known take, never substitute
/// a different face or body under an existing id. A write from an older tab may omit later takes.
fn preserve_takes(old: Option<&Value>, value: &mut Value) -> Result<(), Error> {
    let raws = value["raws"]
        .as_array()
        .filter(|items| items.iter().all(Value::is_string))
        .ok_or_else(|| invalid("A Character needs a list of photos."))?;
    if let Some(raw_pins) = value.get("rawPins").filter(|v| !v.is_null()) {
        let pins = raw_pins
            .as_array()
            .ok_or_else(|| invalid("Each source needs its saved photo digest."))?;
        if pins.len() != raws.len()
            || pins
                .iter()
                .any(|p| !p.is_null() && !p["sha256"].as_str().is_some_and(folder::valid_sha256))
        {
            return Err(invalid("Each source needs its saved photo digest."));
        }
    }
    let looks = value.get_mut("looks").and_then(Value::as_array_mut).ok_or_else(|| invalid("A Character needs a default Look."))?;
    if !looks.first().is_some_and(|l| l["id"] == "default") {
        return Err(invalid("The default Look must be first."));
    }
    let previous = old.and_then(|v| v["looks"].as_array()).map_or(&[][..], Vec::as_slice);
    let mut ids = std::collections::BTreeSet::new();
    for look in looks {
        let id = look["id"].as_str().filter(|s| !s.is_empty()).ok_or_else(|| invalid("Give the Look an id."))?;
        if !ids.insert(id.to_owned()) {
            return Err(invalid("Each Look needs a unique id."));
        }
        let sent = look["takes"].as_array().ok_or_else(|| invalid("A Look needs a list of takes."))?;
        let was = previous.iter().find(|v| v["id"] == id);
        // Existing saved Looks named "Face" or "Body" remain readable and editable in place,
        // while creating or renaming a Look (or adding an alias) to "Face" or "Body" is refused
        // so new Look names never collide with `<Character.face>` / `<Character.body>` (`cl-1851`).
        let mut prior_names = std::collections::HashSet::new();
        if let Some(prev) = was {
            if let Some(n) = prev["name"].as_str() {
                prior_names.insert(graph::name_key(n));
            }
            if let Some(aliases) = prev["aliases"].as_array() {
                for alias in aliases.iter().filter_map(Value::as_str) {
                    prior_names.insert(graph::name_key(alias));
                }
            }
        }
        let next_names = look["name"]
            .as_str()
            .into_iter()
            .chain(
                look["aliases"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str),
            );
        for name in next_names {
            let key = graph::name_key(name);
            if matches!(key.as_str(), "body" | "face") && !prior_names.contains(&key) {
                return Err(invalid(
                    "Look names \"Face\" and \"Body\" are reserved. Choose another Look name.",
                ));
            }
        }
        let Some(was) = was else {
            if !sent.is_empty() || !look["approved"].is_null() {
                return Err(invalid("A new Look starts without generated takes."));
            }
            continue;
        };
        if let Some(chosen) = look.get("approved").filter(|v| !v.is_null()) {
            named(&was["takes"], chosen.as_str().unwrap_or_default())?;
        }
        if was["takes"] != look["takes"] {
            if !was["takes"].as_array().is_some_and(|takes| takes.starts_with(sent)) {
                return Err(invalid("Select one of this Look's existing takes. Generated sheets are read-only."));
            }
            look["takes"] = was["takes"].clone();
            if let Some(selected) = was.get("approved") {
                look["approved"] = selected.clone();
            }
        }
        if was["approved"] != look["approved"] && was["description"] == look["description"]
            && let Some(fields) = look.as_object_mut()
        {
            fields.remove("description");
        }
    }
    if previous.iter().any(|look| !ids.contains(look["id"].as_str().unwrap_or_default())) {
        return Err(invalid("A saved Look is missing. Reload this Character before editing it."));
    }
    Ok(())
}

/// Append to the latest Look in the same transaction as the ordinary project version. A retry
/// or a late completion can neither duplicate a take nor replace a previous selection.
pub(super) fn attach(written: &mut Written, name: &str, id: &str, version: &folder::Version) -> Result<(), Error> {
    let held = written.get_mut(name)?;
    let mut c = held.get("character").cloned().ok_or_else(|| invalid("Missing Character."))?;
    let look = c.get_mut("looks").and_then(Value::as_array_mut).and_then(|items| items.iter_mut().find(|l| l["id"] == id))
        .ok_or_else(|| invalid("The destination Look is missing."))?;
    let takes = look.get_mut("takes").and_then(Value::as_array_mut).ok_or_else(|| invalid("The Look's takes are missing."))?;
    if takes.iter().any(|take| take["id"] == version.id) {
        return Ok(());
    }
    let fields = version.fields.as_ref().ok_or_else(|| invalid("Missing Character request."))?;
    let prompt = fields.get("instruction").and_then(Value::as_str).unwrap_or_default();
    let (face, body, description) = if id == "default" {
        let caption = version.metadata.get("body").and_then(|v| v.get("description")?.as_str()).unwrap_or_default();
        (version.files.get("face").map(String::as_str), version.files.get("body"), caption)
    } else {
        (fields.get("face").and_then(Value::as_str), version.files.get("image"), prompt)
    };
    let (Some(face), Some(body)) = (face, body) else { return Err(invalid("The Character result is missing a sheet.")) };
    let first = takes.is_empty();
    takes.push(json!({
        "id":version.id, "face":face, "body":body, "description":description, "prompt":prompt,
        "sources":fields.get("images").cloned().unwrap_or_else(|| json!([])), "runIds": [version.run_id]
    }));
    if first {
        look["approved"] = json!(version.id);
    }
    held.set("character", c);
    Ok(())
}

/// Remove a discarded take from its owning Look in the same transaction as `lock.discard`.
/// Refuses if any other Look depends on this take as its source, naming the dependent Look(s).
/// Returns whether the discarded take was its owning Look's approved selection.
pub(super) fn discard(written: &mut Written, name: &str, take_id: &str) -> Result<bool, Error> {
    if take_id.is_empty() {
        return Ok(false);
    }
    let held = written.get_mut(name)?;
    let Some(mut c) = held.get("character").cloned() else {
        return Ok(false);
    };
    let Some(looks) = c.get_mut("looks").and_then(Value::as_array_mut) else {
        return Ok(false);
    };
    let Some(owner_index) = looks
        .iter()
        .position(|look| look["takes"].as_array().is_some_and(|takes| takes.iter().any(|t| t["id"] == take_id)))
    else {
        return Ok(false);
    };
    let owner_id = looks[owner_index]["id"].as_str().unwrap_or_default().to_owned();
    let owner_approved = looks[owner_index]["approved"].as_str().map(str::to_owned);
    let dependents: Vec<String> = looks
        .iter()
        .enumerate()
        .filter(|(idx, _)| *idx != owner_index)
        .filter(|(_, other)| {
            other["fromTakeId"].as_str() == Some(take_id)
                || (other["sourceLookId"].as_str() == Some(owner_id.as_str())
                    && other["fromTakeId"].as_str().is_none()
                    && owner_approved.as_deref() == Some(take_id))
        })
        .map(|(_, other)| {
            other["name"]
                .as_str()
                .filter(|s| !s.is_empty())
                .or_else(|| other["id"].as_str())
                .unwrap_or("another Look")
                .to_owned()
        })
        .collect();
    if !dependents.is_empty() {
        let names: Vec<&str> = dependents.iter().map(String::as_str).collect();
        let list = super::history::listing(&names);
        let verb = if dependents.len() == 1 { "depends" } else { "depend" };
        return Err(invalid(&format!("Cannot discard this take because Look {list} {verb} on it.")));
    }
    let owner = &mut looks[owner_index];
    if let Some(takes) = owner.get_mut("takes").and_then(Value::as_array_mut) {
        takes.retain(|t| t["id"] != take_id);
    }
    let was_approved = owner_approved.as_deref() == Some(take_id);
    if was_approved && let Some(map) = owner.as_object_mut() {
        map.remove("approved");
        map.remove("description");
    }
    held.set("character", c);
    Ok(was_approved)
}

/// Structural invariant for a Character box: whenever the resulting box carries a non-null
/// `character` payload, it must remain a tool-less `image` box. Shared by client write guards
/// and history replay (`Written::restore_fields`).
pub(super) fn check_shape(held: &super::written::Boxed, patch: &Map<String, Value>) -> Result<(), Error> {
    if patch.get("character").or_else(|| held.get("character")).is_none_or(Value::is_null) {
        return Ok(());
    }
    if patch.get("tool").or_else(|| held.get("tool")).and_then(Value::as_str).is_some_and(|s| !s.trim().is_empty())
        || patch.get(format::NODE_KIND).or_else(|| held.get(format::NODE_KIND)).and_then(Value::as_str) != Some("image") {
        return Err(invalid("A Character is an image box without a tool."));
    }
    Ok(())
}

/// A tool change would turn a Character into an unrelated generator while leaving pinned files
/// and possibly an in-flight take. A Character must stay a tool-less image box.
pub(super) fn guard(held: &super::written::Boxed, patch: &mut Map<String, Value>) -> Result<(), Error> {
    if held.get("character").is_none() && patch.get("character").is_none_or(Value::is_null) {
        return Ok(());
    }
    check_shape(held, patch)?;
    if let Some(value) = patch.get_mut("character") {
        preserve_takes(held.get("character"), value)?;
    }
    Ok(())
}
