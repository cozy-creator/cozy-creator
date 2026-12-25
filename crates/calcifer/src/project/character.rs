//! A Character render uses the same frozen box, project walk and durable take as any other render.
//! Only its input selection and its two-sheet result differ. No browser need be present at landing.
use super::{Error, Kind, Lock, Value, folder, format, written::Written};
use api::calcifer::project::Runs;
use serde_json::{Map, json};

fn invalid(message: &str) -> Error {
    Error::new(Kind::Validation, "character_look", message)
}

fn named<'a>(items: &'a Value, id: &str) -> Result<&'a Value, Error> {
    let mut found = items.as_array().into_iter().flatten().filter(|item| item["id"] == id);
    found.next().filter(|_| found.next().is_none()).ok_or_else(|| invalid("Choose a saved Look and a single source take."))
}

fn image(lock: &Lock, value: &Value) -> Result<String, Error> {
    value.as_str().filter(|id| {
        folder::valid_sha256(id) && lock.files.get(*id).is_some_and(|file| {
            (file.here || file.stays()) && file.media() == Some("image")
        })
    }).map(str::to_owned).ok_or_else(|| invalid("A reference is missing or is not a project image. Choose a saved image."))
}

/// Like a chat question, rewrite only the render's own copy. Use exact photo digests, so a raw
/// reference may still be used after its original file box is deleted or has another take.
pub(super) fn snapshot(
    written: &mut Written, lock: &Lock, asked: &Runs, id: &str,
) -> Result<(), Error> {
    let [name] = asked.names.as_slice() else { return Err(invalid("Choose one Character.")) };
    if id.is_empty() || asked.n > 1 || asked.seeds.len() > 1 || asked.pickup.is_some()
        || asked.question.is_some() || !asked.returned.is_empty() || asked.approve
    {
        return Err(invalid("Prepare one Look at a time. Select another take on the Look itself."));
    }
    let held = written.get_mut(name)?;
    let character = held.get("character").ok_or_else(|| invalid("Choose a Character."))?;
    let look = named(&character["looks"], id)?;
    let mut fields = vec![(format::NODE_KIND.into(), json!("image"))];
    if id == "default" {
        let pins = character["rawPins"].as_array().filter(|pins| !pins.is_empty()
            && character["raws"].as_array().is_some_and(|raws| raws.len() == pins.len()))
            .ok_or_else(|| invalid("Add a saved photo for each raw reference."))?;
        let images = pins.iter().map(|p| image(lock, &p["sha256"])).collect::<Result<Vec<_>, _>>()?;
        fields.push(("tool".into(), json!("_/character/prepare")));
        fields.push(("images".into(), json!(images)));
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
    held.fields = fields;
    Ok(())
}

/// Generated takes belong to the project. A client can select a known take, never substitute
/// a different face or body under an existing id. A write from an older tab may omit later takes.
fn preserve_takes(old: Option<&Value>, value: &mut Value) -> Result<(), Error> {
    let raws = value["raws"].as_array().ok_or_else(|| invalid("A Character needs a list of photos."))?;
    let pins = value["rawPins"].as_array().map_or(&[][..], Vec::as_slice);
    if raws.len() != pins.len() || pins.iter().any(|p| !p["sha256"].as_str().is_some_and(folder::valid_sha256)) {
        return Err(invalid("Each source needs its saved photo digest."));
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
        let Some(was) = previous.iter().find(|v| v["id"] == id) else {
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
