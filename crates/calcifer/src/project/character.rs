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

/// A stale page may have edited a draft before another tab's take landed. The project owns the
/// takes; preserve them and their selection when the patch didn't see them. Explicit selection
/// of an existing take is allowed. Changes to the Look's description leave the take immutable.
fn preserve_takes(old: &Value, value: &mut Value) -> Result<(), Error> {
    let Some(looks) = value.get_mut("looks").and_then(Value::as_array_mut) else { return Err(invalid("A Character needs a default Look.")) };
    for look in looks.iter_mut() {
        let id = look["id"].as_str().filter(|s| !s.is_empty()).ok_or_else(|| invalid("Give the Look an id."))?;
        let Some(was) = old["looks"].as_array().and_then(|items| items.iter().find(|v| v["id"] == id)) else {
            if look["takes"].as_array().is_some_and(|v| !v.is_empty()) {
                return Err(invalid("A new Look starts without generated takes."));
            }
            continue;
        };
        if was["takes"] != look["takes"] {
            look["takes"] = was["takes"].clone();
            if let Some(selected) = was.get("approved") {
                look["approved"] = selected.clone();
            }
        }
    }
    if old["looks"].as_array().into_iter().flatten().any(|was| !looks.iter().any(|l| l["id"] == was["id"])) {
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

/// A tool change would turn a Character into an unrelated generator while leaving pinned files
/// and possibly an in-flight take. A Character must stay a tool-less image box.
pub(super) fn guard(held: &super::written::Boxed, patch: &mut Map<String, Value>) -> Result<(), Error> {
    if held.get("character").is_none() && patch.get("character").is_none_or(Value::is_null) {
        return Ok(());
    }
    if patch.get("tool").or_else(|| held.get("tool")).and_then(Value::as_str).is_some_and(|s| !s.trim().is_empty())
        || patch.get(format::NODE_KIND).or_else(|| held.get(format::NODE_KIND)).and_then(Value::as_str) != Some("image") {
        return Err(invalid("A Character is an image box without a tool."));
    }
    if let (Some(old), Some(value)) = (held.get("character"), patch.get_mut("character")) {
        preserve_takes(old, value)?;
    }
    Ok(())
}
