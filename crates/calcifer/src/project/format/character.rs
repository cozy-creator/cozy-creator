//! A Character is a tool-less image box. Only one approved take of the referenced
//! Look contributes inputs. Its draft, other Looks and raw sources stay private.
use super::{Asset, Files, Lock, Value, graph, json, name_key};
use serde::Deserialize;
use std::collections::HashSet;

/// Captured as one selection so a body, face and caption cannot come from
/// different attempts. The stable IDs distinguish equal-looking approvals.
pub(in crate::project) struct Selected<'a> {
    pub look: &'a str,
    pub take: &'a str,
    pub face: String,
    pub body: Option<String>,
    pub description: String,
    /// Somebody wrote or changed the description; otherwise it's what `character/prepare` saw.
    pub own_words: bool,
}

impl Selected<'_> {
    pub(super) fn files(&self) -> Files {
        let mut files = Files::from([("image".into(), self.face.clone())]);
        if let Some(body) = &self.body {
            files.insert("body".into(), body.clone());
        }
        files
    }

    pub(super) fn signature(&self, asset: &Asset) -> Value {
        if self.body.is_none() {
            return json!({"character":asset.id,"look":self.look,"take":self.take,"face":self.face,"scope":"face"});
        }
        json!({
            "character": asset.id, "look": self.look, "take": self.take,
            "face": self.face, "body": self.body, "description": self.description
        })
    }
}

#[derive(Deserialize)]
struct Look<'a> {
    id: &'a str,
    name: &'a str,
    #[serde(default, borrow)]
    aliases: Vec<&'a str>,
    approved: Option<&'a str>,
    description: Option<&'a str>,
    #[serde(borrow)]
    takes: Vec<Take<'a>>,
}

#[derive(Deserialize)]
struct Take<'a> {
    id: &'a str,
    face: Option<&'a str>,
    body: Option<&'a str>,
    description: Option<&'a str>,
}

fn image(value: Option<&str>) -> Result<String, &'static str> {
    let text = value.unwrap_or_default();
    let hash = text.strip_prefix("sha256:").unwrap_or(text);
    if hash.len() != 64
        || !hash
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err("an approved sheet is missing its full image digest");
    }
    Ok(format!("sha256:{hash}"))
}

fn description(value: Option<&str>) -> Result<String, &'static str> {
    let text = value.ok_or("the approved description must be text")?;
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    // This field is evidence, never a prompt template or a source of dependencies.
    let lower = line.to_ascii_lowercase();
    if line.contains(['<', '>', '[', ']'])
        || [
            "subject_definitions",
            "summary",
            "retention_analysis",
            "detailed_description",
            "integrated_multimodal_description",
            "overall_soundscape",
            "non_diegetic_music",
        ]
        .iter()
        .any(|header| lower.contains(&format!("{header}:")))
    {
        return Err("remove model labels or section headers from the Look description");
    }
    Ok(line)
}

impl Asset {
    /// A semantic tag on an ordinary file never changes how its mentions work.
    pub(in crate::project) fn character(&self) -> Option<&Value> {
        if self.kind == "image" {
            self.inputs.get("character")
        } else {
            None
        }
    }

    /// Resolve exactly the same selection for rendering, Auto and inspection.
    /// Never use the standing image as a substitute for a missing named Look.
    pub(in crate::project) fn character_reference(
        &self,
        mention: &graph::Mention<'_>,
        lock: &Lock,
    ) -> Result<Selected<'_>, &'static str> {
        let selected = self.select_look(Some(*mention))?;
        for hash in std::iter::once(&selected.face).chain(selected.body.iter()) {
            if !lock
                .files
                .get(hash)
                .is_some_and(|file| (file.here || file.stays()) && file.media() == Some("image"))
            {
                return Err("an approved sheet is missing or is not a project image");
            }
        }
        Ok(selected)
    }

    pub(in crate::project) fn select_look(
        &self,
        mention: Option<graph::Mention<'_>>,
    ) -> Result<Selected<'_>, &'static str> {
        let face_only = mention.is_some_and(|m| m.role.is_face());
        if mention.is_some_and(|m| (!m.role.is_reference() && !face_only) || m.version.is_some() || m.span.is_some()) {
            return Err("use a Character or Character.Look, optionally prefixed with Face:");
        }
        let selector = mention.and_then(|m| m.part);
        let data = self.character().ok_or("this box is not a Character")?;
        let looks =
            Vec::<Look<'_>>::deserialize(&data["looks"]).map_err(|_| "invalid Character Looks")?;
        if looks.first().is_none_or(|look| look.id != "default") {
            return Err("this Character has no Default Look");
        }
        let wanted = name_key(selector.unwrap_or("Default"));
        let mut names = HashSet::new();
        let mut ids = HashSet::new();
        let mut selected = None;
        for look in looks {
            if look.id.is_empty()
                || !ids.insert(look.id)
                || (look.id == "default") != (name_key(look.name) == "default")
            {
                return Err("ambiguous Look identity or missing Default name");
            }
            for &name in std::iter::once(&look.name).chain(&look.aliases) {
                let key = name_key(name);
                if !graph::is_name(name)
                    || !name.chars().any(char::is_alphabetic)
                    || matches!(
                        key.as_str(),
                        "cleaned" | "image" | "video" | "audio" | "file"
                    )
                    || !names.insert(key)
                {
                    return Err("invalid, reserved or ambiguous Look name");
                }
            }
            if name_key(look.name) == wanted
                || look.aliases.iter().any(|name| name_key(name) == wanted)
            {
                selected = Some(look);
            }
        }
        let look = selected.ok_or("this Look does not exist")?;
        let id = look
            .approved
            .filter(|s| !s.is_empty())
            .ok_or("approve a take for this Look first")?;
        let mut matches = look.takes.iter().filter(|take| take.id == id);
        let take = matches.next().ok_or("the approved take is missing")?;
        if matches.next().is_some() {
            return Err("the approved take ID is ambiguous");
        }
        let face = image(take.face)?;
        // No dependency on the turnaround or wardrobe text for a face-only mention.
        let (body, description) = if face_only {
            (None, String::new())
        } else {
            let body = image(take.body)?;
            if face == body {
                return Err("a Character needs separate face and body sheets");
            }
            (Some(body), description(look.description.or(take.description))?)
        };
        // A named Look's take has the instruction that somebody gave for it.
        let own_words = look.description.is_some() || look.id != "default";
        Ok(Selected { look: look.id, take: id, face, body, description, own_words })
    }
}
