//! Bind a Character mention once to an approved snapshot. Each sheet travels as
//! an ordinary image. Keep the grouping until edit promotion determines labels.
use super::{
    Binder, HashMap, PromptBindState, PromptToken, graph, json, name_key, render_tokenized_prompt,
};

pub(super) struct Subject {
    asset: usize,
    face: String,
    body: Option<String>,
    description: String,
}

impl Subject {
    fn token(&self) -> String {
        // Cannot collide with an authored reference (project names exclude '@').
        format!("@character:{}", self.asset)
    }
}

impl Binder<'_> {
    pub(super) fn bind_character(
        &mut self,
        j: usize,
        mention: &graph::Mention<'_>,
        takes: &[&str],
        state: &mut PromptBindState,
    ) -> Result<String, String> {
        if !mention.role.is_reference() || mention.version.is_some() || mention.span.is_some() {
            return Err("a Character needs a plain reference or a named Look".into());
        }
        if let Some(why) = self.unusable(takes, "image") {
            return Err(why);
        }
        let asset = &self.call.doc.assets[j];
        let take = asset.select_look(mention.part)?;
        if let Some(other) = self.selected_looks.get(&j) {
            if other != take.look {
                return Err("two Looks for the same Character require separate shots".into());
            }
            if let Some(subject) = state.characters.iter().find(|s| s.asset == j) {
                return Ok(subject.token());
            }
        }
        self.selected_looks.insert(j, take.look.to_owned());
        let mut add = |sheet: &str, hash: &str, description: &str| -> Result<String, String> {
            if self.call.gone.contains(hash)
                || !self.call.lock.files.get(hash).is_some_and(|file| {
                    (file.here || file.stays()) && file.media() == Some("image")
                })
            {
                return Err(format!(
                    "the approved {sheet} sheet is missing or is not a project image"
                ));
            }
            let key = format!("{} {sheet}", asset.name);
            state.references.push(json!({
                "key": key, "type": "image", "file": hash, "asset_type": "character",
                "role": "reference", "description": description,
                "metadata": {
                    "character_id": asset.id, "look_id": take.look, "take_id": take.take,
                    "sheet": sheet
                }
            }));
            Ok(key)
        };
        let face = add("face", &take.face, &take.description)?;
        let body = (take.face != take.body)
            .then(|| add("body", &take.body, ""))
            .transpose()?;
        let subject = Subject {
            asset: j,
            face,
            body,
            description: take.description,
        };
        let token = subject.token();
        state.characters.push(subject);
        Ok(token)
    }
}

impl PromptBindState {
    /// The six-section dialect numbers pictures independently of videos and
    /// sounds. Group definitions use these labels, even with a plate in slot 1.
    pub(super) fn number_character_images(&mut self) -> Result<(), &'static str> {
        let mut picture = 0;
        for r in &mut self.references {
            if r["type"] != "image" {
                continue;
            }
            picture += 1;
            let Some(key) = r["key"].as_str() else {
                continue;
            };
            for subject in &mut self.characters {
                let name = if key == subject.face {
                    &mut subject.face
                } else if let Some(name) = subject.body.as_mut().filter(|name| key == name.as_str())
                {
                    name
                } else {
                    continue;
                };
                *name = format!("Picture {picture}");
                r["key"] = json!(name);
                break;
            }
        }
        // Ref2VA limits in minimax-h3/src/ref2va.rs. A silent truncation here
        // could turn one person's definition into a reference to somebody else.
        if picture > 9 || self.references.len() > 12 {
            return Err("the selected Looks exceed the six-section picture or media budget");
        }
        let mut names: std::collections::HashSet<_> = (1..=self.characters.len())
            .map(|n| format!("subject {n}"))
            .collect();
        for r in &self.references {
            if let Some(key) = r["key"].as_str()
                && !names.insert(name_key(key))
            {
                return Err("an asset name collides with a Character subject or picture label");
            }
        }
        Ok(())
    }

    pub(super) fn character_text(
        &mut self,
        segments: Vec<PromptToken>,
        original: Option<Vec<PromptToken>>,
        mut labels: HashMap<String, String>,
        six_section: bool,
        renders_description: bool,
    ) -> String {
        let mut definitions = vec![];
        let mut retention = vec![];
        let mut groups = vec![];
        for (i, subject) in self.characters.iter().enumerate() {
            let n = i + 1;
            let name = if six_section {
                format!("<Subject {n}>")
            } else {
                format!("Character {n}")
            };
            labels.insert(subject.token(), name.clone());
            if six_section {
                retention.push(format!(
                    "{name}: fully_preserved - keep this person's appearance."
                ));
            }
            let face = &labels[&subject.face];
            let body = subject.body.as_ref().map(|key| labels[key].as_str());
            if renders_description {
                definitions.push(format!("{name}: {}", subject.description));
                continue;
            }
            let mut line = match body {
                Some(body) => format!(
                    "{name} is one person with the face from {face} and the build and clothes from {body}."
                ),
                None => format!("{name} is the person in {face}."),
            };
            if !subject.description.is_empty() {
                line.push(' ');
                line.push_str(&subject.description);
            }
            groups.push((face.clone(), body.map(str::to_owned)));
            definitions.push(line);
        }
        let mut text = render_tokenized_prompt(segments, &labels);
        if let Some(original) = original {
            if six_section {
                // The model appends each sheet's saved description to its
                // definition unless the rewriter already included it.
                if keeps_groups(&text, &groups) {
                    return text;
                }
                self.said.push(
                    "The rewrite lost a Character grouping. Using the original prompt.".into(),
                );
                text = render_tokenized_prompt(original, &labels);
            } else if self
                .characters
                .iter()
                .all(|subject| text.contains(&subject.description))
            {
                return text;
            }
        }
        let defs = definitions.join("\n");
        if !six_section {
            return format!("{defs}\n{text}");
        }
        let text = text.trim();
        let rest = if let Some(body) = text.strip_prefix("subject_definitions:") {
            format!("\n{}", body.trim_start())
        } else if [
            "summary:",
            "retention_analysis:",
            "detailed_description:",
            "integrated_multimodal_description:",
        ]
        .iter()
        .any(|h| text.starts_with(h))
        {
            format!("\n\n{text}")
        } else {
            let keep = retention.join("\n");
            let shot = if text.starts_with("[Shot ") {
                ""
            } else {
                "[Shot 1] "
            };
            format!(
                "\n\nsummary:\n{text}\n\nretention_analysis:\n{keep}\n\ndetailed_description:\n{shot}{text}"
            )
        };
        format!("subject_definitions:\n{defs}{rest}")
    }
}

/// The six-section formatter accepts a definition led by a subject label.
/// Each actor's views must occur on one line, and that line must be theirs alone.
fn keeps_groups(text: &str, groups: &[(String, Option<String>)]) -> bool {
    let Some((_, section)) = text.split_once("subject_definitions:") else {
        return false;
    };
    let Some((defs, _)) = section.split_once("summary:") else {
        return false;
    };
    let mut claimed = std::collections::HashSet::new();
    groups.iter().all(|(face, body)| {
        let mut lines = defs.lines().filter(|line| {
            line.contains(face) || body.as_ref().is_some_and(|label| line.contains(label))
        });
        let Some(line) = lines.next() else {
            return false;
        };
        // Two separate lines can still collapse distinct actors by reusing
        // the same subject name. Match the renderer's case and separator folds.
        let Some((label, _)) = line
            .trim_start_matches([' ', '\t', '-', '*'])
            .strip_prefix('<')
            .and_then(|s| s.split_once('>'))
        else {
            return false;
        };
        lines.next().is_none()
            && !label.trim().is_empty()
            && claimed.insert(name_key(label))
            && line.contains(face)
            && body.as_ref().is_none_or(|label| line.contains(label))
    })
}
