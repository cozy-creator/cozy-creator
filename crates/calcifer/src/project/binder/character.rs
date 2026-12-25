//! Bind a Character mention once to an approved snapshot. Each sheet travels as
//! an ordinary image. Keep the grouping until edit promotion determines labels.
use super::{
    Binder, HashMap, PromptBindState, PromptToken, graph, json, name_key, render_tokenized_prompt,
};

use api::canonical_prompt::six_section;

pub(super) struct Subject {
    asset: usize,
    face: String,
    body: String,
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
        if let Some(why) = self.unusable(takes, "image") {
            return Err(why);
        }
        let asset = &self.call.doc.assets[j];
        let take = asset.character_reference(mention, self.call.lock)?;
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
            if self.call.gone.contains(hash) {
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
        let body = add("body", &take.body, "")?;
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
                } else if key == subject.body {
                    &mut subject.body
                } else {
                    continue;
                };
                *name = format!("Picture {picture}");
                r["key"] = json!(name);
                break;
            }
        }
        six_section::check_budget(
            self.references
                .iter()
                .map(|r| r["type"].as_str().unwrap_or("")),
        )?;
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
        for (i, subject) in self.characters.iter().enumerate() {
            let n = i + 1;
            let name = if six_section {
                six_section::subject(n)
            } else {
                format!("Character {n}")
            };
            labels.insert(subject.token(), name.clone());
            let mut line = if renders_description {
                format!("{name}:")
            } else {
                format!(
                    "{name} is one person. Use the facial features from {} and the build and clothing from {}. Show the person once, without the sheet layout.",
                    labels[&subject.face], labels[&subject.body]
                )
            };
            if !subject.description.is_empty() {
                line.push(' ');
                line.push_str(&subject.description);
            }
            definitions.push(line);
        }
        let mut text = render_tokenized_prompt(segments, &labels);
        if let Some(original) = original {
            // Keep a rewrite only if it preserves all approved bindings.
            if six_section {
                let groups = self
                    .characters
                    .iter()
                    .map(|s| (labels[&s.face].as_str(), labels[&s.body].as_str()))
                    .collect::<Vec<_>>();
                if six_section::keeps_groups(&text, &groups) {
                    return six_section::render(&text, &definitions);
                }
            } else if definitions.iter().all(|line| text.contains(line)) {
                return text;
            }
            self.said
                .push("The rewrite lost a Character grouping. Using the original prompt.".into());
            text = render_tokenized_prompt(original, &labels);
        }
        if six_section {
            six_section::render(&text, &definitions)
        } else {
            format!("{}\n{text}", definitions.join("\n"))
        }
    }
}
