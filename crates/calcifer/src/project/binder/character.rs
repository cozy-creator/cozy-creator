//! Bind a Character mention once to an approved snapshot. Each sheet travels as
//! an ordinary image (`body` first, then `face`, `cl-1851`). Keep the grouping until edit
//! promotion and Stage 3 binding determine native labels.
use super::{
    Binder, HashMap, PromptBindState, PromptToken, graph, json, name_key, render_tokenized_prompt,
};

use api::canonical_prompt::six_section;

pub(super) struct Subject {
    asset: usize,
    pub(super) group: String,
    face: String,
    body: Option<String>,
    description: String,
}

impl Subject {
    fn token(&self) -> String {
        // Cannot collide with an authored reference (project names exclude '@').
        format!("@character:{}", self.asset)
    }

    pub(super) fn face_only(&self) -> bool {
        self.body.is_none()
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
        let face_only = take.body.is_none();
        if let Some((other, scope)) = self.selected_looks.get(&j) {
            if other != take.look || *scope != face_only {
                return Err("use one Look and either Face or full references for each Character".into());
            }
            if let Some(subject) = state.characters.iter().find(|s| s.asset == j) {
                return Ok(subject.token());
            }
        }
        self.selected_looks.insert(j, (take.look.to_owned(), face_only));
        let group = match mention.part {
            Some(part) if take.look != "default" => format!("{}.{part}", asset.name),
            _ => asset.name.clone(),
        };
        let mut add = |sheet: &str, hash: &str, description: &str| -> Result<String, String> {
            if self.call.gone.contains(hash) {
                return Err(format!(
                    "the approved {sheet} sheet is missing or is not a project image"
                ));
            }
            let key = format!("{} {sheet}", asset.name);
            let semantic_id = format!("{group}.{sheet}");
            let mut reference = json!({
                "key": key, "type": "image", "file": hash, "asset_type": "character",
                "role": "reference", "description": description,
                "metadata": {
                    "character_id": asset.id, "look_id": take.look, "take_id": take.take,
                    "sheet": sheet, "group": group, "semantic_id": semantic_id
                }
            });
            if face_only {
                reference["metadata"]["scope"] = json!("face");
                reference["metadata"]["locked_include"] = json!(true);
            }
            state.references.push(reference);
            Ok(key)
        };
        // Canonical sheet order (`cl-1851`): `body` first, then `face`, copying `description` onto
        // `body` too so omitting `face` never loses the character's appearance description.
        // For `<Face:Name>`, `take.body` is `None` and `take.description` is empty (zero body/wardrobe leak).
        let body = take
            .body
            .as_deref()
            .map(|hash| add("body", hash, &take.description))
            .transpose()?;
        let face = add("face", &take.face, &take.description)?;
        let subject = Subject {
            asset: j,
            group,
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
                } else if let Some(body) = subject.body.as_mut().filter(|b| key == b.as_str()) {
                    body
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

    pub(super) fn face_only_subject_indices(&self) -> Vec<usize> {
        self.characters
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.face_only().then_some(i + 1))
            .collect()
    }

    pub(super) fn semantic_group_labels(&self) -> HashMap<String, String> {
        self.characters
            .iter()
            .map(|s| (s.token(), format!("<{}>", s.group)))
            .collect()
    }

    pub(super) fn character_text(
        &mut self,
        segments: Vec<PromptToken>,
        original: Option<Vec<PromptToken>>,
        mut labels: HashMap<String, String>,
        six_section: bool,
        renders_description: bool,
        editing: bool,
    ) -> String {
        let mut definitions = vec![];
        let mut faces = vec![];
        for (i, subject) in self.characters.iter().enumerate() {
            let n = i + 1;
            let name = if six_section {
                six_section::subject(n)
            } else {
                format!("Character {n}")
            };
            labels.insert(subject.token(), name.clone());
            let mut line = if let Some(body) = &subject.body {
                if renders_description {
                    format!("{name}:")
                } else {
                    format!(
                        "{name} is one person. Use the build and clothing from {} and the facial features from {}. Show the person once, without the sheet layout.",
                        labels[body], labels[&subject.face]
                    )
                }
            } else {
                faces.push(n);
                let face = &labels[&subject.face];
                let mut text = format!("{name} is one person. Use {face} for facial identity only. Show this person once, without the sheet layout.");
                if editing {
                    text.push_str(" Keep this performer's original hair, body, clothing, expression and performance from the source video, except for changes requested by the editor.");
                }
                text
            };
            if !subject.description.is_empty() {
                line.push(' ');
                line.push_str(&subject.description);
            }
            definitions.push(line);
        }
        let text = render_tokenized_prompt(segments, &labels);
        // Per `cl-1851`: NEVER discard a rewrite via prose-scraping (`keeps_prose_bindings` /
        // `six_section::keeps_groups` deleted). Keep rewrites cleanly, sanitizing only face-only
        // retention lines on H3 six-section prompts.
        if original.is_some() {
            return if six_section && !faces.is_empty() {
                six_section::sanitize_face_retention(&text, &faces)
            } else {
                text
            };
        }
        if six_section {
            six_section::render(&text, &definitions, &faces)
        } else {
            format!("{}\n{text}", definitions.join("\n"))
        }
    }
}
