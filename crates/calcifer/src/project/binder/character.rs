//! Bind a Character mention once to an approved snapshot. Each sheet travels as
//! an ordinary image. Keep the grouping until edit promotion determines labels.
use super::{
    Binder, HashMap, PromptBindState, PromptToken, graph, json, name_key, render_tokenized_prompt,
};

use api::canonical_prompt::{contains_media_label, six_section};

#[derive(Clone)]
pub(super) struct Subject {
    asset: usize,
    face: Option<String>,
    body: Option<String>,
    description: String,
    /// `true` when the author explicitly pinned `<Face:Character>` (always enforce face-only retention).
    face_pinned: bool,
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
        let mut add = |sheet: &str, hash: &str, description: &str| -> Result<String, String> {
            if self.call.gone.contains(hash) {
                return Err(format!(
                    "the approved {sheet} sheet is missing or is not a project image"
                ));
            }
            let key = format!("{} {sheet}", asset.name);
            let mut reference = json!({
                "key": key, "type": "image", "file": hash, "asset_type": "character",
                "role": "reference", "description": description,
                "metadata": {
                    "character_id": asset.id, "look_id": take.look, "take_id": take.take,
                    "sheet": sheet
                }
            });
            if face_only {
                reference["metadata"]["scope"] = json!("face");
            }
            state.references.push(reference);
            Ok(key)
        };
        let face = add("face", &take.face, &take.description)?;
        let body = take.body.as_deref().map(|hash| add("body", hash, "")).transpose()?;
        let subject = Subject {
            asset: j,
            face: Some(face),
            body,
            description: take.description,
            face_pinned: face_only,
        };
        let token = subject.token();
        state.characters.push(subject);
        Ok(token)
    }
}

impl PromptBindState {
    /// Drops any Character sheet keys removed from `self.references` by dynamic reference-image
    /// selection (`xs-294`). Fail-closed validation guarantees at least one sheet remains per
    /// bound Character.
    pub(super) fn sync_character_sheets_to_references(&mut self) {
        let kept_keys: std::collections::HashSet<&str> = self
            .references
            .iter()
            .filter_map(|r| r.get("key").and_then(serde_json::Value::as_str))
            .collect();
        for subject in &mut self.characters {
            if subject.face.as_deref().is_some_and(|k| !kept_keys.contains(k)) {
                subject.face = None;
            }
            if subject.body.as_deref().is_some_and(|k| !kept_keys.contains(k)) {
                subject.body = None;
            }
        }
    }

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
                let name = if let Some(face) = subject.face.as_mut().filter(|f| key == f.as_str()) {
                    face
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

    /// Natural-prose rewrites (e.g. `qwen-image-2`, `minimax-h3-image`, `p-h3-image`,
    /// `flux.3-klein`) do not repeat the verbatim `Character N is one person...` boilerplate;
    /// accept them when every bound Character's kept sheet media label(s) survive cleanly
    /// (`cl-1629`, `xs-294`).
    fn keeps_prose_bindings(&self, text: &str, labels: &HashMap<String, String>) -> bool {
        self.characters.iter().all(|subject| {
            let has_any = subject.face.is_some() || subject.body.is_some();
            has_any
                && subject
                    .face
                    .as_ref()
                    .is_none_or(|face| contains_media_label(text, labels[face].as_str()))
                && subject
                    .body
                    .as_ref()
                    .is_none_or(|body| contains_media_label(text, labels[body].as_str()))
        })
    }

    /// Renders bound Character prompt text, returning `(rendered_text, fell_back_to_original)`.
    pub(super) fn character_text(
        &mut self,
        segments: Vec<PromptToken>,
        original: Option<Vec<PromptToken>>,
        mut labels: HashMap<String, String>,
        six_section: bool,
        renders_description: bool,
        editing: bool,
    ) -> (String, bool) {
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
            let mut line = match (&subject.face, &subject.body) {
                (Some(face), Some(body)) => {
                    if renders_description {
                        format!("{name}:")
                    } else {
                        format!(
                            "{name} is one person. Use the facial features from {} and the build and clothing from {}. Show the person once, without the sheet layout.",
                            labels[face], labels[body]
                        )
                    }
                }
                (Some(face), None) => {
                    if subject.face_pinned {
                        faces.push(n);
                    }
                    let face_label = &labels[face];
                    let mut text = format!(
                        "{name} is one person. Use {face_label} for facial identity only. Show this person once, without the sheet layout."
                    );
                    if editing && subject.face_pinned {
                        text.push_str(" Keep this performer's original hair, body, clothing, expression and performance from the source video, except for changes requested by the editor.");
                    }
                    text
                }
                (None, Some(body)) => {
                    let body_label = &labels[body];
                    format!(
                        "{name} is one person. Use {body_label} for build and clothing. Show this person once, without the sheet layout."
                    )
                }
                (None, None) => format!("{name}:"),
            };
            if !subject.description.is_empty() {
                line.push(' ');
                line.push_str(&subject.description);
            }
            definitions.push(line);
        }
        let mut text = render_tokenized_prompt(segments, &labels);
        if let Some(original) = original {
            // Keep a rewrite only if it preserves all approved (and kept) bindings.
            if six_section {
                let groups: Vec<(&str, Option<&str>)> = self
                    .characters
                    .iter()
                    .filter_map(|s| match (&s.face, &s.body) {
                        (Some(f), Some(b)) => Some((labels[f].as_str(), Some(labels[b].as_str()))),
                        (Some(f), None) => Some((labels[f].as_str(), None)),
                        (None, Some(b)) => Some((labels[b].as_str(), None)),
                        (None, None) => None,
                    })
                    .collect();
                if groups.len() == self.characters.len()
                    && six_section::keeps_groups(&text, &groups)
                    && let Some(rewritten) = six_section::render_rewrite(&text, &definitions, &faces)
                {
                    return (rewritten, false);
                }
            } else if definitions.iter().all(|line| text.contains(line))
                || (!renders_description && self.keeps_prose_bindings(&text, &labels))
            {
                return (text, false);
            }
            self.said
                .push("The rewrite lost a Character grouping. Using the original prompt.".into());
            text = render_tokenized_prompt(original, &labels);
            let rendered = if six_section {
                six_section::render(&text, &definitions, &faces)
            } else {
                format!("{}\n{text}", definitions.join("\n"))
            };
            return (rendered, true);
        }
        let rendered = if six_section {
            six_section::render(&text, &definitions, &faces)
        } else {
            format!("{}\n{text}", definitions.join("\n"))
        };
        (rendered, false)
    }
}
