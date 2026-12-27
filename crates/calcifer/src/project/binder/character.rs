//! Bind a Character mention once to an approved snapshot. Each sheet travels as
//! an ordinary image. Keep the grouping until edit promotion determines labels.
use super::{
    Binder, HashMap, PromptBindState, PromptToken, graph, json, name_key, render_tokenized_prompt,
};

use api::canonical_prompt::{contains_media_label, six_section};

pub(super) struct Subject {
    asset: usize,
    face: String,
    body: Option<String>,
    description: String,
    own_words: bool,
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
            face,
            body,
            description: take.description,
            own_words: take.own_words,
        };
        let token = subject.token();
        state.characters.push(subject);
        Ok(token)
    }
}

impl PromptBindState {
    /// Beside another picture the sheets stay apart: from joined ones Qwen-Image 2 mixes two Characters up with Turbo, and it isn't told which
    /// picture is the one to edit.
    pub(super) fn only_characters(&self) -> bool {
        self.references.len() == self.characters.iter().map(|s| 1 + usize::from(s.body.is_some())).sum::<usize>()
    }

    /// A Character with both sheets goes in as one picture: the package joins the sheets marked here. What `character/prepare` wrote of them stays
    /// out, as Qwen's guide says to point at the picture and not to describe a person's features. What somebody wrote themselves stays (cm-016).
    pub(super) fn join_sheets(&mut self) {
        for subject in &mut self.characters {
            let Some(body) = &subject.body else { continue };
            for r in self.references.iter_mut().filter(|r| r["key"] == subject.face.as_str() || r["key"] == body.as_str()) {
                r["metadata"]["joined"] = json!(true);
                if !subject.own_words {
                    r["description"] = json!("");
                }
            }
            if !subject.own_words {
                subject.description.clear();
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

    /// Natural-prose rewrites (e.g. `qwen-image-2`, `minimax-h3-image`, `p-h3-image`,
    /// `flux.3-klein`) do not repeat the verbatim `Character N is one person...` boilerplate;
    /// accept them when every bound Character's required face (and full-look body) media label
    /// survives cleanly (`cl-1629`).
    fn keeps_prose_bindings(&self, text: &str, labels: &HashMap<String, String>) -> bool {
        self.characters.iter().all(|subject| {
            let face = labels[&subject.face].as_str();
            contains_media_label(text, face)
                && subject
                    .body
                    .as_ref()
                    .is_none_or(|body| contains_media_label(text, labels[body].as_str()))
        })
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
                        "{name} is one person. Use the facial features from {} and the build and clothing from {}. Show the person once, without the sheet layout.",
                        labels[&subject.face], labels[body]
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
        let mut text = render_tokenized_prompt(segments, &labels);
        if let Some(original) = original {
            // Keep a rewrite only if it preserves all approved bindings.
            if six_section {
                let groups = self
                    .characters
                    .iter()
                    .map(|s| (labels[&s.face].as_str(), s.body.as_ref().map(|k| labels[k].as_str())))
                    .collect::<Vec<_>>();
                if six_section::keeps_groups(&text, &groups)
                    && let Some(rewritten) = six_section::render_rewrite(&text, &definitions, &faces)
                {
                    return rewritten;
                }
            } else if definitions.iter().all(|line| text.contains(line))
                || (!renders_description && self.keeps_prose_bindings(&text, &labels))
            {
                return text;
            }
            self.said
                .push("The rewrite lost a Character grouping. Using the original prompt.".into());
            text = render_tokenized_prompt(original, &labels);
        }
        if six_section {
            six_section::render(&text, &definitions, &faces)
        } else {
            format!("{}\n{text}", definitions.join("\n"))
        }
    }
}
