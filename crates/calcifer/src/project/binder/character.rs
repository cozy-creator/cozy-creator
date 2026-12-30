//! Bind a Character mention once to an approved snapshot. Each sheet travels as
//! an ordinary image (`face` first, then `body`, preserving RC direct-call and pre-PR saved
//! rewrite ordering). Keep the grouping until edit promotion and Stage 3 binding determine labels.
use super::{
    Binder, HashMap, PromptBindState, PromptToken, graph, json, name_key, render_tokenized_prompt,
};

use api::canonical_prompt::{contains_media_label, six_section};
use serde_json::Value;

pub(super) struct Subject {
    asset: usize,
    pub(super) group: String,
    face: String,
    body: Option<String>,
    description: String,
    own_words: bool,
}

/// Said where a rewrite can't be used because its people can't be told apart.
pub(super) const WHO_IS_WHO: &str = "Your prompt went out as you wrote it: the rewrite didn't say clearly which Character is who. \"Refresh\" at the enhanced prompt asks for a new one.";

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
        // Preserve RC sheet order (`face` first, then `body`) so direct calls and pre-PR saved
        // rewrites keep identical `<Picture 1>` / `<Picture 2>` mappings. Copy `description` onto
        // `body` too so omitting `face` via Qwen-4 never loses the character's appearance text.
        // For `<Face:Name>`, `take.body` is `None` and `take.description` is empty (zero body/wardrobe leak).
        let face = add("face", &take.face, &take.description)?;
        let body = take
            .body
            .as_deref()
            .map(|hash| add("body", hash, &take.description))
            .transpose()?;
        let subject = Subject {
            asset: j,
            group,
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

    /// Natural-prose rewrites from non-selecting rewriters (custom `.wasm` packages, official
    /// native rewriters, and saved pre-PR rewrites) do not repeat the verbatim
    /// `Character N is one person...` boilerplate; accept them when every bound Character's
    /// required face (and full-look body) media label survives cleanly (`cl-1629`, `cl-1851`).
    pub(super) fn keeps_prose_bindings(
        &self,
        text: &str,
        labels: &HashMap<String, String>,
    ) -> bool {
        self.characters.iter().all(|subject| {
            let Some(face) = labels.get(&subject.face).map(String::as_str) else {
                return false;
            };
            contains_media_label(text, face)
                && subject.body.as_ref().is_none_or(|body| {
                    labels
                        .get(body)
                        .map(String::as_str)
                        .is_some_and(|label| contains_media_label(text, label))
                })
        })
    }

    /// Checks whether a non-selecting rewrite on a non-H3-video model preserved its Character
    /// bindings (either verbatim `Character N` definitions or, for models that do not render
    /// `{description}` labels, every required Character media label via [`Self::keeps_prose_bindings`]).
    pub(super) fn keeps_non_six_section_rewrite(
        &self,
        text: &str,
        labels: &HashMap<String, String>,
        renders_description: bool,
        editing: bool,
    ) -> bool {
        if !renders_description && self.keeps_prose_bindings(text, labels) {
            return true;
        }
        self.characters.iter().enumerate().all(|(i, subject)| {
            let name = format!("Character {}", i + 1);
            let mut line = if let Some(body) = &subject.body {
                if renders_description {
                    format!("{name}:")
                } else {
                    let (Some(face_lbl), Some(body_lbl)) =
                        (labels.get(&subject.face), labels.get(body))
                    else {
                        return false;
                    };
                    format!(
                        "{name} is one person. Use the facial features from {face_lbl} and the build and clothing from {body_lbl}. Show the person once, without the sheet layout."
                    )
                }
            } else {
                let Some(face_lbl) = labels.get(&subject.face) else {
                    return false;
                };
                let mut def = format!(
                    "{name} is one person. Use {face_lbl} for facial identity only. Show this person once, without the sheet layout."
                );
                if editing {
                    def.push_str(" Keep this performer's original hair, body, clothing, expression and performance from the source video, except for changes requested by the editor.");
                }
                def
            };
            if !subject.description.is_empty() {
                line.push(' ');
                line.push_str(&subject.description);
            }
            text.contains(&line)
        })
    }

    /// An H3 six-section rewrite in which each chosen character's `<Subject N>` line is Cozy's own and names that character's chosen sheets
    /// alone (`cl-1851`). N is the rewrite's: its scene is told with it. `Ok(Err)`, with what to say: it can't be used, as it isn't clear
    /// who is who in it, or a face alone shares a `retention_analysis:` line and would be given somebody's clothes.
    pub(super) fn ground_six_section_rewrite(
        &self,
        prompt_text: &str,
        references: &mut [Value],
        editing: bool,
    ) -> Result<Result<String, &'static str>, &'static str> {
        six_section::check_budget(
            references
                .iter()
                .map(|r| r["type"].as_str().unwrap_or("")),
        )?;

        let mut picture = 0usize;
        let mut char_pics: Vec<(Option<String>, Option<String>)> =
            vec![(None, None); self.characters.len()];
        let mut sem_to_pic: Vec<(String, String)> = Vec::new();

        for r in references.iter_mut() {
            if r["type"] != "image" {
                continue;
            }
            picture += 1;
            let pic_key = format!("Picture {picture}");
            let pic_tag = format!("<{pic_key}>");
            let meta_group = r
                .get("metadata")
                .and_then(|m| m.get("group"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            let meta_sheet = r
                .get("metadata")
                .and_then(|m| m.get("sheet"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            let meta_sem = r
                .get("metadata")
                .and_then(|m| m.get("semantic_id"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            if let (Some(group), Some(sheet)) = (meta_group, meta_sheet)
                && let Some(idx) = self
                    .characters
                    .iter()
                    .position(|s| name_key(&s.group) == name_key(&group))
            {
                match sheet.as_str() {
                    "face" => char_pics[idx].0 = Some(pic_tag.clone()),
                    "body" => char_pics[idx].1 = Some(pic_tag.clone()),
                    _ => {}
                }
                if let Some(sem) = meta_sem {
                    sem_to_pic.push((format!("<{sem}>"), pic_tag));
                }
                r["key"] = json!(pic_key);
            }
        }

        let mut names: std::collections::HashSet<_> = (1..=self.characters.len())
            .map(|n| format!("subject {n}"))
            .collect();
        for r in references.iter() {
            if let Some(key) = r["key"].as_str()
                && !names.insert(name_key(key))
            {
                return Err("an asset name collides with a Character subject or picture label");
            }
        }

        // Replace any surviving raw `<group.sheet>` tags left after Stage 3 expansion with their
        // canonical `<Picture N>` labels so zero orphan semantic tags remain.
        let mut text = prompt_text.to_owned();
        for (sem_tag, pic_tag) in &sem_to_pic {
            text = text.replace(sem_tag, pic_tag);
        }

        let chosen = self.characters.iter().zip(&char_pics).filter(|(_, (face, body))| face.is_some() || body.is_some()).collect::<Vec<_>>();
        if chosen.is_empty() {
            return Ok(Ok(text));
        }
        let people = chosen.iter().map(|(_, (face, body))| face.iter().chain(body).cloned().collect()).collect::<Vec<Vec<_>>>();
        let Some(numbers) = six_section::numbers(&text, &people) else {
            return Ok(Err(WHO_IS_WHO));
        };
        let mut definitions = Vec::new();
        let mut faces = Vec::new();
        for ((subject, (face_pic, body_pic)), n) in chosen.into_iter().zip(numbers) {
            let name = six_section::subject(n);
            let mut def = if subject.face_only() {
                faces.push(n);
                let face = face_pic.as_deref().unwrap_or("<Picture 1>");
                let mut line = format!(
                    "{name} is one person. Use {face} for facial identity only. Show this person once, without the sheet layout."
                );
                if editing {
                    line.push_str(" Keep this performer's original hair, body, clothing, expression and performance from the source video, except for changes requested by the editor.");
                }
                line
            } else {
                match (face_pic.as_deref(), body_pic.as_deref()) {
                    (Some(face), Some(body)) => format!(
                        "{name} is one person. Use the facial features from {face} and the build and clothing from {body}. Show the person once, without the sheet layout."
                    ),
                    (None, Some(body)) => format!(
                        "{name} is one person. Use the build and appearance from {body}. Show the person once, without the sheet layout."
                    ),
                    (Some(face), None) => format!(
                        "{name} is one person. Use the facial features from {face}. Show the person once, without the sheet layout."
                    ),
                    (None, None) => unreachable!(),
                }
            };
            if !subject.description.is_empty() {
                def.push(' ');
                def.push_str(&subject.description);
            }
            definitions.push((n, def));
        }
        definitions.sort_by_key(|(n, _)| *n);
        let grounded = six_section::render_with_pictures(&text, &definitions, &faces, &people.concat());
        Ok(six_section::sanitize_face_retention(&grounded, &faces)
            .ok_or("The rewrite mixed a face-only Character retention line. Using the original prompt."))
    }

    pub(super) fn character_text(
        &self,
        segments: Vec<PromptToken>,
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
        let text = render_tokenized_prompt(segments, &labels);
        if six_section {
            six_section::render(&text, &definitions, &faces)
        } else {
            format!("{}\n{text}", definitions.join("\n"))
        }
    }
}
