//! Bind a Character mention once to an approved snapshot. Each sheet travels as
//! an ordinary image (`face` first, then `body`, preserving RC direct-call and pre-PR saved
//! rewrite ordering). Keep the grouping until edit promotion and Stage 3 binding determine labels.
use super::{
    Binder, HashMap, PromptBindState, PromptToken, graph, json, name_key, render_tokenized_prompt,
};

use api::canonical_prompt::six_section;
use serde_json::Value;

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

    /// Deterministically ground EVERY chosen character in an H3 six-section rewrite (`cl-1851`):
    /// - Numbers kept character image sheets as `Picture N` (matching RC and `needs::labels::settle`)
    /// - Replaces every chosen character's `<Subject N>` line inside `subject_definitions:` with
    ///   Cozy's exact definition naming ONLY that character's own chosen `<Picture k>` sheet(s)
    ///   (never allowing a rewrite to swap or mix sheets between actors)
    /// - Rejects (`Ok(None)`) any `retention_analysis:` line that mixes a face-only subject onto a
    ///   multi-person or non-leading line so face-only refs never inherit clothing/body details.
    pub(super) fn ground_six_section_rewrite(
        &self,
        prompt_text: &str,
        references: &mut [Value],
        editing: bool,
    ) -> Result<Option<String>, &'static str> {
        six_section::check_budget(
            references
                .iter()
                .map(|r| r["type"].as_str().unwrap_or("")),
        )?;

        let mut picture = 0usize;
        let mut char_pics: Vec<(Option<String>, Option<String>)> =
            vec![(None, None); self.characters.len()];
        let mut character_pictures: Vec<String> = Vec::new();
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
                character_pictures.push(pic_tag.clone());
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

        let mut definitions = Vec::new();
        let mut faces = Vec::new();
        for (subject, (face_pic, body_pic)) in self.characters.iter().zip(char_pics.iter()) {
            if face_pic.is_none() && body_pic.is_none() {
                continue;
            }
            let n = definitions.len() + 1;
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
            definitions.push(def);
        }

        if definitions.is_empty() {
            return Ok(Some(text));
        }

        Ok(six_section::render_rewrite_with_pictures(
            &text,
            &definitions,
            &faces,
            &character_pictures,
        ))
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
            if six_section {
                if let Some(rewritten) = six_section::render_rewrite(&text, &definitions, &faces) {
                    return rewritten;
                }
                self.said
                    .push("The rewrite lost a Character grouping. Using the original prompt.".into());
                text = render_tokenized_prompt(original, &labels);
            } else {
                return text;
            }
        }
        if six_section {
            six_section::render(&text, &definitions, &faces)
        } else {
            format!("{}\n{text}", definitions.join("\n"))
        }
    }
}
