//! The H3 six-section dialect maps a face and optional body to a single subject.
//! Both the project planner and H3 execution use the same media limits.
pub const H3_MAX_IMAGE_REFERENCES: usize = 9;
pub const H3_MAX_VIDEO_REFERENCES: usize = 3;
pub const H3_MAX_AUDIO_REFERENCES: usize = 3;
pub const H3_MAX_REFERENCES: usize = 12;

pub fn check_budget(kinds: impl IntoIterator<Item = impl AsRef<str>>) -> Result<(), &'static str> {
    let (mut images, mut videos, mut audio) = (0, 0, 0);
    for kind in kinds {
        match kind.as_ref() {
            "image" => images += 1,
            "video" => videos += 1,
            "audio" => audio += 1,
            _ => return Err("unknown media kind in a Character prompt"),
        }
    }
    if images > H3_MAX_IMAGE_REFERENCES
        || videos > H3_MAX_VIDEO_REFERENCES
        || audio > H3_MAX_AUDIO_REFERENCES
        || images + videos + audio > H3_MAX_REFERENCES
    {
        return Err("selected Looks exceed the H3 picture, video, sound or total reference limit");
    }
    Ok(())
}

pub fn subject(n: usize) -> String {
    format!("<Subject {n}>")
}

/// A rewriter may change the action. It may not renumber, exchange or split a
/// subject's sheets. A label mentioned in another definition is ambiguous.
pub fn keeps_groups(text: &str, groups: &[(&str, Option<&str>)]) -> bool {
    let Some((defs, _)) = text
        .trim_start()
        .strip_prefix("subject_definitions:")
        .and_then(|section| section.split_once("summary:"))
    else {
        return false;
    };
    groups.iter().enumerate().all(|(i, &(face, body))| {
        let tag = subject(i + 1);
        let mut lines = defs
            .lines()
            .filter(|s| s.contains(face) || body.is_some_and(|b| s.contains(b)) || s.contains(&tag));
        let Some(line) = lines.next() else {
            return false;
        };
        lines.next().is_none()
            && line
                .trim_start_matches([' ', '\t', '-', '*'])
                .starts_with(&tag)
            && line.matches(face).count() == 1
            && match body {
                Some(b) => line.matches(b).count() == 1 && line.find(face) < line.find(b),
                None => line.matches("<Picture ").count() == 1,
            }
    })
}

fn face_retention(i: usize) -> String {
    format!("{}: partially_preserved - keep the facial identity only.", subject(i))
}

pub fn render(text: &str, definitions: &[String], faces: &[usize]) -> String {
    let text = text.trim();
    let defs = definitions.join("\n");
    let rest = if let Some(body) = text.strip_prefix("subject_definitions:") {
        // Use the approved definitions even when the rewriter supplied its own
        // wording. Leave other people and subsequent sections intact.
        let (prior, rest) = body.split_once("summary:").unwrap_or((body, ""));
        let extra = prior
            .lines()
            .filter(|line| {
                let line = line.trim_start_matches([' ', '\t', '-', '*']);
                !(1..=definitions.len()).any(|n| line.starts_with(&subject(n)))
            })
            .collect::<Vec<_>>()
            .join("\n");
        let mut suffix = String::new();
        if !extra.trim().is_empty() {
            suffix.push('\n');
            suffix.push_str(extra.trim());
        }
        if body.contains("summary:") {
            suffix.push_str("\n\nsummary:");
            suffix.push_str(rest);
        }
        suffix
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
        let keep = (1..=definitions.len())
            .map(|i| {
                if faces.contains(&i) {
                    face_retention(i)
                } else {
                    format!("{}: fully_preserved - keep this person's appearance.", subject(i))
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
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

/// Only sanitize model-written retention lines. Leave explicit editor instructions intact.
pub fn render_rewrite(text: &str, definitions: &[String], faces: &[usize]) -> Option<String> {
    let prompt = render(text, definitions, faces);
    if faces.is_empty() {
        return Some(prompt);
    }
    // A rewrite can reassert full clothing retention even after its subject
    // definitions have been corrected. Protect only the affected subject lines.
    let mut retention = false;
    let mut lines = Vec::new();
    for line in prompt.lines() {
        let trimmed = line.trim_start_matches([' ', '\t', '-', '*']);
        if trimmed.starts_with("retention_analysis:") {
            retention = true;
        } else if ["summary:", "detailed_description:", "integrated_multimodal_description:", "overall_soundscape:", "non_diegetic_music:"].iter().any(|h| trimmed.starts_with(h)) {
            retention = false;
        }
        if retention && let Some(&i) = faces.iter().find(|&&n| trimmed.contains(&subject(n))) {
            // Never remove or transfer a second actor's instructions on a shared line.
            if !trimmed.starts_with(&subject(i)) || trimmed.matches("<Subject ").count() != 1 {
                return None;
            }
            lines.push(face_retention(i));
        } else {
            lines.push(line.to_owned());
        }
    }
    Some(lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewritten_subjects_cannot_exchange_sheets_or_overwrite_the_binding() {
        let groups = [
            ("<Picture 1>", Some("<Picture 2>")),
            ("<Picture 3>", Some("<Picture 4>")),
        ];
        let text = "subject_definitions:\n<Subject 1> from <Picture 1> and <Picture 2>\n<Subject 2> from <Picture 3> and <Picture 4>\nsummary:\nWave.";
        assert!(keeps_groups(text, &groups));
        assert!(!keeps_groups(
            &text.replace("<Picture 1> and <Picture 2>", "<Picture 2> and <Picture 1>"),
            &groups
        ));
        assert!(!keeps_groups(
            &text.replace("<Picture 2>", "<Picture 4>"),
            &groups
        ));
        let result = render(
            text,
            &["<Subject 1> approved".into(), "<Subject 2> approved".into()],
            &[],
        );
        assert_eq!(
            result,
            "subject_definitions:\n<Subject 1> approved\n<Subject 2> approved\n\nsummary:\nWave."
        );
        let mixed = "summary:\nWave.\nretention_analysis:\n<Subject 1>: keep <Subject 2> in the red coat.";
        assert!(render_rewrite(mixed, &["<Subject 1> approved".into()], &[1]).is_none());
        assert!(check_budget(["image"; 9]).is_ok());
        assert!(check_budget(["image"; 10]).is_err());
    }
}
