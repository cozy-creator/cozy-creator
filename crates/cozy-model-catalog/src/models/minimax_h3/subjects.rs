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

/// Sanitize face-only retention lines without discarding Qwen-4 rewrites (`cl-1851`).
pub fn sanitize_face_retention(text: &str, faces: &[usize]) -> String {
    if faces.is_empty() {
        return text.to_owned();
    }
    let mut retention = false;
    let mut lines = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start_matches([' ', '\t', '-', '*']);
        if trimmed.starts_with("retention_analysis:") {
            retention = true;
        } else if [
            "summary:",
            "detailed_description:",
            "integrated_multimodal_description:",
            "overall_soundscape:",
            "non_diegetic_music:",
        ]
        .iter()
        .any(|h| trimmed.starts_with(h))
        {
            retention = false;
        }
        if retention
            && let Some(&i) = faces.iter().find(|&&n| trimmed.contains(&subject(n)))
            && trimmed.starts_with(&subject(i))
            && trimmed.matches("<Subject ").count() == 1
        {
            lines.push(face_retention(i));
        } else {
            lines.push(line.to_owned());
        }
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_and_budget_work_without_prose_scraping() {
        let text = "subject_definitions:\n<Subject 1> from <Picture 1> and <Picture 2>\n<Subject 2> from <Picture 3> and <Picture 4>\nsummary:\nWave.";
        let result = render(
            text,
            &["<Subject 1> approved".into(), "<Subject 2> approved".into()],
            &[],
        );
        assert_eq!(
            result,
            "subject_definitions:\n<Subject 1> approved\n<Subject 2> approved\n\nsummary:\nWave."
        );
        let face_text = "summary:\nWave.\nretention_analysis:\n<Subject 1>: fully_preserved - keep clothing.";
        assert!(
            sanitize_face_retention(face_text, &[1])
                .contains("<Subject 1>: partially_preserved - keep the facial identity only.")
        );
        assert!(check_budget(["image"; 9]).is_ok());
        assert!(check_budget(["image"; 10]).is_err());
    }
}
