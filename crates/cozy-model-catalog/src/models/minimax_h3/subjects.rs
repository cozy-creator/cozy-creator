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

const SECTION_HEADERS: &[&str] = &[
    "summary:",
    "retention_analysis:",
    "detailed_description:",
    "integrated_multimodal_description:",
    "overall_soundscape:",
    "non_diegetic_music:",
];

fn split_first_section(body: &str) -> (&str, Option<&str>) {
    let mut offset = 0usize;
    for raw_line in body.split_inclusive('\n') {
        let trimmed = raw_line.trim_start_matches([' ', '\t', '-', '*']);
        if SECTION_HEADERS.iter().any(|h| trimmed.starts_with(h)) {
            return (&body[..offset], Some(&body[offset..]));
        }
        offset += raw_line.len();
    }
    (body, None)
}

pub fn render(text: &str, definitions: &[String], faces: &[usize]) -> String {
    render_with_pictures(text, definitions, faces, &[])
}

/// Deterministically replace every chosen character's `<Subject N>` definition line inside
/// `subject_definitions:` with Cozy's exact per-character sheet definitions (stripping any
/// model-written line referencing `<Subject 1..=N>` or any bound character `<Picture k>`),
/// leaving non-character lines and all subsequent sections intact.
pub fn render_with_pictures(
    text: &str,
    definitions: &[String],
    faces: &[usize],
    character_pictures: &[String],
) -> String {
    let text = text.trim();
    let defs = definitions.join("\n");
    let rest = if let Some(body) = text.strip_prefix("subject_definitions:") {
        // Use the approved definitions even when the rewriter supplied its own
        // wording or mixed sheets. Leave non-character definitions and subsequent sections intact.
        let (prior, after) = split_first_section(body);
        let extra = prior
            .lines()
            .filter(|line| {
                let line = line.trim_start_matches([' ', '\t', '-', '*']);
                if line.is_empty() {
                    return false;
                }
                let names_subject = (1..=definitions.len()).any(|n| line.contains(&subject(n)));
                let names_char_picture = character_pictures
                    .iter()
                    .any(|pic| !pic.is_empty() && line.contains(pic.as_str()));
                !names_subject && !names_char_picture
            })
            .collect::<Vec<_>>()
            .join("\n");
        let mut suffix = String::new();
        if !extra.trim().is_empty() {
            suffix.push('\n');
            suffix.push_str(extra.trim());
        }
        if let Some(after) = after {
            let trimmed_after = after.trim_start();
            if !trimmed_after.is_empty() {
                suffix.push_str("\n\n");
                suffix.push_str(trimmed_after);
            }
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

/// Sanitize face-only retention lines. Returns `None` if a `retention_analysis:` line mentions a
/// face-only subject on a multi-person or non-leading line so a face-only reference can NEVER pull
/// clothing/body retention details from another actor's line.
pub fn sanitize_face_retention(text: &str, faces: &[usize]) -> Option<String> {
    if faces.is_empty() {
        return Some(text.to_owned());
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
        if retention && let Some(&i) = faces.iter().find(|&&n| trimmed.contains(&subject(n))) {
            // Never let a face-only subject share a retention line with another person or inherit
            // clothes/body details from a non-leading mention.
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

/// Deterministically enforce approved `<Subject N>` definitions AND sanitize face-only retention
/// lines. Returns `None` if a face-only subject appears on an unsafe multi-person retention line.
pub fn render_rewrite(text: &str, definitions: &[String], faces: &[usize]) -> Option<String> {
    render_rewrite_with_pictures(text, definitions, faces, &[])
}

pub fn render_rewrite_with_pictures(
    text: &str,
    definitions: &[String],
    faces: &[usize],
    character_pictures: &[String],
) -> Option<String> {
    let prompt = render_with_pictures(text, definitions, faces, character_pictures);
    sanitize_face_retention(&prompt, faces)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_rewrite_grounds_subjects_and_rejects_face_only_multi_person_retention() {
        let text = "subject_definitions:\nThe woman in <Picture 1> and <Picture 4> is <Subject 1>.\n<Subject 2> from <Picture 2> and <Picture 3>\n<Audio 1> is the ambient track.\nsummary:\nWave.";
        let result = render_with_pictures(
            text,
            &["<Subject 1> approved".into(), "<Subject 2> approved".into()],
            &[],
            &[
                "<Picture 1>".into(),
                "<Picture 2>".into(),
                "<Picture 3>".into(),
                "<Picture 4>".into(),
            ],
        );
        assert_eq!(
            result,
            "subject_definitions:\n<Subject 1> approved\n<Subject 2> approved\n<Audio 1> is the ambient track.\n\nsummary:\nWave."
        );

        // Single-subject face-only retention line is rewritten safely.
        let face_text = "summary:\nWave.\nretention_analysis:\n<Subject 1>: fully_preserved - keep red coat.";
        assert!(
            sanitize_face_retention(face_text, &[1])
                .expect("single-subject face line sanitized")
                .contains("<Subject 1>: partially_preserved - keep the facial identity only.")
        );

        // Multi-person retention line mentioning a face-only subject MUST return None so the
        // face-only subject never pulls clothing/body details from a shared line.
        for unsafe_line in [
            "summary:\nWave.\nretention_analysis:\n<Subject 1> and <Subject 2>: fully_preserved - keep their coats.",
            "summary:\nWave.\nretention_analysis:\n<Subject 2>: keep <Subject 1> in the red coat.",
            "summary:\nWave.\nretention_analysis:\nKeep <Subject 1>'s jacket and boots.",
        ] {
            assert!(
                render_rewrite(unsafe_line, &["<Subject 1> approved".into()], &[1]).is_none(),
                "must reject unsafe multi-person face-only retention line: {unsafe_line}"
            );
        }

        // Works even when `subject_definitions:` is followed directly by `detailed_description:`.
        let no_summary = "subject_definitions:\n<Subject 1> bogus\ndetailed_description:\n[Shot 1] Walk.";
        assert_eq!(
            render(no_summary, &["<Subject 1> approved".into()], &[]),
            "subject_definitions:\n<Subject 1> approved\n\ndetailed_description:\n[Shot 1] Walk."
        );

        assert!(check_budget(["image"; 9]).is_ok());
        assert!(check_budget(["image"; 10]).is_err());
    }
}
