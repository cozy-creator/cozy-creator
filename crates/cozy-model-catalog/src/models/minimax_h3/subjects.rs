//! The H3 six-section dialect maps two ordered sheets to a single subject.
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
pub fn keeps_groups(text: &str, groups: &[(&str, &str)]) -> bool {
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
            .filter(|s| s.contains(face) || s.contains(body) || s.contains(&tag));
        let Some(line) = lines.next() else {
            return false;
        };
        lines.next().is_none()
            && line
                .trim_start_matches([' ', '\t', '-', '*'])
                .starts_with(&tag)
            && line.contains(face)
            && line.contains(body)
    })
}

pub fn render(text: &str, definitions: &[String]) -> String {
    let text = text.trim();
    let defs = definitions.join("\n");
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
        let keep = (1..=definitions.len())
            .map(|i| {
                format!(
                    "{}: fully_preserved - keep this person's appearance.",
                    subject(i)
                )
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
