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

/// `line`'s `<Subject N>` numbers, in the order they stand.
fn subjects_in(line: &str) -> impl Iterator<Item = usize> + '_ {
    line.split("<Subject ").skip(1).filter_map(|rest| rest.split_once('>')?.0.parse().ok())
}

fn unmarked(line: &str) -> &str {
    line.trim_start_matches([' ', '\t', '-', '*'])
}

/// Whether a definition line is about something else than a person: it begins with the tag of, say, a sound (`<Tape> is the voice of …`).
fn of_something_else<'a>(line: &str, mut pictures: impl Iterator<Item = &'a String>) -> bool {
    line.starts_with('<') && !line.starts_with("<Subject ") && !pictures.any(|picture| line.starts_with(picture.as_str()))
}

/// The number a rewrite's own `subject_definitions:` give each person, told by the pictures (`people[i]`) its line names. The scene is
/// told with these numbers, in whatever order the rewriter chose. `None` unless everybody has one of their own.
pub fn numbers(text: &str, people: &[Vec<String>]) -> Option<Vec<usize>> {
    defined(split_first_section(text.trim().strip_prefix("subject_definitions:")?).0, people)?.0.into_iter().collect()
}

/// As `numbers`, and whoever a text in sections names nowhere gets the next free one. `None` where it speaks of a subject that it
/// doesn't say who it is: that may be them.
pub fn numbers_for_all(text: &str, people: &[Vec<String>]) -> Option<Vec<usize>> {
    let text = text.trim();
    let definitions = match text.strip_prefix("subject_definitions:") {
        Some(body) => split_first_section(body).0,
        None => SECTION_HEADERS.iter().any(|header| text.starts_with(header)).then_some("")?,
    };
    let (mut numbers, others) = defined(definitions, people)?;
    let unclear = people.iter().zip(&numbers).any(|(pictures, n)| n.is_none() && pictures.iter().any(|picture| text.contains(picture.as_str())))
        || subjects_in(text).any(|n| !numbers.contains(&Some(n)) && !others.contains(&n));
    if unclear && numbers.contains(&None) {
        return None;
    }
    let mut last = subjects_in(text).max().unwrap_or_default();
    for n in numbers.iter_mut().filter(|n| n.is_none()) {
        last += 1;
        *n = Some(last);
    }
    numbers.into_iter().collect()
}

/// The number that `definitions` give each person, if any, and those of others who have a picture. `None` if it isn't clear who is who.
fn defined(definitions: &str, people: &[Vec<String>]) -> Option<(Vec<Option<usize>>, Vec<usize>)> {
    let mut numbers = vec![None; people.len()];
    let mut others = Vec::new();
    for line in definitions.lines().map(unmarked).filter(|line| !of_something_else(line, people.iter().flatten())) {
        let first = subjects_in(line).next();
        let leads = first.filter(|&n| line.starts_with(&subject(n)));
        let mut named = (0..people.len()).filter(|&i| people[i].iter().any(|picture| line.contains(picture.as_str())));
        let Some(person) = named.next() else {
            // Somebody from another picture, unless it only says more of a person.
            others.extend(leads.filter(|_| line.matches('<').count() > subjects_in(line).count()));
            continue;
        };
        if named.next().is_some() {
            return None;
        }
        let Some(n) = leads.or(first) else { continue };
        if (leads.is_none() && subjects_in(line).any(|other| other != n)) || numbers[person].is_some_and(|had| had != n) {
            return None;
        }
        numbers[person] = Some(n);
    }
    let own = numbers.iter().enumerate().all(|(i, n)| n.is_none_or(|own| !numbers[..i].contains(n) && !others.contains(&own)));
    own.then_some((numbers, others))
}

pub fn render(text: &str, definitions: &[String], faces: &[usize]) -> String {
    let definitions = definitions.iter().cloned().enumerate().map(|(i, line)| (i + 1, line)).collect::<Vec<_>>();
    render_with_pictures(text, &definitions, faces, &[])
}

/// Replaces the `subject_definitions:` line of each person in `definitions`, by number, with Cozy's own, and strikes out every other
/// line about a person that names one of their pictures. The rest stays, also a line that only mentions them (`<Voice> is the voice of
/// <Subject 1>`).
pub fn render_with_pictures(
    text: &str,
    definitions: &[(usize, String)],
    faces: &[usize],
    character_pictures: &[String],
) -> String {
    let text = text.trim();
    let defs = definitions.iter().map(|(_, line)| line.as_str()).collect::<Vec<_>>().join("\n");
    let rest = if let Some(body) = text.strip_prefix("subject_definitions:") {
        // Use the approved definitions even when the rewriter supplied its own
        // wording or mixed sheets. Leave non-character definitions and subsequent sections intact.
        let (prior, after) = split_first_section(body);
        let extra = prior
            .lines()
            .filter(|line| {
                let line = unmarked(line);
                !line.is_empty()
                    && !definitions.iter().any(|(n, _)| line.starts_with(&subject(*n)))
                    && (of_something_else(line, character_pictures.iter())
                        || !character_pictures.iter().any(|picture| line.contains(picture.as_str())))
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
    } else if SECTION_HEADERS.iter().any(|h| text.starts_with(h)) {
        format!("\n\n{text}")
    } else {
        let keep = definitions
            .iter()
            .map(|&(i, _)| {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn people_keep_the_numbers_the_rewrite_gave_them() {
        let person = |pictures: &[usize]| pictures.iter().map(|n| format!("<Picture {n}>")).collect::<Vec<_>>();
        let people = [person(&[1, 2]), person(&[3]), person(&[4, 5])];
        let told = |lines: &str| numbers(&format!("subject_definitions:\n{lines}\n\nsummary:\nWave."), &people);
        assert_eq!(told("<Subject 1> from <Picture 4> and <Picture 5>\n- <Subject 2> from <Picture 3>\nThe man in <Picture 1> and <Picture 2> is <Subject 3>."), Some(vec![3, 2, 1]));
        // Somebody from a plain picture comes first; a voice is no second line for its person.
        assert_eq!(told("<Subject 1> is the man in <Photo>.\n<Subject 2> from <Picture 1>, friend of <Subject 1>\n<Subject 3> from <Picture 3>\n<Subject 4> from <Picture 4>\n<Voice> is the voice of <Subject 2>.\n<Tape> is the voice of <Picture 1> and <Picture 2>, heard by <Subject 3>."), Some(vec![2, 3, 4]));
        for unclear in [
            "<Subject 1> from <Picture 1>\n<Subject 2> from <Picture 3>",
            "<Subject 1> from <Picture 1> and <Picture 3>\n<Subject 2> from <Picture 4>",
            "<Subject 1> from <Picture 1>\n<Subject 1> from <Picture 3>\n<Subject 2> from <Picture 4>",
            "<Subject 1> from <Picture 1>\n<Subject 2> from <Picture 2>\n<Subject 3> from <Picture 3>\n<Subject 4> from <Picture 4>",
            "<Subject 1> from <Photo>\n<Subject 1> from <Picture 1>\n<Subject 2> from <Picture 3>\n<Subject 3> from <Picture 4>",
            "Next to <Subject 1> stands <Subject 2> from <Picture 1>\n<Subject 3> from <Picture 3>\n<Subject 4> from <Picture 4>",
        ] {
            assert_eq!(told(unclear), None, "{unclear}");
        }
        assert_eq!(numbers("Two people in a park", &people), None);
    }

    #[test]
    fn whoever_a_text_names_nowhere_gets_the_next_number() {
        let people = [vec!["<Picture 1>".to_owned(), "<Picture 2>".to_owned()], vec!["<Picture 3>".to_owned()]];
        let told = |text: &str| numbers_for_all(text, &people);
        assert_eq!(told("subject_definitions:\n<Subject 1> is the yard in <Yard>.\n<Subject 3> from <Picture 3>\n\nsummary:\n<Subject 3> waves in <Subject 1>."), Some(vec![4, 3]));
        assert_eq!(told("summary:\nAn empty yard."), Some(vec![1, 2]));
        for unclear in [
            "Two people in a park",
            "subject_definitions:\n<Subject 1> is a woman in a red coat.\n<Subject 2> from <Picture 3>\n\nsummary:\nWave.",
            "subject_definitions:\n<Subject 2> from <Picture 3>\n\nsummary:\n<Subject 1> waves.",
            "subject_definitions:\n<Subject 1> from <Picture 3>\n\nsummary:\nThe woman in <Picture 1> waves.",
            "subject_definitions:\n<Subject 1> from <Picture 1> and <Picture 3>\n\nsummary:\nWave.",
        ] {
            assert_eq!(told(unclear), None, "{unclear}");
        }
    }

    #[test]
    fn definitions_are_replaced_and_a_shared_retention_line_never_dresses_a_face() {
        let text = "subject_definitions:\nThe woman in <Picture 1> and <Picture 4> is <Subject 1>.\n<Subject 2> from <Picture 2> and <Picture 3>\n<Audio 1> is the voice of <Subject 1>.\n<Audio 2> is the voice of <Picture 2> and <Picture 3>.\n<Picture 2> has the red coat.\nsummary:\nWave.";
        let result = render_with_pictures(
            text,
            &[(1, "<Subject 1> approved".into()), (2, "<Subject 2> approved".into())],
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
            "subject_definitions:\n<Subject 1> approved\n<Subject 2> approved\n<Audio 1> is the voice of <Subject 1>.\n<Audio 2> is the voice of <Picture 2> and <Picture 3>.\n\nsummary:\nWave."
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
                sanitize_face_retention(unsafe_line, &[1]).is_none(),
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
