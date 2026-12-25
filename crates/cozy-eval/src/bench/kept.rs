//! What a rewrite kept of the prompt it was made from: the pictures it names, its quoted text, and MiniMax-H3's sections.

use api::guides::for_tool;
use serde::Serialize;

use super::schema::{CacheRecord, ModelBenchSpec, PromptCase};
use crate::protocols::extract_quoted_text;

#[derive(Debug, PartialEq, Serialize)]
pub(super) struct Kept {
    /// How many things the rewrite had to keep.
    pub(super) asked: usize,
    /// Those it lost, in words.
    pub(super) lost: Vec<String>,
}

/// None if nothing rewrote `rec`'s prompt, or `case` has other words by now.
pub(super) fn of_record(rec: &CacheRecord, case: Option<&PromptCase>, model: Option<&ModelBenchSpec>) -> Option<Kept> {
    let case = case.filter(|case| rec.rewrite_s.is_some() && case.prompt == rec.prompt_original)?;
    // The rewriter was given `cozy_prompt`, which names the pictures; `prompt_original` doesn't.
    let given = case.cozy_prompt.as_deref().unwrap_or(&case.prompt);
    let lineage = model.and_then(|model| for_tool(model.cozy_target_for_case(case), None, None)).map_or("", |guide| guide.lineage.as_str());
    Some(kept(given, &rec.prompt_sent, lineage, !case.ref_paths.is_empty()))
}

/// Each `<name>` once: a key that is the same for `<My_Dog>` and `<my-dog>`, and the name as written.
fn mentions(text: &str) -> Vec<(String, &str)> {
    let mut found: Vec<(String, &str)> = Vec::new();
    for (at, _) in text.match_indices('<') {
        let Some((name, _)) = text[at + 1..].split_once('>') else { break };
        let key = name.to_ascii_lowercase().replace('_', "-");
        let named = !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-.:".contains(&b));
        if named && key != "think" && !name.starts_with(':') && !name.ends_with(':') && found.iter().all(|(known, _)| *known != key) {
            found.push((key, name));
        }
    }
    found
}

fn kept(given: &str, rewrite: &str, lineage: &str, has_refs: bool) -> Kept {
    let edits = given.to_ascii_lowercase().contains("<edit:");
    // Which picture it edits is the box's own prompt's to say, not the rewrite's.
    let (given, rewrite) = (given.replace("<edit:", "<"), rewrite.replace("<edit:", "<"));
    let (named, left, quoted) = (mentions(&given), mentions(&rewrite), extract_quoted_text(&given));
    // Any other model than H3 may name its pictures its own way (`image 1`), but then all of them.
    let own_way = left.iter().all(|(_, name)| {
        let number = name.strip_prefix("image").filter(|_| lineage == "qwen-image-2");
        number.is_some_and(|number| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
    });
    let mut asked = named.len() + quoted.len();
    let mut lost = Vec::new();
    if lineage == "minimax-h3" || !own_way {
        lost.extend(named.iter().filter(|(key, _)| left.iter().all(|(known, _)| known != key)).map(|(_, name)| format!("<{name}>")));
    }
    lost.extend(quoted.iter().filter(|text| !rewrite.contains(text.as_str())).map(|text| format!("\"{text}\"")));
    if lineage == "minimax-h3" && !edits {
        let lower = rewrite.to_ascii_lowercase();
        let sections: &[&[&str]] = if has_refs {
            &[&["subject_definitions"], &["summary"], &["retention_analysis"], &["detailed_description", "integrated_multimodal_description"], &["overall_soundscape"]]
        } else {
            &[&["shot 1", "summary"], &["overall_soundscape"]]
        };
        let has = |name: &&str| lower.contains(&format!("[{name}]")) || (*name != "shot 1" && lower.contains(&format!("{name}:")));
        asked += sections.len();
        lost.extend(sections.iter().filter(|names| !names.iter().any(has)).map(|names| format!("the section {}", names.join(" or "))));
    }
    Kept { asked, lost }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rewrite_keeps_names_quotes_and_sections() {
        let raw = "change the jacket on <edit:ref1> with text \"PIXEL PALACE\"";
        let lost = |rewrite: &str, lineage: &str| kept(raw, rewrite, lineage, true).lost;
        let good = "[Shot 1] Keep face of <edit:ref1> preserved, replace jacket, neon \"PIXEL PALACE\" sign\noverall_soundscape: Street breeze";
        assert_eq!(kept(raw, good, "minimax-h3", true), Kept { asked: 2, lost: vec![] });
        assert_eq!(lost("[Shot 1] Keep the face, replace jacket, neon \"PIXAL PALACE\" sign", "minimax-h3"), ["<ref1>", "\"PIXEL PALACE\""]);

        let own_way = "Keep the subject's face and framing in Image 1 preserved, replace jacket with crimson wool, neon \"PIXEL PALACE\" sign";
        assert!(lost(good, "qwen-image-2").is_empty() && lost(own_way, "qwen-image-2").is_empty() && lost(own_way, "flux-3-klein").is_empty());
        let numbered = own_way.replace("Image 1", "<image1>");
        assert!(lost(&numbered, "qwen-image-2").is_empty());
        assert_eq!(lost(&numbered, "flux-3-klein"), ["<ref1>"]);
        let both = kept("<ref1> next to <My_Dog>", "<my-dog> beside a woman", "qwen-image-2", true);
        assert_eq!(both, Kept { asked: 2, lost: vec!["<ref1>".into()] });

        let video = "[Shot 1] A vintage steam train crosses a misty stone viaduct at dawn.\noverall_soundscape: Rhythmic chugging and distant wind.";
        let train = |rewrite: &str, has_refs| kept("steam train at dawn", rewrite, "minimax-h3", has_refs);
        assert_eq!(train(video, false), Kept { asked: 2, lost: vec![] });
        assert_eq!(train("A vintage steam train at dawn.", false).lost, ["the section shot 1 or summary", "the section overall_soundscape"]);
        let six = "subject_definitions: a\nsummary: b\nretention_analysis: c\ndetailed_description: [Shot 1] d\noverall_soundscape: e";
        assert_eq!(train(six, true), Kept { asked: 5, lost: vec![] });
        assert_eq!(train(&six.replace("retention_analysis", "analysis"), true).lost, ["the section retention_analysis"]);
        assert_eq!(kept("steam train at dawn", "A train.", "qwen-image-2", false), Kept { asked: 0, lost: vec![] });
    }
}
