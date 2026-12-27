//! What size and shape a prompt asks for, which Qwen4 reads in a question of its own (cl-1806). So one that asks for none is rewritten by
//! the very question it always was.
use std::collections::BTreeMap;

use api::param_inference::{Chosen, InferableParamSpec, answer_schema};
use serde_json::{Map, Value, json};
use strassen_media::aspect::parse_reduced_aspect_ratio;

const GUIDE: &str = include_str!("size.md");

/// The question about `prompt`: what of `specs` its words ask for.
pub(crate) fn asked(prompt: &str, edits: bool, specs: &[InferableParamSpec]) -> Map<String, Value> {
    let mut payload = Map::from_iter([
        ("system".into(), json!(GUIDE.trim_end())),
        ("prompt".into(), json!(json!({"prompt": prompt, "edits": edits}).to_string())),
        ("schema".into(), answer_schema(specs)),
        ("thinking".into(), json!(false)),
        ("max_tokens".into(), json!(256)),
        ("temperature".into(), json!(0.0)),
    ]);
    api::builtins::plain_sampling("qwen4/ask", &mut payload);
    payload
}

/// What `answer` read from `prompt`, whose words have to stand there. `original` is the size of the edited picture.
pub(crate) fn read(answer: &str, prompt: &str, original: Option<(u32, u32)>, specs: &[InferableParamSpec]) -> Result<BTreeMap<String, Chosen>, serde_json::Error> {
    let mut read: Option<BTreeMap<String, Option<Chosen>>> = serde_json::from_str(answer)?;
    if let Some(read) = &mut read
        && !matches!(read.get("aspect_ratio"), Some(Some(_)))
        && let Some(shape) = read.get("megapixels").and_then(|size| shape_said(size.as_ref()?))
    {
        read.insert("aspect_ratio".into(), Some(shape));
    }
    let settled = |(name, read): (String, Option<Chosen>)| {
        let spec = specs.iter().find(|spec| spec.name == name)?;
        Some((name, spec.settle(&read?, prompt, original)?))
    };
    Ok(read.into_iter().flatten().filter_map(settled).collect())
}

/// The shape of a size whose width and height stand in the words, as in "1920 x 1080". Qwen4 at times answers only how large that is.
fn shape_said(size: &Chosen) -> Option<Chosen> {
    let (width, height) = size.value.as_str()?.split_once(['x', '×'])?;
    let numbers: Vec<&str> = size.said.split(|c: char| !c.is_ascii_digit()).collect();
    let said = [width, height].iter().all(|side| numbers.contains(&side.trim()));
    let (width, height) = parse_reduced_aspect_ratio(&format!("{width}:{height}"), 0.01, 100.0).ok()?.filter(|_| said)?;
    Some(Chosen { value: json!(format!("{width}:{height}")), ..size.clone() })
}
