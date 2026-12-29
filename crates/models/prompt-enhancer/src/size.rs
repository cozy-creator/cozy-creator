//! What size and shape a prompt asks for, which Qwen4 reads in a question of its own (cl-1806). So one that asks for none is rewritten by
//! the very question it always was.
use std::collections::BTreeMap;

use api::param_inference::{BoundsPolicy, InferableParamSpec, KEEP_SIZE, sanitize_param_value_with_policy};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use strassen_media::{BINARY_MEGAPIXEL, aspect::parse_reduced_aspect_ratio};

const GUIDE: &str = include_str!("size.md");
const SHAPE: &str = "aspect_ratio";
const SIZE: &str = "megapixels";
/// What's answered for the size where an edited picture is to keep its own.
const ORIGINAL: &str = "original";

/// Whether `spec` is read here, and not chosen by the guide of its model.
pub(crate) fn reads(spec: &InferableParamSpec) -> bool {
    [SHAPE, SIZE, KEEP_SIZE].contains(&spec.name.as_str())
}

/// The question about `prompt`: what of `specs` its words ask for.
pub(crate) fn asked(prompt: &str, edits: bool, specs: &[InferableParamSpec]) -> Map<String, Value> {
    let value = |spec: &InferableParamSpec| match spec.name.as_str() {
        SIZE => json!({"anyOf": [{"type": "number"}, {"type": "string", "maxLength": 11}]}),
        _ if !spec.allowed_ratios.is_empty() => json!({"enum": spec.allowed_ratios}),
        _ => json!({"type": "string", "maxLength": 9}),
    };
    let settings: Map<String, Value> = specs.iter().filter(|spec| spec.name != KEEP_SIZE).map(|spec| {
        let read = json!({"type": "object", "properties": {"said": {"type": "string", "maxLength": 200}, "value": value(spec)}, "required": ["said", "value"]});
        (spec.name.clone(), json!({"anyOf": [{"type": "null"}, read]}))
    }).collect();
    let names: Vec<&String> = settings.keys().collect();
    let mut payload = Map::from_iter([
        ("system".into(), json!(GUIDE.trim_end())),
        ("prompt".into(), json!(json!({"prompt": prompt, "edits": edits}).to_string())),
        ("schema".into(), json!({"anyOf": [{"type": "null"}, {"type": "object", "required": names, "properties": settings}]})),
        ("thinking".into(), json!(false)),
        ("max_tokens".into(), json!(256)),
        ("temperature".into(), json!(0.0)),
    ]);
    api::builtins::plain_sampling("qwen4/ask", &mut payload);
    payload
}

/// A value, and the person's own words that ask for it.
#[derive(Deserialize)]
struct Read {
    said: String,
    value: Value,
}

/// The settings that `answer` read from `prompt`. Each one's words have to stand there, or nobody asked for it. `original` is the size of the
/// edited picture. What the model doesn't make comes as the nearest it does.
pub(crate) fn read(answer: &str, prompt: &str, original: Option<(u32, u32)>, specs: &[InferableParamSpec]) -> Result<BTreeMap<String, Value>, serde_json::Error> {
    let answer: Option<BTreeMap<String, Option<Read>>> = serde_json::from_str(answer)?;
    let mut said: BTreeMap<String, Read> = answer.into_iter().flatten().filter_map(|(name, read)| Some((name, read.filter(|read| stands_in(&read.said, prompt))?))).collect();
    let spec = |name: &str| specs.iter().find(|spec| spec.name == name);
    let made = |name: &str, value: &Value| sanitize_param_value_with_policy(value, spec(name)?, BoundsPolicy::Clamp, false);
    let mut out = BTreeMap::new();
    if let Some(size) = said.remove(SIZE) {
        let text = size.value.as_str().map(str::trim);
        let own = original.filter(|_| text == Some(ORIGINAL));
        let pixels = own.or_else(|| text.and_then(sides));
        if !said.contains_key(SHAPE) && let Some(value) = shape_said(&size) {
            said.insert(SHAPE.into(), Read { said: size.said.clone(), value });
        }
        let value = pixels.map_or_else(|| size.value.clone(), |(width, height)| json!(f64::from(width) * f64::from(height) / BINARY_MEGAPIXEL));
        out.extend(made(SIZE, &value).map(|value| (SIZE.to_owned(), value)));
        // Another shape can't have the original's size. Then only its megapixels are left of it.
        if let Some(own) = own && !said.contains_key(SHAPE) && spec(KEEP_SIZE).and_then(|spec| spec.keeps).is_some_and(|keeps| keeps.holds(own)) {
            out.insert(KEEP_SIZE.into(), json!(true));
        }
    }
    out.extend(said.get(SHAPE).and_then(|shape| Some((SHAPE.to_owned(), made(SHAPE, &shape.value)?))));
    Ok(out)
}

fn sides(size: &str) -> Option<(u32, u32)> {
    let (width, height) = size.split_once(['x', '×'])?;
    Some((width.trim().parse().ok()?, height.trim().parse().ok()?))
}

/// The shape of a size whose width and height stand in the words, as in "1920 x 1080". Qwen4 at times answers only how large that is.
fn shape_said(size: &Read) -> Option<Value> {
    let (width, height) = sides(size.value.as_str()?)?;
    let numbers: Vec<&str> = size.said.split(|c: char| !c.is_ascii_digit()).collect();
    let said = [width, height].iter().all(|side| numbers.contains(&side.to_string().as_str()));
    let (width, height) = parse_reduced_aspect_ratio(&format!("{width}:{height}"), 0.01, 100.0).ok()?.filter(|_| said)?;
    Some(json!(format!("{width}:{height}")))
}

/// `text` in one case and spacing, with a mark in place of each name of a picture or a person, as in `<edit:Wide shot>`: that asks for nothing.
fn unnamed(text: &str) -> String {
    let mut parts = text.split('<');
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        match part.split_once('>') {
            Some((_, rest)) => out.extend(["\0", rest]),
            None => out.extend(["<", part]),
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Whether `said` stands in `written`: whole words, where words have spaces.
pub(crate) fn stands_in(said: &str, written: &str) -> bool {
    let (said, written) = (unnamed(said), unnamed(written));
    let word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
    let whole = |at: usize| {
        let (before, after) = (written[..at].chars().next_back(), written[at + said.len()..].chars().next());
        !(word(before) && word(said.chars().next())) && !(word(after) && word(said.chars().next_back()))
    };
    said.contains(char::is_alphanumeric) && written.match_indices(&said).any(|(at, _)| whole(at))
}

#[cfg(test)]
mod tests {
    use super::stands_in;

    #[test]
    fn only_a_persons_own_words_ask_for_something() {
        for (said, written) in [("in 4K", "Turn the lantern on in <edit:Pier>, In  4k."), ("same size as <edit:Pier>", "Fog, same size as <edit:Pier>"), ("4K分辨率", "海港的清晨，4K分辨率"), ("in 4K", "a gap < 3 mm, in 4K")] {
            assert!(stands_in(said, written), "{said:?} in {written:?}");
        }
        for (said, written) in [("Wide shot", "Make it rain in <edit:Wide shot>"), ("square", "<Square> walks her dog"), ("<edit:Wide shot>", "Make it rain in <edit:Wide shot>"), ("rain in 4K", "rain <x> in 4K"), ("2 m", "12 megapixels"), ("", "anything")] {
            assert!(!stands_in(said, written), "{said:?} in {written:?}");
        }
    }
}
