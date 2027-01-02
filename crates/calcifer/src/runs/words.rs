//! `cozy run <model>`: its words say which function runs, as a box's do (`api::workflow`).

use std::borrow::Cow;

use api::{
    calcifer::RunRequest,
    error::{Error, Kind},
    interface::Interface,
    workflow::{By, Gets, Mentioned, Workflows},
};
use serde_json::{Map, Value, json};

use crate::project::{graph, workflows::takes};

const PROMPT: &str = "prompt";

/// The function that `ask`, which names `interface`'s package alone, runs, and `ask` as that function reads it. `as_written`: no language model
/// writes its prompt. None: nothing says which.
pub(super) fn asked<'a>(interface: &Interface, ask: &'a RunRequest, as_written: bool) -> Result<Option<(String, Cow<'a, RunRequest>)>, Error> {
    let flows = Workflows::of(interface);
    let Some((kind, _)) = flows.ordinary.iter().find(|(_, function)| flows.leads(function)) else { return Ok(None) };
    let term = ask.terms.iter().position(|term| super::named_term(term).is_none_or(|(key, ..)| key.eq_ignore_ascii_case(PROMPT)));
    let held = ask.input.as_ref().and_then(|input| input.get(PROMPT)).map(|prompt| prompt.get("text").unwrap_or(prompt));
    let text = match term {
        Some(at) => Some(super::named_term(&ask.terms[at]).map_or(ask.terms[at].as_str(), |(_, text, _)| text)),
        None => held.and_then(Value::as_str),
    };
    let text = text.unwrap_or_default().to_owned();
    let raw = graph::mentions(&text);
    // What a mention names is known once its function reads it, and refused there if it takes no such thing.
    let words: Vec<Mentioned> = raw.iter().map(|raw| {
        let (role, name) = graph::strip_role(raw);
        let prefix = (!role.is_reference()).then(|| &raw[..raw.len() - name.len() - 1]);
        let takes = flows.flows.iter().find(|flow| prefix.is_some_and(|prefix| flow.workflow.keyword.eq_ignore_ascii_case(prefix)));
        Mentioned { prefix, name, kind: takes.map_or("image", |flow| flow.workflow.kinds[0].as_str()) }
    }).collect();
    let Some(runs) = flows.runs(kind, None, &words, None)? else { return Ok(None) };
    if runs.function.contains('/') {
        let keyword = runs.flow.map(|(flow, _)| flow.workflow.keyword).unwrap_or_default();
        return Err(Error::new(Kind::Usage, "function_elsewhere", format!("{keyword} is made by {}.", runs.function)).next(format!("cozy run {}", runs.function)));
    }
    let Some((flow, on)) = runs.flow.filter(|_| runs.by == By::Keyword) else { return Ok(Some((runs.function, Cow::Borrowed(ask)))) };
    let mut fields = Map::from_iter([(PROMPT.to_owned(), json!(text))]);
    takes(&mut fields, &flow, &on, false);
    if let Some(told) = flow.told(&text, &words, &on).filter(|_| as_written) {
        fields.insert(PROMPT.into(), json!(if flow.gets == Gets::Marked { format!("<edit:{on}> {told}") } else { told }));
    }
    let mut ask = ask.clone();
    let text = fields.remove(PROMPT);
    match (term, text) {
        (Some(at), Some(text)) => ask.terms[at] = format!("{PROMPT}={}", text.as_str().unwrap_or_default()),
        (Some(at), None) => drop(ask.terms.remove(at)),
        (None, text) => {
            if let Some(prompt) = ask.input.as_mut().and_then(|input| input.get_mut(PROMPT)) {
                let held = if prompt.is_object() { &mut prompt["text"] } else { prompt };
                *held = text.unwrap_or_default();
            }
        }
    }
    // What the word stands for, over nothing that's said beside it.
    ask.terms.extend(fields.iter().filter(|(field, _)| !ask.input.as_ref().is_some_and(|input| input.contains_key(*field))).map(|(field, value)| format!("{field}:={value}")).collect::<Vec<_>>());
    Ok(Some((runs.function, Cow::Owned(ask))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_of_a_model_goes_by_its_words() {
        let h3 = api::builtins::find("minimax-h3").unwrap().interface();
        let run = |terms: &[&str], as_written| {
            let ask = RunRequest { target: "minimax-h3".into(), terms: terms.iter().map(|term| (*term).to_owned()).collect(), ..Default::default() };
            asked(&h3, &ask, as_written).map(|found| found.map(|(function, ask)| (function, ask.terms.clone()))).map_err(|why| why.message.clone())
        };
        let of = |function: &str, terms: &[&str]| Ok(Some((function.to_owned(), terms.iter().map(|term| (*term).to_owned()).collect::<Vec<_>>())));
        assert_eq!(run(&["a fox crosses a lake", "seed=7"], false), of("generate", &["a fox crosses a lake", "seed=7"]));
        assert_eq!(run(&["prompt=make <Edit:clip> winter"], false), of("edit", &["prompt=make <Edit:clip> winter"]));
        assert_eq!(run(&["<Motion:clip> <mia>", "seed=7"], false), of("edit", &["prompt=<edit:clip> <mia>", "seed=7", r#"edit:="motion_transfer""#]));
        assert_eq!(run(&["<Motion:clip> <mia>"], true), of("edit", &["prompt=<edit:clip> <mia> replaces the person in the guide video and makes their movements.", r#"edit:="motion_transfer""#]));
        assert_eq!(run(&["<Upscale:clip>"], false), of("upscale", &[r#"video:="<clip>""#]));
        assert_eq!(run(&["<Motion:clip>"], false), Err("Motion also needs a picture or a character.".into()));
        assert_eq!(run(&["<Orbit:mia>"], false), Err("Orbit is made by orbit/orbit.".into()));
        // One that only works on something finished has several functions and no words that lead to one.
        assert_eq!(asked(&api::builtins::find("seedvr2").unwrap().interface(), &RunRequest::default(), false).unwrap(), None);
    }
}
