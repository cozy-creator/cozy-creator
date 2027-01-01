//! A box holds a model, and its words say which function of it runs (`api::workflow`). What a box says becomes that function's call here, as
//! the project is read, so that everything after it finds a function with its fields, as if they had been written.

use std::sync::Arc;

use ::api::workflow::{self, By, Flow, Gets, Mentioned, Runs, WorkflowChoice, Workflows};
use serde_json::{Map, Value, json};

use super::{
    folder::{Folder, Lock},
    format::{Asset, Doc, PROMPT, made_here},
    graph,
    written::Written,
};
use crate::api::Api;
use ::api::error::{Error, Kind};

/// What a box says itself, where its call isn't just that.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Said {
    pub target: String,
    pub tool: Option<String>,
    pub inputs: Map<String, Value>,
    pub written: Option<Map<String, Value>>,
    pub made: Map<String, Value>,
}

/// The call a box makes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Called {
    pub target: String,
    pub tool: String,
    pub inputs: Map<String, Value>,
    pub written: Option<Map<String, Value>>,
    pub made: Map<String, Value>,
    /// Its prompt where no language model writes one: the workflow's own text (`Flow::told`). None: what the person wrote.
    pub told: Option<String>,
    pub runs: Runs,
}

/// What the kind of a box that holds model `plain` is, where nothing else says it. None: `plain` is no model this project knows.
pub(super) fn makes<'a>(lock: &'a Lock, plain: &str, node_kind: Option<&str>) -> Option<&'a str> {
    kind_of(model(&lock.workflows, plain)?, node_kind)
}

fn kind_of<'a>(flows: &'a Workflows, node_kind: Option<&str>) -> Option<&'a str> {
    let kinds = || flows.ordinary.keys().map(String::as_str);
    kinds().find(|kind| Some(*kind) == node_kind).or_else(|| kinds().next())
}

fn model<'a>(held: &'a std::collections::BTreeMap<String, Workflows>, plain: &str) -> Option<&'a Workflows> {
    Workflows::builtin(plain).or_else(|| held.get(plain))
}

/// The project a render is asked with, knowing the words of the packages installed here.
pub(super) fn asked(api: &Arc<Api>, folder: &Folder, written: &Written) -> Result<Doc, Error> {
    let doc = Doc::asked(folder, written)?;
    if learns(api, folder, &doc) { Doc::asked(folder, written) } else { Ok(doc) }
}

/// Keeps in the project what its installed packages declare: those it knows already, as the release here has them, and for a word that nothing it knows
/// does, `<Enhance:Photo>`, the best ranked package that does it. It's kept on this computer, like all that a project has read of a package. Whether
/// there was anything new.
pub(super) fn learns(api: &Arc<Api>, folder: &Folder, doc: &Doc) -> bool {
    let installed = api.packages.installed_manifests();
    // What it holds of a package is that of the release installed here.
    let named: std::collections::HashSet<&str> = doc.assets.iter().filter_map(Asset::holds).collect();
    let held = installed.iter().filter(|(package, _)| ::api::builtins::find(package).is_none() && (doc.workflows.contains_key(*package) || named.contains(package.as_str())));
    let mut found: std::collections::BTreeMap<String, Workflows> = held.map(|(package, (_, interface))| (package.clone(), Workflows::of(interface))).filter(|(package, its)| doc.workflows.get(package) != Some(its)).collect();
    for (i, asset) in doc.assets.iter().enumerate().filter(|(_, asset)| asset.refused.is_some()) {
        let raw = graph::mentions_in(&Value::Object(asset.inputs.clone()));
        for word in raw.iter().filter_map(|raw| doc.word(i, raw)) {
            let does = installed.iter().filter(|(package, _)| !doc.workflows.contains_key(*package)).flat_map(|(package, (_, interface))| {
                let its = workflow::finishing_of(package, interface).into_iter().filter(|(_, flow)| flow.counts_elsewhere() && flow.asked(&word, &asset.kind));
                its.map(move |(rank, _)| (rank, package, interface))
            });
            if let Some((_, package, interface)) = does.min_by_key(|(rank, package, _)| (std::cmp::Reverse(*rank), *package)) {
                found.insert(package.clone(), Workflows::of(interface));
            }
        }
    }
    !found.is_empty() && folder.update_lock(|lock| lock.workflows.extend(found)).is_ok()
}

impl Asset {
    /// What it's told apart by among its rewrites: its model, else the one function it names.
    pub(crate) fn holds(&self) -> Option<&str> {
        self.said.as_ref().map_or(self.tool.as_deref(), |said| said.tool.as_deref())
    }

    /// What makes it, as its box says it: a model, or one function.
    pub(crate) fn named(&self) -> &str {
        self.said.as_ref().map_or(&self.target, |said| &said.target)
    }

    /// Why its words can't be made, before anything is planned for them.
    pub(crate) fn refusal(&self) -> Option<Error> {
        let (message, remedy) = self.refused.as_ref()?;
        let why = Error::new(Kind::Validation, "workflow_refused", format!("{}: {message}", self.name));
        Some(match remedy { Some(remedy) => why.remedy(remedy), None => why })
    }

    /// What a page is told of the function that runs.
    pub(crate) fn box_runs(&self) -> Option<api::calcifer::project::BoxRuns> {
        if let Some((message, remedy)) = &self.refused {
            let refused = remedy.iter().fold(message.clone(), |said, remedy| format!("{said} {remedy}"));
            return Some(api::calcifer::project::BoxRuns { tool: String::new(), by: None, keyword: None, on: None, refused: Some(refused) });
        }
        let runs = self.runs.as_ref()?;
        let (keyword, on) = runs.flow.as_ref().map(|(flow, on)| (flow.workflow.keyword.clone(), on.clone())).unzip();
        Some(api::calcifer::project::BoxRuns { tool: self.tool.clone()?, by: Some(runs.by), keyword, on, refused: None })
    }

    /// Its `models` and `lora` as its box says them.
    pub(crate) fn made_said(&self) -> &Map<String, Value> {
        self.said.as_ref().map_or(&self.made, |said| &said.made)
    }

    /// Its inputs as its box says them.
    pub(crate) fn typed(&self) -> &Map<String, Value> {
        let (written, inputs) = self.said.as_ref().map_or((&self.written, &self.inputs), |said| (&said.written, &said.inputs));
        written.as_ref().unwrap_or(inputs)
    }
}

impl Doc {
    /// The call that box `i` makes, with the workflow `chosen` for words that name none. It changes nothing. `Ok(None)`: what makes it has no
    /// workflows this project knows.
    pub(crate) fn called(&self, i: usize, chosen: Option<&WorkflowChoice>) -> Result<Option<Called>, Error> {
        let asset = &self.assets[i];
        let said = asset.said.clone().unwrap_or_else(|| Said { target: asset.target.clone(), tool: asset.tool.clone(), inputs: asset.inputs.clone(), written: asset.written.clone(), made: asset.made.clone() });
        let Some(tool) = said.tool.as_deref().filter(|tool| !made_here(tool) && !api::calcifer::tool::is_auto(tool)) else { return Ok(None) };
        let (flows, package, named) = match model(&self.workflows, tool) {
            Some(flows) => (flows, tool, None),
            None => match tool.rsplit_once('/').and_then(|(package, function)| Some((model(&self.workflows, package)?, package, function))) {
                Some((flows, package, function)) => (flows, package, Some(function)),
                None => return Ok(None),
            },
        };
        let Some(kind) = kind_of(flows, asset.node_kind.as_deref()) else { return Ok(None) };
        // A shot of a timeline has words of its own.
        let shots = asset.video_timeline.as_ref().is_some_and(|timeline| !timeline.is_null());
        let raw = if shots { vec![] } else { graph::mentions_in(&Value::Object(said.inputs.clone())) };
        let words: Vec<Mentioned> = raw.iter().filter_map(|raw| self.word(i, raw)).collect();
        // A clip put into the field that only an edit has asks for the edit.
        let filled = |flow: &&Flow| flow.workflow.bare && flow.gets != Gets::Mentioned && said.inputs.get(&flow.workflow.field).is_some_and(|value| !value.is_null());
        let named = named.or_else(|| flows.flows.iter().find(filled).map(|flow| flow.function.as_str()));
        let installed: Vec<Flow> = self.workflows.iter().flat_map(|(package, its)| {
            its.flows.iter().filter(|flow| flow.workflow.on_take).map(move |flow| Flow { function: format!("{package}/{}", flow.function), ..flow.clone() })
        }).collect();
        if named.is_none() && kind != super::format::TEXT
            && let Some((prefix, name)) = raw.iter().find_map(|raw| self.names_nothing(i, raw).filter(|(prefix, _)| flows.knows(&installed, prefix)))
        {
            return Err(Error::new(Kind::Validation, "workflow_refused", format!("There's no {name} here.")).remedy(format!("Put a box of this project after {prefix}, or take it out.")));
        }
        let Some(runs) = flows.runs_among(&installed, kind, named, &words, chosen)? else { return Ok(None) };
        let own = !runs.function.contains('/');
        let mut called = Called {
            target: match (own, said.tool.as_deref() == Some(package)) {
                (false, _) => runs.function.clone(),
                (true, false) => said.target.clone(),
                (true, true) => match said.target.split_once('@') {
                    Some((target, release)) => format!("{target}/{}@{release}", runs.function),
                    None => format!("{}/{}", said.target, runs.function),
                },
            },
            tool: if own { format!("{package}/{}", runs.function) } else { runs.function.clone() },
            inputs: said.inputs,
            written: said.written,
            // Another package's models aren't this one's.
            made: if own { said.made } else { Map::new() },
            told: None,
            runs,
        };
        if let Some(models) = called.made.get_mut("models").and_then(Value::as_object_mut) {
            models.retain(|slot, _| !flows.waits(&called.runs.function, slot));
        }
        if let Some((flow, on)) = called.runs.flow.clone() {
            if let Some(text) = called.inputs.get(PROMPT).and_then(Value::as_str) {
                let named: Vec<String> = graph::mentions(text).into_iter().map(str::to_owned).collect();
                let words: Vec<Mentioned> = named.iter().filter_map(|raw| self.word(i, raw)).collect();
                called.told = flow.told(text, &words, &on).map(|told| match flow.gets {
                    Gets::Marked => format!("<edit:{on}> {told}"),
                    _ => told,
                });
            }
            let chosen = called.runs.by == By::Chosen;
            for inputs in [Some(&mut called.inputs), called.written.as_mut()].into_iter().flatten() {
                takes(inputs, &flow, &on, chosen);
            }
        } else if let Some((field, on)) = flows.changes(&called.runs.function, kind, &words)
            && called.inputs.get(field).is_none_or(Value::is_null)
        {
            for inputs in [Some(&mut called.inputs), called.written.as_mut()].into_iter().flatten() {
                inputs.insert(field.to_owned(), json!(format!("<{on}>")));
            }
        }
        Ok(Some(called))
    }

    /// Each box's call in place of what it says, which is kept beside it.
    pub(super) fn decide(&mut self) {
        for i in 0..self.assets.len() {
            let called = self.called(i, None);
            let known = |makes: &std::collections::BTreeMap<String, String>, tool: &str| makes.contains_key(tool);
            let asset = &mut self.assets[i];
            match called {
                Ok(None) => {}
                Err(why) => asset.refused = Some((why.message.clone(), why.remedy.clone())),
                Ok(Some(called)) => {
                    let Called { target, tool, inputs, written, made, told, runs } = called;
                    let same = asset.target == target && asset.inputs == inputs && asset.written == written && asset.made == made;
                    if !same {
                        asset.tool_makes = known(&self.makes, &tool);
                        asset.said = Some(Said {
                            target: std::mem::replace(&mut asset.target, target),
                            tool: asset.tool.replace(tool),
                            inputs: std::mem::replace(&mut asset.inputs, inputs),
                            written: std::mem::replace(&mut asset.written, written),
                            made: std::mem::replace(&mut asset.made, made),
                        });
                    }
                    (asset.told, asset.runs) = (told, Some(runs));
                }
            }
        }
    }

    /// The fields that box `i`'s function gets where nothing was rewritten.
    pub(crate) fn told_fields(&self, i: usize, mut fields: Map<String, Value>) -> Map<String, Value> {
        if let Some(told) = &self.assets[i].told {
            fields.insert(PROMPT.to_owned(), json!(told));
        }
        fields
    }

    /// The word and the name in `raw`, a mention in box `i`, where the project has nothing of that name.
    fn names_nothing<'a>(&self, i: usize, raw: &'a str) -> Option<(&'a str, &'a str)> {
        let (role, name) = graph::strip_role(raw);
        let gone = !role.is_reference() && graph::mention(raw).is_some() && self.mentioned(i, raw).is_none();
        gone.then(|| (&raw[..raw.len() - name.len() - 1], name))
    }

    /// `raw`, a mention in box `i`, with what it names. None: nothing here, or words.
    fn word<'a>(&'a self, i: usize, raw: &'a str) -> Option<Mentioned<'a>> {
        let (role, name) = graph::strip_role(raw);
        let (j, _) = self.mentioned(i, raw)?;
        let of = &self.assets[j];
        let read = graph::mention(raw);
        // What a shot comes after is no word of its model's.
        if of.text.is_some() || read.is_some_and(|read| read.comes_after()) {
            return None;
        }
        let still = read.is_some_and(|read| read.span.is_some_and(graph::Span::is_single_frame) || read.part.is_some());
        let kind = if of.character().is_some() { "character" } else if still { "image" } else { of.kind.as_str() };
        Some(Mentioned { prefix: (!role.is_reference()).then(|| &raw[..raw.len() - name.len() - 1]), name, kind })
    }
}

/// `inputs` as `flow`'s function reads them: the mention `on` where it has it, and the settings that come with the word.
pub(crate) fn takes(inputs: &mut Map<String, Value>, flow: &Flow, on: &str, chosen: bool) {
    let keyword = &flow.workflow.keyword;
    let mut put = |raw: &str| {
        let (role, name) = graph::strip_role(raw);
        let prefix = &raw[..raw.len() - name.len()];
        let its = name.eq_ignore_ascii_case(on) && (prefix.trim_end_matches(':').eq_ignore_ascii_case(keyword) || chosen && role.is_reference());
        // `<edit:…>` stays as it's written: every model reads it so.
        (its && !(role.is_edit() && flow.gets == Gets::Marked)).then(|| match flow.gets {
            Gets::Marked => format!("<edit:{on}>"),
            Gets::Mentioned => format!("<{on}>"),
            Gets::Field => flow.workflow.called.clone(),
        })
    };
    inputs.values_mut().for_each(|value| super::format::each_text(value, &mut |text| *text = graph::mentions_replaced(text, &mut put)));
    if flow.gets == Gets::Field {
        inputs.insert(flow.workflow.field.clone(), json!(format!("<{on}>")));
        if inputs.get(PROMPT).and_then(Value::as_str).is_some_and(|text| text.trim() == flow.workflow.called) {
            inputs.remove(PROMPT);
        }
    }
    inputs.extend(flow.workflow.sets.clone());
}
