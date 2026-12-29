//! Which function of a model a box's words ask for (`cl-1912`). A box holds a model; what its package declares (`interface::Workflow`) and
//! what the words mention say which function runs, with which settings, and what it's told. The one place that decides it, without a language
//! model: for projects, `cozy run` and the API.

use std::{collections::BTreeMap, sync::LazyLock};

use serde::{Deserialize, Serialize};

use crate::{
    builtins,
    calcifer::{goes::filled_lines, tool::makes},
    error::{Error, Kind},
    interface::{Callable, Interface, ToolRole, Type, Workflow},
    model_ref::slot_leaf,
    target::display_package,
};

/// The workflow that a rewriter chose for words that name none, as the keyword its person could have written. One without settings leaves
/// them at the function's own.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowChoice {
    pub keyword: String,
    /// The mention it's for, as the words name it, without a prefix: `Video1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<String>,
}

/// One mention in a box's words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mentioned<'a> {
    /// What stands before it: `Motion` in `<Motion:Video1>`.
    pub prefix: Option<&'a str>,
    /// Without the prefix, as it's written.
    pub name: &'a str,
    /// `video`, `image`, `audio`, `text` or `character`. One frame of a video is an image.
    pub kind: &'a str,
}

/// What decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS), ts(rename = "DecidedBy"))]
#[serde(rename_all = "snake_case")]
pub enum By {
    /// Its caller names the function.
    Named,
    /// A keyword in the words.
    Keyword,
    /// The rewriter, for exactly these words.
    Chosen,
    /// Nothing asks for another.
    Ordinary,
}

/// How a function gets the file its keyword stands before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum Gets {
    /// Its words mark it: `<edit:Video1>`.
    Marked,
    /// Its words mention it.
    Mentioned,
    /// In the field alone.
    Field,
}

/// A workflow with the function that declares it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct Flow {
    /// Its own package's, or another's as `package/function`.
    pub function: String,
    pub makes: String,
    pub gets: Gets,
    #[serde(flatten)]
    pub workflow: Workflow,
}

/// The function that runs, and what comes with it.
#[derive(Clone, Debug, PartialEq)]
pub struct Runs {
    /// Its own package's, or another's as `package/function`.
    pub function: String,
    pub by: By,
    /// What a keyword or a rewriter asks for, and the mention it's for.
    pub flow: Option<(Flow, String)>,
}

/// What a package declares of all this: what decides a box's function needs no more of it, so a project keeps it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Workflows {
    /// The function that makes each kind where the words ask for nothing else.
    pub ordinary: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flows: Vec<Flow>,
    /// The files that those functions take in a field of their own, which a mention may name too: `<first-frame:Photo>`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
    /// The model slots of each function that a box's words can lead to.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub slots: BTreeMap<String, Vec<String>>,
}

/// A Character's face alone: `<Face:Mia>`.
const FACE: &str = "face";

/// The one prefix that every model reads (`<edit:…>`): where no workflow takes what it stands before, it's the model's own matter.
const EDIT: &str = "edit";

impl Flow {
    fn is(&self, prefix: &str) -> bool {
        self.workflow.keyword.eq_ignore_ascii_case(prefix)
    }

    fn takes(&self, kind: &str) -> bool {
        self.workflow.kinds.iter().any(|takes| takes == kind)
    }

    /// Whether `word` asks for it, in a box of `kind`.
    pub fn asked(&self, word: &Mentioned, kind: &str) -> bool {
        word.prefix.is_some_and(|prefix| self.is(prefix)) && self.takes(word.kind) && self.makes == kind
    }

    /// Whether `words` mention what it needs beside `on`.
    fn has_beside(&self, words: &[Mentioned], on: &str) -> bool {
        let beside = &self.workflow.beside;
        beside.is_empty() || words.iter().any(|word| word.name != on && beside.iter().any(|kind| kind == word.kind))
    }

    /// What its function is told of `words` where no language model writes it (`Workflow::text`); None: `words` as they are. `mentions` are
    /// those in `words`, `on` the keyword's. It isn't named in what comes back: the function has it by its field.
    pub fn told(&self, words: &str, mentions: &[Mentioned], on: &str) -> Option<String> {
        let Workflow { text, called, .. } = &self.workflow;
        if text.is_empty() {
            return None;
        }
        let written = |word: &Mentioned| word.prefix.map_or_else(|| format!("<{}>", word.name), |prefix| format!("<{prefix}:{}>", word.name));
        let mut own = words.trim().to_owned();
        for word in mentions.iter().filter(|word| word.name == on && word.prefix.is_some_and(|prefix| self.is(prefix))) {
            let mention = written(word);
            own = match own.strip_prefix(&mention) {
                Some(rest) => rest.trim_start().to_owned(),
                None => own.replace(&mention, called),
            };
        }
        // Mentions alone say nothing that the lines below don't.
        let bare = mentions.iter().fold(own.clone(), |said, word| said.replace(&written(word), ""));
        if !bare.chars().any(char::is_alphanumeric) {
            own.clear();
        }
        let mut beside: Vec<String> = vec![];
        for word in mentions.iter().filter(|word| word.name != on && matches!(word.kind, "image" | "character")) {
            let mention = format!("<{}>", word.name);
            if !beside.contains(&mention) {
                beside.push(mention);
            }
        }
        let lines = filled_lines(text, |name| match name {
            "words" => own.trim().to_owned(),
            "on" => called.clone(),
            "beside" => beside.join(" and "),
            _ => String::new(),
        });
        Some(lines.filter_map(|(line, said)| said.then_some(line)).collect::<Vec<_>>().join("\n"))
    }
}

fn takes_file(ty: &Type) -> bool {
    match ty {
        Type::Asset(_) | Type::Media { .. } | Type::Pickup(_) => true,
        Type::List(one) => takes_file(one.plain()),
        _ => false,
    }
}

/// What `package` does with something finished, whatever model a box has, each with its `router_priority`.
pub fn finishing_of(package: &str, interface: &Interface) -> Vec<(i32, Flow)> {
    let of = |callable: &Callable| {
        let rank = callable.tool.as_ref().map_or(0, |tool| tool.router_priority);
        flows(callable, &format!("{package}/{}", callable.name)).into_iter().filter(|flow| flow.workflow.on_take).map(move |flow| (rank, flow))
    };
    interface.callables.iter().flat_map(of).collect()
}

/// Each built-in's, by its name.
static BUILTINS: LazyLock<BTreeMap<&'static str, Workflows>> = LazyLock::new(|| {
    builtins::BUILTINS.iter().map(|package| (display_package(package.package), Workflows::of(&package.interface()))).collect()
});

/// What works on something finished, whatever model a box has, each once: the first in `router_priority`, then in the packages' order.
static FINISHING: LazyLock<Vec<Flow>> = LazyLock::new(|| {
    let mut ranked: Vec<(i32, Flow)> = builtins::BUILTINS.iter().flat_map(|package| finishing_of(display_package(package.package), &package.interface())).collect();
    ranked.sort_by_key(|(rank, _)| std::cmp::Reverse(*rank));
    ranked.into_iter().map(|(_, flow)| flow).collect()
});

/// What works on something finished, whatever model a box has.
pub fn finishing() -> &'static [Flow] {
    &FINISHING
}

impl Workflows {
    /// The built-in `package`'s, by any of its names.
    pub fn builtin(package: &str) -> Option<&'static Self> {
        BUILTINS.get(display_package(builtins::find(package)?.package))
    }

    pub fn of(interface: &Interface) -> Self {
        let public = interface.public();
        let named = || public.iter().filter_map(|name| interface.callables.iter().find(|callable| callable.name == **name));
        let mut ordinary: BTreeMap<String, String> = BTreeMap::new();
        // The one declared so, else a tool that generates it, else one that isn't for something finished (a language model's), else any function.
        let anew = || named().filter(|callable| !callable.workflows.iter().any(|flow| flow.on_take));
        let generates = |callable: &&Callable| callable.role.unwrap_or_default() == ToolRole::Generate;
        let tools = || anew().filter(|callable| callable.tool.is_some());
        for callable in named().filter(|one| one.ordinary).chain(tools().filter(generates)).chain(tools()).chain(anew().filter(generates)).chain(named()) {
            if let Some(kind) = makes(callable) {
                ordinary.entry(kind.to_owned()).or_insert_with(|| callable.name.clone());
            }
        }
        let flows = interface.callables.iter().flat_map(|callable| flows(callable, &callable.name)).collect();
        let mut its = Self { ordinary, flows, files: vec![], slots: BTreeMap::new() };
        for callable in interface.callables.iter().filter(|callable| its.leads(&callable.name)).collect::<Vec<_>>() {
            let slots = callable.models.iter().map(|slot| slot.param.clone()).chain(interface.call_slots(callable).into_iter().map(|slot| slot.path.clone()));
            its.slots.insert(callable.name.clone(), slots.collect());
            let files = callable.request.fields.iter().filter(|field| takes_file(field.ty.plain())).map(|field| field.name.clone());
            its.files.extend(files.filter(|name| !its.files.contains(name)).collect::<Vec<_>>());
        }
        its
    }

    /// Whether a model chosen for `slot` waits for another function of the model than `function`: a box keeps it, and this one isn't sent it.
    pub fn waits(&self, function: &str, slot: &str) -> bool {
        let has = |slots: &Vec<String>| slots.iter().any(|own| own == slot || slot_leaf(own) == slot_leaf(slot));
        self.slots.get(function).is_some_and(|own| !has(own)) && self.slots.values().any(has)
    }

    /// The function that makes a box of `kind` whose words mention `words`: `named` by its caller, else a keyword's, else the one `chosen`
    /// for exactly these words, else the ordinary one. `Ok(None)`: the package makes nothing of the kind.
    ///
    /// Asked with each of `open` as `chosen`, it says what that keyword would run, and changes nothing.
    pub fn runs(&self, kind: &str, named: Option<&str>, words: &[Mentioned], chosen: Option<&WorkflowChoice>) -> Result<Option<Runs>, Error> {
        self.runs_among(&[], kind, named, words, chosen)
    }

    /// The same, with the words of `installed` packages for something finished, after the built-in ones.
    pub fn runs_among(&self, installed: &[Flow], kind: &str, named: Option<&str>, words: &[Mentioned], chosen: Option<&WorkflowChoice>) -> Result<Option<Runs>, Error> {
        let mut asked: Option<(Flow, &Mentioned)> = None;
        for word in words {
            let Some(prefix) = word.prefix else { continue };
            let own: Vec<&Flow> = self.flows.iter().filter(|flow| flow.is(prefix) && flow.makes == kind).collect();
            let Some(flow) = own.iter().find(|flow| flow.takes(word.kind)).map(|flow| (*flow).clone()).or_else(|| {
                FINISHING.iter().chain(installed).find(|flow| flow.is(prefix) && flow.takes(word.kind) && flow.makes == kind).cloned()
            }) else {
                // Any model reads it, or it's one of the function's own files.
                if prefix.eq_ignore_ascii_case(EDIT) || named.is_some() || own.is_empty() && self.has_file(prefix) {
                    continue;
                }
                let own = if own.is_empty() { FINISHING.iter().chain(installed).filter(|flow| flow.is(prefix) && flow.makes == kind).collect() } else { own };
                if own.is_empty() {
                    if let Some(other) = self.flows.iter().chain(FINISHING.iter()).chain(installed).find(|flow| flow.is(prefix)) {
                        return Err(refused(format!("{} makes {}, so it needs a box of its own.", other.workflow.keyword, article(&other.makes))));
                    }
                    return Err(refused(format!("Nothing here knows {prefix}.")).remedy(format!("Write <{}> to mention it.", word.name)));
                }
                let kinds: Vec<&str> = own.iter().flat_map(|flow| flow.workflow.kinds.iter().map(|kind| article(kind))).collect();
                return Err(refused(format!("{} takes {}, and {} is {}.", own[0].workflow.keyword, kinds.join(" or "), word.name, article(word.kind))));
            };
            if let Some((other, _)) = asked.as_ref().filter(|(other, _)| !other.is(&flow.workflow.keyword)) {
                return Err(refused(format!("{} and {} can't go together in one prompt.", other.workflow.keyword, flow.workflow.keyword)).remedy("Keep one of them."));
            }
            asked = asked.or(Some((flow, word)));
        }
        if let Some((flow, word)) = asked {
            let keyword = &flow.workflow.keyword;
            // A function that's named runs, whatever the words say: an upscale asked for on a take stays one.
            if let Some(named) = named.filter(|named| *named != flow.function) {
                return Ok(Some(Runs { function: named.to_owned(), by: By::Named, flow: None }));
            }
            // Edits of several are told apart as they're bound, where two spellings of one clip count once.
            let several = |other: &&Mentioned| other.prefix.is_some_and(|prefix| flow.is(prefix)) && !other.name.eq_ignore_ascii_case(word.name);
            if !flow.is(EDIT) && words.iter().any(|other| several(&other)) {
                return Err(refused(format!("{keyword} takes one {}.", article(word.kind).trim_start_matches("a "))).remedy("Give each a box of its own."));
            }
            if !flow.has_beside(words, word.name) {
                let needs: Vec<&str> = flow.workflow.beside.iter().map(|kind| article(kind)).collect();
                return Err(refused(format!("{keyword} also needs {}.", needs.join(" or "))).remedy(format!("Mention one beside <{keyword}:{}>.", word.name)));
            }
            let by = if named.is_some() { By::Named } else { By::Keyword };
            return Ok(Some(Runs { function: flow.function.clone(), by, flow: Some((flow, word.name.to_owned())) }));
        }
        if let Some(named) = named {
            return Ok(Some(Runs { function: named.to_owned(), by: By::Named, flow: None }));
        }
        let kept = chosen.and_then(|chosen| {
            let on = chosen.on.as_deref()?;
            let word = words.iter().find(|word| word.name == on)?;
            let flow = self.flows.iter().find(|flow| flow.is(&chosen.keyword) && flow.makes == kind && flow.takes(word.kind) && flow.has_beside(words, on))?;
            Some(Runs { function: flow.function.clone(), by: By::Chosen, flow: Some((flow.clone(), on.to_owned())) })
        });
        Ok(kept.or_else(|| Some(Runs { function: self.ordinary.get(kind)?.clone(), by: By::Ordinary, flow: None })))
    }

    fn has_file(&self, prefix: &str) -> bool {
        let key = |name: &str| name.replace(['-', '_'], "").to_ascii_lowercase();
        key(prefix) == FACE || self.files.iter().any(|name| key(name) == key(prefix))
    }

    /// The function that a model is first of all: what its boxes run where nothing says more.
    pub fn main(&self) -> Option<&str> {
        self.ordinary.values().map(String::as_str).find(|function| self.leads(function))
    }

    /// Whether the words of a box of the model can lead to `function`: they ask for it, or for nothing else.
    pub fn leads(&self, function: &str) -> bool {
        let mut its = self.flows.iter().filter(|flow| flow.function == function).peekable();
        match its.peek() {
            Some(_) => its.any(|flow| !flow.workflow.on_take),
            None => self.ordinary.values().any(|ordinary| ordinary == function),
        }
    }

    /// What the words might ask for besides the ordinary function, though they don't say it: each workflow with each mention it takes.
    /// Empty: there's nothing to choose. One that works on something finished is asked for, never guessed.
    pub fn open(&self, kind: &str, words: &[Mentioned]) -> Vec<(&Flow, WorkflowChoice)> {
        let own = self.flows.iter().filter(|flow| flow.makes == kind && !flow.workflow.on_take);
        own.flat_map(|flow| {
            let mut on: Vec<&str> = vec![];
            for word in words.iter().filter(|word| word.prefix.is_none() && flow.takes(word.kind) && flow.has_beside(words, word.name)) {
                if !on.contains(&word.name) {
                    on.push(word.name);
                }
            }
            on.into_iter().map(move |on| (flow, WorkflowChoice { keyword: flow.workflow.keyword.clone(), on: Some(on.to_owned()) }))
        }).collect()
    }
}

fn flows(callable: &Callable, function: &str) -> Vec<Flow> {
    let Some(makes) = makes(callable) else { return vec![] };
    let fields = &callable.request.fields;
    let prompt = |name: &str| fields.iter().any(|field| field.name == name && matches!(field.ty.plain(), Type::Prompt(_)));
    let gets = |flow: &Workflow| match (prompt(&flow.field), callable.supports_edit) {
        (true, _) => Gets::Mentioned,
        (false, Some(true)) => Gets::Marked,
        _ => Gets::Field,
    };
    callable.workflows.iter().map(|flow| Flow { function: function.to_owned(), makes: makes.to_owned(), gets: gets(flow), workflow: flow.clone() }).collect()
}

fn article(kind: &str) -> &str {
    match kind {
        "video" => "a video",
        "image" => "a picture",
        "audio" => "a sound",
        "text" => "a text",
        "character" => "a character",
        other => other,
    }
}

fn refused(message: String) -> Error {
    Error::new(Kind::Validation, "workflow_refused", message)
}

/// What is wrong with `interface`'s workflows, for whoever publishes it. None: nothing.
pub fn fault(interface: &Interface) -> Option<String> {
    let mut ordinary: Vec<&str> = vec![];
    for callable in &interface.callables {
        if callable.ordinary && let Some(kind) = makes(callable) {
            if ordinary.contains(&kind) {
                return Some(format!("two functions are the ordinary one for {kind}"));
            }
            ordinary.push(kind);
        }
        for flow in &callable.workflows {
            let word = &flow.keyword;
            if !word.starts_with(|c: char| c.is_ascii_alphabetic()) || !word.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
                return Some(format!("{word:?} can't be a keyword: it's a letter, then letters, digits and -"));
            }
            if flow.kinds.is_empty() {
                return Some(format!("{word} takes nothing"));
            }
            let field = |function: &Callable, name: &str| function.request.fields.iter().any(|field| field.name.replace('_', "-").eq_ignore_ascii_case(&name.replace('_', "-")));
            if !word.eq_ignore_ascii_case(EDIT) && interface.callables.iter().any(|function| field(function, word)) {
                return Some(format!("{word} is a field already"));
            }
            if interface.callables.iter().filter_map(|function| function.tool.as_ref()).any(|tool| tool.reserved.iter().any(|tag| tag.eq_ignore_ascii_case(word))) {
                return Some(format!("{word} is one of the model's own tags"));
            }
            let clashes = |other: &&Callable| makes(other) == makes(callable) && other.workflows.iter().any(|other| !std::ptr::eq(other, flow) && other.keyword.eq_ignore_ascii_case(word) && other.kinds.iter().any(|kind| flow.kinds.contains(kind)));
            if interface.callables.iter().any(|other| clashes(&other)) {
                return Some(format!("{word} stands for two workflows"));
            }
            if let Some(missing) = std::iter::once(&flow.field).chain(flow.sets.keys()).find(|name| !callable.request.fields.iter().any(|field| field.name == **name)) {
                return Some(format!("{word}: {} has no field {missing}", callable.name));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(package: &str) -> Workflows {
        Workflows::builtin(package).unwrap().clone()
    }

    fn word(written: &'static str, kind: &'static str) -> Mentioned<'static> {
        let (prefix, name) = written.split_once(':').map_or((None, written), |(prefix, name)| (Some(prefix), name));
        Mentioned { prefix, name, kind }
    }

    fn say(flows: &Workflows, named: Option<&str>, words: &[Mentioned], chosen: Option<(&str, &str)>) -> String {
        let chosen = chosen.map(|(keyword, on)| WorkflowChoice { keyword: keyword.into(), on: Some(on.into()) });
        match flows.runs("video", named, words, chosen.as_ref()) {
            Ok(Some(runs)) => match runs.flow {
                Some((flow, on)) => format!("{} {:?} {on} {:?} {}", runs.function, runs.by, flow.gets, serde_json::Value::Object(flow.workflow.sets)),
                None => format!("{} {:?}", runs.function, runs.by),
            },
            Ok(None) => "nothing".into(),
            Err(why) => why.message.clone(),
        }
    }

    #[test]
    fn a_box_of_a_model_runs_what_its_words_ask_for() {
        let (h3, clip, mia, photo) = (of("minimax-h3"), word("Video1", "video"), word("Mia", "character"), word("Photo", "image"));
        for (named, words, chosen, runs) in [
            (None, vec![], None, "generate Ordinary"),
            (None, vec![clip], None, "generate Ordinary"),
            (None, vec![word("Edit:Video1", "video")], None, "edit Keyword Video1 Marked {}"),
            (None, vec![word("edit:Video1:0-48", "video"), photo], None, "edit Keyword Video1:0-48 Marked {}"),
            (None, vec![word("motion:Video1", "video"), mia], None, r#"edit Keyword Video1 Marked {"edit":"motion_transfer"}"#),
            (None, vec![word("Upscale:Video1", "video")], None, "upscale Keyword Video1 Field {}"),
            (None, vec![word("Orbit:Mia", "character")], None, "orbit/orbit Keyword Mia Mentioned {}"),
            // A picture marked to edit is the model's own matter, as in every model.
            (None, vec![word("edit:Photo", "image")], None, "generate Ordinary"),
            (None, vec![word("first-frame:Photo", "image")], None, "generate Ordinary"),
            (None, vec![clip, mia], Some(("Motion", "Video1")), r#"edit Chosen Video1 Marked {"edit":"motion_transfer"}"#),
            // Its words lost what it was chosen for.
            (None, vec![clip], Some(("Motion", "Video1")), "generate Ordinary"),
            (None, vec![mia], Some(("Edit", "Video1")), "generate Ordinary"),
            (None, vec![word("Edit:Video1", "video"), mia], Some(("Motion", "Video1")), "edit Keyword Video1 Marked {}"),
            (Some("upscale"), vec![clip], None, "upscale Named"),
            (Some("edit"), vec![word("Motion:Video1", "video"), mia], None, r#"edit Named Video1 Marked {"edit":"motion_transfer"}"#),
            // An old box: a clip marked in a new video.
            (Some("generate"), vec![word("edit:Video1", "video")], None, "generate Named"),
            (Some("upscale"), vec![word("Motion:Video1", "video"), mia], None, "upscale Named"),
            (None, vec![word("Edit:Video1.3:0-240", "video")], None, "edit Keyword Video1.3:0-240 Marked {}"),
            (None, vec![word("Motion:Video1", "video")], None, "Motion also needs a picture or a character."),
            (None, vec![word("Motion:Mia", "character")], None, "Motion takes a video, and Mia is a character."),
            (None, vec![word("Enhance:Photo", "image")], None, "Nothing here knows Enhance."),
            (None, vec![word("FirstFrame:Photo", "image"), word("Face:Mia", "character")], None, "generate Ordinary"),
            (None, vec![word("Caption:Photo", "image")], None, "Caption makes a text, so it needs a box of its own."),
            (None, vec![word("Motion:Video1", "video"), word("Motion:Video2", "video"), mia], None, "Motion takes one video."),
            (None, vec![word("Upscale:Video1", "video"), word("Upscale:Video2", "video")], None, "Upscale takes one video."),
            // Whoever names a function is told by it.
            (Some("generate"), vec![word("Enhance:Photo", "image")], None, "generate Named"),
            (None, vec![word("Motion:Video1", "video"), word("Style:Video1", "video"), mia], None, "Motion and Style can't go together in one prompt."),
        ] {
            assert_eq!(say(&h3, named, &words, chosen), runs, "{named:?} {words:?} {chosen:?}");
        }
    }

    #[test]
    fn an_installed_packages_word_counts_in_any_models_box_after_the_built_in_ones() {
        let named = |package: &str, keyword: &str| {
            let mut flow = finishing()[0].clone();
            (flow.function, flow.makes, flow.workflow.keyword, flow.workflow.kinds) = (format!("{package}/sharpen"), "video".into(), keyword.into(), vec!["video".into()]);
            flow
        };
        let installed = [named("acme/clean", "Enhance"), named("acme/large", "Upscale")];
        let says = |keyword: &str| of("ltx-2.5").runs_among(&installed, "video", None, &[Mentioned { prefix: Some(keyword), name: "Video1", kind: "video" }], None).unwrap().unwrap().function;
        assert_eq!(says("Enhance"), "acme/clean/sharpen");
        assert_eq!(says("Upscale"), of("ltx-2.5").runs("video", None, &[word("Upscale:Video1", "video")], None).unwrap().unwrap().function);
    }

    #[test]
    fn a_model_without_an_upscaler_uses_the_first_there_is() {
        let ltx = of("ltx-2.5");
        assert!(say(&ltx, None, &[word("Upscale:Video1", "video")], None).ends_with("/upscale Keyword Video1 Field {}"));
        // Another model's own keyword is none of its.
        assert_eq!(say(&ltx, None, &[word("Motion:Video1", "video")], None), "Nothing here knows Motion.");
        // One clip named twice is one clip.
        let twice = [word("Upscale:Video1", "video"), word("Upscale:video1", "video")];
        assert!(say(&ltx, None, &twice, None).ends_with("/upscale Keyword Video1 Field {}"));
    }

    #[test]
    fn a_model_chosen_for_an_edit_waits_for_one() {
        let h3 = of("minimax-h3");
        assert!(h3.waits("generate", "motion_transfer") && !h3.waits("edit", "motion_transfer"));
        assert!(!h3.waits("generate", "base_model") && !h3.waits("edit", "base_model"));
        assert!(!h3.waits("generate", "no_such_slot"), "it's refused, not kept back");
    }

    #[test]
    fn only_what_the_words_mention_leaves_a_choice() {
        let h3 = of("minimax-h3");
        let names = |words: &[Mentioned]| h3.open("video", words).into_iter().map(|(_, choice)| choice.keyword).collect::<Vec<_>>();
        assert_eq!(names(&[]), [""; 0]);
        assert_eq!(names(&[word("Mia", "character"), word("Photo", "image")]), [""; 0], "an orbit is asked for, never guessed");
        assert_eq!(names(&[word("Video1", "video")]), ["Edit", "Style"]);
        assert_eq!(names(&[word("Video1", "video"), word("Mia", "character")]), ["Edit", "Motion", "Style", "Swap"]);
        assert_eq!(names(&[word("Edit:Video1", "video")]), [""; 0]);
    }

    #[test]
    fn a_keyword_alone_tells_the_model_what_it_means() {
        let h3 = of("minimax-h3");
        let told = |words: &str, mentions: &[Mentioned]| {
            let (flow, on) = h3.runs("video", None, mentions, None).unwrap().unwrap().flow.unwrap();
            flow.told(words, mentions, &on)
        };
        let (motion, mia) = (word("Motion:Video1", "video"), word("Mia", "character"));
        let moves = "<Mia> makes the movements of the person in the guide video.";
        assert_eq!(told("<Motion:Video1> <Mia>", &[motion, mia]).unwrap(), moves);
        assert_eq!(told("<Motion:Video1> <Mia> on a {beside} beach", &[motion, mia]).unwrap(), format!("{moves}\n<Mia> on a {{beside}} beach"));
        assert_eq!(told("<Mia> dances as in <Motion:Video1>.", &[motion, mia]).unwrap(), format!("{moves}\n<Mia> dances as in the guide video."));
        assert_eq!(told("<Style:Video1> a woodcut", &[word("Style:Video1", "video")]).unwrap(), "The whole of the guide video in another style.\na woodcut");
        assert_eq!(told("make <Edit:Video1> winter", &[word("Edit:Video1", "video")]), None, "an edit says what the person says");
    }

    #[test]
    fn a_package_whose_words_dont_hold_is_refused() {
        let package = |workflow: serde_json::Value| serde_json::json!({
            "format": "cozy.package/1", "package": "acme/reel", "release": "0.1.0",
            "functions": [{
                "name": "make", "module": "reel", "export": "make", "tool": {"label": "Reel", "named": "reel", "reserved": ["cutoff"]}, "workflows": [workflow],
                "request": {"fields": [{"name": "prompt", "type": {"prompt": {"kinds": ["video"]}}, "wire": "required"}, {"name": "pace", "type": "int", "wire": "optional"}]},
                "result": {"fields": [{"name": "video", "type": {"asset": "video"}}]},
            }],
        });
        let flow = |keyword: &str, field: &str, sets: serde_json::Value| serde_json::json!({"keyword": keyword, "does": "Slows it", "field": field, "kinds": ["video"], "sets": sets});
        for (workflow, says) in [
            (flow("Slow", "prompt", serde_json::json!({"pace": 1})), None),
            (flow("Pace", "prompt", serde_json::json!({})), Some("Pace is a field already")),
            (flow("Cutoff", "prompt", serde_json::json!({})), Some("Cutoff is one of the model's own tags")),
            (flow("Slow", "clip", serde_json::json!({})), Some("Slow: make has no field clip")),
            (flow("Slow", "prompt", serde_json::json!({"speed": 1})), Some("Slow: make has no field speed")),
            (flow("slow down", "prompt", serde_json::json!({})), Some("\"slow down\" can't be a keyword: it's a letter, then letters, digits and -")),
        ] {
            let document = package(workflow);
            assert_eq!(fault(&Interface::parse(&document).unwrap()).as_deref(), says);
            // It has no module either, which isn't what this is about.
            let refused = crate::package_manifest::PackageManifest::validate_for_publish(&document).unwrap_err();
            assert_eq!(refused.iter().find_map(|why| why.strip_prefix("workflows: ")), says);
        }
    }

    #[test]
    fn every_builtin_has_one_ordinary_function_for_what_it_makes_and_no_faults() {
        for package in builtins::BUILTINS {
            assert_eq!(fault(&package.interface()), None, "{}", package.package);
        }
        for (package, kind, function) in [("minimax-h3", "video", "generate"), ("ltx-2.5", "video", "generate"), ("qwen-image-2", "image", "image"), ("p-h3-image", "image", "generate"), ("minimax-h3-image", "image", "generate"), ("flux.3-klein", "image", "image"), ("birefnet", "image", "remove_background"), ("qwen3", "text", "write"), ("qwen4", "text", "write")] {
            assert_eq!(of(package).ordinary.get(kind).map(String::as_str), Some(function), "{package}");
        }
    }
}
