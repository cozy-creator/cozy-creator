//! Which of a function's models a request needs (cl-1103; Paul, 11-16: "plan, without having to install packages and run
//! arbitrary code"). A package says it in its interface: on a model slot or a called function, `needs` is one CEL boolean
//! expression over `request`, the request as JSON with each field it leaves out at its declared default. Calcifer (a quote, what a
//! box prepares) and Engine (what a call fetches before it starts) read it here, with one evaluator. A slot with no rule is always
//! needed, and one whose rule gives no answer for a request is as one with none.
//!
//! What a call then wants of its models is one walk here too (`wants`, `resolved`): its slots by the rules' answers and, for a
//! function that calls others, theirs, its own package's or another's (cl-1123: Orbit's `render_shot` is H3's). Calcifer walks it
//! to quote a call and to tell a machine what to fetch ahead of one (Paul, 11-17: "calcifer says 'okay, I'm going to send machine-A
//! this request, so I should tell it to download the required files'"); a machine walks it for a call sent with no such word. The
//! two can't disagree on what a request needs.
//!
//! The same plan also says what the request costs (`estimate`, cl-1286): its size variables and, on a machine, its time and peaks.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

mod estimate;
mod expr;
pub mod invocation_plan;
pub mod labels;
pub use estimate::{Card, Cost, Declared, Estimated, Pictures, pictures, OUTPUTS};
pub use expr::{MAX_ALLOC_BYTES, MAX_STEPS};
pub use invocation_plan::{BoundInvocationPlan, bind_invocation_plan};

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use api::interface::{Field, PromptSpec, Struct, Type};
use estimate::AdmittedEstimate;
use expr::{BinaryOp, Context, Expr, Literal, MacroKind, MapKey, Program, UnaryOp, Value as ExprValue};
use serde::Deserialize as _;
use serde_json::{Map, Value};

/// The one name a rule reads.
const REQUEST: &str = "request";
/// The longest rule, as the Runtime's describer holds one (`MAX_NEEDS_RULE`).
const MAX_RULE: usize = 1024;
/// List tests (`exists`, `all`, …) one inside another: a rule takes at most a request's length squared.
const MAX_NESTED: usize = 2;
/// What a rule may do, said where it does something else.
const MAY: &str = "a rule has `&&`, `||`, `!`, comparisons, `in`, `size()`, `has()`, and `exists`, `all`, `exists_one` over a list";

/// One call's answers: each ruled model slot (by its parameter) or called function (by its name) of its function, by what its
/// rule says of the request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Answers {
    /// Its rule holds: the call waits on its weights.
    pub needed: BTreeSet<String>,
    /// Its rule doesn't hold: nothing of it is fetched for the call.
    pub unneeded: BTreeSet<String>,
    /// Its rule gave no answer, and why: it is as one with no rule.
    pub unanswered: Vec<(String, String)>,
}

/// What a rule on `call`, one of `entry`'s, goes by: its function's name. Where `entry` calls one of that name in another package too (a
/// prompt's rewriter calls Qwen4's `ask` or Qwen3.5's), behind its package: `qwen4/ask`.
fn call_name(entry: &Value, call: &Value) -> Option<String> {
    let function = call["function"].as_str()?;
    let twice = calls(entry).any(|other| other["function"] == function && package_of(other) != package_of(call));
    Some(if twice { behind(&package_of(call), function) } else { function.to_owned() })
}

/// `function` behind its `package`, as a rule goes by it where its caller calls two of that name.
pub fn behind(package: &str, function: &str) -> String {
    format!("{}/{function}", short(package))
}

fn calls(entry: &Value) -> impl Iterator<Item = &Value> {
    entry["calls"].as_array().into_iter().flatten()
}

/// The package `call` names, as `short` spells it; empty: its caller's own.
fn package_of(call: &Value) -> String {
    short(call["package"].as_str().unwrap_or_default())
}

/// A package's name, one of Cozy's own without its `_/`.
fn short(package: &str) -> String {
    normalized(package.strip_prefix("_/").unwrap_or(package))
}

/// What the rule on `entry`'s call of `function` in `package` goes by (`Answers`).
fn called_name(entry: &Value, package: &str, function: &str) -> String {
    let package = short(package);
    let named = calls(entry).filter(|call| call["function"] == function).find(|call| [package.as_str(), ""].contains(&package_of(call).as_str()));
    named.and_then(|call| call_name(entry, call)).unwrap_or_else(|| function.to_owned())
}

/// Each rule of an interface's entrypoint: a model slot's by its parameter, a called function's by its name (`call_name`).
pub fn rules(entry: &Value) -> Vec<(String, String)> {
    let slots = api::interface::models(entry).iter().filter_map(|slot| {
        let parameter = api::interface::slot_param(slot)?;
        Some((parameter.to_owned(), slot["needs"].as_str()?.to_owned()))
    });
    slots.chain(calls(entry).filter_map(|call| Some((call_name(entry, call)?, call["needs"].as_str()?.to_owned())))).collect()
}

/// Deserialize a function's request schema from either `entry["request"]` or `cozy.package/1`'s `entry["fields"]`.
fn request_struct_of(entry: &Value) -> Result<Struct, String> {
    let entry = api::interface::normalized_function(entry)?;
    if let Some(req) = entry.get("request").filter(|v| !v.is_null()) {
        Struct::deserialize(req).map_err(|error| format!("its request can't be read: {error}"))
    } else {
        Ok(Struct::default())
    }
}

/// One rule or estimate fault found when admitting a package manifest (cl-1364).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleFault {
    pub function: String,
    pub slot: String,
    pub reason: String,
}

#[derive(Clone, Debug)]
struct AdmittedEntry {
    request: Result<Struct, String>,
    /// Each declared `needs` rule: `Ok(compiled_program)` if checked & admitted, or `Err(reason)`
    /// if rejected at admission (kept as no rule -> lands in `Answers::unanswered`).
    rules: Vec<(String, Result<Program, String>)>,
    estimate: AdmittedEstimate,
}

/// A manifest's checked and pre-compiled `needs` and `estimate` rules (cl-1364).
///
/// Built once when an interface enters Calcifer or Engine (`Admitted::of`), so raw untrusted CEL
/// text is never parsed or evaluated on the hot path, and every rule is validated against the
/// checker's grammar, length cap, and nesting depth before any evaluation runs.
#[derive(Clone, Debug, Default)]
pub struct Admitted {
    entries: BTreeMap<String, AdmittedEntry>,
    faults: Vec<RuleFault>,
}

impl Admitted {
    /// Checks and compiles every `needs` rule and `estimate` expression in `document` once.
    ///
    /// A rule with a fault is kept as no rule (its slot lands in `Answers::unanswered` and is
    /// fetched as if it had no rule) and recorded in [`Admitted::faults`] so callers can warn once
    /// naming package, function, and slot.
    pub fn of(document: &Value) -> Self {
        let mut entries = BTreeMap::new();
        let mut faults = Vec::new();
        for entry in api::interface::entrypoints(document) {
            let Some(function) = api::interface::name(entry) else { continue };
            let raw_rules = rules(entry);
            let has_estimate = entry.get("estimate").is_some();
            let request = request_struct_of(entry);
            let mut compiled_rules = Vec::with_capacity(raw_rules.len());
            let admitted_estimate = match &request {
                Ok(schema) => {
                    for (slot, rule) in raw_rules {
                        match compile_checked_rule(&rule, schema) {
                            Ok(program) => compiled_rules.push((slot, Ok(program))),
                            Err(reason) => {
                                faults.push(RuleFault {
                                    function: function.to_owned(),
                                    slot: slot.clone(),
                                    reason: reason.clone(),
                                });
                                compiled_rules.push((slot, Err(reason)));
                            }
                        }
                    }
                    // Also validate every prompt field's `labels[].when` rules at admission (xs-253).
                    for (field_name, rule_idx, when_expr) in prompt_label_when_rules(schema) {
                        if let Err(reason) = check_label_when(&when_expr, schema) {
                            faults.push(RuleFault {
                                function: function.to_owned(),
                                slot: format!("{field_name}.labels[{rule_idx}].when"),
                                reason,
                            });
                        }
                    }
                    if has_estimate {
                        let declared = Declared::of(entry);
                        let est = AdmittedEstimate::compile(declared, schema);
                        for reason in &est.faults {
                            faults.push(RuleFault {
                                function: function.to_owned(),
                                slot: "estimate".to_owned(),
                                reason: reason.clone(),
                            });
                        }
                        est
                    } else {
                        AdmittedEstimate::default()
                    }
                }
                Err(why) => {
                    for (slot, _) in raw_rules {
                        faults.push(RuleFault {
                            function: function.to_owned(),
                            slot: slot.clone(),
                            reason: why.clone(),
                        });
                        compiled_rules.push((slot, Err(why.clone())));
                    }
                    if has_estimate {
                        faults.push(RuleFault {
                            function: function.to_owned(),
                            slot: "estimate".to_owned(),
                            reason: why.clone(),
                        });
                    }
                    AdmittedEstimate::default()
                }
            };
            entries.insert(
                function.to_owned(),
                AdmittedEntry {
                    request,
                    rules: compiled_rules,
                    estimate: admitted_estimate,
                },
            );
        }
        Self { entries, faults }
    }

    /// Faults found while admitting this manifest's rules and estimates.
    pub fn faults(&self) -> &[RuleFault] {
        &self.faults
    }

    /// Evaluates admitted `needs` rules for `entrypoint` against `sent` under the crate's step and
    /// allocation budget (`MAX_STEPS`, `MAX_ALLOC_BYTES`).
    pub fn answers(&self, entrypoint: &str, sent: &Value) -> Answers {
        let mut answers = Answers::default();
        let Some(entry) = self.entries.get(entrypoint) else { return answers };
        if entry.rules.is_empty() {
            return answers;
        }
        let schema = match &entry.request {
            Ok(schema) => schema,
            Err(why) => {
                answers.unanswered = entry.rules.iter().map(|(name, _)| (name.clone(), why.clone())).collect();
                return answers;
            }
        };
        let req = fill_request(schema, sent);
        let mut context = Context::default();
        context.add_var(REQUEST, value(&req));
        for (name, rule) in &entry.rules {
            match rule {
                Ok(program) => match eval_bool_program(program, &context) {
                    Ok(true) => {
                        answers.needed.insert(name.clone());
                    }
                    Ok(false) => {
                        answers.unneeded.insert(name.clone());
                    }
                    Err(why) => {
                        answers.unanswered.push((name.clone(), why));
                    }
                },
                Err(why) => {
                    answers.unanswered.push((name.clone(), why.clone()));
                }
            }
        }
        answers
    }

    /// Evaluates admitted `estimate` size variables for `entrypoint` against `sent` under budget.
    pub fn cost(&self, entrypoint: &str, sent: &Value, pictures: &Pictures) -> Cost {
        let Some(entry) = self.entries.get(entrypoint) else {
            return Cost::fallback(sent, vec![]);
        };
        match &entry.request {
            Ok(schema) => Cost::from_admitted(schema, &entry.estimate, sent, pictures),
            Err(why) => Cost::fallback(
                sent,
                entry
                    .estimate
                    .declared
                    .size
                    .iter()
                    .map(|(name, _)| (name.clone(), why.clone()))
                    .collect(),
            ),
        }
    }

    /// The plan of a call of `entrypoint` in `document` using this admitted rule set.
    pub fn plan(&self, document: &Value, others: &[Other<'_>], entrypoint: &str, sent: Option<&Value>, pictures: &Pictures) -> Plan {
        if api::interface::entrypoint(document, entrypoint).is_none() {
            return Plan::default();
        }
        let answers = sent.map(|sent| self.answers(entrypoint, sent)).unwrap_or_default();
        let wants = wants(document, others, entrypoint, &answers);
        let cost = sent.map(|sent| self.cost(entrypoint, sent, pictures)).unwrap_or_default();
        Plan { answers, wants, cost }
    }
}

/// What `entry`'s rules say of the request `sent`, as its function gets it bound; one sent as nothing is its defaults.
///
/// Every rule is checked against `entry`'s request schema before evaluation and runs under the
/// step and allocation budget (`MAX_STEPS`, `MAX_ALLOC_BYTES`). Prefer [`Admitted::answers`] when
/// evaluating repeatedly against the same manifest.
pub fn answers(entry: &Value, sent: &Value) -> Answers {
    let mut answers = Answers::default();
    let rules = rules(entry);
    if rules.is_empty() {
        return answers;
    }
    let schema = match request_struct_of(entry) {
        Ok(schema) => schema,
        Err(why) => {
            answers.unanswered = rules.into_iter().map(|(name, _)| (name, why.clone())).collect();
            return answers;
        }
    };
    let req = fill_request(&schema, sent);
    let mut context = Context::default();
    context.add_var(REQUEST, value(&req));
    for (name, rule) in rules {
        match compile_checked_rule(&rule, &schema).and_then(|program| eval_bool_program(&program, &context)) {
            Ok(true) => answers.needed.insert(name),
            Ok(false) => answers.unneeded.insert(name),
            Err(why) => {
                answers.unanswered.push((name, why));
                continue;
            }
        };
    }
    answers
}

/// `sent` as `entry`'s expressions read it: its fields at their declared types, each it leaves out at its default; one sent as nothing
/// is its defaults.
fn fill_request(request: &Struct, sent: &Value) -> Value {
    let mut obj = match sent {
        Value::Object(members) => fields(&request.fields, members),
        _ => fields(&request.fields, &Map::new()),
    };
    if !obj.contains_key("face_identity") || obj.get("face_identity").is_some_and(Value::is_null) {
        obj.insert("face_identity".to_owned(), Value::String("off".to_owned()));
    }
    Value::Object(obj)
}

/// One request's plan of a call (cl-1103, cl-1286; Paul, 11-18: "we give it a prediction, and it says 'I need x models, and inference
/// will take y'"): what its rules say of it, what it wants of its models, and its cost (`Cost`: its size, and what it takes on a machine).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub answers: Answers,
    pub wants: Wants,
    pub cost: Cost,
}

/// The plan of a call of `entrypoint` in `document` (others as `wants`) with the request `sent`; none: a call sent with no request,
/// whose rules answer nothing and whose size is unknown.
pub fn plan(document: &Value, others: &[Other<'_>], entrypoint: &str, sent: Option<&Value>) -> Plan {
    let Some(entry) = api::interface::entrypoint(document, entrypoint) else { return Plan::default() };
    let answers = sent.map(|sent| answers(entry, sent)).unwrap_or_default();
    let wants = wants(document, others, entrypoint, &answers);
    let cost = sent.map(|sent| Cost::of(entry, sent, &Pictures::new())).unwrap_or_default();
    Plan { answers, wants, cost }
}

/// Another package a walk goes into: its distribution, as a call names it (`calls[].package`), and its interface (an environment's
/// callee App, cl-1123). Its slots and functions are named behind it: `<distribution>/<function>.models.<parameter>`.
pub type Other<'a> = (&'a str, &'a Value);

/// A call's package and the others it may call: `None` is its own, `Some(i)` the i-th other.
struct Packages<'a> {
    own: &'a Value,
    others: &'a [Other<'a>],
}

impl<'a> Packages<'a> {
    fn document(&self, package: Option<usize>) -> &'a Value {
        package.map_or(self.own, |at| self.others[at].1)
    }

    /// The package a call `from` a function of `from` goes to: another's when it is one of `others`, else `from`'s own.
    fn called(&self, from: Option<usize>, call: &Value) -> Option<usize> {
        let named = call["package"].as_str().map(short);
        named.and_then(|named| self.others.iter().position(|(distribution, _)| short(distribution) == named)).or(from)
    }

    /// What a walk names `function` of `package`: bare, its own; behind its distribution, another's.
    fn named(&self, package: Option<usize>, function: &str) -> String {
        match package {
            None => function.to_owned(),
            Some(at) => format!("{}/{function}", self.others[at].0),
        }
    }

    /// The function a walk's name names, with its package.
    fn entry(&self, name: &str) -> Option<(Option<usize>, &'a Value)> {
        match name.rsplit_once('/') {
            None => api::interface::entrypoint(self.own, name).map(|entry| (None, entry)),
            Some((distribution, function)) => {
                let at = self.others.iter().position(|(held, _)| *held == distribution)?;
                api::interface::entrypoint(self.others[at].1, function).map(|entry| (Some(at), entry))
            }
        }
    }
}

/// A distribution's name as Python compares them (PEP 503): `minimax_h3` is `minimax-h3`.
fn normalized(name: &str) -> String {
    let mut said = String::with_capacity(name.len());
    for part in name.split(['-', '_', '.']).filter(|part| !part.is_empty()) {
        if !said.is_empty() {
            said.push('-');
        }
        said.push_str(&part.to_ascii_lowercase());
    }
    said
}

/// What a call wants of its models, by slot (`<function>.models.<parameter>`; another package's behind its distribution,
/// `<distribution>/<function>.models.<parameter>`), as its function's needs rules say of its request
/// (`wants`): the slots it waits for before it starts; for each function it may call that no rule answers for, the slots that one
/// waits for, of which what they all read is waited for; and what it may read besides, by group, fetched only in the background. A
/// slot named in none is never fetched for it. Each side resolves a slot to a checkpoint itself (`resolved`): Calcifer by its Hub
/// card, to quote a call; a machine for its lane and store, to fetch one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Wants {
    pub needed: Vec<String>,
    pub either: Vec<Vec<String>>,
    pub extras: Vec<(String, Vec<String>)>,
}

impl Wants {
    /// Each function a slot of it belongs to, once, in the order first named; another package's behind its distribution.
    pub fn functions(&self) -> Vec<&str> {
        let slots = self.needed.iter().chain(self.either.iter().flatten()).chain(self.extras.iter().flat_map(|(_, slots)| slots));
        let mut functions: Vec<&str> = vec![];
        for function in slots.filter_map(|slot| slot.split_once(".models.").map(|(function, _)| function)) {
            if !functions.contains(&function) {
                functions.push(function);
            }
        }
        functions
    }
}

/// The extras of a function's own on-demand slots, as a group.
pub const ON_DEMAND: &str = "its on-demand models";

/// What a call of `entrypoint` in the interface `document` wants of its models, by slot, given what its rules say of the request
/// (`answers`; none, for a call sent with no request): its own slots and its calls' (cl-1281). Of its own it waits for each slot but
/// an on-demand one, and for one whose rule holds; one whose rule doesn't hold is never fetched; the rest of its on-demand slots are
/// its extras. For each function it calls (`callees`: H3's `generate` calls its segments; Orbit's `render_shot` is H3's, one of
/// `others`), what that one waits for is waited for when its rule says this request calls it, and is `either` when no rule answers,
/// of which what they all read is waited for; the rest of each is an extra. A called function's own rules read its own request,
/// which only its call brings (Orbit builds H3's in code): none of them answers here.
pub fn wants(document: &Value, others: &[Other<'_>], entrypoint: &str, answers: &Answers) -> Wants {
    let mut wants = Wants::default();
    let Some(root) = api::interface::entrypoint(document, entrypoint) else { return wants };
    if !api::interface::models(root).is_empty() {
        let (needed, extras) = split(root, answers, "");
        wants.needed = needed;
        if !extras.is_empty() {
            wants.extras.push((ON_DEMAND.to_owned(), extras));
        }
    }
    let (packages, unasked) = (Packages { own: document, others }, Answers::default());
    for callee in callees(document, others, entrypoint, &answers.unneeded) {
        let Some((package, entry)) = packages.entry(&callee) else { continue };
        let behind = match package {
            None => String::new(),
            Some(at) => format!("{}/", others[at].0),
        };
        let (needed, extras) = split(entry, &unasked, &behind);
        let own = package.map_or_else(|| document["package"].as_str().unwrap_or_default(), |at| others[at].0);
        match api::interface::name(entry).is_some_and(|name| answers.needed.contains(&called_name(root, own, name))) {
            true => {
                wants.needed.extend(needed);
                if !extras.is_empty() {
                    wants.extras.push((callee, extras));
                }
            }
            false => {
                wants.either.push(needed.clone());
                wants.extras.push((callee, [needed, extras].concat()));
            }
        }
    }
    wants
}

/// `entry`'s own slots by `answers`, each path `behind` its package's name when it is another's: those it waits for (each but an
/// on-demand one, raw weights too, and one whose rule holds), and its extras (an on-demand one no rule answers). One whose rule
/// doesn't hold is in neither.
fn split(entry: &Value, answers: &Answers, behind: &str) -> (Vec<String>, Vec<String>) {
    let (mut needed, mut extras) = (vec![], vec![]);
    for slot in api::interface::models(entry) {
        let Some(parameter) = api::interface::slot_param(slot) else { continue };
        let Ok(path) = api::interface::full_slot_path(api::interface::name(entry).unwrap_or_default(), slot) else { continue };
        if answers.unneeded.contains(parameter) {
            continue;
        }
        let raw = slot["weights"].as_bool() == Some(true);
        let on_demand = slot["on_demand"].as_bool() == Some(true);
        match !on_demand || raw || answers.needed.contains(parameter) {
            true => needed.push(format!("{behind}{path}")),
            false => extras.push(format!("{behind}{path}")),
        }
    }
    (needed, extras)
}

/// The functions that construct a model and that `entrypoint` of `document` calls: those its `calls` name (the Runtime's static
/// reading, through its own helpers), its package's own or one of `others`' (cl-1123: Orbit's `render_shot`, H3's), and theirs in
/// turn, in each package's order, its own first (cl-1077: H3's `edit` brought `upscale`'s upscaler). Another package's is named
/// behind its distribution (`minimax-h3/ref2va_segment`). One that declares no `calls` and has no model of its own may call any
/// internal one of its package. One its rules say the request doesn't call (`uncalled`) is left out, and what only it reaches.
pub fn callees(document: &Value, others: &[Other<'_>], entrypoint: &str, uncalled: &BTreeSet<String>) -> Vec<String> {
    let packages = Packages { own: document, others };
    let constructs = |entry: &Value| api::interface::models(entry).iter().any(|slot| slot["weights"].as_bool() != Some(true));
    let root = api::interface::entrypoint(document, entrypoint);
    if root.is_some_and(|entry| entry.get("calls").is_none() && !api::interface::models(entry).is_empty()) {
        return vec![];
    }
    let reached = root.filter(|entry| entry.get("calls").is_some()).map(|root| {
        let (mut reached, mut pending) = (BTreeSet::new(), vec![(None, root)]);
        while let Some((package, entry)) = pending.pop() {
            for call in entry["calls"].as_array().into_iter().flatten() {
                let Some(called) = call["function"].as_str() else { continue };
                if std::ptr::eq(entry, root) && call_name(root, call).is_some_and(|name| uncalled.contains(&name)) {
                    continue;
                }
                let to = packages.called(package, call);
                if reached.insert((to, called.to_owned())) {
                    pending.extend(api::interface::entrypoint(packages.document(to), called).map(|entry| (to, entry)));
                }
            }
        }
        reached
    });
    let mut found = vec![];
    for package in std::iter::once(None).chain((0..others.len()).map(Some)) {
        for entry in api::interface::entrypoints(packages.document(package)).filter(|entry| constructs(entry)) {
            let Some(name) = api::interface::name(entry) else { continue };
            let called = match &reached {
                Some(reached) => reached.contains(&(package, name.to_owned())),
                None => package.is_none() && api::interface::internal(entry),
            };
            if called {
                found.push(packages.named(package, name));
            }
        }
    }
    found
}

/// Checkpoints by their id, each with the components read of it (none: all of it).
pub type Selected = Vec<(String, Vec<String>)>;

/// `Wants` as checkpoints: what the call waits for, and its extras by group.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Resolved {
    pub needed: Selected,
    pub extras: Vec<(String, Selected)>,
}

/// `wants` as checkpoints, each slot by `resolve`: its checkpoint with the components read of it, then each LoRA its request puts on
/// it, whole (cl-1281: a slot's LoRAs are fetched as its model is); none: it reads nothing here. What the call waits for is what
/// every function of its `either` reads, each one resolved whole (one that doesn't is left out), and each needed slot's; then each
/// group of extras. Each checkpoint once in each, with the components any of its slots reads.
pub fn resolved(wants: &Wants, resolve: impl Fn(&str) -> Option<Selected>) -> Resolved {
    let selected = |slots: &[String]| {
        let mut selected = Selected::new();
        joined(&mut selected, slots.iter().filter_map(|slot| resolve(slot.as_str())).flatten().collect());
        selected
    };
    let each: Vec<Selected> = (wants.either.iter())
        .filter_map(|slots| slots.iter().map(|slot| resolve(slot.as_str())).collect::<Option<Vec<Selected>>>())
        .map(|all| {
            let mut one = Selected::new();
            joined(&mut one, all.into_iter().flatten().collect());
            one
        })
        .collect();
    let mut needed = shared_of(&each);
    joined(&mut needed, selected(wants.needed.as_slice()));
    let extras = (wants.extras.iter())
        .map(|(group, slots)| (group.clone(), selected(slots.as_slice())))
        .filter(|(_, selected)| !selected.is_empty())
        .collect();
    Resolved { needed, extras }
}

/// What the checkpoints and components of `each` all share. No components names a whole checkpoint.
fn shared_of(each: &[Selected]) -> Selected {
    let holds = |list: &Selected, header: &str, component: Option<&str>| {
        list.iter().any(|(held, components)| held == header && (components.is_empty() || component.is_none_or(|component| components.iter().any(|c| c == component))))
    };
    let mut shared: Selected = vec![];
    for (header, components) in each.first().into_iter().flatten() {
        let names: Vec<Option<&str>> = match components.is_empty() {
            true => vec![None],
            false => components.iter().map(|component| Some(component.as_str())).collect(),
        };
        for component in names.into_iter().filter(|component| each.iter().all(|list| holds(list, header, *component))) {
            match (shared.iter_mut().find(|(held, _)| held == header), component) {
                (Some((_, components)), Some(component)) => components.push(component.to_owned()),
                (Some((_, components)), None) => components.clear(),
                (None, _) => shared.push((header.clone(), component.map(str::to_owned).into_iter().collect())),
            }
        }
    }
    shared
}

/// `more` added to `into`: each checkpoint once, with the components either reads (none: all of it).
fn joined(into: &mut Selected, more: Selected) {
    for (checkpoint, components) in more {
        match into.iter_mut().find(|(held, _)| *held == checkpoint) {
            Some((_, held)) if components.is_empty() => held.clear(),
            Some((_, held)) if held.is_empty() => {}
            Some((_, held)) => {
                let new: Vec<String> = components.into_iter().filter(|component| !held.contains(component)).collect();
                held.extend(new);
            }
            None => into.push((checkpoint, components)),
        }
    }
}

/// Each rule of the interface `document` that can't be read against its function's request, in words: a package with one isn't
/// published, installed or run. A document with no rules has none.
pub fn faults(document: &Value) -> Vec<String> {
    let mut faults = vec![];
    for entry in api::interface::entrypoints(document) {
        let rules = rules(entry);
        if rules.is_empty() {
            continue;
        }
        let function = api::interface::name(entry).unwrap_or_default();
        let request = match request_struct_of(entry) {
            Ok(request) => request,
            Err(error) => {
                faults.push(format!("{function}: {error}"));
                continue;
            }
        };
        for (name, rule) in rules {
            if let Err(why) = check(&rule, &request) {
                faults.push(format!("{function}: the rule for {name}, `{rule}`: {why}"));
            }
        }
    }
    faults
}

/// Collect `(field_name, label_index, when_expr)` for every prompt field label rule carrying `when`.
fn prompt_label_when_rules(schema: &Struct) -> Vec<(String, usize, String)> {
    let mut out = Vec::new();
    for field in &schema.fields {
        if let Type::Prompt(spec) = field.ty.plain() {
            for (idx, rule) in spec.labels.iter().enumerate() {
                if let Some(when) = rule.when.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    out.push((field.name.clone(), idx, when.to_owned()));
                }
            }
        }
    }
    out
}

/// Validate a single prompt-label `when` CEL rule against `request` (declared fields), `references`, and `ref`.
pub fn check_label_when(rule: &str, request: &Struct) -> Result<(), String> {
    let program = compiled(rule)?;
    match (Checker { request: &request.fields, mode: Mode::LabelWhen }).of(program.expr(), &[], 0)? {
        Kind::Bool | Kind::Any => Ok(()),
        other => Err(format!("it gives {}, not true or false", other.said())),
    }
}

/// Evaluate a prompt-label `when` CEL rule safely under `MAX_STEPS` / `MAX_ALLOC_BYTES` (`xs-253`).
pub fn eval_label_when(
    rule: &str,
    request_schema: &Struct,
    sent: &Value,
    references: &[Value],
    current_ref: &Value,
) -> Result<bool, String> {
    let program = compiled(rule)?;
    match (Checker { request: &request_schema.fields, mode: Mode::LabelWhen }).of(program.expr(), &[], 0)? {
        Kind::Bool | Kind::Any => {}
        other => return Err(format!("it gives {}, not true or false", other.said())),
    }
    let req = fill_request(request_schema, sent);
    let mut context = Context::default();
    context.add_var(REQUEST, value(&req));
    context.add_var("references", value(&Value::Array(references.to_vec())));
    context.add_var("ref", value(current_ref));
    eval_bool_program(&program, &context)
}

/// Each prompt-label `when` rule or placeholder fault in `document`, in words (`xs-253`).
pub fn label_when_faults(document: &Value) -> Vec<String> {
    let mut faults = Vec::new();
    for entry in api::interface::entrypoints(document) {
        let function = api::interface::name(entry).unwrap_or_default();
        let request = match request_struct_of(entry) {
            Ok(request) => request,
            Err(error) => {
                faults.push(format!("{function}: {error}"));
                continue;
            }
        };
        for field in &request.fields {
            if let Type::Prompt(spec) = field.ty.plain() {
                if let Err(why) = spec.validate() {
                    faults.push(format!("{function}.{}: {why}", field.name));
                }
                for (idx, rule) in spec.labels.iter().enumerate() {
                    if let Some(when) = rule.when.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                        if let Err(why) = check_label_when(when, &request) {
                            faults.push(format!(
                                "{function}.{}.labels[{idx}].when (`{when}`): {why}",
                                field.name
                            ));
                        }
                    }
                }
            }
        }
    }
    faults
}

/// Each expression of the interface `document`'s estimates (cl-1286) that can't be read against its function's request, in words: a
/// package with one isn't published, installed or run, as one with a broken rule isn't.
pub fn estimate_faults(document: &Value) -> Vec<String> {
    let mut faults = vec![];
    for entry in api::interface::entrypoints(document).filter(|entry| entry.get("estimate").is_some()) {
        let function = api::interface::name(entry).unwrap_or_default();
        let declared = Declared::of(entry);
        let request = match request_struct_of(entry) {
            Ok(request) => request,
            Err(error) => {
                faults.push(format!("{function}: {error}"));
                continue;
            }
        };
        let unknown = (entry["estimate"].as_object().into_iter().flatten()).filter(|(name, _)| *name != "size" && !OUTPUTS.contains(&name.as_str()));
        for (name, _) in unknown {
            faults.push(format!("{function}: its estimate has no `{name}`: it has `size`, {}", OUTPUTS.map(|o| format!("`{o}`")).join(", ")));
        }
        faults.extend(declared_faults(&declared, &request).into_iter().map(|fault| format!("{function}: {fault}")));
    }
    faults
}

/// Each expression of `declared` that can't be read against `request`, in words.
fn declared_faults(declared: &Declared, request: &Struct) -> Vec<String> {
    let names: Vec<String> = declared.size.iter().map(|(name, _)| name.clone()).collect();
    let checks = (declared.size.iter().map(|(name, expression)| (format!("size {name}"), expression, None)))
        .chain(declared.outputs.iter().map(|(name, expression)| (name.clone(), expression, Some(names.as_slice()))));
    checks
        .filter_map(|(name, expression, size)| check_number(expression, request, size).err().map(|why| format!("its estimate's {name}, `{expression}`: {why}")))
        .collect()
}

/// Checks an estimate's `expression` against what it reads: the request alone (`size` None, a size variable), or the request, the size
/// variables named and the machine (an output); and that it gives a number. Why not, in words.
pub fn check_number(expression: &str, request: &Struct, size: Option<&[String]>) -> Result<(), String> {
    let program = compiled(expression)?;
    let mode = size.map_or(Mode::Size, Mode::Output);
    match (Checker { request: &request.fields, mode }).of(program.expr(), &[], 0)? {
        Kind::Int | Kind::Float | Kind::Any => Ok(()),
        other => Err(format!("it gives {}, not a number", other.said())),
    }
}

/// The functions whose rows an estimate's `expression` reads: `""` for `measured(machine)`, its own; the name of each
/// `measured(machine, "function")`.
pub(crate) fn measured_names_in_expr(root: &Expr) -> Vec<String> {
    fn walk(node: &Expr, found: &mut Vec<String>) {
        match node {
            Expr::Call { target, name, args } => {
                match (name.as_str(), args.get(1)) {
                    (estimate::MEASURED, Some(Expr::Literal(Literal::String(other)))) => found.push(other.clone()),
                    (estimate::MEASURED, None) => found.push(String::new()),
                    _ => {}
                }
                if let Some(target) = target {
                    walk(target, found);
                }
                args.iter().for_each(|arg| walk(arg, found));
            }
            Expr::Select { operand, .. } | Expr::Unary { operand, .. } => walk(operand, found),
            Expr::Index { operand, index } => {
                walk(operand, found);
                walk(index, found);
            }
            Expr::Binary { left, right, .. } => {
                walk(left, found);
                walk(right, found);
            }
            Expr::Conditional { cond, then_branch, else_branch } => {
                walk(cond, found);
                walk(then_branch, found);
                walk(else_branch, found);
            }
            Expr::List(elements) => elements.iter().for_each(|element| walk(element, found)),
            Expr::Map(entries) => entries.iter().for_each(|(k, v)| {
                walk(k, found);
                walk(v, found);
            }),
            Expr::Comprehension { range, filter, body, .. } => {
                walk(range, found);
                if let Some(filter) = filter {
                    walk(filter, found);
                }
                walk(body, found);
            }
            Expr::Literal(_) | Expr::Ident(_) | Expr::Struct => {}
        }
    }
    let mut found = vec![];
    walk(root, &mut found);
    found
}

/// `sent` as a rule reads it: each field it leaves out at its declared default, at any depth, and a prompt sent as words alone as
/// its text with no references. A field with no default that isn't sent stays out.
fn fields(declared: &[Field], sent: &Map<String, Value>) -> Map<String, Value> {
    let mut filled = sent.clone();
    for field in declared {
        if let Some(held) = sent.get(&field.name).or(field.default.as_ref()) {
            filled.insert(field.name.clone(), typed(&field.ty, held));
        }
    }
    filled
}

fn typed(ty: &Type, held: &Value) -> Value {
    match (ty, held) {
        (Type::Struct(inner) | Type::Pickup(inner), Value::Object(members)) => Value::Object(fields(&inner.fields, members)),
        (Type::Media { extras, .. }, Value::Object(members)) => Value::Object(fields(&extras.fields, members)),
        (Type::List(item), Value::Array(items)) => Value::Array(items.iter().map(|held| typed(item, held)).collect()),
        (Type::Map(item), Value::Object(members)) => {
            Value::Object(members.iter().map(|(name, held)| (name.clone(), typed(item, held))).collect())
        }
        (Type::Prompt(_), Value::String(text)) => serde_json::json!({"text": text, "references": []}),
        (Type::Prompt(spec), Value::Object(members)) => {
            let mut prompt = members.clone();
            prompt.entry("text").or_insert_with(|| Value::String(String::new()));
            let refs = normalize_prompt_references(prompt.get("references"), spec);
            prompt.insert("references".to_owned(), refs);
            Value::Object(prompt)
        }
        // A number its schema says is one, as one, so `request.duration / 15.0` reads a whole number sent as a number.
        (Type::Float, Value::Number(number)) => number.as_f64().map_or(Value::Null, |n| serde_json::json!(n)),
        (Type::Union { .. }, Value::Null) => Value::Null,
        // `T | None`, set: as `T`.
        (Type::Union { .. }, held) if !std::ptr::eq(ty.plain(), ty) => typed(ty.plain(), held),
        (_, held) => held.clone(),
    }
}

/// Media keys that identify a prompt reference's kind when `"type"` is omitted.
const PROMPT_MEDIA_KEYS: [&str; 4] = ["image", "video", "audio", "text"];

fn single_prompt_kind(spec: &PromptSpec) -> Option<&str> {
    match spec.kinds() {
        [only] if !only.is_empty() => Some(only.as_str()),
        _ => None,
    }
}

fn inferred_prompt_ref_type(obj: &Map<String, Value>, spec: &PromptSpec) -> Option<String> {
    if let Some(kind) = obj.get("kind").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        return Some(kind.to_owned());
    }
    let mut media_keys = PROMPT_MEDIA_KEYS
        .into_iter()
        .filter(|key| obj.get(*key).is_some_and(|v| !v.is_null()));
    if let (Some(only), None) = (media_keys.next(), media_keys.next()) {
        return Some(only.to_owned());
    }
    single_prompt_kind(spec).map(str::to_owned)
}

fn normalize_prompt_ref(item: &Value, map_key: Option<&str>, spec: &PromptSpec) -> Value {
    match item {
        Value::Object(members) => {
            let mut obj = members.clone();
            if let Some(key) = map_key {
                obj.entry("key".to_owned())
                    .or_insert_with(|| Value::String(key.to_owned()));
            }
            if obj.get("type").is_none_or(Value::is_null)
                && let Some(inferred) = inferred_prompt_ref_type(&obj, spec)
            {
                obj.insert("type".to_owned(), Value::String(inferred));
            }
            Value::Object(obj)
        }
        Value::String(s) => {
            let mut obj = Map::new();
            if let Some(key) = map_key {
                obj.insert("key".to_owned(), Value::String(key.to_owned()));
            }
            obj.insert("file".to_owned(), Value::String(s.clone()));
            if let Some(kind) = single_prompt_kind(spec) {
                obj.insert("type".to_owned(), Value::String(kind.to_owned()));
            }
            Value::Object(obj)
        }
        other => other.clone(),
    }
}

fn normalize_prompt_references(refs: Option<&Value>, spec: &PromptSpec) -> Value {
    match refs {
        None | Some(Value::Null) => Value::Array(vec![]),
        Some(Value::Array(items)) => {
            Value::Array(items.iter().map(|item| normalize_prompt_ref(item, None, spec)).collect())
        }
        Some(Value::Object(entries)) => Value::Array(
            entries
                .iter()
                .filter(|(_, item)| !item.is_null())
                .map(|(key, item)| normalize_prompt_ref(item, Some(key.as_str()), spec))
                .collect(),
        ),
        Some(other) => other.clone(),
    }
}

fn eval_bool_program(program: &Program, context: &Context) -> Result<bool, String> {
    match program.eval(context) {
        Ok(ExprValue::Bool(holds)) => Ok(holds),
        Ok(other) => Err(format!("it gives {}, not true or false", named(&other))),
        Err(error) => Err(first_line(&error)),
    }
}

fn compile_checked_rule(rule: &str, request: &Struct) -> Result<Program, String> {
    let program = compiled(rule)?;
    match (Checker { request: &request.fields, mode: Mode::Rule }).of(program.expr(), &[], 0)? {
        Kind::Bool | Kind::Any => Ok(program),
        other => Err(format!("it gives {}, not true or false", other.said())),
    }
}

/// Checks `rule` against the request it reads: it is CEL, it reads `request` alone, every field it names is one the request
/// declares, and it gives true or false. Why not, in words.
pub fn check(rule: &str, request: &Struct) -> Result<(), String> {
    compile_checked_rule(rule, request).map(|_| ())
}

fn compiled(rule: &str) -> Result<Program, String> {
    if rule.len() > MAX_RULE {
        return Err(format!("it is longer than {MAX_RULE} characters"));
    }
    Program::parse(rule).map_err(|error| format!("it isn't CEL: {}", first_line(&error)))
}

fn first_line(text: &str) -> String {
    text.lines().map(str::trim).find(|line| !line.is_empty()).unwrap_or_default().to_owned()
}

/// A request's JSON as CEL holds it: whole numbers as `int`, so `request.steps == 8` compares as written.
fn value(json: &Value) -> ExprValue {
    match json {
        Value::Null => ExprValue::Null,
        Value::Bool(held) => ExprValue::Bool(*held),
        Value::Number(number) => match (number.as_i64(), number.as_f64()) {
            (Some(whole), _) => ExprValue::Int(whole),
            (None, Some(real)) => ExprValue::Float(real),
            (None, None) => ExprValue::Null,
        },
        Value::String(text) => ExprValue::String(Arc::from(text.as_str())),
        Value::Array(items) => ExprValue::List(Arc::new(items.iter().map(value).collect())),
        Value::Object(members) => {
            let held: BTreeMap<MapKey, ExprValue> =
                members.iter().map(|(name, member)| (MapKey::String(Arc::from(name.as_str())), value(member))).collect();
            ExprValue::Map(Arc::new(held))
        }
    }
}

fn named(value: &ExprValue) -> &'static str {
    match value {
        ExprValue::List(_) => "a list",
        ExprValue::Map(_) => "a group of fields",
        ExprValue::Int(_) | ExprValue::UInt(_) | ExprValue::Float(_) => "a number",
        ExprValue::String(_) => "text",
        ExprValue::Null => "nothing",
        _ => "something else",
    }
}

/// What a part of a rule is, as far as the request's schema says.
#[derive(Clone, Debug)]
enum Kind<'a> {
    Bool,
    Int,
    Float,
    Text,
    Null,
    List(Box<Kind<'a>>),
    Map(Box<Kind<'a>>),
    Fields(&'a [Field]),
    /// A file with its description, and its version's own fields.
    Media(&'a [Field]),
    Prompt,
    /// It, or nothing.
    Optional(Box<Kind<'a>>),
    /// An estimate's size variables, by name: each a number.
    Size(&'a [String]),
    /// The machine an estimate is of (`estimate::Card`).
    Machine,
    /// A benchmark row (`measured`).
    Row,
    /// A prompt reference entry (`n`, `i`, `role`, `kind`, `name`, `description`).
    Ref,
    /// The schema doesn't say: its evaluation answers.
    Any,
}

impl Kind<'_> {
    fn said(&self) -> &'static str {
        match self {
            Kind::Bool => "true or false",
            Kind::Int => "a whole number",
            Kind::Float => "a number",
            Kind::Text => "text",
            Kind::Null => "nothing",
            Kind::List(_) => "a list",
            Kind::Map(_) => "a map",
            Kind::Fields(_) => "a group of fields",
            Kind::Media(_) => "a file",
            Kind::Prompt => "a prompt",
            Kind::Optional(_) => "a value that may be unset (compare it with `!= null`)",
            Kind::Size(_) => "the size variables",
            Kind::Machine => "the machine",
            Kind::Row => "a benchmark row",
            Kind::Ref => "a reference",
            Kind::Any => "a value",
        }
    }
}

fn kind(ty: &Type) -> Kind<'_> {
    match ty {
        Type::Bool => Kind::Bool,
        Type::Int | Type::Seed => Kind::Int,
        Type::Float => Kind::Float,
        Type::Str | Type::Shape => Kind::Text,
        Type::Null => Kind::Null,
        Type::Literal(members) => literal(members),
        Type::List(item) => Kind::List(Box::new(kind(item))),
        Type::Map(item) => Kind::Map(Box::new(kind(item))),
        Type::Struct(inner) | Type::Pickup(inner) => Kind::Fields(&inner.fields),
        Type::Media { extras, .. } => Kind::Media(&extras.fields),
        Type::Prompt(_) => Kind::Prompt,
        Type::Union { branches, .. } => {
            let mut set = branches.iter().filter(|branch| **branch != Type::Null);
            match (set.next(), set.next()) {
                (Some(one), None) if branches.len() > 1 => Kind::Optional(Box::new(kind(one))),
                (Some(one), None) => kind(one),
                _ => Kind::Any,
            }
        }
        Type::Asset(_) | Type::Tree | Type::Model | Type::Json | Type::Unknown => Kind::Any,
    }
}

fn literal(members: &[Value]) -> Kind<'static> {
    if members.iter().all(Value::is_boolean) {
        Kind::Bool
    } else if members.iter().all(|member| member.is_i64() || member.is_u64()) {
        Kind::Int
    } else if members.iter().all(Value::is_number) {
        Kind::Float
    } else if members.iter().all(Value::is_string) {
        Kind::Text
    } else {
        Kind::Any
    }
}

/// `held`'s member `field`.
fn member<'a>(held: &Kind<'a>, field: &str) -> Result<Kind<'a>, String> {
    let among = |fields: &'a [Field]| fields.iter().find(|declared| declared.name == field).map(|declared| kind(&declared.ty));
    let absent = |has: Vec<&str>| format!("it has no field `{field}`; it has {}", has.join(", "));
    match held {
        Kind::Fields(fields) => {
            let fields: &'a [Field] = fields;
            among(fields).ok_or_else(|| absent(fields.iter().map(|declared| declared.name.as_str()).collect()))
        }
        Kind::Media(extras) => {
            let extras: &'a [Field] = extras;
            match field {
                "file" | "description" | "metadata" => Ok(Kind::Any),
                _ => among(extras).ok_or_else(|| {
                    absent(["file", "description", "metadata"].into_iter().chain(extras.iter().map(|declared| declared.name.as_str())).collect())
                }),
            }
        }
        Kind::Prompt => match field {
            "text" => Ok(Kind::Text),
            "references" => Ok(Kind::List(Box::new(Kind::Any))),
            _ => Err(absent(vec!["text", "references"])),
        },
        Kind::Optional(inner) => member(inner, field),
        Kind::Size(names) => match names.iter().any(|name| name == field) {
            true => Ok(Kind::Float),
            false => Err(absent(names.iter().map(String::as_str).collect())),
        },
        Kind::Machine => match field {
            "gpu" | "lane" | "cpu" => Ok(Kind::Text),
            _ if estimate::MACHINE.contains(&field) => Ok(Kind::Float),
            _ => Err(absent(estimate::MACHINE.to_vec())),
        },
        Kind::Row => match field {
            "gpu" | "lane" => Ok(Kind::Text),
            "request" => Ok(Kind::Map(Box::new(Kind::Float))),
            _ if estimate::ROW.contains(&field) => Ok(Kind::Float),
            _ => Err(absent(estimate::ROW.to_vec())),
        },
        Kind::Ref => match field {
            "n" | "i" => Ok(Kind::Int),
            "role" | "kind" | "type" | "name" | "key" | "description" => Ok(Kind::Text),
            _ => Err(absent(vec!["n", "i", "role", "kind", "name", "description"])),
        },
        Kind::Map(item) => Ok((**item).clone()),
        Kind::Any => Ok(Kind::Any),
        other => Err(format!("it is {}, which has no fields", other.said())),
    }
}

/// A name a list test binds, and what it holds.
type Name<'a> = (String, Kind<'a>);

struct Checker<'a> {
    request: &'a [Field],
    mode: Mode<'a>,
}

/// What an expression is: a needs rule, an estimate's size variable (the request and `pow`, `sum`), or an estimate's output (those, the
/// size variables named, `machine` and `measured`).
#[derive(Clone, Copy)]
enum Mode<'a> {
    Rule,
    LabelWhen,
    Size,
    Output(&'a [String]),
}

impl<'a> Checker<'a> {
    fn truth(held: &Kind<'a>, sign: &str) -> Result<(), String> {
        match held {
            Kind::Bool | Kind::Any => Ok(()),
            other => Err(format!("{sign} takes true or false, and is given {}", other.said())),
        }
    }

    /// What `node` is, with `names` bound, `nested` list tests deep.
    fn of(&self, node: &Expr, names: &[Name<'a>], nested: usize) -> Result<Kind<'a>, String> {
        match node {
            Expr::Literal(literal) => Ok(match literal {
                Literal::Bool(_) => Kind::Bool,
                Literal::Int(_) | Literal::UInt(_) => Kind::Int,
                Literal::Float(_) => Kind::Float,
                Literal::String(_) => Kind::Text,
                Literal::Null => Kind::Null,
                Literal::Bytes(_) => Kind::Any,
            }),
            Expr::Ident(name) => match names.iter().rev().find(|(bound, _)| bound == name) {
                Some((_, held)) => Ok(held.clone()),
                None if name == REQUEST => Ok(Kind::Fields(self.request)),
                None => match (self.mode, name.as_str()) {
                    (Mode::Output(size), "size") => Ok(Kind::Size(size)),
                    (Mode::Output(_), "machine") => Ok(Kind::Machine),
                    (Mode::Output(_), _) => Err(format!("`{name}` isn't known: an estimate reads `{REQUEST}`, `size` and `machine`")),
                    (Mode::Size, _) => Err(format!("`{name}` isn't known: a size variable reads `{REQUEST}` alone")),
                    (Mode::Rule, _) => Err(format!("`{name}` isn't known: a rule reads `{REQUEST}` alone")),
                    (Mode::LabelWhen, "references") => Ok(Kind::List(Box::new(Kind::Ref))),
                    (Mode::LabelWhen, "ref") => Ok(Kind::Ref),
                    (Mode::LabelWhen, _) => Err(format!("`{name}` isn't known: a label `when` rule reads `{REQUEST}`, `references` and `ref`")),
                },
            },
            Expr::Select { operand, field, test } => {
                let held = self.of(operand, names, nested)?;
                let found = member(&held, field)
                    .or_else(|why| {
                        if matches!(operand.as_ref(), Expr::Ident(name) if name == REQUEST)
                            && field == "face_identity"
                        {
                            Ok(Kind::Text)
                        } else {
                            Err(why)
                        }
                    })
                    .map_err(|why| format!("`{}`: {why}", spelled(operand)))?;
                Ok(if *test { Kind::Bool } else { found })
            }
            Expr::Index { operand, index } => {
                let base = self.of(operand, names, nested)?;
                self.of(index, names, nested)?;
                match base {
                    Kind::List(item) | Kind::Map(item) => Ok(*item),
                    Kind::Any | Kind::Optional(_) => Ok(Kind::Any),
                    other => Err(format!("`[ ]` reads a list or a map, and is given {}", other.said())),
                }
            }
            Expr::Unary { op, operand } => {
                let held = self.of(operand, names, nested)?;
                match op {
                    UnaryOp::Not => {
                        Self::truth(&held, "`!`")?;
                        Ok(Kind::Bool)
                    }
                    UnaryOp::Neg => Ok(match held {
                        Kind::Int => Kind::Int,
                        Kind::Float => Kind::Float,
                        _ => Kind::Any,
                    }),
                }
            }
            Expr::Binary { op, left, right } => {
                let lhs = self.of(left, names, nested)?;
                let rhs = self.of(right, names, nested)?;
                match op {
                    BinaryOp::And | BinaryOp::Or => {
                        let sign = if *op == BinaryOp::And { "`&&`" } else { "`||`" };
                        Self::truth(&lhs, sign)?;
                        Self::truth(&rhs, sign)?;
                        Ok(Kind::Bool)
                    }
                    BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge | BinaryOp::In => {
                        Ok(Kind::Bool)
                    }
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod => {
                        if (matches!(lhs, Kind::Int) && matches!(rhs, Kind::Float))
                            || (matches!(lhs, Kind::Float) && matches!(rhs, Kind::Int))
                        {
                            return Err("it mixes a whole number with a number: write `double(…)` around the whole one, or `2.0` for `2`".into());
                        }
                        Ok(match lhs {
                            Kind::Int => Kind::Int,
                            Kind::Float => Kind::Float,
                            Kind::Text => Kind::Text,
                            _ => Kind::Any,
                        })
                    }
                }
            }
            Expr::Conditional { cond, then_branch, else_branch } => {
                let cond_kind = self.of(cond, names, nested)?;
                Self::truth(&cond_kind, "`? :`")?;
                let then_kind = self.of(then_branch, names, nested)?;
                let else_kind = self.of(else_branch, names, nested)?;
                Ok(match (then_kind, else_kind) {
                    (Kind::Bool, Kind::Bool) => Kind::Bool,
                    _ => Kind::Any,
                })
            }
            Expr::Call { target, name, args } => self.call(target.as_deref(), name, args, names, nested),
            Expr::Comprehension { range, kind, iter_var, iter_var2, filter, body } => {
                self.each(range, *kind, iter_var, iter_var2.as_deref(), filter.as_deref(), body, names, nested)
            }
            Expr::List(elements) => {
                for element in elements {
                    self.of(element, names, nested)?;
                }
                Ok(Kind::List(Box::new(Kind::Any)))
            }
            Expr::Map(entries) => {
                for (key, value) in entries {
                    self.of(key, names, nested)?;
                    self.of(value, names, nested)?;
                }
                Ok(Kind::Any)
            }
            Expr::Struct => Err(format!("it builds a message; {MAY}")),
        }
    }

    fn call(
        &self,
        target: Option<&Expr>,
        name: &str,
        raw_args: &[Expr],
        names: &[Name<'a>],
        nested: usize,
    ) -> Result<Kind<'a>, String> {
        let target = match target {
            Some(target) => Some(self.of(target, names, nested)?),
            None => None,
        };
        let mut args = vec![];
        for arg in raw_args {
            args.push(self.of(arg, names, nested)?);
        }
        let counted = |held: &Kind<'a>| matches!(held, Kind::List(_) | Kind::Map(_) | Kind::Text | Kind::Any);
        match name {
            "size" => match target.as_ref().or(args.first()) {
                Some(held) if counted(held) => Ok(Kind::Int),
                Some(Kind::Optional(inner)) if counted(inner) => Ok(Kind::Int),
                Some(other) => Err(format!("`size()` counts a list, a map or text, and is given {}", other.said())),
                None => Err("`size()` counts a list, a map or text".into()),
            },
            "contains" | "startsWith" | "endsWith" | "bool" => Ok(Kind::Bool),
            "int" | "uint" => Ok(Kind::Int),
            "double" => Ok(Kind::Float),
            "string" => Ok(Kind::Text),
            "min" | "max" => Ok(Kind::Any),
            estimate::MEASURED if matches!(self.mode, Mode::Output(_)) => {
                match (args.first(), raw_args.get(1), raw_args.len()) {
                    (Some(Kind::Machine), _, 1)
                    | (Some(Kind::Machine), Some(Expr::Literal(Literal::String(_))), 2 | 3) => Ok(Kind::Row),
                    _ => Err("`measured` takes `machine`, may name another function of its package, and may give a placeholder row: `measured(machine, \"generate\", {\"warm_ms\": 1000.0})`".into()),
                }
            }
            "pow" if !matches!(self.mode, Mode::Rule) => match args.len() {
                2 => Ok(Kind::Float),
                _ => Err("`pow(x, y)` takes two numbers".into()),
            },
            "sum" if !matches!(self.mode, Mode::Rule) => match args.first() {
                Some(Kind::List(_) | Kind::Any) => Ok(Kind::Float),
                _ => Err("`sum(list)` adds a list of numbers".into()),
            },
            "words" if !matches!(self.mode, Mode::Rule) => match (args.len(), args.first()) {
                (1, Some(Kind::Text | Kind::Any | Kind::Optional(_))) => Ok(Kind::Float),
                _ => Err("`words(text)` counts a text's words".into()),
            },
            "megapixels" if matches!(self.mode, Mode::Size) => match (args.len(), args.first()) {
                (1, Some(Kind::Text | Kind::Any | Kind::Optional(_))) => Ok(Kind::Float),
                _ => Err("`megapixels(file)` takes a picture of the request".into()),
            },
            other if !matches!(self.mode, Mode::Rule) => Err(format!("`{other}` isn't something an estimate may call; it calls `measured`, `pow`, `sum`, `min`, `max`, `words`, `megapixels` in a size, and what a rule may")),
            other => Err(format!("`{other}` isn't something a rule may call; {MAY}")),
        }
    }

    /// A list test (`exists`, `all`, `exists_one`, `map`, `filter`).
    #[allow(clippy::too_many_arguments)]
    fn each(
        &self,
        range: &Expr,
        kind: MacroKind,
        iter_var: &str,
        iter_var2: Option<&str>,
        filter: Option<&Expr>,
        body: &Expr,
        names: &[Name<'a>],
        nested: usize,
    ) -> Result<Kind<'a>, String> {
        if nested == MAX_NESTED {
            return Err(format!("it tests lists more than {MAX_NESTED} deep"));
        }
        let (first_kind, second_kind) = match self.of(range, names, nested)? {
            Kind::List(item) => match iter_var2 {
                Some(_) => (Kind::Int, *item),
                None => (*item, Kind::Any),
            },
            Kind::Map(val) => (Kind::Text, *val),
            Kind::Any | Kind::Optional(_) => (Kind::Any, Kind::Any),
            other => return Err(format!("`exists`, `all` and the like read a list, and are given {}", other.said())),
        };
        let mut inner = names.to_vec();
        inner.push((iter_var.to_owned(), first_kind.clone()));
        if let Some(second) = iter_var2 {
            inner.push((second.to_owned(), second_kind));
        }
        if let Some(filter) = filter {
            let fk = self.of(filter, &inner, nested + 1)?;
            Self::truth(&fk, "`map()`")?;
        }
        let body_kind = self.of(body, &inner, nested + 1)?;
        match kind {
            MacroKind::All | MacroKind::Exists | MacroKind::ExistsOne => {
                Self::truth(&body_kind, "`exists`/`all`")?;
                Ok(Kind::Bool)
            }
            MacroKind::Filter => {
                Self::truth(&body_kind, "`filter()`")?;
                Ok(Kind::List(Box::new(first_kind)))
            }
            MacroKind::Map => Ok(Kind::List(Box::new(body_kind))),
        }
    }
}

/// A part of a rule as its author wrote it, where it is a name and its fields: `request.beats`. Else `it`.
fn spelled(node: &Expr) -> String {
    match node {
        Expr::Ident(name) => name.clone(),
        Expr::Select { operand, field, test: false } => format!("{}.{field}", spelled(operand)),
        _ => "it".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::{
        estimate::{Benchmark, References},
        machine::JobSize,
    };
    use serde_json::json;

    fn holds(rule: &str, req: &Value) -> Result<bool, String> {
        let program = compiled(rule)?;
        let mut context = Context::default();
        context.add_var(REQUEST, value(req));
        eval_bool_program(&program, &context)
    }

    #[test]
    fn manifest_normalization_matches_conditional_slots_and_request_fields() {
        for (request, slot) in [
            (json!({"fields":[{"name":"flag","type":"bool"}]}), json!({"slot":"aux"})),
            (json!({"request":{"fields":[{"name":"flag","type":"bool"}]}}), json!({"path":"generate.models.aux"})),
        ] {
            let mut function = request;
            function["name"] = json!("generate");
            function["models"] = json!([slot]);
            function["models"][0]["needs"] = json!("request.flag");
            let doc = json!({"functions":[function]});
            let admitted = Admitted::of(&doc);
            assert!(admitted.faults().is_empty());
            for flag in [true, false] {
                let answers = admitted.answers("generate", &json!({"flag":flag}));
                let needed = wants(&doc, &[], "generate", &answers).needed;
                assert_eq!(answers.unneeded.contains("aux"), !flag);
                if flag { assert_eq!(needed, ["generate.models.aux"]); } else { assert!(needed.is_empty()); }
            }
        }
    }

    #[test]
    fn cl_1364_admitted_rejects_nested_comprehensions_and_budget_caps_dos() {
        // 1. Pathological 10-nested comprehension in a package manifest must be rejected at
        //    `Admitted::of` (and kept as no rule -> lands in `unanswered`, never evaluated!).
        let ten_nested = "request.xs.all(a, request.xs.all(b, request.xs.all(c, request.xs.all(d, request.xs.all(e, request.xs.all(f, request.xs.all(g, request.xs.all(h, request.xs.all(i, request.xs.all(j, j >= 0))))))))))";
        let hostile_doc = json!({
            "entrypoints": [{
                "name": "generate",
                "request": {
                    "fields": [{"name": "xs", "type": {"list": "int"}, "default": []}]
                },
                "models": [{
                    "path": "generate.models.evil",
                    "needs": ten_nested
                }]
            }]
        });
        let admitted = Admitted::of(&hostile_doc);
        assert_eq!(admitted.faults().len(), 1);
        assert_eq!(admitted.faults()[0].function, "generate");
        assert_eq!(admitted.faults()[0].slot, "evil");
        assert!(admitted.faults()[0].reason.contains("more than 2 deep"));

        let req_10 = json!({"xs": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]});
        let start = std::time::Instant::now();
        let ans = admitted.answers("generate", &req_10);
        assert!(start.elapsed().as_millis() < 100, "admitted rejection must be instantaneous");
        assert!(ans.needed.is_empty());
        assert!(ans.unneeded.is_empty());
        assert_eq!(ans.unanswered.len(), 1);
        assert_eq!(ans.unanswered[0].0, "evil");

        // Even if the raw 10-nested expression is evaluated directly via `expr::Program::eval`,
        // the step budget stops it deterministically in milliseconds rather than spinning 10^10 steps!
        let start = std::time::Instant::now();
        let direct_err = holds(ten_nested, &req_10).unwrap_err();
        assert!(start.elapsed().as_millis() < 250, "budget must stop 10^10 blowup fast");
        assert!(direct_err.contains("evaluation budget"), "got: {direct_err}");

        // 2. Valid 2-nested comprehension over a huge request list (10,000 items -> 10^8 pairs)
        //    passes admission, then trips the 10,000-step evaluation budget cleanly.
        let two_nested = "request.xs.all(a, request.xs.all(b, a + b >= 0))";
        let valid_doc = json!({
            "entrypoints": [{
                "name": "generate",
                "request": {
                    "fields": [{"name": "xs", "type": {"list": "int"}, "default": []}]
                },
                "models": [{
                    "path": "generate.models.heavy",
                    "needs": two_nested
                }]
            }]
        });
        let admitted_valid = Admitted::of(&valid_doc);
        assert!(admitted_valid.faults().is_empty(), "{:?}", admitted_valid.faults());
        let big_list: Vec<i64> = (0..10_000).collect();
        let start = std::time::Instant::now();
        let ans_big = admitted_valid.answers("generate", &json!({"xs": big_list}));
        assert!(start.elapsed().as_millis() < 250, "2-nested over 10k items must fail fast");
        assert!(ans_big.needed.is_empty());
        assert!(ans_big.unneeded.is_empty());
        assert_eq!(ans_big.unanswered.len(), 1);
        assert!(ans_big.unanswered[0].1.contains("evaluation budget"), "got: {:?}", ans_big.unanswered);

        // 3. Memory blowup via string concatenation doubling must trip the 1 MiB allocation cap.
        let s64 = "a".repeat(64 * 1024);
        let concat_bomb = "size(request.s + request.s + request.s + request.s + request.s + request.s + request.s + request.s + request.s + request.s + request.s + request.s + request.s + request.s + request.s + request.s + request.s) > 0";
        let mem_err = holds(concat_bomb, &json!({"s": s64})).unwrap_err();
        assert!(mem_err.contains("evaluation budget"), "expected alloc budget error, got: {mem_err}");

        // 4. All built-in packages admit with zero faults and well within budget.
        for builtin in api::builtins::all() {
            let doc = builtin.interface_value();
            let adm = Admitted::of(&doc);
            assert!(
                adm.faults().is_empty(),
                "builtin {} has admitted faults: {:?}",
                builtin.package,
                adm.faults()
            );
        }
    }

    #[test]
    fn real_packages_needs_rules() {
        // Anima & SDXL: reference_strength > 0 && references.exists(r, r.type == "image") + control.exists(...)
        let steered = r#"request.reference_strength > 0 && request.prompt.references.exists(r, r.type == "image")"#;
        let mapped = r#"request.control.exists(c, c.strength > 0 && c.kind in ["pose", "depth", "canny", "lineart", "sketch"])"#;
        let req_with_img = json!({
            "reference_strength": 0.4,
            "prompt": {"text": "a cat", "references": [{"type": "image"}]},
            "control": [{"kind": "depth", "strength": 0.8}],
        });
        let req_without_img = json!({
            "reference_strength": 0.4,
            "prompt": {"text": "a cat", "references": [{"type": "audio"}]},
            "control": [{"kind": "depth", "strength": 0.0}],
        });
        assert_eq!(holds(steered, &req_with_img), Ok(true));
        assert_eq!(holds(steered, &req_without_img), Ok(false));
        assert_eq!(holds(mapped, &req_with_img), Ok(true));
        assert_eq!(holds(mapped, &req_without_img), Ok(false));

        // Fibo-2 / Qwen-Image-2 / Moss-Image: all() & !() & != false
        let no_pic = r#"request.prompt_upsampling != false && request.prompt.references.all(r, r.type != "image")"#;
        assert_eq!(
            holds(no_pic, &json!({"prompt_upsampling": true, "prompt": {"text": "hi", "references": []}})),
            Ok(true)
        );
        assert_eq!(
            holds(no_pic, &json!({"prompt_upsampling": true, "prompt": {"text": "hi", "references": [{"type": "image"}]}})),
            Ok(false)
        );
        assert_eq!(
            holds(no_pic, &json!({"prompt_upsampling": false, "prompt": {"text": "hi", "references": []}})),
            Ok(false)
        );

        // MiniMax-H3 shot needs rules (single-field `prompt` + `pickup`)
        let ref2va = "size(request.prompt.references) > 0 || request.pickup != null";
        let fl2va = "size(request.prompt.references) == 0 && request.pickup == null";
        let plain_shot = json!({
            "prompt": {"text": "a walk along the pier", "references": []},
            "pickup": null,
        });
        assert_eq!(holds(ref2va, &plain_shot), Ok(false));
        assert_eq!(holds(fl2va, &plain_shot), Ok(true));
        let with_ref = json!({
            "prompt": {"text": "<hero> walks", "references": [{"type": "image"}]},
            "pickup": null,
        });
        assert_eq!(holds(ref2va, &with_ref), Ok(true));
        assert_eq!(holds(fl2va, &with_ref), Ok(false));
        let with_pickup = json!({
            "prompt": {"text": "continue the walk", "references": []},
            "pickup": {"take": "sha256:abc", "out_frame": 124},
        });
        assert_eq!(holds(ref2va, &with_pickup), Ok(true));
        assert_eq!(holds(fl2va, &with_pickup), Ok(false));
    }

    /// Ideogram's steps of three edits on one card, by the pixels asked and the picture read: 1.13, 2.78 and 18.7 s.
    #[test]
    fn an_edits_step_grows_with_its_picture() {
        let interface = api::builtins::find("ideogram-4-6").unwrap().interface_value();
        assert_eq!(estimate_faults(&interface), Vec::<String>::new());
        let pictures = Pictures::from([("sha256:hd".to_owned(), 2.0736), ("sha256:photo".to_owned(), 12.0), ("sha256:phone".to_owned(), 48.0), ("sha256:most".to_owned(), 16.777)]);
        let cost = |function: &str, more: Value, file: &str| {
            let mut sent = json!({"prompt": {"text": "A hat for image 1", "references": [{"key": "a", "type": "image", "role": "edit", "file": file}]}});
            sent.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            Cost::of(api::interface::entrypoint(&interface, function).unwrap(), &sent, &pictures)
        };
        let work = |function: &str, more: Value, file: &str| cost(function, more, file).size.values["work"];
        let hd = work("generate", json!({"megapixels": 4}), "sha256:hd");
        for (step_s, asked) in [(1.13, work("generate", json!({}), "sha256:hd")), (18.7, work("generate", json!({}), "sha256:photo"))] {
            assert!((asked / hd * 2.78 / step_s - 1.0).abs() < 0.05, "{} for {step_s} s", asked / hd * 2.78);
        }
        // The Canvas always names its megapixels; a shape asked for makes the usual four.
        assert_eq!(work("image", json!({"megapixels": 4}), "sha256:hd"), hd);
        assert_eq!(work("generate", json!({"aspect_ratio": "1:1"}), "sha256:hd"), hd);
        let words = Cost::of(api::interface::entrypoint(&interface, "generate").unwrap(), &json!({"prompt": "A lighthouse"}), &pictures);
        assert!((words.size.values["work"] - 16.384 * (1.0 + 0.0585 * 16.384)).abs() < 1e-6 && words.size.values["steps"] == 12.0);
        // The model makes anything above 4096 x 4096 smaller first.
        for more in [json!({}), json!({"megapixels": 4})] {
            assert_eq!(work("generate", more.clone(), "sha256:phone"), work("generate", more, "sha256:most"));
        }
        let unmeasured = cost("generate", json!({}), "sha256:elsewhere");
        assert!(unmeasured.unmeasured() && unmeasured.size.values["steps"] == 12.0 && !unmeasured.size.values.contains_key("work"));
    }

    #[test]
    fn real_h3_and_qwen_image_2_estimates() {
        // Real MiniMax-H3 shot estimate formula (`duration_s`) + generic list-sum comprehension coverage.
        let h3_builtin = api::builtins::find("minimax-h3").expect("minimax-h3 builtin").interface_value();
        let h3_gen = api::interface::entrypoint(&h3_builtin, "generate").expect("minimax-h3/generate");
        let h3_cost = Cost::of(h3_gen, &json!({"duration_s": 10.0, "turbo": true}), &Pictures::new());
        assert!(h3_cost.faults.is_empty(), "h3 estimate faults: {:?}", h3_cost.faults);
        assert!(h3_cost.size_unanswered.is_empty());
        assert_eq!(h3_cost.size.values.get("seconds"), Some(&10.0));
        assert_eq!(h3_cost.size.values.get("segments"), None);
        assert_eq!(h3_cost.size.values.get("steps"), Some(&8.0));
        // A pickup samples the frames it goes on from too.
        let pickup = json!({"duration_s": 10.0, "pickup": {"take": {}, "out_frame": 90}, "carried_frames": 39});
        assert_eq!(Cost::of(h3_gen, &pickup, &Pictures::new()).size.values.get("seconds"), Some(&11.625));

        // A picture it's pinned to is one latent frame more: of these 10 s, 72 have 41,472 rows, and three more 1,728.
        let pinned = json!([{"image": "sha256:a", "at_s": 2.0}, {"image": "sha256:b", "at_s": 5.0}, {"image": "sha256:c", "at_s": 8.0}]);
        let with = |more: Value, seconds: f64| {
            let mut asked = json!({"duration_s": seconds, "turbo": true});
            asked.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            Cost::of(h3_gen, &asked, &Pictures::new())
        };
        for more in [json!({"keyframes": pinned}), json!({"first_frame": "sha256:a", "last_frame": "sha256:c", "keyframes": [pinned[1]]})] {
            let share = with(more, 10.0).size.values["seconds"] / 10.0 - 1.0;
            assert!((share - 1728.0 / 41472.0).abs() < 0.001, "{share}");
        }

        // Its formula reads only a row's seconds, so one from before the function declared its steps times it all the same.
        let mut refs = References::default();
        let request = JobSize { values: [("seconds".to_owned(), 15.0)].into(), ..Default::default() };
        refs.add("minimax-h3", &[Benchmark { function: "generate".into(), gpu: "NVIDIA GeForce RTX 5090".into(), gpus: 1, warm_ms: 230_000, request, ..Default::default() }]);
        let card = Card { gpu: "NVIDIA GeForce RTX 5090".into(), gpus: 1, memory_bytes: 32 << 30, ..Default::default() };
        let shot = Cost::of(h3_gen, &json!({"duration_s": 15.0, "turbo": true}), &Pictures::new());
        assert_eq!(shot.on("minimax-h3/generate", &card, &refs).ms.map(f64::round), Some(230_000.0));
        // Also at its longest, and a past run's by its own pictures, not by this one's.
        let longest = with(json!({"keyframes": pinned}), 15.0);
        let there = shot.formula_at("minimax-h3/generate", &card, &refs, [&longest.size]);
        for ms in [longest.on("minimax-h3/generate", &card, &refs).ms.unwrap(), there[0].1] {
            assert!((1.03..1.06).contains(&(ms / 230_000.0)), "{ms}");
        }

        // Preserve `sum(list.map(...))` estimate comprehension coverage (multi-segment timing curve).
        let shot_seconds = "sum(request.clips.map(c, double(c.duration)))";
        let row_seconds = "measured(machine).request.seconds";
        let asked_shape = "(0.06 + 0.94 * (max(0.17, pow(min(size.seconds, 15.0) / 15.0, 1.6)) + 0.585 * (double(int((size.seconds + 14.999) / 15.0)) - 1.0)) * size.steps / 8.0)";
        let row_shape = format!("(0.06 + 0.94 * (max(0.17, pow(min({row_seconds}, 15.0) / 15.0, 1.6)) + 0.585 * (double(int(({row_seconds} + 14.999) / 15.0)) - 1.0)))");
        let h3_entry = json!({
            "name": "generate",
            "request": {
                "fields": [
                    {"name": "clips", "type": {"list": {"fields": [{"name": "duration", "type": "float"}]}}, "default": []},
                    {"name": "turbo", "type": "bool", "default": true},
                    {"name": "steps", "type": {"union": ["int", "null"]}, "default": null}
                ]
            },
            "estimate": {
                "size": {
                    "clips": "double(size(request.clips))",
                    "seconds": shot_seconds,
                    "segments": format!("double(int(({shot_seconds} + 14.999) / 15.0))"),
                    "steps": "request.turbo ? 8.0 : (request.steps != null ? double(request.steps) : 40.0)",
                },
                "ms": format!("measured(machine).warm_ms * {asked_shape} / {row_shape}"),
            }
        });
        let doc = json!({"entrypoints": [h3_entry]});
        assert_eq!(estimate_faults(&doc), Vec::<String>::new());

        let cost = Cost::of(&doc["entrypoints"][0], &json!({"clips": [{"duration": 15}, {"duration": 15}], "turbo": true}), &Pictures::new());
        assert!(cost.faults.is_empty());
        assert!(cost.size_unanswered.is_empty());
        assert_eq!(cost.size.values.get("clips"), Some(&2.0));
        assert_eq!(cost.size.values.get("seconds"), Some(&30.0));
        assert_eq!(cost.size.values.get("segments"), Some(&2.0));
        assert_eq!(cost.size.values.get("steps"), Some(&8.0));

        let mut refs = References::default();
        let mut row_size = JobSize::default();
        row_size.values.insert("seconds".into(), 15.0);
        row_size.values.insert("steps".into(), 8.0);
        refs.add("minimax-h3", &[Benchmark {
            function: "generate".into(),
            gpu: "NVIDIA GeForce RTX 4090".into(),
            gpus: 1,
            lane: "int8-convrot".into(),
            warm_ms: 335_000,
            request: row_size,
            ..Default::default()
        }]);
        let card = Card {
            gpu: "NVIDIA GeForce RTX 4090".into(),
            gpus: 1,
            memory_bytes: 25_757_220_864,
            lane: "int8-convrot".into(),
            ..Default::default()
        };
        let est = cost.on("minimax-h3/generate", &card, &refs);
        assert!(est.declared);
        // 30s = 15s (1.0) + 1 extra segment (0.585) => 0.06 + 0.94 * 1.585 = 1.5499 * 335000 = 519216.5 ms
        let ms = est.ms.expect("H3 estimate ms");
        assert!((ms - 335_000.0 * (0.06 + 0.94 * 1.585)).abs() < 1e-3, "got {ms}");

        // Real Qwen-Image-2 box estimate: string->double, words(), short-circuit ternary avoiding missing row
        let qwen_gen = r#"measured(machine, "generate")"#;
        let qwen_box = "measured(machine)";
        let qwen_asked = format!("{qwen_gen}.warm_ms * (0.966 * pow(size.megapixels / {qwen_gen}.request.megapixels, 1.19) * size.steps / 40.0 + 0.034)");
        let qwen_box_pic = format!("{qwen_gen}.warm_ms * (0.966 * pow({qwen_box}.request.megapixels / {qwen_gen}.request.megapixels, 1.19) * {qwen_box}.request.steps / 40.0 + 0.034)");
        let qwen_rewrite = format!("({qwen_box}.warm_ms - {qwen_box_pic}) * pow(max(size.prompt_words, 1.0) / max({qwen_box}.request.prompt_words, 1.0), 0.29)");
        let qwen_entry = json!({
            "name": "image",
            "request": {
                "fields": [
                    {"name": "prompt", "type": {"prompt": ["image"]}, "default": ""},
                    {"name": "megapixels", "type": "str", "default": "2"},
                    {"name": "turbo", "type": "bool", "default": true},
                    {"name": "prompt_upsampling", "type": "bool", "default": true}
                ]
            },
            "estimate": {
                "size": {
                    "megapixels": "double(request.megapixels)",
                    "steps": "request.turbo ? 4.0 : 40.0",
                    "prompt_upsampling": "request.prompt_upsampling ? 1.0 : 0.0",
                    "prompt_words": "words(request.prompt.text)"
                },
                "ms": format!("{qwen_asked} + (size.prompt_upsampling == 1.0 ? {qwen_rewrite} : 0.0)")
            }
        });
        let qdoc = json!({"entrypoints": [qwen_entry]});
        assert_eq!(estimate_faults(&qdoc), Vec::<String>::new());

        // With prompt_upsampling=false and NO `image` row (only `generate` row), short-circuit must succeed!
        let qcost = Cost::of(
            &qdoc["entrypoints"][0],
            &json!({"prompt": "A red bicycle against a white wall at night.", "prompt_upsampling": false}),
            &Pictures::new(),
        );
        assert_eq!(qcost.size.values.get("megapixels"), Some(&2.0));
        assert_eq!(qcost.size.values.get("steps"), Some(&4.0));
        assert_eq!(qcost.size.values.get("prompt_upsampling"), Some(&0.0));
        assert_eq!(qcost.size.values.get("prompt_words"), Some(&9.0));

        let mut qrefs = References::default();
        let mut gen_size = JobSize::default();
        gen_size.values.insert("megapixels".into(), 2.0);
        qrefs.add("qwen-image-2", &[Benchmark {
            function: "generate".into(),
            gpu: "NVIDIA GeForce RTX 4090".into(),
            gpus: 1,
            lane: "int8-convrot".into(),
            warm_ms: 20_000,
            request: gen_size,
            ..Default::default()
        }]);
        let qest = qcost.on("qwen-image-2/image", &card, &qrefs);
        assert!(qest.declared, "short-circuit failed: {:?}", qest.unanswered);
        let expected = 20_000.0 * (0.966 * 4.0 / 40.0 + 0.034);
        assert!((qest.ms.unwrap() - expected).abs() < 1e-3);
    }

    #[test]
    fn checker_diagnostics() {
        let req: Struct = serde_json::from_value(json!({
            "fields": [
                {"name": "duration", "type": "float", "default": 5.0},
                {"name": "steps", "type": "int", "default": 8},
                {"name": "turbo", "type": "bool", "default": true},
                {"name": "items", "type": {"list": {"list": {"list": "int"}}}}
            ]
        }))
        .unwrap();

        assert!(check("request.turbo", &req).is_ok());
        assert!(check("request.durtion > 0", &req).unwrap_err().contains("durtion"));
        assert!(check("request.steps", &req).unwrap_err().contains("not true or false"));
        assert!(check("request.steps + 1.0 > 0.0", &req).unwrap_err().contains("mixes a whole number"));
        assert!(check("Msg{a: 1}", &req).unwrap_err().contains("builds a message"));
        assert!(check("foo(request.turbo)", &req).unwrap_err().contains("isn't something a rule may call"));
        assert!(check("other.turbo", &req).unwrap_err().contains("`other` isn't known"));
        // Nesting limit MAX_NESTED = 2: 2 levels ok, 3 levels refused.
        assert!(check("request.items.exists(a, a.exists(b, size(b) > 0))", &req).is_ok());
        assert!(
            check("request.items.exists(a, a.exists(b, b.exists(c, c > 0)))", &req)
                .unwrap_err()
                .contains("more than 2 deep")
        );
        // Rule length limit
        let huge = format!("request.turbo{}", " && true".repeat(200));
        assert!(check(&huge, &req).unwrap_err().contains("longer than"));
    }

    #[test]
    fn builtin_prompt_enhancer_slots_are_never_needed_at_render() {
        // Owner decision (2026-12-17, xs-261 B7): no prompt upsampler runs inside a render;
        // enhancer slots stay on each builtin (`needs: "false"`) only for Calcifer's Enhance step.
        for (pkg, ep_name, slots) in [
            ("minimax-h3-image", "generate", &["expander"][..]),
            ("p-h3-image", "generate", &["expander"][..]),
            ("flux.3-klein", "generate", &["expander"][..]),
            ("flux.3-klein", "generate_turbo", &["expander"][..]),
            ("flux.3-klein", "image", &["expander"][..]),
            ("qwen-image-2", "generate", &["expander_t2i", "expander_i2i"][..]),
            ("qwen-image-2", "generate_turbo", &["expander_t2i", "expander_i2i"][..]),
            ("qwen-image-2", "image", &["expander_t2i", "expander_i2i"][..]),
        ] {
            let doc = api::builtins::find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}")).interface_value();
            assert_eq!(faults(&doc), Vec::<String>::new(), "{pkg} has needs rule faults");
            let entry = api::interface::entrypoint(&doc, ep_name).unwrap_or_else(|| panic!("{pkg} missing {ep_name}"));

            let ans = answers(entry, &json!({}));
            assert!(ans.unanswered.is_empty(), "{pkg}/{ep_name} unanswered: {:?}", ans.unanswered);
            for slot in slots {
                assert!(
                    ans.unneeded.contains(*slot),
                    "{pkg}/{ep_name} must never need `{slot}` at render time (needed={:?})",
                    ans.needed
                );
            }
        }
    }

    /// Cozy's functions without a model of their own that call another package's: each waits for just those its request calls (cl-1763).
    #[test]
    fn a_function_waits_for_the_models_of_those_it_calls() {
        let document = |package: &str| api::builtins::find(package).unwrap().interface_value();
        let (qwen4, qwen35, image) = (document("qwen4"), document("qwen3.5"), document("qwen-image-2"));
        let others: Vec<Other<'_>> = vec![("qwen4", &qwen4), ("qwen3.5", &qwen35), ("qwen-image-2", &image)];
        let waits = |package: &str, function: &str, request: Value| {
            let document = document(package);
            let answers = answers(api::interface::entrypoint(&document, function).unwrap(), &request);
            assert_eq!(answers.unanswered, vec![]);
            let wants = wants(&document, &others, function, &answers);
            (wants.needed.into_iter().map(|slot| slot.split(".models.").next().unwrap().to_owned()).collect::<Vec<_>>(), wants.either.len())
        };
        let enhance = |mode: Value| waits("prompt-enhancer", "enhance", mode);
        assert_eq!(enhance(json!({"prompt": "a boat"})), (vec!["qwen4/ask".to_owned()], 0));
        assert_eq!(enhance(json!({"prompt": "a boat", "mode": "qwen4"})), (vec!["qwen4/ask".to_owned()], 0));
        assert_eq!(enhance(json!({"prompt": "a boat", "mode": "official"})), (vec!["qwen3.5/ask".to_owned()], 0));
        // Its only call that has a model: what it may call is what it does.
        assert_eq!(waits("prompt-enhancer", "divide", json!({"prompt": "a boat", "segments": []})), (vec![], 1));
        let (mut sheets, either) = waits("character", "prepare", json!({"images": []}));
        sheets.sort();
        sheets.dedup();
        assert_eq!((sheets, either), (vec!["qwen-image-2/image".to_owned(), "qwen4/ask".to_owned()], 0));
    }

    #[test]
    fn no_builtin_declares_removed_face_identity_slots() {
        let targets: &[(&str, &[&str])] = &[
            ("flux.3-klein", &["generate", "generate_turbo", "image"]),
            ("minimax-h3", &["generate", "edit", "retake"]),
            ("minimax-h3-image", &["generate"]),
            ("p-h3-image", &["generate"]),
            ("qwen-image-2", &["generate", "generate_turbo", "image"]),
        ];
        let face_slots = ["face_detector", "face_embedder", "face_swapper"];
        for &(pkg, eps) in targets {
            let doc = api::builtins::find(pkg).unwrap_or_else(|| panic!("missing builtin {pkg}")).interface_value();
            assert_eq!(faults(&doc), Vec::<String>::new(), "{pkg} has needs rule faults");
            for &ep_name in eps {
                let entry = api::interface::entrypoint(&doc, ep_name).unwrap_or_else(|| panic!("{pkg} missing {ep_name}"));
                let models = api::interface::models(entry);
                for slot in face_slots {
                    let forbidden = format!("{ep_name}.models.{slot}");
                    assert!(
                        !models.iter().any(|m| m["path"] == forbidden),
                        "{pkg}/{ep_name} must not declare {forbidden}"
                    );
                }
            }
        }
    }

    #[test]
    fn all_builtin_interfaces_pass_needs_and_estimate_static_checks() {
        for builtin in api::builtins::all() {
            let doc = builtin.interface_value();
            let manifest = api::package_manifest::PackageManifest::from_value(&doc)
                .unwrap_or_else(|e| panic!("builtin `{}` failed PackageManifest parse: {e}", builtin.package));
            manifest
                .validate_static()
                .unwrap_or_else(|errs| panic!("builtin `{}` failed static manifest validation: {errs:?}", builtin.package));
            let rule_faults = faults(&doc);
            assert!(
                rule_faults.is_empty(),
                "builtin `{}` failed static `needs` rule check: {rule_faults:?}",
                builtin.package
            );
            let est_faults = estimate_faults(&doc);
            assert!(
                est_faults.is_empty(),
                "builtin `{}` failed static `estimate` check: {est_faults:?}",
                builtin.package
            );
            let when_faults = label_when_faults(&doc);
            assert!(
                when_faults.is_empty(),
                "builtin `{}` failed static prompt label `when` check: {when_faults:?}",
                builtin.package
            );
        }
    }

    #[test]
    fn prompt_reference_normalization_infers_missing_type_and_handles_shorthands() {
        let make_entry = |prompt_type: Value| {
            json!({
                "name": "generate",
                "request": {"fields": [{"name": "prompt", "type": prompt_type}]},
                "models": [{"path": "generate.models.vae_encoder", "needs": r#"request.prompt.references.exists(r, r.type == "image")"#}]
            })
        };
        let single_kind = make_entry(json!({"prompt": ["image"]}));
        let multi_kind = make_entry(json!({"prompt": ["image", "audio"]}));
        let eval = |entry: &Value, refs: Value| {
            answers(entry, &json!({"prompt": {"text": "edit <fox>", "references": refs}}))
        };

        // 1. Object ref omitting `type`, string shorthand, and map-form refs on a single-kind image prompt -> needed.
        for refs in [
            json!([{"key": "fox", "file": "sha256:abc"}]),
            json!(["sha256:abc"]),
            json!({"fox": {"file": "sha256:abc"}}),
            json!({"fox": "sha256:abc"}),
        ] {
            let ans = eval(&single_kind, refs);
            assert!(ans.unanswered.is_empty(), "unexpected unanswered: {:?}", ans.unanswered);
            assert!(ans.needed.contains("vae_encoder"));
        }

        // 2. Explicit `type: "audio"` is NEVER overwritten (single-kind or multi-kind) -> unneeded.
        for entry in [&single_kind, &multi_kind] {
            let ans = eval(entry, json!([{"key": "sfx", "type": "audio", "file": "sha256:aud"}]));
            assert!(ans.unanswered.is_empty(), "unexpected unanswered: {:?}", ans.unanswered);
            assert!(ans.unneeded.contains("vae_encoder") && !ans.needed.contains("vae_encoder"));
        }

        // 3. Explicit media key (`image`) on a multi-kind `["image", "audio"]` prompt infers `type: "image"`.
        let ans = eval(&multi_kind, json!([{"key": "fox", "image": "sha256:abc"}]));
        assert!(ans.unanswered.is_empty(), "unexpected unanswered: {:?}", ans.unanswered);
        assert!(ans.needed.contains("vae_encoder"));

        // 4. Multi-kind bare string shorthand & ambiguous multi-media-key object do not fabricate `type`.
        let multi_ty = Type::Prompt(PromptSpec::from_kinds(vec!["image".into(), "audio".into()]));
        assert_eq!(
            typed(&multi_ty, &json!({"text": "hi", "references": ["sha256:abc", {"image": "a", "audio": "b"}]})),
            json!({"text": "hi", "references": [{"file": "sha256:abc"}, {"image": "a", "audio": "b"}]})
        );

        // 5. Real `minimax-h3-image/generate` builtin evaluates object ref without `type` cleanly.
        let h3_img = api::builtins::find("minimax-h3-image").expect("minimax-h3-image builtin").interface_value();
        let ans = Admitted::of(&h3_img).answers(
            "generate",
            &json!({"prompt": {"text": "edit <fox>", "references": [{"key": "fox", "file": "sha256:abc"}]}}),
        );
        assert!(ans.unanswered.is_empty(), "minimax-h3-image unanswered: {:?}", ans.unanswered);
        assert!(ans.needed.contains("vae_encoder"));
    }
}
