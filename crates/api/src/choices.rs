//! A run's model choices as people write them, bound to a function's slots: `model.<slot>=` and
//! `--lora [slot=]ref[,strength]`, and the `models:` and `lora:` beside the request's fields in
//! `cozy run --input` and in a project's render blocks. The one binder for `cozy run` and Calcifer.
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    error::{Error, Kind},
    interface::{Callable, Field, Slot},
    machine::ModelChoice,
    model_ref::{self, ModelRef},
};

/// One model slot's choice: its reference as written, and the adapters applied to it in order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Choice {
    /// The root slot's parameter, or another callable's full slot path.
    pub slot: String,
    pub reference: Option<String>,
    pub adapters: Vec<Adapter>,
    /// In a LoRA slot, whose model is the LoRA: its strength, as [`Adapter::strength`].
    pub strength: Option<String>,
}

/// A LoRA. The machine applies each of its parts to the component of its slot's model, of those
/// the call runs, named like it or that its layers fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Adapter {
    pub reference: String,
    /// A canonical decimal; empty when none was given, which Calcifer fills with the LoRA's recommended
    /// strength, else 1, as it records the run.
    pub strength: String,
}

/// Model slots that a function had once, by its name: what was saved for one is left out and said, and no project stops rendering over it.
const GONE_SLOTS: &[(&str, &str)] = &[("edit", "head_swap")];

/// The choices for one function: its own slots and those of the calls it makes.
pub struct Choices<'a> {
    /// How refusals name it (`org/pkg/fn`).
    target: &'a str,
    callable: &'a str,
    own: &'a [Slot],
    calls: Vec<&'a Slot>,
    chosen: BTreeMap<String, Choice>,
    /// Unknown keys of `models` and `lora` entries, as people read their paths.
    pub dropped: Vec<String>,
    /// A slot chosen again: what the later choice replaced. The later one wins (a flag over its
    /// `--input` file).
    pub replaced: Vec<String>,
}

impl<'a> Choices<'a> {
    /// `callable`'s choices; `target` names it in refusals (empty: its name).
    pub fn new(target: &'a str, callable: &'a str, own: &'a [Slot], calls: Vec<&'a Slot>) -> Self {
        let target = if target.is_empty() { callable } else { target };
        Self { target, callable, own, calls, chosen: BTreeMap::new(), dropped: vec![], replaced: vec![] }
    }

    /// The slots chosen for, by name.
    pub fn slots_chosen(&self) -> impl Iterator<Item = &str> {
        self.chosen.keys().map(String::as_str)
    }

    pub fn into_choices(self) -> Vec<Choice> {
        self.chosen.into_values().collect()
    }

    /// Takes `models:` and `lora:` out of `document`, which holds the request's fields beside them.
    pub fn take(&mut self, document: &mut Map<String, Value>) -> Result<(), Error> {
        let keys: Vec<String> = document.keys().filter(|k| matches!(k.as_str(), "models" | "lora")).cloned().collect();
        for key in keys {
            match (key.as_str(), document.remove(&key).expect("a key just listed")) {
                ("models", models) => self.envelope(models)?,
                (_, Value::Array(list)) => self.overlays(None, &list, "lora")?,
                _ => {
                    return Err(usage("lora_malformed", "lora must be a list of {ref, strength}")
                        .remedy("lora: [{ref: org/lora, strength: 0.8}]"));
                }
            }
        }
        Ok(())
    }

    /// `{"<slot>": {"ref": "…", "lora": [{"ref": "…", "strength": 0.8}]}}`.
    fn envelope(&mut self, value: Value) -> Result<(), Error> {
        let malformed = || {
            usage("model_binding_invalid", "models must be an object keyed by model slot").remedy(
                r#"{"models": {"<slot>": {"ref": "org/model@release", "lora": [{"ref": "org/lora", "strength": 0.8}]}}}"#,
            )
        };
        let Value::Object(slots) = value else {
            return Err(malformed());
        };
        // A model slot takes one model (Paul, 11-12): two keys naming one slot (a parameter and its path) with two models are refused.
        let mut named: BTreeMap<String, (String, String)> = BTreeMap::new();
        for (slot, entry) in slots {
            let Value::Object(entry) = entry else {
                return Err(malformed());
            };
            if GONE_SLOTS.contains(&(self.callable, slot.as_str())) && self.own(&slot).is_none() {
                self.dropped.push(format!("models.{slot}"));
                continue;
            }
            if let Some(reference) = entry.get("ref").and_then(Value::as_str) {
                for path in self.slots(&slot)? {
                    if let Some((key, was)) = named.get(&path).filter(|(_, was)| was != reference) {
                        return Err(usage("model_slot_twice", format!("{path} was given two models, {was} ({key}) and {reference} ({slot}), but a model slot takes one."))
                            .remedy("Keep one: pick it in Models & LoRAs, or name the slot once."));
                    }
                    named.insert(path, (slot.clone(), reference.to_owned()));
                }
                self.choose(&slot, reference.to_owned())?;
            }
            match entry.get("lora") {
                None => {}
                Some(Value::Array(list)) => self.overlays(Some(&slot), list, &format!("models.{slot}.lora"))?,
                Some(_) => return Err(malformed()),
            }
            let unknown = entry.keys().filter(|k| !matches!(k.as_str(), "ref" | "lora"));
            self.dropped.extend(unknown.map(|k| format!("models.{slot}.{k}")));
        }
        Ok(())
    }

    /// `[{ref, strength}]` at `path`.
    fn overlays(&mut self, slot: Option<&str>, list: &[Value], path: &str) -> Result<(), Error> {
        for (i, entry) in list.iter().enumerate() {
            let at = format!("{path}[{i}]");
            let Value::Object(entry) = entry else {
                return Err(usage("lora_malformed", format!("{at} is not {{ref, strength}}")));
            };
            let reference = entry.get("ref").and_then(Value::as_str).unwrap_or_default();
            let strength = match entry.get("strength") {
                None | Some(Value::Null) => String::new(),
                Some(Value::Number(n)) => n.to_string(),
                Some(Value::String(s)) => s.clone(),
                Some(_) => return Err(usage("lora_strength_invalid", format!("{at}.strength is not a number"))),
            };
            let unknown = entry.keys().filter(|k| !matches!(k.as_str(), "ref" | "strength"));
            self.dropped.extend(unknown.map(|k| format!("{at}.{k}")));
            let given = if strength.is_empty() { String::new() } else { format!(",{strength}") };
            let written = match slot {
                Some(slot) => format!("{slot}={reference}{given}"),
                None => format!("{reference}{given}"),
            };
            self.lora(slot, reference, &strength, &written)?;
        }
        Ok(())
    }

    /// One LoRA on the slot named, else on the function's model ([`Self::lora_slots`]); `written`
    /// is how the person wrote it.
    pub fn lora(&mut self, slot: Option<&str>, reference: &str, strength: &str, written: &str) -> Result<(), Error> {
        let reference = reference.trim();
        if reference.is_empty() {
            return Err(usage("lora_malformed", format!("--lora {written} names no LoRA")));
        }
        let slots = match slot {
            Some(slot) if ident(slot) => self.slots(slot)?,
            Some(slot) => {
                return Err(usage("lora_malformed", format!("--lora {written}: {slot:?} is not a model slot")).remedy(
                    format!(
                        "--lora <org/lora>[,strength] adapts the function's model; <slot>=<org/lora> names one of: {}",
                        self.slot_names().join(", ")
                    ),
                ));
            }
            None => self.lora_slots(written)?,
        };
        let weight = if strength.trim().is_empty() { String::new() } else { model_ref::strength(strength)? };
        // A LoRA slot (a raw checkpoint of no layout, which the function hands to a call by its ref: Orbit's `lora`, cl-1281)
        // takes the LoRA as its model, as `models.<slot>.ref` does: Paul, every LoRA is overridable.
        if let [param] = slots.as_slice()
            && let Some(own) = self.own(param).filter(|slot| lora_slot(slot))
        {
            let (param, default) = (own.param.clone(), own.default.clone().unwrap_or_default());
            self.choose(&param, reference.to_owned())?;
            self.replaced.push(format!("--lora {written}: {reference} is the model of LoRA slot {param}, in place of {default}"));
            return self.at(vec![param], |choice| {
                choice.strength = Some(weight.clone());
                Ok(())
            });
        }
        let adapter = Adapter { reference: reference.to_owned(), strength: weight };
        self.at(slots, |choice| {
            choice.adapters.push(adapter.clone());
            Ok(())
        })
    }

    /// `model.<slot>=<reference>`.
    pub fn choose(&mut self, slot: &str, reference: String) -> Result<(), Error> {
        let slots = self.slots(slot)?;
        // One without a default holds any checkpoint: `quantize`'s source.
        let is_lora = matches!(slots.as_slice(), [one] if self.own(one).is_some_and(|slot| lora_slot(slot) && slot.default.is_some()));
        let mut replaced = vec![];
        self.at(slots, |choice| {
            choice.strength = is_lora.then(String::new);
            if let Some(was) = choice.reference.replace(reference.clone()).filter(|was| *was != reference) {
                replaced.push(format!("model slot {slot}: {reference} replaces {was}"));
            }
            Ok(())
        })?;
        self.replaced.append(&mut replaced);
        Ok(())
    }

    fn at(&mut self, slots: Vec<String>, mut f: impl FnMut(&mut Choice) -> Result<(), Error>) -> Result<(), Error> {
        for slot in slots {
            f(self.chosen.entry(slot.clone()).or_insert_with(|| Choice { slot, ..Choice::default() }))?;
        }
        Ok(())
    }

    fn own(&self, asked: &str) -> Option<&Slot> {
        self.own.iter().find(|s| s.param == asked || s.path == asked)
    }

    /// Where a LoRA naming no slot goes: [`lora_models`], alternatives a request chooses between each, else when those are one
    /// model. More than one is refused, naming each.
    fn lora_slots(&self, written: &str) -> Result<Vec<String>, Error> {
        let (candidates, alternatives) = lora_models(self.own, &self.calls);
        // A function that builds no model a LoRA applies to but declares one LoRA slot (Orbit's `lora`, which it hands to its
        // call by its ref, cl-1281): the LoRA takes that slot. Paul: every LoRA is overridable.
        let lora_slots: Vec<&Slot> = self.own.iter().filter(|slot| lora_slot(slot)).collect();
        if let [one] = lora_slots.as_slice()
            && candidates.iter().all(|(slot, _)| slot.contains(".models."))
        {
            return Ok(vec![one.param.clone()]);
        }
        if alternatives {
            return Ok(candidates.into_iter().map(|(slot, _)| slot).collect());
        }
        let mut models: Vec<(String, Vec<&str>)> = Vec::new();
        for (_, slot) in &candidates {
            match models.iter_mut().find(|(m, _)| *m == model_of(slot)) {
                Some((_, params)) if params.contains(&slot.param.as_str()) => {}
                Some((_, params)) => params.push(&slot.param),
                None => models.push((model_of(slot), vec![&slot.param])),
            }
        }
        let name = self.target;
        match models.len() {
            // Nothing it runs takes a LoRA, and two or more LoRA slots are a choice to name.
            0 => match lora_slots.as_slice() {
                [] => Err(usage("lora_slot_absent", format!("--lora {written}: {name} loads no model a LoRA applies to"))),
                many => {
                    let names: Vec<String> = many.iter().map(|slot| format!("--lora {}={written}", slot.param)).collect();
                    Err(usage(
                        "lora_slot_ambiguous",
                        format!("--lora {written}: {name} has {} LoRA slots; name one: {}", many.len(), names.join(" or ")),
                    )
                    .remedy(names.join("\n  ")))
                }
            },
            1 => Ok(candidates.into_iter().map(|(slot, _)| slot).collect()),
            n => {
                let each = |f: &dyn Fn(&str, &str) -> String| -> Vec<String> {
                    (models.iter()).flat_map(|(m, params)| params.iter().map(|p| f(p, m))).collect()
                };
                Err(usage(
                    "lora_slot_ambiguous",
                    format!(
                        "--lora {written}: {name} runs {n} models a LoRA could adapt: {}; name one: {}",
                        each(&|p, m| format!("{p} ({m})")).join(", "),
                        each(&|p, _| format!("--lora {p}={written}")).join(" or ")
                    ),
                )
                .remedy(each(&|p, _| format!("--lora {p}={written}")).join("\n  ")))
            }
        }
    }

    /// The short slot names a run may choose: its own, and those of the calls it makes.
    fn slot_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.own.iter().map(|s| s.param.as_str()).collect();
        for slot in &self.calls {
            if !names.contains(&slot.param.as_str()) {
                names.push(&slot.param);
            }
        }
        names
    }

    /// The slots `asked` names: a declared slot (its parameter or path), another callable's full
    /// slot path (`[org/pkg/]callable.models.param`), whose machine checks it, or a parameter the
    /// calls it makes declare (every one of them, which must load one model class).
    fn slots(&self, asked: &str) -> Result<Vec<String>, Error> {
        if let Some(slot) = self.own(asked) {
            return Ok(vec![slot.param.clone()]);
        }
        if child_slot(asked) && !asked.starts_with(&format!("{}.", self.callable)) {
            return Ok(vec![asked.to_owned()]);
        }
        let called: Vec<&Slot> = self.calls.iter().copied().filter(|s| s.param == asked).collect();
        if let Some(first) = called.first() {
            if let Some(other) = called.iter().find(|s| s.class != first.class) {
                return Err(usage(
                    "model_slot_ambiguous",
                    format!(
                        "{asked} names slots of different models in {}'s calls: {} ({}) and {} ({})",
                        self.callable, first.path, first.class, other.path, other.class
                    ),
                )
                .remedy("name one by its path, `<callable>.models.<parameter>`"));
            }
            return Ok(called.iter().map(|s| s.path.clone()).collect());
        }
        let mut declared: Vec<&str> = self.own.iter().map(|s| s.param.as_str()).collect();
        let through: BTreeSet<&str> = self.calls.iter().map(|s| s.param.as_str()).collect();
        declared.extend(through.iter().filter(|p| !declared.contains(p)).collect::<Vec<_>>());
        let remedy = match declared.is_empty() {
            true => format!("{} has no model slots.", self.callable),
            false => format!("Its slots are {}.", declared.join(", ")),
        };
        Err(usage("model_slot_unknown", format!("{} has no model slot {asked:?}.", self.callable)).remedy(remedy))
    }
}

/// Each slot's choice as the machine takes it, its adapters by the same reference grammar.
pub fn wire(models: &[Choice]) -> Result<Vec<ModelChoice>, Error> {
    models
        .iter()
        .map(|choice| {
            let mut out = match &choice.reference {
                Some(reference) => {
                    let (base, components) = model_ref::components(reference.trim());
                    let mut parsed = ModelRef::parse(base)?.choice(&choice.slot);
                    parsed.components = components;
                    parsed
                }
                None => ModelChoice { parameter: choice.slot.clone(), ..Default::default() },
            };
            out.strength.clone_from(&choice.strength);
            for adapter in &choice.adapters {
                out.adapters.push(ModelRef::parse(&adapter.reference)?.adapter(&adapter.strength));
            }
            Ok(out)
        })
        .collect()
}

fn ident(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// A LoRA slot: a raw checkpoint of no layout (a bare `Weights`, class `Model`), which its function hands to a call by its ref
/// (cl-1281). A `Weights[M]` of a model's layout is that model's checkpoint, not a LoRA.
fn lora_slot(slot: &Slot) -> bool {
    slot.weights && slot.class == "Model"
}

/// A model chosen for a slot that one value of a setting is for, as its rule says and no more: `request.edit == "vfx_edit"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlyFor {
    pub slot: String,
    pub setting: String,
    pub value: Value,
    /// What the setting is where nobody sets it.
    pub default: Option<Value>,
}

impl OnlyFor {
    /// Said where a call with `payload` doesn't use it.
    pub fn unused(&self, payload: &Map<String, Value>) -> Option<String> {
        let is = payload.get(&self.setting).filter(|is| !is.is_null()).or(self.default.as_ref())?;
        let shown = is.as_str().map_or_else(|| is.to_string(), str::to_owned);
        (*is != self.value).then(|| format!("What you chose for {} isn't used, as {} is {shown}.", self.slot, self.setting))
    }
}

/// Those of `chosen`, `callable`'s slots by name or path, that are for one value of a setting.
pub fn only_for<'a>(callable: &Callable, chosen: impl IntoIterator<Item = &'a str>) -> Vec<OnlyFor> {
    let of = |slot: &str| {
        let slot = callable.models.iter().find(|own| own.param == model_ref::slot_leaf(slot))?;
        let (setting, value) = slot.needs.as_deref()?.strip_prefix("request.")?.split_once(" == ")?;
        Some(OnlyFor { slot: slot.param.clone(), setting: setting.to_owned(), value: serde_json::from_str(value).ok()?, default: callable.field(setting)?.default.clone() })
    };
    chosen.into_iter().filter_map(of).collect()
}

/// The settings that a choice of models names by itself, of those that `set` leaves to a rewriter: who gives a LoRA for `vfx_edit` asks for
/// that kind of edit. Choices for different kinds name none.
pub fn named<'a>(callable: &Callable, chosen: impl IntoIterator<Item = &'a str>, set: &Map<String, Value>) -> Map<String, Value> {
    let set = crate::param_inference::collect_explicit_fields(set);
    let free = |name: &str| callable.field(name).is_some_and(Field::is_inferable) && !crate::param_inference::is_param_locked(callable, name, &set);
    let chosen = only_for(callable, chosen);
    let alone = |one: &OnlyFor| chosen.iter().all(|other| other.setting != one.setting || other.value == one.value);
    chosen.iter().filter(|one| free(&one.setting) && alone(one)).map(|one| (one.setting.clone(), one.value.clone())).collect()
}

/// Whether a slot holds a LoRA, by a word of its name (`turbo_lora`) or its class (`FunAccLoRA`; not `Flora`).
pub fn holds_lora(name: &str, class: &str) -> bool {
    let word = |text: &str| matches!(text.to_ascii_lowercase().as_str(), "lora" | "loras");
    name.split(['_', '-']).any(word) || word(class) || ["LoRA", "Lora"].iter().any(|said| class.contains(said))
}

/// A call's main model, the one a run's `--lane` names, of its constructed `slots` that hold no LoRA: (slot, marked `primary`, loads with every
/// call). It's the first marked one that always loads, or, when none is marked, the first that does. Of marked ones that all
/// load on demand (Klein's `full` and `model`) it's each, as a request loads only one.
pub fn main_slots<T>(slots: impl Iterator<Item = (T, bool, bool)>) -> Vec<T> {
    let mut slots: Vec<_> = slots.collect();
    let marked = slots.iter().any(|(_, primary, _)| *primary);
    slots.retain(|(_, primary, _)| *primary || !marked);
    if let Some(always) = slots.iter().position(|(.., always)| *always) {
        return vec![slots.swap_remove(always).0];
    }
    slots.into_iter().filter(|_| marked).map(|(slot, ..)| slot).collect()
}

/// [`main_slots`] as one: of several, the one named as a model usually is.
fn main_slot<'s>(slots: impl Iterator<Item = &'s Slot>) -> Option<&'s Slot> {
    let mains = main_slots(slots.filter(|s| !s.weights && !holds_lora(&s.param, &s.class)).map(|s| (s, s.primary == Some(true), !s.on_demand)));
    model_ref::find_primary_slot(&mains, |s| s.param.as_str()).or(mains.first()).copied()
}

/// Where a LoRA naming no slot goes (cl-1241), and whether those are alternatives a request chooses between. Of the slots that
/// take LoRAs (`Slot::loras`), the function's own, else its calls': those that load with every call; else, each loading on
/// demand (behind a `needs` rule: Klein's box's `full` and `model`), each of them, whichever the request loads taking it (the
/// coordinator, 11-18). Klein's text encoder, a constructed slot before its DiT, takes none. An interface written before
/// `loras` keeps its main models.
fn lora_models<'s>(own: &'s [Slot], calls: &[&'s Slot]) -> (Vec<(String, &'s Slot)>, bool) {
    if !own.iter().chain(calls.iter().copied()).any(|slot| slot.loras.is_some()) {
        return (main_models(own, calls), false);
    }
    let takes = |slot: &&Slot| !slot.weights && slot.loras.as_ref().is_some_and(|loras| !loras.is_empty());
    let mut named: Vec<(String, &'s Slot)> = own.iter().filter(takes).map(|slot| (slot.param.clone(), slot)).collect();
    if named.is_empty() {
        named = calls.iter().copied().filter(takes).map(|slot| (slot.path.clone(), slot)).collect();
    }
    let always: Vec<(String, &'s Slot)> = named.iter().filter(|(_, slot)| !slot.on_demand).cloned().collect();
    match always.is_empty() {
        true => {
            let alternatives = !named.is_empty();
            (named, alternatives)
        }
        false => (always, false),
    }
}

/// A function's main model, or each call's when it has none of its own. Each with what `Choices` names it by.
fn main_models<'s>(own: &'s [Slot], calls: &[&'s Slot]) -> Vec<(String, &'s Slot)> {
    if let Some(slot) = main_slot(own.iter()) {
        return vec![(slot.param.clone(), slot)];
    }
    let mut callees: Vec<&str> = calls.iter().map(|s| callee(&s.path)).collect();
    callees.dedup();
    (callees.into_iter())
        .filter_map(|c| main_slot(calls.iter().copied().filter(|s| callee(&s.path) == c)))
        .map(|s| (s.path.clone(), s))
        .collect()
}

/// One model: the same default `org/name`, else (no default) the same class.
fn model_of(slot: &Slot) -> String {
    match &slot.default {
        Some(default) => default.split('@').next().unwrap_or(default).to_ascii_lowercase(),
        None => slot.class.clone(),
    }
}

/// What a function runs when that's one model, by its main slot: what `models:` goes on. A LoRA naming no slot goes on
/// [`lora_models`].
pub(crate) fn main_model<'s>(own: &'s [Slot], calls: &[&'s Slot]) -> Option<&'s Slot> {
    let mains = main_models(own, calls);
    let (_, first) = mains.first()?;
    mains.iter().all(|(_, slot)| model_of(slot) == model_of(first) && slot.param == first.param).then_some(*first)
}

/// The callable a slot path (`<callable>.models.<param>`) belongs to.
fn callee(path: &str) -> &str {
    path.split(".models.").next().unwrap_or(path)
}

/// `[org/pkg/]callable.models.param`: another callable's slot, which its machine checks.
fn child_slot(asked: &str) -> bool {
    let tail = asked.rsplit('/').next().unwrap_or(asked);
    let mut parts = tail.split('.');
    matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some(callable), Some("models"), Some(param), None) if ident(callable) && ident(param)
    ) && asked.matches('/').count() != 1
}

fn usage(code: &str, message: impl Into<String>) -> Error {
    Error::new(Kind::Usage, code, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn wire_preserves_explicit_component_selector_on_model_choice() {
        let choices = vec![Choice {
            slot: "model".into(),
            reference: Some("prunaai/p-h3-image@0.2.1:prompt_upsampler".into()),
            ..Default::default()
        }];
        let wired = wire(&choices).expect("wire component-qualified model ref");
        assert_eq!(wired.len(), 1);
        assert_eq!(wired[0].parameter, "model");
        assert_eq!(wired[0].model, "prunaai/p-h3-image");
        assert_eq!(wired[0].release, "0.2.1");
        assert_eq!(wired[0].components, vec!["prompt_upsampler".to_owned()]);
    }

    /// The LoRA that a slot's model is, as H3's edits have one: what's asked last counts, with its strength.
    #[test]
    fn a_lora_slots_model_has_the_strength_it_was_given() {
        let slot = |param: &str, default: Option<&str>| -> Slot {
            serde_json::from_value(serde_json::json!({"path": format!("edit.models.{param}"), "param": param, "class": "Model", "weights": true, "default": default})).unwrap()
        };
        let own = [slot("vfx_edit", Some("author/vfx@1.0")), slot("source", None)];
        let wired = |asks: &[(&str, &str)]| {
            let mut choices = Choices::new("", "edit", &own, vec![]);
            for (flag, value) in asks {
                match *flag {
                    "lora" => choices.lora(Some("vfx_edit"), "author/other@2.0", value, "vfx_edit=author/other@2.0").unwrap(),
                    slot => choices.choose(slot, (*value).to_owned()).unwrap(),
                }
            }
            let [one] = <[ModelChoice; 1]>::try_from(wire(&choices.into_choices()).unwrap()).unwrap();
            assert!(one.adapters.is_empty());
            (one.model, one.strength)
        };
        for (given, strength) in [("0.7", "0.7"), ("0", "0"), ("", "")] {
            assert_eq!(wired(&[("lora", given)]), ("author/other".into(), Some(strength.into())));
        }
        assert_eq!(wired(&[("vfx_edit", "author/third@1.0")]), ("author/third".into(), Some(String::new())), "its card's");
        assert_eq!(wired(&[("lora", "0.7"), ("vfx_edit", "author/third@1.0")]), ("author/third".into(), Some(String::new())));
        assert_eq!(wired(&[("source", "author/any@1.0")]), ("author/any".into(), None), "any checkpoint");
        // What was saved for a slot that's gone goes unused, and is said; asked for now, it's refused.
        let mut choices = Choices::new("", "edit", &own, vec![]);
        let saved = serde_json::json!({"models": {"head_swap": {"ref": "author/head@1.0"}, "vfx_edit": {"ref": "author/vfx@2.0"}}});
        choices.take(&mut saved.as_object().unwrap().clone()).unwrap();
        assert_eq!((choices.dropped.clone(), choices.into_choices().len()), (vec!["models.head_swap".to_owned()], 1));
        assert_eq!(Choices::new("", "edit", &own, vec![]).choose("head_swap", "author/head@1.0".into()).unwrap_err().code, "model_slot_unknown");
        let mut choices = Choices::new("", "edit", &own, vec![]);
        choices.lora(Some("vfx_edit"), "author/other@2.0", "0.7", "vfx_edit=author/other@2.0,0.7").unwrap();
        assert!(!choices.replaced.concat().contains("strength"), "{:?}", choices.replaced);
    }

    /// A LoRA given for one kind of H3's edit names that kind, so nobody chooses another; and one that isn't used is said.
    #[test]
    fn a_choice_for_one_kind_of_edit_names_the_kind() {
        let interface = crate::builtins::find("minimax-h3").unwrap().interface();
        let edit = interface.callables.iter().find(|callable| callable.name == "edit").unwrap();
        let set = |set: Value| set.as_object().unwrap().clone();
        let named = |chosen: &[&'static str], fields: Value| Value::Object(super::named(edit, chosen.iter().copied(), &set(fields)));
        for kind in ["character_swap", "style_transfer", "vfx_edit", "motion_transfer"] {
            assert_eq!(named(&[kind], json!({"prompt": "Make it red."})), json!({"edit": kind}));
            assert!(super::only_for(edit, [kind])[0].unused(&set(json!({"edit": kind}))).is_none());
        }
        assert_eq!(named(&["edit.models.style_transfer", "base_model"], json!({"edit": null})), json!({"edit": "style_transfer"}), "a slot by its path, beside another");
        assert_eq!(named(&["style_transfer"], json!({"edit": "vfx_edit"})), json!({}), "what's set counts");
        assert_eq!(named(&["style_transfer", "vfx_edit"], json!({})), json!({}), "two kinds name none");
        assert_eq!(named(&["base_model", "turbo_lora"], json!({})), json!({}));
        let unused = |fields: Value| super::only_for(edit, ["style_transfer", "base_model"]).iter().filter_map(|choice| choice.unused(&set(fields.clone()))).collect::<Vec<_>>();
        assert_eq!(unused(json!({"edit": "character_swap"})), ["What you chose for style_transfer isn't used, as edit is character_swap."]);
        assert_eq!(unused(json!({})), ["What you chose for style_transfer isn't used, as edit is vfx_edit."], "its default");
    }
}
