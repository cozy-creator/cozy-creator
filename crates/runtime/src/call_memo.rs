//! The machine memo of memoized callables (`memoize=True`). A run of one, top-level or a
//! child call, is answered from the success this machine holds for its signer under the same
//! computation, and starts nothing; a success is held (`Objects::hold_memo`). A computation is
//! the callable's operation identity (`operation`), the environment it runs in, the commit of Cozy
//! that runs it (a built-in's code, a `.wasm` package's runtime), its request as given (files by
//! content), its attention pin and lane and the models it runs with. Its condition (`memo_requires`, its optional `Seed` fields as its
//! Runtime describes them) names the parameters a request must give for it to be memoizable at all.
use crate::{stored::ModelChoice, catalog::Generation, gpu_service::Plan, journal::InputFile};
use serde_json::{json, Value};
use tensorfs::sha256;

pub(crate) enum Memo {
    /// Not memoizable: not declared so, or nothing identifies its code or environment.
    Off,
    /// Memoizable, but the request does not meet its author's condition: why.
    Unmet(String),
    /// Its computation (`sha256:<hex>`), and what keyed its code.
    Key(String, Basis),
}

/// What keys a memoized function's code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Basis {
    /// Its package's whole source.
    Package,
}

impl Basis {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Basis::Package => "package",
        }
    }
}

/// The memo of a call of `invocable` (its declaration) in App `application` of `generation`.
pub(crate) fn of(
    generation: &Generation,
    application: &str,
    invocable: &Value,
    request: &Value,
    files: &[InputFile],
    (attention, lane): (&str, &str),
    models: Value,
) -> Memo {
    if invocable["memoize"].as_bool() != Some(true) {
        return Memo::Off;
    }
    let missing: Vec<_> = invocable["memo_requires"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|name| request.get(*name).is_none_or(Value::is_null))
        .collect();
    if !missing.is_empty() {
        return Memo::Unmet(format!("{} not given", missing.join(", ")));
    }
    let Some((operation, basis)) = operation(generation, application, invocable) else {
        return Memo::Off;
    };
    if generation.environment.is_empty() {
        return Memo::Off;
    }
    let mut files: Vec<_> = files.iter().map(|f| json!([f.input_id, f.digest, f.media_type])).collect();
    files.sort_by_key(|file| file.to_string());
    let mut computation = json!({"operation": operation, "environment": generation.environment, "cozy": api::version(),
        "request": checkpoints(request), "files": files, "attention": attention, "models": models});
    // A lane asked is part of what ran, whatever the Hub would pick.
    if !lane.is_empty() {
        computation["lane"] = lane.into();
    }
    Memo::Key(format!("sha256:{}", sha256::hex_digest(&crate::boundary_json::exact(&computation))), basis)
}

/// The request with each model artifact it carries as its checkpoint's header: the run that
/// produced a checkpoint is provenance, never part of a consumer's computation.
fn checkpoints(value: &Value) -> Value {
    const ARTIFACT: [&str; 4] = ["checkpoint", "output_slot", "producer_request_id", "transaction"];
    match value {
        Value::Object(fields) if fields.len() == ARTIFACT.len() && ARTIFACT.iter().all(|k| fields.contains_key(*k)) => {
            json!({"checkpoint": fields["checkpoint"]})
        }
        Value::Object(fields) => Value::Object(fields.iter().map(|(k, v)| (k.clone(), checkpoints(v))).collect()),
        Value::Array(items) => Value::Array(items.iter().map(checkpoints).collect()),
        other => other.clone(),
    }
}

/// The models a call runs with: each slot's checkpoints and adapters once resolved (its raw
/// sources too) with the parts it reads of them, else the choices it carries.
pub(crate) fn models(plan: Option<&Plan>, choices: &[ModelChoice]) -> Value {
    match plan {
        Some(plan) => plan
            .slots
            .iter()
            .map(|slot| json!({"slot": slot.binding.model_binding_path,
                "snapshot": slot.binding.snapshot, "components": slot.binding.components}))
            .chain(plan.sources.iter().map(|source| {
                let mut read = json!({"source": source.parameter, "manifest": source.manifest, "components": source.components});
                if let Some(strength) = source.strength {
                    read["strength"] = strength.into();
                }
                read
            }))
            .collect(),
        None => {
            let mut chosen: Vec<_> = choices
                .iter()
                .map(|choice| sha256::hex_digest(&crate::stored::encode(choice)))
                .collect();
            chosen.sort();
            json!(chosen)
        }
    }
}

/// A memoized function's operation identity, the same on every machine, with the module and the
/// export: keyed by the package's source digest. A package without one memoizes nothing.
pub(crate) fn operation(generation: &Generation, application: &str, invocable: &Value) -> Option<(String, Basis)> {
    if !(application.is_empty() || application == generation.application) {
        return None;
    }
    let (module, export) = (invocable["module"].as_str()?, invocable["export"].as_str()?);
    let base = &generation.source_digest;
    let operation = format!("sha256:{}", sha256::hex_digest(format!("{base}\0{module}\0{export}").as_bytes()));
    (!base.is_empty()).then_some((operation, Basis::Package))
}
