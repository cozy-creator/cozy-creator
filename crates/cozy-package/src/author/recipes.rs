//! Validate declarations before publication. Runtime and TensorFS still decide whether the
//! hardware, encoder and source checkpoint support the selected conversion.

use std::collections::BTreeSet;

use api::interface::{Callable, Interface, RECIPES, Recipe, Type};
use api::model_ref;
use serde::Deserialize;
use serde_json::Value;

// Check the structure of the wire plan without installing an encoder or executing hooks.
// Reject misspelled filters: an omitted inclusion/exclusion can broaden a conversion.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    kind: String,
    #[serde(default)]
    encoding: String,
    #[serde(default)]
    components: Vec<String>,
    #[serde(default)]
    include: Vec<String>,
    #[serde(default)]
    exclude: Vec<String>,
    #[serde(default)]
    encodings: Vec<Override>,
    output_precision: Option<String>,
    hook: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Override {
    pattern: String,
    encoding: String,
}

fn nonblank(field: &str, value: &str) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!("{field} cannot be empty"));
    }
    Ok(())
}

fn validate_plan(raw: &Value) -> Result<(), String> {
    let plan = Plan::deserialize(raw).map_err(|e| format!("invalid plan: {e}"))?;
    match plan.kind.as_str() {
        "quantization" => nonblank("plan.encoding", &plan.encoding)?,
        "selection" if plan.include.is_empty() => {
            return Err("selection requires plan.include".into());
        }
        "selection" => {}
        "derivation" => nonblank("plan.hook", plan.hook.as_deref().unwrap_or_default())?,
        other => return Err(format!("unknown plan.kind {other:?}")),
    }
    for name in &plan.components {
        nonblank("plan.components entry", name)?;
    }
    for pattern in plan.include.iter().chain(&plan.exclude) {
        nonblank("plan include/exclude pattern", pattern)?;
    }
    for rule in plan.encodings {
        nonblank("plan.encodings pattern", &rule.pattern)?;
        nonblank("plan.encodings encoding", &rule.encoding)?;
    }
    if let Some(precision) = plan.output_precision {
        nonblank("plan.output_precision", &precision)?;
    }
    Ok(())
}

fn validate_recipe(
    raw: &Value,
    callable: &Callable,
    selections: &mut BTreeSet<(String, String)>,
) -> Result<(), String> {
    let entry = Recipe::deserialize(raw).map_err(|e| format!("invalid recipe: {e}"))?;
    // The reader is intentionally tolerant of old manifests. A new authoring error
    // must not lose a calibration hook or relax component matching.
    for key in raw.as_object().ok_or("recipe must be a table")?.keys() {
        if !matches!(
            key.as_str(),
            "name" | "lane" | "module" | "export" | "fingerprint" | "calibrate" | "model" | "plan"
        ) {
            return Err(format!("unknown recipe field {key:?}"));
        }
    }
    for key in raw["model"]
        .as_object()
        .ok_or("model must be a table")?
        .keys()
    {
        if !matches!(key.as_str(), "class" | "component_use") {
            return Err(format!("unknown model field {key:?}"));
        }
    }
    let name = raw["name"].as_str().ok_or("missing string name")?;
    model_ref::label("recipe name", name).map_err(|e| e.into_message())?;
    model_ref::lane(&entry.lane)?;
    if !callable
        .weights_outputs
        .iter()
        .any(|o| o.output_id == entry.lane)
    {
        return Err(format!(
            "lane {:?} has no matching quantize.weights_outputs entry",
            entry.lane
        ));
    }
    // FLUX.2 supplies multiple named recipes for the same output lane.
    if !selections.insert((entry.lane.clone(), name.to_owned())) {
        return Err(format!(
            "duplicate recipe {name:?} for lane {:?}",
            entry.lane
        ));
    }
    nonblank("model.class", &entry.model.class)?;
    for (method, components) in &entry.model.component_use {
        nonblank("model.component_use method", method)?;
        for component in components {
            nonblank("model.component_use entry", component)?;
        }
    }
    for field in ["module", "export", "calibrate"] {
        if let Some(value) = raw.get(field) {
            nonblank(
                field,
                value
                    .as_str()
                    .ok_or_else(|| format!("{field} must be a string"))?,
            )?;
        }
    }
    if raw.get("calibrate").is_some()
        && !callable
            .models
            .iter()
            .any(|s| !s.weights && s.class == entry.model.class)
    {
        return Err(format!(
            "missing calibration slot for model.class {:?}",
            entry.model.class
        ));
    }
    if let Some(value) = raw.get("fingerprint") {
        let digest = value.as_str().ok_or("fingerprint must be a string")?;
        if !digest.is_empty() {
            digest
                .parse::<api::ids::Digest>()
                .map_err(|e| format!("invalid fingerprint: {e}"))?;
        }
    }
    validate_plan(&raw["plan"])
}

pub(super) fn validate(doc: &Value) -> Result<(), String> {
    let Some(recipes) = doc.get("recipes").and_then(Value::as_array) else {
        return Ok(());
    };
    let interface = Interface::parse(doc)?;
    let callable = interface
        .callables
        .iter()
        .find(|c| c.name == RECIPES)
        .ok_or("recipes require a valid quantize function")?;
    // Calcifer binds the first positional argument as the raw checkpoint.
    if !callable
        .models
        .first()
        .is_some_and(|s| s.weights && s.param == "source" && !s.class.trim().is_empty())
    {
        return Err("quantize requires a source weights slot as its first model".into());
    }
    for field in ["lane", "package", "release", "recipe"] {
        if !matches!(callable.field(field).map(|f| &f.ty), Some(Type::Str)) {
            return Err(format!("quantize requires a string field {field:?}"));
        }
    }
    let mut outputs = BTreeSet::new();
    for output in &callable.weights_outputs {
        model_ref::lane(&output.output_id)?;
        if !outputs.insert(&output.output_id) {
            return Err(format!("duplicate quantize output {:?}", output.output_id));
        }
    }
    let mut selections = BTreeSet::new();
    for (index, recipe) in recipes.iter().enumerate() {
        validate_recipe(recipe, callable, &mut selections)
            .map_err(|e| format!("recipes[{index}]: {e}"))?;
    }
    Ok(())
}
