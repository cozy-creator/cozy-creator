//! Shared wire preparation and checked access to model-specific requests.
use cozy_plugin_spec::{ModelInputs, ModelSpec};
use serde_json::Value;

use crate::{ModelError, ModelPlugin, PreparedInvocation, Result};

pub fn check_retired_fields(spec: &ModelSpec, entrypoint: &str, payload: &Value) -> Result<()> {
    if let Some(fields) = payload.as_object() {
        for key in fields.keys() {
            spec.check_retired_field(Some(entrypoint), key)?;
        }
    }
    Ok(())
}

/// Canonicalize reference maps before typed parsing erases the distinction
/// between ordered lists and unordered maps. Array order is author-provided.
pub fn normalize_reference_maps(payload: &mut Value) {
    for key in ["prompt", "instructions"] {
        if let Some(refs) = payload.get_mut(key).and_then(|p| p.get_mut("references"))
            && let Some(map) = refs.as_object_mut()
        {
            map.sort_keys();
        }
    }
    if let Some(Value::Object(map)) = payload.get_mut("references") {
        map.sort_keys();
    }
}

/// Extension methods shared by single- and multi-entrypoint plugins. The caller
/// resolves aliases first, so retired fields use the canonical entrypoint.
pub trait NormalizedModelPlugin: ModelPlugin {
    fn normalize_request(&self, entrypoint: &str, mut payload: Value) -> Result<Value> {
        check_retired_fields(self.spec(), entrypoint, &payload)?;
        if payload.is_null() {
            payload = Value::Object(Default::default());
        }
        normalize_reference_maps(&mut payload);
        Ok(payload)
    }

    fn parse_inputs<I: ModelInputs>(&self, payload: Value) -> Result<I> {
        let payload = self.normalize_request(I::ENTRYPOINT, payload)?;
        Ok(I::from_wire_value(payload)?)
    }
}

impl<P: ModelPlugin + ?Sized> NormalizedModelPlugin for P {}

impl PreparedInvocation {
    pub fn new(entrypoint: impl Into<String>, request: impl Send + 'static) -> Self {
        Self {
            entrypoint: entrypoint.into(),
            request: Box::new(request),
            features: Default::default(),
            geometry: None,
            adjustments: Vec::new(),
            text_pre_encode: None,
            turbo: false,
            variant_override: None,
            lora_activations: Default::default(),
            session_key_tags: Default::default(),
        }
    }

    pub fn request_mut<T: 'static>(&mut self) -> Result<&mut T> {
        self.request
            .downcast_mut::<T>()
            .ok_or_else(|| mismatch(&self.entrypoint))
    }

    pub fn into_request<T: 'static>(self) -> Result<T> {
        self.request
            .downcast::<T>()
            .map(|r| *r)
            .map_err(|_| mismatch(&self.entrypoint))
    }
}

pub fn positive_steps(steps: Option<i64>, default: usize) -> Result<usize> {
    match steps {
        None => Ok(default),
        Some(s) if s > 0 => Ok(s as usize),
        Some(s) => Err(ModelError::InvalidInput(format!("`steps` must be >= 1, got {s}"))),
    }
}

fn mismatch(ep: &str) -> ModelError {
    ModelError::InvalidInput(format!("mismatched prepared request type for `{ep}`"))
}

/// Extract an optional runtime-only argument before parsing the catalog type.
/// Match ModelInputs alias handling, including null and duplicate keys.
pub fn take_wire_field<T: serde::de::DeserializeOwned>(
    payload: &mut Value,
    entrypoint: &'static str,
    field: &'static str,
    aliases: &[&'static str],
) -> Result<Option<T>> {
    let Some(map) = payload.as_object_mut() else {
        return Ok(None);
    };
    let raw = cozy_plugin_spec::__private::take_field_or_alias(entrypoint, map, field, aliases)?;
    raw.filter(|v| !v.is_null())
        .map(|v| cozy_plugin_spec::__private::deserialize_field(field, v))
        .transpose()
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn duplicate_runtime_alias_refused() {
        let take =
            |payload: &mut Value| take_wire_field::<u32>(payload, "generate", "steps", &["count"]);
        let mut raw = json!({"count":8,"seed":42});
        assert_eq!(take(&mut raw).unwrap(), Some(8));
        assert_eq!(raw, json!({"seed":42}));
        assert!(take(&mut json!({"steps":8,"count":8})).is_err());
        assert!(take(&mut json!({"steps":"bad"})).is_err());
        assert_eq!(take(&mut json!({"steps":null})).unwrap(), None);
    }
}
