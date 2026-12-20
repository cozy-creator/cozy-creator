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

fn mismatch(ep: &str) -> ModelError {
    ModelError::InvalidInput(format!("mismatched prepared request type for `{ep}`"))
}

/// Validate an optional image-to-image strength before applying the endpoint default.
pub fn denoise_strength(value: Option<f64>) -> Result<Option<f64>> {
    if let Some(d) = value && (!d.is_finite() || d <= 0.0 || d > 1.0) {
        return Err(ModelError::InvalidInput(format!(
            "`denoise` ({d}) must be finite and in (0.0, 1.0]"
        )));
    }
    Ok(value)
}

pub fn bounded_steps(value: Option<i64>, default: usize, max: i64) -> Result<usize> {
    match value {
        Some(s) if !(1..=max).contains(&s) => Err(ModelError::InvalidInput(format!(
            "`steps` ({s}) must be in 1..={max}"
        ))),
        Some(s) => Ok(s as usize),
        None => Ok(default),
    }
}

pub fn image_guidance(value: Option<f64>, default: f32) -> Result<f32> {
    match value {
        Some(g) if !g.is_finite() || !(0.0..=50.0).contains(&g) => Err(ModelError::InvalidInput(
            format!("`guidance` ({g}) must be finite and in 0.0..=50.0"),
        )),
        Some(g) => Ok(g as f32),
        None => Ok(default),
    }
}

pub fn parse_aspect_or_square(aspect_ratio: Option<&cozy_plugin_spec::AspectRatio>) -> (u32, u32) {
    let Some(ar) = aspect_ratio else {
        return (1, 1);
    };
    let Ok((aw, ah)) = strassen_media::aspect::parse_aspect_pair(ar.as_str()) else {
        return (1, 1);
    };
    let scale = 1000.0;
    let w = (aw * scale).round().max(1.0) as u32;
    let h = (ah * scale).round().max(1.0) as u32;
    (w, h)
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
    fn explicit_sampling_values_keep_the_model_bounds_and_defaults() {
        assert_eq!(denoise_strength(None).unwrap(), None);
        assert_eq!(denoise_strength(Some(1.0)).unwrap(), Some(1.0));
        assert!(denoise_strength(Some(0.0)).is_err());
        assert_eq!(bounded_steps(None, 16, 50).unwrap(), 16);
        assert_eq!(bounded_steps(Some(50), 16, 50).unwrap(), 50);
        assert!(bounded_steps(Some(51), 16, 50).is_err());
        assert_eq!(image_guidance(Some(0.0), 3.5).unwrap(), 0.0);
        assert!(image_guidance(Some(f64::NAN), 3.5).is_err());
    }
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
