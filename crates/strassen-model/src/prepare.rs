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
    if let Some(refs) = payload.get_mut("prompt").and_then(|p| p.get_mut("references"))
        && let Some(map) = refs.as_object_mut()
    {
        map.sort_keys();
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

/// Image properties shared by the admission request and its feature map.
/// Model-specific axes can be appended to the prepared features.
pub struct ImagePreparation<'a> {
    pub geometry: strassen::DenoiseGeometry,
    pub aspect_ratio: Option<&'a str>,
    pub steps: usize,
    pub seed: u64,
    pub count: u32,
    pub turbo: bool,
    pub references: usize,
    pub format: cozy_plugin_spec::ImageFormat,
}

impl ImagePreparation<'_> {
    pub fn prepare(
        self,
        meta: &crate::PrepareMeta,
        entrypoint: &str,
        request: impl Send + 'static,
    ) -> PreparedInvocation {
        let mut prepared = PreparedInvocation::new(entrypoint, request);
        prepared.turbo = self.turbo;
        prepared.set_image_geometry(self.geometry);
        let features = &mut prepared.features;
        features.insert("steps".into(), self.steps.into());
        features.insert("seed".into(), self.seed.into());
        features.insert("num_images".into(), self.count.into());
        features.insert("turbo".into(), self.turbo.into());
        features.insert("block_count".into(), meta.block_count.into());
        features.insert("reference_count".into(), self.references.into());
        features.insert("output_format".into(), self.format.as_str().into());
        if let Some(ratio) = self.aspect_ratio {
            features.insert("aspect_ratio".into(), ratio.into());
        }
        if let Some(mode) = &meta.residency_mode {
            features.insert("residency_mode".into(), mode.clone());
        }
        prepared
    }
}

impl PreparedInvocation {
    /// Staging can reveal a new aspect ratio. Keep both consumers in sync.
    pub fn set_image_geometry(&mut self, geometry: strassen::DenoiseGeometry) {
        self.features.insert("width".into(), geometry.width.into());
        self.features.insert("height".into(), geometry.height.into());
        self.geometry = Some(geometry);
    }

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

/// Canonicalize plain-text entrypoints that accept a structured Calcifer prompt.
/// Do not call on multimodal prompt inputs, where references must be retained.
pub fn normalize_text_fields(payload: &mut Value, label: &str) -> Result<()> {
    if payload.is_null() {
        *payload = Value::Object(Default::default());
    }
    let obj = payload.as_object_mut().ok_or_else(|| {
        ModelError::InvalidInput(format!("{label} request payload must be a JSON object"))
    })?;
    for field in ["prompt", "negative_prompt"] {
        let Some(value) = obj.get_mut(field) else {
            continue;
        };
        let text = match value {
            Value::String(_) => continue,
            Value::Null => String::new(),
            Value::Object(map) => match map.remove("text") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s,
                _ => {
                    return Err(ModelError::InvalidInput(format!(
                        "{field}.text must be a string"
                    )));
                }
            },
            other => {
                return Err(ModelError::InvalidInput(format!(
                    "{field} must be a string or structured prompt object, got {other}"
                )));
            }
        };
        *value = Value::String(text);
    }
    if obj
        .get("aspect_ratio")
        .and_then(Value::as_str)
        .is_some_and(|s| s.trim().is_empty())
    {
        obj.insert("aspect_ratio".into(), Value::Null);
    }
    Ok(())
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
    fn structured_text_preserves_explicit_settings() {
        let mut request = json!({"prompt":{"text":"clouds"},"negative_prompt":null,"duration":0,"aspect_ratio":" "});
        normalize_text_fields(&mut request, "video").unwrap();
        assert_eq!(
            request,
            json!({"prompt":"clouds","negative_prompt":"","duration":0,"aspect_ratio":null})
        );
        assert!(normalize_text_fields(&mut json!({"prompt":{"text":false}}), "video").is_err());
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
