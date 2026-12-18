//! `cozytensors/1` component manifest inspection ([`ComponentInspector`]) and unified quantization
//! policy lane parsing ([`parse_quant_policy`]).

use std::collections::HashMap;

use serde_json::Value;
use strassen::adapter::QuantPolicy;
use tensorfs::format::Component;

use crate::{Error, Result};

/// Indexed view over a `tensorfs::format::Component`'s parsed JSON config and tensor shapes.
///
/// Replaces duplicated per-model JSON parsing, indexed block counting (`blocks.<i/>.*`), and
/// shape-lookup loops across `from_component` implementations.
#[derive(Debug, Clone)]
pub struct ComponentInspector<'a> {
    component: &'a Component,
    config_json: Value,
    shapes: HashMap<&'a str, &'a [u64]>,
    is_composed: bool,
}

impl<'a> ComponentInspector<'a> {
    /// Build an inspector over `component`, parsing its config JSON once and indexing all tensor
    /// shapes by key.
    pub fn new(component: &'a Component) -> Self {
        let config_json: Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| Value::Object(Default::default()));
        let mut shapes = HashMap::with_capacity(component.tensors.len());
        for t in &component.tensors {
            shapes.entry(t.key.as_str()).or_insert(t.shape.as_slice());
        }
        let is_composed = component
            .assets
            .contains_key(strassen::internal::weights::COMPOSED_ADAPTER_GRAPH_ASSET);
        Self {
            component,
            config_json,
            shapes,
            is_composed,
        }
    }

    /// Borrow the underlying `tensorfs::format::Component`.
    #[inline]
    pub fn component(&self) -> &'a Component {
        self.component
    }

    /// Borrow the parsed component configuration JSON object.
    #[inline]
    pub fn config_json(&self) -> &Value {
        &self.config_json
    }

    /// Read a non-negative integer config field as `usize`.
    #[inline]
    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.config_json
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
    }

    /// Read a non-negative integer config field as `u64`.
    #[inline]
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.config_json.get(key).and_then(Value::as_u64)
    }

    /// Read a numeric config field as `f64`.
    #[inline]
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.config_json.get(key).and_then(Value::as_f64)
    }

    /// Read a boolean config field.
    #[inline]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.config_json.get(key).and_then(Value::as_bool)
    }

    /// Read a string config field.
    #[inline]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.config_json.get(key).and_then(Value::as_str)
    }

    /// Read a JSON numeric array config field as `Vec<f32>`.
    pub fn get_f32_vec(&self, key: &str) -> Option<Vec<f32>> {
        let arr = self.config_json.get(key)?.as_array()?;
        arr.iter()
            .map(|v| v.as_f64().map(|x| x as f32))
            .collect::<Option<Vec<f32>>>()
    }

    /// Count indexed modules under `prefix` (e.g. `"transformer_blocks."` or `"layers."`),
    /// returning `Some(max_index + 1)` if at least one tensor key matches `<prefix><usize>[.*]`,
    /// or `None` if no matching keys exist.
    pub fn count_indexed_prefix(&self, prefix: &str) -> Option<usize> {
        let mut max_idx: Option<usize> = None;
        for t in &self.component.tensors {
            if let Some(rest) = t.key.strip_prefix(prefix)
                && let Some(idx_str) = rest.split('.').next()
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_idx = Some(max_idx.map_or(idx, |m| m.max(idx)));
            }
        }
        max_idx.and_then(|m| m.checked_add(1))
    }

    /// Look up the raw shape slice of tensor `key`, falling back to
    /// `<path>.base_layer.{weight,bias}` on Cozy composed adapter views (`model_adapters.json`).
    #[inline]
    pub fn tensor_shape(&self, key: &str) -> Option<&'a [u64]> {
        if let Some(&shape) = self.shapes.get(key) {
            return Some(shape);
        }
        if self.is_composed
            && let Some(alias) = strassen::internal::weights::base_layer_alias_key(key)
        {
            return self.shapes.get(alias.as_str()).copied();
        }
        None
    }

    /// Look up a 1D tensor's length as `usize`.
    #[inline]
    pub fn shape_1d(&self, key: &str) -> Option<usize> {
        match self.tensor_shape(key)? {
            &[d0] => usize::try_from(d0).ok(),
            _ => None,
        }
    }

    /// Look up a 2D tensor's `(rows, cols)` shape as `(usize, usize)`.
    #[inline]
    pub fn shape_2d(&self, key: &str) -> Option<(usize, usize)> {
        match self.tensor_shape(key)? {
            &[d0, d1] => Some((usize::try_from(d0).ok()?, usize::try_from(d1).ok()?)),
            _ => None,
        }
    }

    /// Return `true` if `key` is present in the component's tensor inventory (including
    /// `<path>.base_layer.{weight,bias}` aliases on composed adapter views).
    #[inline]
    pub fn has_tensor(&self, key: &str) -> bool {
        self.tensor_shape(key).is_some()
    }

    /// Return `true` if any tensor key in the component starts with `prefix`.
    pub fn has_prefix(&self, prefix: &str) -> bool {
        self.component
            .tensors
            .iter()
            .any(|t| t.key.starts_with(prefix))
    }
}

/// Parse a CLI/config quantization lane string into a [`QuantPolicy`].
///
/// Accepts:
/// - `"auto"`
/// - `"bf16"` | `"bfloat16"`
/// - `"fp8"` | `"fp8.rowwise"` | `"fp8_rowwise"`
/// - `"int8"` | `"int8.convrot"` | `"int8_convrot"`
/// - `"w4a8"` | `"w4a8.convrot"` | `"w4a8_convrot"`
/// - `"nvfp4"` | `"svdq"` | `"svdq-nvfp4"` | `"svdq.nvfp4"` | `"svdq_nvfp4"`
pub fn parse_quant_policy(raw: &str) -> Result<QuantPolicy> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(QuantPolicy::auto()),
        "bf16" | "bfloat16" => Ok(QuantPolicy::force_bf16()),
        "fp8" | "fp8.rowwise" | "fp8_rowwise" => Ok(QuantPolicy::force_fp8()),
        "int8" | "int8.convrot" | "int8_convrot" => Ok(QuantPolicy::force_int8()),
        "w4a8" | "w4a8.convrot" | "w4a8_convrot" => Ok(QuantPolicy::force_w4a8()),
        "nvfp4" | "svdq" | "svdq-nvfp4" | "svdq.nvfp4" | "svdq_nvfp4" => {
            Ok(QuantPolicy::force_svdq())
        }
        other => Err(Error::Config(format!(
            "unknown quantization lane {other:?}; expected one of auto, bf16, fp8, int8, w4a8, nvfp4"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;
    use tensorfs::format::{Body, ClassRef, Dtype as TfsDtype, Location, Tensor as TfsTensor};

    use super::*;

    fn sample_component() -> Component {
        let mut config = serde_json::Map::new();
        config.insert("dim".into(), json!(3072));
        config.insert("eps".into(), json!(1e-6));
        config.insert("flow_map".into(), json!(true));
        config.insert("model_id".into(), json!("demo"));
        config.insert("scales".into(), json!([1.0, 2.5, 4.0]));
        Component {
            name: "transformer".into(),
            class: ClassRef {
                name: "DemoTransformer".into(),
                library: "demo".into(),
                version: "0.1.0".into(),
            },
            config,
            tensors: vec![
                TfsTensor {
                    key: "img_in.weight".into(),
                    dtype: TfsDtype::BF16,
                    shape: vec![3072, 64],
                    body: Body::Data(Location::default()),
                },
                TfsTensor {
                    key: "blocks.0.norm.weight".into(),
                    dtype: TfsDtype::BF16,
                    shape: vec![128],
                    body: Body::Data(Location::default()),
                },
                TfsTensor {
                    key: "blocks.7.norm.weight".into(),
                    dtype: TfsDtype::BF16,
                    shape: vec![128],
                    body: Body::Data(Location::default()),
                },
                TfsTensor {
                    key: "target_timestep_embedder.linear_1.weight".into(),
                    dtype: TfsDtype::BF16,
                    shape: vec![3072, 256],
                    body: Body::Data(Location::default()),
                },
            ],
            assets: BTreeMap::new(),
            config_file: None,
        }
    }

    #[test]
    fn component_inspector_reads_config_shapes_and_indexed_prefixes() {
        let comp = sample_component();
        let insp = ComponentInspector::new(&comp);

        assert_eq!(insp.get_usize("dim"), Some(3072));
        assert_eq!(insp.get_u64("dim"), Some(3072));
        assert_eq!(insp.get_f64("eps"), Some(1e-6));
        assert_eq!(insp.get_bool("flow_map"), Some(true));
        assert_eq!(insp.get_str("model_id"), Some("demo"));
        assert_eq!(insp.get_f32_vec("scales"), Some(vec![1.0, 2.5, 4.0]));
        assert_eq!(insp.get_usize("missing"), None);

        assert_eq!(insp.count_indexed_prefix("blocks."), Some(8));
        assert_eq!(insp.count_indexed_prefix("missing."), None);
        assert_eq!(insp.shape_1d("blocks.0.norm.weight"), Some(128));
        assert_eq!(insp.shape_1d("img_in.weight"), None);
        assert_eq!(insp.shape_2d("img_in.weight"), Some((3072, 64)));
        assert_eq!(insp.tensor_shape("img_in.weight"), Some(&[3072u64, 64][..]));
        assert!(insp.has_tensor("img_in.weight"));
        assert!(!insp.has_tensor("nonexistent.weight"));
        assert!(insp.has_prefix("target_timestep_embedder."));
        assert!(!insp.has_prefix("guidance."));
    }

    #[test]
    fn component_inspector_aliases_base_layer_only_in_composed_views() {
        let mut comp = sample_component();
        comp.tensors[0].key = "img_in.base_layer.weight".into();

        // Without `model_adapters.json`, `.base_layer.weight` must not silently alias.
        let raw_insp = ComponentInspector::new(&comp);
        assert!(!raw_insp.has_tensor("img_in.weight"));
        assert_eq!(raw_insp.shape_2d("img_in.weight"), None);

        // With `model_adapters.json`, canonical keys resolve to `.base_layer.{weight,bias}`.
        comp.assets.insert(
            strassen::internal::weights::COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(),
            tensorfs::format::ObjectRef {
                sha256: "a".repeat(64),
                length: 2,
            },
        );
        let composed_insp = ComponentInspector::new(&comp);
        assert!(composed_insp.has_tensor("img_in.weight"));
        assert_eq!(composed_insp.shape_2d("img_in.weight"), Some((3072, 64)));
        assert_eq!(
            composed_insp.tensor_shape("img_in.weight"),
            Some(&[3072u64, 64][..])
        );
    }

    #[test]
    fn parse_quant_policy_handles_all_aliases_and_rejects_unknown() {
        assert_eq!(parse_quant_policy("auto").unwrap(), QuantPolicy::auto());
        assert_eq!(parse_quant_policy(" BF16 ").unwrap(), QuantPolicy::force_bf16());
        assert_eq!(parse_quant_policy("bfloat16").unwrap(), QuantPolicy::force_bf16());
        assert_eq!(parse_quant_policy("fp8").unwrap(), QuantPolicy::force_fp8());
        assert_eq!(parse_quant_policy("fp8.rowwise").unwrap(), QuantPolicy::force_fp8());
        assert_eq!(parse_quant_policy("fp8_rowwise").unwrap(), QuantPolicy::force_fp8());
        assert_eq!(parse_quant_policy("int8").unwrap(), QuantPolicy::force_int8());
        assert_eq!(parse_quant_policy("int8.convrot").unwrap(), QuantPolicy::force_int8());
        assert_eq!(parse_quant_policy("int8_convrot").unwrap(), QuantPolicy::force_int8());
        assert_eq!(parse_quant_policy("w4a8").unwrap(), QuantPolicy::force_w4a8());
        assert_eq!(parse_quant_policy("w4a8.convrot").unwrap(), QuantPolicy::force_w4a8());
        assert_eq!(parse_quant_policy("w4a8_convrot").unwrap(), QuantPolicy::force_w4a8());
        assert_eq!(parse_quant_policy("nvfp4").unwrap(), QuantPolicy::force_svdq());
        assert_eq!(parse_quant_policy("svdq").unwrap(), QuantPolicy::force_svdq());
        assert_eq!(parse_quant_policy("svdq-nvfp4").unwrap(), QuantPolicy::force_svdq());
        assert_eq!(parse_quant_policy("svdq.nvfp4").unwrap(), QuantPolicy::force_svdq());
        assert!(matches!(parse_quant_policy("fp3"), Err(Error::Config(_))));
    }
}
