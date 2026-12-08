//! SDXL request option validation (loud refusal of retired settings) and UNet quantization
//! lane selection helpers (`bf16` / `fp8` / `int8` / `w4a8` / `auto`).
//!
//! **Owner decision (2026-12-07):** Zero-Python Rust Strassen (`xs-235`); trimmed SDXL final
//! parity (`xs-238` — inpaint feathered mask/composite, WebP, quant lanes, and loud refusal of
//! retired HiDiffusion/FaceID settings).

use serde_json::{Map, Value};
use strassen::v1::adapter::QuantPolicy;

use crate::{Result, SdxlError};

/// Owner decision stamp cited in every retired-key refusal message.
pub const SDXL_OWNER_DECISION_TAG: &str = "Owner decision (2026-12-07)";

/// Retired HiDiffusion request/config keys that MUST fail loudly with [`SdxlError::Config`]
/// rather than being silently ignored (even when supplied as `false` or `null`).
pub const SDXL_RETIRED_HIDIFFUSION_KEYS: &[&str] = &[
    "hidiffusion",
    "hi_diffusion",
    "use_hidiffusion",
    "enable_hidiffusion",
    "apply_hidiffusion",
    "hidiffusion_applied",
];

/// Retired FaceID / FaceLoRA request/config keys that MUST fail loudly with [`SdxlError::Config`]
/// rather than being silently ignored (even when supplied as `false` or `null`).
pub const SDXL_RETIRED_FACEID_KEYS: &[&str] = &[
    "faceid",
    "face_id",
    "use_faceid",
    "ip_adapter_faceid",
    "face_adapter",
    "face_lora",
    "face_identity",
    "faceid_scale",
    "faceid_plus_v2",
];

/// Normalize an option key for exact retired-key matching (ASCII lowercase, `-` -> `_`).
fn normalize_option_key(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('-', "_")
}

/// Check a single option key (with optional dotted JSON path for diagnostics) against all
/// retired SDXL keys.
fn check_single_option_key(raw_key: &str, path: &str) -> Result<()> {
    let norm = normalize_option_key(raw_key);
    if SDXL_RETIRED_HIDIFFUSION_KEYS.contains(&norm.as_str()) {
        return Err(SdxlError::Config(format!(
            "retired SDXL option {path:?} is not supported ({SDXL_OWNER_DECISION_TAG}: \
             HiDiffusion was retired from zero-Python Rust SDXL; remove {raw_key:?} from the request/config)"
        )));
    }
    if SDXL_RETIRED_FACEID_KEYS.contains(&norm.as_str()) {
        return Err(SdxlError::Config(format!(
            "retired SDXL option {path:?} is not supported ({SDXL_OWNER_DECISION_TAG}: \
             FaceID / FaceLoRA was retired from zero-Python Rust SDXL; use IP-Adapter Plus ViT-H \
             and remove {raw_key:?} from the request/config)"
        )));
    }
    Ok(())
}

fn validate_json_value(value: &Value, prefix: &str) -> Result<()> {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                let path = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                check_single_option_key(k, &path)?;
                validate_json_value(v, &path)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                let path = if prefix.is_empty() {
                    format!("[{idx}]")
                } else {
                    format!("{prefix}[{idx}]")
                };
                validate_json_value(item, &path)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Validate a JSON request/config value for retired SDXL options (`hidiffusion`, `hi_diffusion`,
/// `use_hidiffusion`, `faceid`, `ip_adapter_faceid`, `face_lora`, and normalized aliases).
///
/// Inspects objects and nested objects/arrays recursively and fails loudly with
/// [`SdxlError::Config`] citing `Owner decision (2026-12-07)` whenever any retired key is present,
/// regardless of its value (`true`, `false`, `null`, etc.).
pub fn validate_sdxl_request_options(options: &Value) -> Result<()> {
    validate_json_value(options, "")
}

/// Validate a JSON object map of SDXL request/config options for retired keys.
pub fn validate_sdxl_request_map(options: &Map<String, Value>) -> Result<()> {
    for (k, v) in options {
        check_single_option_key(k, k)?;
        validate_json_value(v, k)?;
    }
    Ok(())
}

/// Validate an iterator of top-level SDXL request/config option key names for retired keys.
pub fn validate_sdxl_option_keys<'a>(keys: impl IntoIterator<Item = &'a str>) -> Result<()> {
    for key in keys {
        check_single_option_key(key, key)?;
    }
    Ok(())
}

/// Default quantization policy for the SDXL UNet (`QuantPolicy::auto()`): automatically preserves
/// checkpoint-encoded `fp8.rowwise`, `int8.convrot`, and `w4a8.convrot` weights on quantizable
/// linear layers while keeping convolutions, norms, biases, and time/add embeddings in BF16.
pub fn sdxl_unet_default_quant_policy() -> QuantPolicy {
    QuantPolicy::auto()
}

/// Numerically safe BF16 quantization policy for SDXL's `AutoencoderKL` VAE.
pub fn sdxl_vae_safe_quant_policy() -> QuantPolicy {
    QuantPolicy::force_bf16()
}

/// Numerically safe BF16 quantization policy for SDXL's dual CLIP text encoders (`ViT-L` + `ViT-bigG`).
pub fn sdxl_clip_safe_quant_policy() -> QuantPolicy {
    QuantPolicy::force_bf16()
}

/// Parse an SDXL UNet quantization lane selector (`auto`, `bf16`, `fp8`, `int8`, `w4a8`) into a
/// `strassen::v1::adapter::QuantPolicy`.
pub fn parse_sdxl_quant_policy(raw: &str) -> Result<QuantPolicy> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(QuantPolicy::auto()),
        "bf16" | "bfloat16" => Ok(QuantPolicy::force_bf16()),
        "fp8" | "fp8.rowwise" | "fp8_rowwise" => Ok(QuantPolicy::force_fp8()),
        "int8" | "int8.convrot" | "int8_convrot" => Ok(QuantPolicy::force_int8()),
        "w4a8" | "w4a8.convrot" | "w4a8_convrot" => Ok(QuantPolicy::force_w4a8()),
        other => Err(SdxlError::Config(format!(
            "unsupported SDXL quantization lane {other:?}; expected one of auto, bf16, fp8, int8, w4a8"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use strassen::kernels::{QuantLane, SmArch};

    use super::*;

    #[test]
    fn retired_hidiffusion_and_faceid_keys_fail_loudly_even_when_false_or_null() {
        let required_retired = [
            "hidiffusion",
            "hi_diffusion",
            "use_hidiffusion",
            "enable_hidiffusion",
            "apply_hidiffusion",
            "hidiffusion_applied",
            "hi-diffusion",
            "HiDiffusion",
            "faceid",
            "face_id",
            "use_faceid",
            "ip_adapter_faceid",
            "ip-adapter-faceid",
            "face_adapter",
            "face_lora",
            "face-lora",
            "face_identity",
            "faceid_scale",
            "faceid_plus_v2",
        ];

        for key in required_retired {
            for val in [json!(true), json!(false), json!(null), json!(0), json!("")] {
                let mut map = Map::new();
                map.insert(key.to_owned(), val);
                let err = validate_sdxl_request_map(&map)
                    .expect_err(&format!("expected retired key {key:?} to fail loudly"));
                let msg = err.to_string();
                assert!(
                    matches!(err, SdxlError::Config(_)),
                    "expected SdxlError::Config for {key:?}, got {err:?}"
                );
                assert!(
                    msg.contains(SDXL_OWNER_DECISION_TAG),
                    "refusal for {key:?} must cite {SDXL_OWNER_DECISION_TAG}, got: {msg}"
                );

                let obj = Value::Object(map);
                assert!(validate_sdxl_request_options(&obj).is_err());
            }
            assert!(validate_sdxl_option_keys([key]).is_err());
        }
    }

    #[test]
    fn nested_retired_keys_fail_loudly_with_path() {
        let req = json!({
            "width": 1024,
            "height": 1024,
            "options": {
                "adapters": [
                    { "ip_adapter_faceid": false }
                ]
            }
        });
        let err = validate_sdxl_request_options(&req).unwrap_err();
        let msg = err.to_string();
        assert!(matches!(err, SdxlError::Config(_)));
        assert!(msg.contains("options.adapters[0].ip_adapter_faceid"));
        assert!(msg.contains(SDXL_OWNER_DECISION_TAG));

        let nested_hi = json!({
            "sdxl": { "use_hidiffusion": false }
        });
        let err_hi = validate_sdxl_request_options(&nested_hi).unwrap_err();
        assert!(err_hi.to_string().contains("sdxl.use_hidiffusion"));
        assert!(err_hi.to_string().contains(SDXL_OWNER_DECISION_TAG));
    }

    #[test]
    fn valid_and_innocent_keys_are_accepted() {
        // Explicit negative tests ensuring innocent keys containing substrings like "face" or
        // "diffusion" are NOT falsely rejected.
        let req = json!({
            "prompt": "a portrait of a smiling face in warm diffusion lighting",
            "negative_prompt": "blurry",
            "width": 1024,
            "height": 1024,
            "steps": 30,
            "guidance": 7.0,
            "strength": 0.9,
            "mask_blur": 8.0,
            "padding_mask_crop": 32,
            "quant_lane": "fp8",
            "output_format": "webp",
            "surface_detail": true,
            "interface_id": "canvas-1",
            "diffusion_steps": 30,
            "ip_adapter_scale": 0.4,
            "control": [{ "kind": "inpaint", "strength": 1.0 }]
        });
        validate_sdxl_request_options(&req).unwrap();
        validate_sdxl_option_keys([
            "prompt",
            "surface_detail",
            "interface_id",
            "diffusion_steps",
            "ip_adapter_scale",
        ])
        .unwrap();
    }

    #[test]
    fn parse_sdxl_quant_policy_supports_all_lanes_and_rejects_unknown() {
        assert_eq!(parse_sdxl_quant_policy("auto").unwrap(), QuantPolicy::auto());
        assert_eq!(parse_sdxl_quant_policy("bf16").unwrap(), QuantPolicy::force_bf16());
        assert_eq!(parse_sdxl_quant_policy("fp8").unwrap(), QuantPolicy::force_fp8());
        assert_eq!(parse_sdxl_quant_policy("fp8.rowwise").unwrap(), QuantPolicy::force_fp8());
        assert_eq!(parse_sdxl_quant_policy("int8").unwrap(), QuantPolicy::force_int8());
        assert_eq!(parse_sdxl_quant_policy("int8.convrot").unwrap(), QuantPolicy::force_int8());
        assert_eq!(parse_sdxl_quant_policy("w4a8").unwrap(), QuantPolicy::force_w4a8());
        assert_eq!(parse_sdxl_quant_policy("w4a8.convrot").unwrap(), QuantPolicy::force_w4a8());

        // Safe defaults
        assert_eq!(sdxl_unet_default_quant_policy(), QuantPolicy::auto());
        assert_eq!(sdxl_vae_safe_quant_policy(), QuantPolicy::force_bf16());
        assert_eq!(sdxl_clip_safe_quant_policy(), QuantPolicy::force_bf16());

        // Verify Auto preserves stored FP8/INT8/W4A8 on SM89
        let auto = sdxl_unet_default_quant_policy();
        assert_eq!(
            auto.resolve_lane("down_blocks.2.attentions.0.proj_in.weight", QuantLane::Fp8Rowwise, SmArch::Sm89),
            QuantLane::Fp8Rowwise
        );
        assert_eq!(
            auto.resolve_lane("down_blocks.2.attentions.0.proj_in.weight", QuantLane::Int8ConvRot, SmArch::Sm89),
            QuantLane::Int8ConvRot
        );
        assert_eq!(
            auto.resolve_lane("down_blocks.2.attentions.0.proj_in.weight", QuantLane::W4A8ConvRot, SmArch::Sm89),
            QuantLane::W4A8ConvRot
        );

        let err = parse_sdxl_quant_policy("fp3").unwrap_err();
        assert!(matches!(err, SdxlError::Config(_)));
    }
}
