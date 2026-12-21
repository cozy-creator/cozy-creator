//! `Component::config_as` reads a stored config exactly as the `config_json` text round trip did,
//! without printing and re-parsing it (xs-283 P1).

use cozytensors::format::{config_json, Component, Config, Header};
use serde::Deserialize;

/// A Diffusers-style config with the value kinds HF configs hold, read back from header bytes.
fn stored() -> Component {
    let config: Config = serde_json::from_str(
        r#"{"_class_name": "AutoencoderKL", "_diffusers_version": "0.36.0", "block_out_channels": [128, 256, 512, 512],
            "latents_mean": null, "norm_eps": 1e-06, "scaling_factor": 0.13025, "shift_factor": 1.0, "sample_size": 1024,
            "use_quant_conv": true, "rope": {"axes_dims_rope": [16, 56, 56], "theta": 10000.0}, "act_fn": "silu"}"#,
    )
    .unwrap();
    let component = Component { name: "vae".into(), config, ..Default::default() };
    let header = Header::new(Vec::new(), None, vec![component], Default::default()).unwrap();
    let read = Header::from_cbor(&header.to_cbor().unwrap()).unwrap();
    read.component("vae").unwrap().clone()
}

#[test]
fn config_as_value_equals_the_text_round_trip() {
    let vae = stored();
    let round_trip: serde_json::Value = serde_json::from_slice(&config_json(&vae.config)).unwrap();
    assert_eq!(vae.config_as::<serde_json::Value>().unwrap(), round_trip);
}

#[derive(Debug, PartialEq, Deserialize)]
struct Vae {
    block_out_channels: Vec<u64>,
    norm_eps: f64,
    scaling_factor: f64,
    latents_mean: Option<Vec<f64>>,
    use_quant_conv: bool,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct NeedsMissing {
    in_channels: u64,
}

#[test]
fn config_as_reads_a_typed_config_and_names_the_component_when_it_cannot() {
    let vae = stored();
    let typed: Vae = vae.config_as().unwrap();
    let expected = Vae { block_out_channels: vec![128, 256, 512, 512], norm_eps: 1e-6, scaling_factor: 0.13025, latents_mean: None, use_quant_conv: true };
    assert_eq!(typed, expected);
    let err = vae.config_as::<NeedsMissing>().unwrap_err().to_string();
    assert!(err.contains("\"vae\"") && err.contains("in_channels"), "{err}");
}
