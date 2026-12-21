//! First-party conversion definitions for the sdxl package.

use cozy_plugin_spec::{EntrypointSpec, OutputKind, QuantizePlanSpec, RecipeSpec, WeightsOutputSpec, entrypoint_spec};
use crate::shared::{MODEL_RESULT_JSON, QUANTIZE_SOURCE_SLOTS, QuantizeInput};

const QUANTIZE_WEIGHTS_OUTPUTS: &[WeightsOutputSpec] = &[
    WeightsOutputSpec {
        output_id: "fp8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "int8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
    WeightsOutputSpec {
        output_id: "w4a8",
        max_bytes: Some(9007199254740991),
        mime_type: Some("application/vnd.cozy.model-manifest"),
    },
];

pub(super) const QUANTIZE: EntrypointSpec = entrypoint_spec::<QuantizeInput>(OutputKind::Multi)
    .with_slots(QUANTIZE_SOURCE_SLOTS)
    .with_module("cozy_runtime.derive.recipes")
    .with_memoize(false, &[])
    .with_accelerator(false)
    .with_result_json(MODEL_RESULT_JSON)
    .with_weights_outputs(QUANTIZE_WEIGHTS_OUTPUTS);

pub(super) const RECIPES: &[RecipeSpec] = &[
    RecipeSpec {
        name: "fp8",
        lane: "fp8",
        module: "sdxl",
        export: "FP8",
        fingerprint: "sha256:d865814f43384ea086cc53312903e1e0b22da670564a2e4cd77dce9968d0850d",
        calibrate: None,
        model_class: "SdxlModel",
        component_use: &[
            ("generate", &["text_encoder", "text_encoder_2", "unet", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "fp8.rowwise",
            components: &["unet"],
            include: &[],
            exclude: &[],
            encodings: &[],
            output_precision: None,
            hook: None,
        },
    },
    RecipeSpec {
        name: "int8",
        lane: "int8",
        module: "sdxl",
        export: "INT8",
        fingerprint: "sha256:4ae66a3913bde9a9af947185288d4b9afa8d71054c91ec3a56dca7c425872f16",
        calibrate: None,
        model_class: "SdxlModel",
        component_use: &[
            ("generate", &["text_encoder", "text_encoder_2", "unet", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "int8.convrot",
            components: &["unet"],
            include: &["unet.down_blocks.2.attentions.*.transformer_blocks.*.attn[12].to_[qkv].weight", "unet.down_blocks.2.attentions.*.transformer_blocks.*.attn[12].to_out.0.weight", "unet.down_blocks.2.attentions.*.transformer_blocks.*.ff.net.*weight", "unet.down_blocks.2.attentions.*.proj_[io]*.weight", "unet.mid_block.attentions.*.transformer_blocks.*.attn[12].to_[qkv].weight", "unet.mid_block.attentions.*.transformer_blocks.*.attn[12].to_out.0.weight", "unet.mid_block.attentions.*.transformer_blocks.*.ff.net.*weight", "unet.mid_block.attentions.*.proj_[io]*.weight", "unet.up_blocks.0.attentions.*.transformer_blocks.*.attn[12].to_[qkv].weight", "unet.up_blocks.0.attentions.*.transformer_blocks.*.attn[12].to_out.0.weight", "unet.up_blocks.0.attentions.*.transformer_blocks.*.ff.net.*weight", "unet.up_blocks.0.attentions.*.proj_[io]*.weight", "unet.*_blocks.1.attentions.*.transformer_blocks.*.attn2.to_[kv].weight", "unet.*_blocks.1.attentions.*.transformer_blocks.*.ff.net.2.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
    RecipeSpec {
        name: "w4a8",
        lane: "w4a8",
        module: "sdxl",
        export: "W4A8",
        fingerprint: "sha256:692f0b4746bc61b34ce88c67a80caf64c59a24d7be417d401e13785c351db199",
        calibrate: None,
        model_class: "SdxlModel",
        component_use: &[
            ("generate", &["text_encoder", "text_encoder_2", "unet", "vae"]),
        ],
        plan: QuantizePlanSpec {
            kind: "quantization",
            encoding: "w4a8.convrot",
            components: &["unet"],
            include: &["unet.down_blocks.2.attentions.*.transformer_blocks.*.attn[12].to_[qkv].weight", "unet.down_blocks.2.attentions.*.transformer_blocks.*.attn[12].to_out.0.weight", "unet.down_blocks.2.attentions.*.transformer_blocks.*.ff.net.*weight", "unet.down_blocks.2.attentions.*.proj_[io]*.weight", "unet.mid_block.attentions.*.transformer_blocks.*.attn[12].to_[qkv].weight", "unet.mid_block.attentions.*.transformer_blocks.*.attn[12].to_out.0.weight", "unet.mid_block.attentions.*.transformer_blocks.*.ff.net.*weight", "unet.mid_block.attentions.*.proj_[io]*.weight", "unet.up_blocks.0.attentions.*.transformer_blocks.*.attn[12].to_[qkv].weight", "unet.up_blocks.0.attentions.*.transformer_blocks.*.attn[12].to_out.0.weight", "unet.up_blocks.0.attentions.*.transformer_blocks.*.ff.net.*weight", "unet.up_blocks.0.attentions.*.proj_[io]*.weight", "unet.*_blocks.1.attentions.*.transformer_blocks.*.attn2.to_[kv].weight", "unet.*_blocks.1.attentions.*.transformer_blocks.*.ff.net.2.weight"],
            exclude: &[],
            encodings: &[],
            output_precision: Some("preserve"),
            hook: None,
        },
    },
];
