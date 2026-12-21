//! MiniMax-H3 video, upscale and orbit unit tests.

#![forbid(unsafe_code)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};
use serde_json::{Value, json};
use strassen::adapter::{AttentionBackend, InferenceProfile};
use strassen::SmArch;
use strassen_model::{ErasedModelPlugin, ModelPlugin, PrepareMeta, WeightSlots};
use tensorfs::format::{
    Body, ClassRef, Component, Config, Dtype as TfDtype, Header, Location, Metadata,
    Tensor as TfTensor,
};
use tensorfs::sha256::digest as sha256_digest;
use tensorfs::store::{Checkpoint, Store};

use crate::checkpoints::{H3ReferenceMemo, H3ReferenceMemoKey, h3_trunk_need_set};
use crate::plates::{H3AdapterKind, PlateMode};
use crate::plugin::MinimaxH3Plugin;
use crate::plugin_video_exec::{
    BoundH3Plate, build_h3_adapter_stack, build_h3_adapter_stack_for_trunk,
    minimax_h3_adapter_keys, resolve_upscale_draft_hw,
};
use crate::plugin_video_req::{
    H3LoraRequest, MediaSource, MinimaxH3PreparedRequest, MinimaxH3Request,
    MinimaxH3UpscaleRequest, OrbitRequest, is_orbit_request, parse_minimax_h3_wire_request,
    resolve_plate_default_frames,
};
use crate::ref2va::RefKind;
use crate::regenerate::{Regenerate2kPlan, RegeneratePreset, RegenerateResolution};
use crate::{
    H3_MAX_DURATION_S, H3_MAX_FRAMES, H3_MIN_FRAMES, MinimaxH3Variant, frames_for_duration,
};

fn make_staged(entries: &[(&str, MediaKind, &str)]) -> StagedInputs {
    let mut s = StagedInputs::new();
    for &(id, kind, path) in entries {
        s.insert(ResolvedStagedMedia::from_path(id, kind, PathBuf::from(path)));
    }
    s
}

fn build_tiny_plate_lora_safetensors(dim: usize, rank: usize, scale_val: f32) -> Vec<u8> {
    let a_vals: Vec<f32> = (0..rank * dim)
        .map(|i| (((i % 7) as f32) - 3.0) * scale_val)
        .collect();
    let b_vals: Vec<f32> = (0..dim * rank)
        .map(|i| (((i % 5) as f32) - 2.0) * scale_val)
        .collect();
    let alpha_val = [rank as f32];

    let mut a_bytes = Vec::with_capacity(a_vals.len() * 4);
    for v in a_vals {
        a_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut b_bytes = Vec::with_capacity(b_vals.len() * 4);
    for v in b_vals {
        b_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut alpha_bytes = Vec::with_capacity(4);
    for v in alpha_val {
        alpha_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let o0 = 0usize;
    let o1 = o0 + a_bytes.len();
    let o2 = o1 + b_bytes.len();
    let o3 = o2 + alpha_bytes.len();

    let header = json!({
        "transformer_blocks.0.attn.to_q.lora_A.weight": {
            "dtype": "F32",
            "shape": [rank, dim],
            "data_offsets": [o0, o1]
        },
        "transformer_blocks.0.attn.to_q.lora_B.weight": {
            "dtype": "F32",
            "shape": [dim, rank],
            "data_offsets": [o1, o2]
        },
        "transformer_blocks.0.attn.to_q.alpha": {
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [o2, o3]
        }
    });
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + o3);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&a_bytes);
    out.extend_from_slice(&b_bytes);
    out.extend_from_slice(&alpha_bytes);
    out
}

fn tiny_h3_plate_checkpoints(dir: &Path, dim: usize) -> (Checkpoint, Checkpoint) {
    let store = Store::shared(dir).unwrap();
    let mut bytes = Vec::new();
    let mut tensor = |key: &str, rows: usize, cols: usize, period: usize| {
        let offset = bytes
            .len()
            .next_multiple_of(tensorfs::format::ALIGN as usize);
        bytes.resize(offset, 0);
        for i in 0..rows * cols {
            let val = ((i % period) as f32 - (period / 2) as f32) * 0.5;
            bytes.extend_from_slice(&((val.to_bits() >> 16) as u16).to_le_bytes());
        }
        TfTensor {
            key: format!("transformer_blocks.0.attn.to_q.{key}"),
            dtype: TfDtype::BF16,
            shape: vec![rows as u64, cols as u64],
            body: Body::Data(Location {
                chunk: 0,
                offset: offset as u64,
                length: (2 * rows * cols) as u64,
            }),
        }
    };
    let target = tensor("weight", dim, dim, 1);
    let a = tensor("lora_A.weight", 4, dim, 7);
    let b = tensor("lora_B.weight", dim, 4, 5);
    let obj = store.put_bytes(&bytes).unwrap();
    let checkpoint = |name: &str, config, tensors| {
        let component = Component {
            name: name.to_owned(),
            class: ClassRef::new("", "", ""),
            config,
            tensors,
            ..Default::default()
        };
        let header =
            Header::new(vec![obj.clone()], None, vec![component], Metadata::new()).unwrap();
        let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        store.checkpoint_by_digest(&id.sha256).unwrap()
    };
    let mut config = Config::new();
    config.insert("lora_alpha".into(), json!(4));
    config.insert("r".into(), json!(4));
    (
        checkpoint("transformer_ref", Config::new(), vec![target]),
        checkpoint("transformer", config, vec![a, b]),
    )
}

#[test]
fn parse_minimax_h3_request_all_modes_and_audio_only_refusal() {
    let empty_inputs = StagedInputs::new();

    // 1. T2VA default canvas (1344x768, 5s -> 124 aligned frames), turbo=true default (8 steps).
    let t2va = MinimaxH3Request::from_payload(
        &json!({ "prompt": "a quiet mountain lake at dusk" }),
        "generate",
        &empty_inputs,
    )
    .unwrap();
    assert_eq!((t2va.width, t2va.height), (1344, 768));
    assert_eq!(t2va.num_frames, frames_for_duration(5).unwrap());
    assert_eq!(t2va.steps, 8);
    assert!(t2va.turbo);
    assert_eq!(t2va.qwen3vl_mode_str(), "t2va");
    assert_eq!(t2va.target_trunk(), MinimaxH3Variant::Fl2va);

    let t2va_full = MinimaxH3Request::from_payload(
        &json!({ "prompt": "a quiet mountain lake at dusk", "turbo": false }),
        "generate",
        &empty_inputs,
    )
    .unwrap();
    assert!(!t2va_full.turbo);
    assert_eq!(t2va_full.steps, 30);

    // 2. Ref2VA (image + video + audio refs).
    let ref2va = MinimaxH3Request::from_payload(
        &json!({
            "prompt": "the character from <Picture 1> sings in <Video 1>",
            "image_references": ["image_references.0"],
            "video_references": [{"file": "video_references.0", "has_audio": true}],
            "audio_references": ["audio_references.0"],
            "aspect_ratio": "1:1",
            "duration_s": 3,
            "seed": 99
        }),
        "generate",
        &empty_inputs,
    )
    .unwrap();
    assert_eq!(ref2va.references.len(), 3);
    assert_eq!(ref2va.references[0].kind, RefKind::Image);
    assert_eq!(ref2va.references[1].kind, RefKind::Video);
    assert_eq!(ref2va.references[2].kind, RefKind::Audio);
    assert_eq!((ref2va.width, ref2va.height), (768, 768));
    assert_eq!(ref2va.qwen3vl_mode_str(), "ref2va");
    assert_eq!(ref2va.target_trunk(), MinimaxH3Variant::Ref2va);

    // 3. All 5 plate edit modes with exact-case trigger injection & guide_video requirement.
    let plate_cases = [
        ("character_swap", PlateMode::CharacterSwap),
        ("head_swap", PlateMode::HeadSwap),
        ("style_transfer", PlateMode::StyleTransfer),
        ("vfx_edit", PlateMode::VfxEdit),
        ("motion_transfer", PlateMode::MotionTransfer),
    ];
    for (name, expected_mode) in plate_cases {
        let missing = MinimaxH3Request::from_payload(
            &json!({ "prompt": "edit scene", "plate": name }),
            "edit",
            &empty_inputs,
        );
        assert!(missing.is_err(), "plate {name} without guide_video must fail");

        let req = MinimaxH3Request::from_payload(
            &json!({
                "prompt": "replace protagonist with <Picture 1>",
                "edit_mode": name,
                "guide_video": "/tmp/plate.mp4",
                "images": ["/tmp/char.png"]
            }),
            "edit",
            &empty_inputs,
        )
        .unwrap();
        assert_eq!(req.plate, Some(expected_mode));
        let expected_trigger = expected_mode.spec().trigger;
        assert!(
            req.effective_prompt.contains(&expected_trigger),
            "plate {name} missing exact-case trigger {expected_trigger:?}"
        );
        assert!(!expected_mode.spec().qwen_sees_plate);
        assert_eq!(req.target_trunk(), MinimaxH3Variant::Ref2va);
    }

    // 4. AVContext v3 continuation + retake + PDD-8 Turbo (request JSON `loras` ignored).
    let cont_retake = MinimaxH3Request::from_payload(
        &json!({
            "prompt": "continue tracking shot",
            "av_context": { "file": "av_context", "carry_frames": 39, "carry_audio": true },
            "retake": [1.5, 3.5],
            "source_video": "source_video",
            "turbo": true,
            "loras": [{"name": "film-grain", "path": "/etc/passwd", "strength": 0.75}]
        }),
        "generate_turbo",
        &empty_inputs,
    )
    .unwrap();
    assert!(cont_retake.turbo);
    assert_eq!(cont_retake.steps, 8);
    assert_eq!(cont_retake.continuation.as_ref().unwrap().carry_frames, 39);
    assert_eq!(cont_retake.retake.as_ref().unwrap().start_s, 1.5);
    assert_eq!(cont_retake.retake.as_ref().unwrap().end_s, 3.5);
    assert!(cont_retake.loras.is_empty());

    // 5. Audio-only Ref2VA MUST be refused loudly.
    let audio_only = MinimaxH3Request::from_payload(
        &json!({
            "prompt": "only audio ref",
            "audio_references": ["/tmp/song.wav"]
        }),
        "generate",
        &empty_inputs,
    );
    assert!(audio_only.is_err());
    assert!(audio_only.unwrap_err().contains("audio-only"));
}

#[test]
fn h3_duplicate_plate_adapter_refused_and_legacy_generate_edit_mode_preserved() {
    let dir = tempfile::tempdir().unwrap();
    let dim = 16usize;
    let (primary, plate_ck) = tiny_h3_plate_checkpoints(dir.path(), dim);
    let local_plate = dir.path().join("local-plate.safetensors");
    std::fs::write(&local_plate, build_tiny_plate_lora_safetensors(dim, 4, 0.5)).unwrap();

    let plate = BoundH3Plate {
        mode: PlateMode::MotionTransfer,
        checkpoint: &plate_ck,
        primary: &primary,
    };

    let mut dup_req = MinimaxH3Request::from_payload(
        &json!({
            "prompt": "follow",
            "plate": "guide.mp4",
            "edit": "motion_transfer",
            "turbo": false
        }),
        "edit",
        &StagedInputs::new(),
    )
    .unwrap();
    dup_req.loras.push(H3LoraRequest {
        name: "local-plate".into(),
        path: Some(local_plate.clone()),
        model_ref: None,
        strength: 1.0,
        kind: H3AdapterKind::Plate(PlateMode::MotionTransfer),
    });
    let err = build_h3_adapter_stack_for_trunk(
        &dup_req,
        dup_req.target_trunk(),
        None,
        None,
        None,
        None,
        Some(plate),
    )
    .err()
    .expect("duplicate plate adapter must be refused");
    assert!(err.to_string().contains("duplicate H3 edit adapter"));

    // Legacy `generate` + `edit_mode` with internally attached plate adapter remains supported.
    let mut legacy_req = MinimaxH3Request::from_payload(
        &json!({
            "prompt": "follow",
            "edit_mode": "motion_transfer",
            "guide_video": "guide.mp4",
            "turbo": false
        }),
        "generate",
        &StagedInputs::new(),
    )
    .unwrap();
    legacy_req.loras.push(H3LoraRequest {
        name: "local-plate".into(),
        path: Some(local_plate),
        model_ref: None,
        strength: 1.0,
        kind: H3AdapterKind::Plate(PlateMode::MotionTransfer),
    });
    let built = build_h3_adapter_stack(&legacy_req, None, None).unwrap();
    assert_eq!(built.applied_names, ["local-plate"]);
    assert_eq!(built.lora_set.as_deref().unwrap().adapters().len(), 1);
}

#[test]
fn minimax_h3_adapter_keys_distinguish_plate_and_turbo_transitions() {
    let empty = StagedInputs::new();
    let mk_req = |payload: Value, ep: &str| {
        MinimaxH3Request::from_payload(&payload, ep, &empty).unwrap()
    };
    let req_turbo = mk_req(json!({ "prompt": "scene", "turbo": true }), "generate");
    let req_turbo_motion = mk_req(
        json!({
            "prompt": "scene",
            "plate": "guide.mp4",
            "edit": "motion_transfer",
            "turbo": true
        }),
        "edit",
    );
    let req_turbo_style = mk_req(
        json!({
            "prompt": "scene",
            "plate": "guide.mp4",
            "edit": "style_transfer",
            "turbo": true
        }),
        "edit",
    );
    let req_base_motion = mk_req(
        json!({
            "prompt": "scene",
            "plate": "guide.mp4",
            "edit": "motion_transfer",
            "turbo": false
        }),
        "edit",
    );

    let k_turbo_0 = minimax_h3_adapter_keys(
        MinimaxH3Variant::Ref2va,
        Some("pdd8-sha"),
        None,
        None,
        &req_turbo,
    );
    let k_turbo_motion = minimax_h3_adapter_keys(
        MinimaxH3Variant::Ref2va,
        Some("pdd8-sha"),
        None,
        Some("motion-sha-1"),
        &req_turbo_motion,
    );
    let k_turbo_style = minimax_h3_adapter_keys(
        MinimaxH3Variant::Ref2va,
        Some("pdd8-sha"),
        None,
        Some("style-sha-1"),
        &req_turbo_style,
    );
    let k_base_motion = minimax_h3_adapter_keys(
        MinimaxH3Variant::Ref2va,
        Some("pdd8-sha"),
        None,
        Some("motion-sha-1"),
        &req_base_motion,
    );
    let k_turbo_1 = minimax_h3_adapter_keys(
        MinimaxH3Variant::Ref2va,
        Some("pdd8-sha"),
        None,
        None,
        &req_turbo,
    );

    assert_ne!(k_turbo_0, k_turbo_motion);
    assert_ne!(k_turbo_motion, k_turbo_style);
    assert_ne!(k_turbo_style, k_base_motion);
    assert_ne!(k_base_motion, k_turbo_1);
    assert_eq!(k_turbo_0, k_turbo_1);

    let k_turbo_motion_v2 = minimax_h3_adapter_keys(
        MinimaxH3Variant::Ref2va,
        Some("pdd8-sha"),
        None,
        Some("motion-sha-2"),
        &req_turbo_motion,
    );
    assert_ne!(k_turbo_motion, k_turbo_motion_v2);

    let mut req_with_user = req_turbo_motion.clone();
    req_with_user.loras.push(H3LoraRequest {
        name: "user-style".into(),
        path: None,
        model_ref: Some("cozy/user@1.0".into()),
        strength: 0.5,
        kind: H3AdapterKind::User,
    });
    let k_stack = minimax_h3_adapter_keys(
        MinimaxH3Variant::Ref2va,
        Some("pdd8-sha"),
        None,
        Some("motion-sha-1"),
        &req_with_user,
    );
    assert_eq!(k_stack.len(), 3);
    assert_eq!(k_stack[0].kind, "pdd8_overlay");
    assert_eq!(k_stack[1].kind, "plate_lora");
    assert_eq!(k_stack[1].name, "motion_transfer");
    assert_eq!(k_stack[2].name, "user-style");
}

#[test]
fn minimax_h3_upscale_draft_hw_and_profile_attention_and_beats_and_pickup() {
    // Upscale draft sizing keeps resizer hops <= 4x.
    let draft_1440 = resolve_upscale_draft_hw(272, 480, RegenerateResolution::R1440p);
    assert_eq!(draft_1440, (768, 1344));
    let plan_1440 = Regenerate2kPlan::build(
        7,
        draft_1440,
        RegenerateResolution::R1440p,
        0.7,
        RegeneratePreset::Standard,
    )
    .unwrap();
    assert_eq!(plan_1440.computed_hw, (1440, 2560));
    assert_eq!(plan_1440.upscale_passes_latent_hw, vec![(90, 160)]);
    assert_eq!(
        resolve_upscale_draft_hw(480, 272, RegenerateResolution::R1440p),
        (1344, 768)
    );
    assert_eq!(
        resolve_upscale_draft_hw(64, 64, RegenerateResolution::R768p),
        (64, 64)
    );

    // Owner decision (2026-12-11): default profile is Fast (4+4 Sol on Turbo, 10+20 on Regular).
    let inputs = StagedInputs::new();
    let default_req =
        MinimaxH3Request::from_payload(&json!({"prompt": "cinematic neon"}), "generate", &inputs)
            .unwrap();
    assert_eq!(default_req.profile, InferenceProfile::Fast);
    let pol_4090 = default_req.resolve_attention_policy(SmArch::Sm89).unwrap();
    assert_eq!(pol_4090.backend, AttentionBackend::BlockSparseInt8Mma);
    assert_eq!(pol_4090.dense_first_steps, 4);

    let full_req = MinimaxH3Request::from_payload(
        &json!({"prompt": "cinematic neon", "quality": "full"}),
        "generate",
        &inputs,
    )
    .unwrap();
    assert_eq!(full_req.profile, InferenceProfile::Quality);
    let draft_req = MinimaxH3Request::from_payload(
        &json!({"prompt": "cinematic neon", "quality": "draft"}),
        "generate",
        &inputs,
    )
    .unwrap();
    assert_eq!(draft_req.profile, InferenceProfile::Aggressive);

    let up_def = MinimaxH3UpscaleRequest::from_payload(
        &json!({"video": "vid0", "prompt": "neon"}),
        &inputs,
    )
    .unwrap();
    assert_eq!(up_def.profile, InferenceProfile::Fast);
    assert_eq!(
        up_def.resolve_attention_policy(SmArch::Sm120).unwrap().dense_first_steps,
        1
    );

    // Retired backends refused loudly.
    for retired in [
        "flash-attn3-fp8",
        "sageattention-fp16pv",
        "flashinfer-bf16-fp8",
        "sol-bf16-pv",
    ] {
        let err = MinimaxH3Request::from_payload(
            &json!({"prompt": "neon", "attention_backend": retired}),
            "generate",
            &inputs,
        )
        .expect_err("retired attention_backend must fail loudly");
        assert!(err.contains("retired"), "expected retired error for {retired}: {err}");
    }

    // Single-field `prompt` + `duration_s` + aspect ratio not transposed + explicit steps disables turbo.
    let req_9_16 = MinimaxH3Request::from_payload(
        &json!({
            "prompt": {
                "text": "[summary]\nNeon rain in Tokyo.\n\n[detailed_description]\n[Shot 1] Wide shot of wet crosswalk.\nAt 00:04.000, close-up of ripples in a puddle."
            },
            "duration_s": 7,
            "aspect_ratio": "9:16"
        }),
        "generate",
        &inputs,
    )
    .unwrap();
    assert_eq!((req_9_16.width, req_9_16.height), (768, 1344));
    assert_eq!(req_9_16.duration_s, 7);
    assert!(
        req_9_16
            .effective_prompt
            .starts_with("integrated_multimodal_description: ")
    );
    assert!(req_9_16.effective_prompt.contains("Neon rain in Tokyo."));
    assert!(req_9_16.effective_prompt.contains("[Shot 1] Wide shot of wet crosswalk."));
    assert!(req_9_16.effective_prompt.contains("non_diegetic_music: N/A"));
    assert!(!req_9_16.effective_prompt.contains("audio: N/A"));
    assert!(!req_9_16.effective_prompt.contains("overall_soundscape"));

    let explicit_steps = MinimaxH3Request::from_payload(
        &json!({ "prompt": "misty cedar ridge", "turbo": true, "steps": 50 }),
        "generate",
        &inputs,
    )
    .unwrap();
    assert!(!explicit_steps.turbo);
    assert_eq!(explicit_steps.steps, 50);

    // Video edit role inside `prompt.references` classifies as anchor video plate and excludes from Qwen refs.
    let staged_edit = make_staged(&[
        ("prompt.references.0.file", MediaKind::Video, "/spool/plate.mp4"),
        ("prompt.references.1.file", MediaKind::Image, "/spool/hero.png"),
    ]);
    let edit_role_req = MinimaxH3Request::from_payload(
        &json!({
            "prompt": {
                "text": "Turn <clip> into twilight with <hero>",
                "references": [
                    { "key": "clip", "type": "video", "file": "prompt.references.0.file", "role": "edit" },
                    { "key": "hero", "type": "image", "file": "prompt.references.1.file", "role": "reference" }
                ]
            },
            "duration": 5.0
        }),
        "generate",
        &staged_edit,
    )
    .unwrap();
    assert_eq!(
        edit_role_req.guide_video,
        Some(MediaSource::Staged(PathBuf::from("/spool/plate.mp4")))
    );
    assert_eq!(edit_role_req.references.len(), 1);
    assert_eq!(edit_role_req.references[0].kind, RefKind::Image);
    assert_eq!(edit_role_req.duration_s, 5);

    // Pickup with cached latents + decoder attention pin.
    let staged_pickup = make_staged(&[
        ("pickup.take.file", MediaKind::Video, "/spool/prev.mp4"),
        ("pickup.take.latents", MediaKind::Image, "/spool/prev_ctx.safetensors"),
    ]);
    let pickup_req = MinimaxH3Request::from_payload(
        &json!({
            "prompt": "The runner leaps across the rooftop",
            "pickup": {
                "take": {
                    "file": "pickup.take.file",
                    "latents": "pickup.take.latents",
                    "own": true
                },
                "out_frame": 124
            },
            "carried_frames": 39,
            "attention_backend": "int8-mma"
        }),
        "generate",
        &staged_pickup,
    )
    .unwrap();
    assert_eq!(pickup_req.target_trunk(), MinimaxH3Variant::Ref2va);
    assert!(pickup_req.continuation.is_some());
    assert_eq!(
        pickup_req
            .resolve_decoder_attention_policy(SmArch::Sm120)
            .unwrap()
            .backend,
        AttentionBackend::Int8Mma
    );

    // All 5 retired fields (`instructions`, `summary`, `beats`, `soundscape`, `music`) fail loudly.
    for retired in ["instructions", "summary", "beats", "soundscape", "music"] {
        let gen_err = MinimaxH3Request::from_payload(&json!({ retired: "legacy" }), "generate", &inputs)
            .expect_err("retired field must fail loudly on generate");
        assert!(
            gen_err.contains("retired"),
            "expected retired error on generate for `{retired}`, got: {gen_err}"
        );
        let edit_err = MinimaxH3Request::from_payload(
            &json!({ "plate": "plate.mp4", retired: "legacy" }),
            "edit",
            &inputs,
        )
        .expect_err("retired field must fail loudly on edit");
        assert!(
            edit_err.contains("retired"),
            "expected retired error on edit for `{retired}`, got: {edit_err}"
        );
    }
    let up_err = MinimaxH3UpscaleRequest::from_payload(
        &json!({ "video": "vid0", "instructions": "legacy" }),
        &inputs,
    )
    .expect_err("upscale must refuse retired instructions");
    assert!(up_err.contains("retired"), "got: {up_err}");
}

#[test]
fn minimax_h3_plate_edit_omitting_duration_defaults_to_max_frames_without_5s_truncation() {
    let inputs = StagedInputs::new();

    // 1. `minimax-h3/edit` without `duration_s` defaults to 15 s (`H3_MAX_FRAMES = 362`) so >5 s
    //    plates are trimmed to their actual decoded length rather than silently truncated to 5 s.
    let edit_default = MinimaxH3Request::from_payload(
        &json!({
            "plate": "plate_12s.mp4",
            "edit": "vfx_edit",
            "prompt": "[summary]\nAdd falling twilight snow across the street."
        }),
        "edit",
        &inputs,
    )
    .unwrap();
    assert_eq!(edit_default.duration_s, H3_MAX_DURATION_S);
    assert_eq!(edit_default.num_frames, H3_MAX_FRAMES);
    assert!(edit_default.effective_prompt.contains("vfx_edit:"));
    assert!(
        edit_default
            .effective_prompt
            .contains("[video editing] Add falling twilight snow across the street.")
    );

    // 2. Explicit `duration_s` on `minimax-h3/edit` overrides the 15 s plate ceiling cleanly.
    let edit_capped = MinimaxH3Request::from_payload(
        &json!({
            "plate": "plate_12s.mp4",
            "edit": "style_transfer",
            "prompt": "Painterly oil-on-canvas look.",
            "duration_s": 8
        }),
        "edit",
        &inputs,
    )
    .unwrap();
    assert_eq!(edit_capped.duration_s, 8);
    assert_eq!(edit_capped.num_frames, frames_for_duration(8).unwrap());

    // 3. `role: "edit"` anchor video inside `prompt.references` omitting `duration_s` also
    //    preserves full plate duration up to `H3_MAX_FRAMES`.
    let staged_anchor = make_staged(&[
        ("prompt.references.0.file", MediaKind::Video, "/spool/plate_10s.mp4"),
    ]);
    let anchor_default = MinimaxH3Request::from_payload(
        &json!({
            "prompt": {
                "text": "Turn <clip> into golden-hour fog",
                "references": [
                    { "key": "clip", "type": "video", "file": "prompt.references.0.file", "role": "edit" }
                ]
            }
        }),
        "generate",
        &staged_anchor,
    )
    .unwrap();
    assert_eq!(anchor_default.duration_s, H3_MAX_DURATION_S);
    assert_eq!(anchor_default.num_frames, H3_MAX_FRAMES);

    // 4. Plain `minimax-h3/generate` without a plate still defaults to 5 s (124 frames).
    let plain_gen = MinimaxH3Request::from_payload(
        &json!({ "prompt": "A quiet alpine lake at sunrise." }),
        "generate",
        &inputs,
    )
    .unwrap();
    assert_eq!(plain_gen.duration_s, 5);
    assert_eq!(plain_gen.num_frames, frames_for_duration(5).unwrap());
}

#[test]
fn minimax_h3_base_and_ref2va_templates_never_force_silence_and_emit_keyframe_alignment() {
    let inputs = StagedInputs::new();

    // T2VA: colon-terminated `integrated_multimodal_description:` with prose audio preserved.
    let t2va = MinimaxH3Request::from_payload(
        &json!({ "prompt": "Ocean waves crashing on rocks under golden light." }),
        "generate",
        &inputs,
    )
    .unwrap();
    assert!(
        t2va.effective_prompt
            .starts_with("integrated_multimodal_description: Ocean waves crashing on rocks under golden light.")
    );
    assert!(t2va.effective_prompt.ends_with("\n\nnon_diegetic_music: N/A"));
    assert!(!t2va.effective_prompt.contains("audio: N/A"));
    assert!(!t2va.effective_prompt.contains("overall_soundscape"));

    // I2VA: emits verbatim upstream first-frame instruction line.
    let i2va = MinimaxH3Request::from_payload(
        &json!({
            "prompt": "[Shot 1] Cyclist lifts umbrella while rain patters steadily.",
            "first_frame": "first.png"
        }),
        "generate",
        &inputs,
    )
    .unwrap();
    assert!(i2va.effective_prompt.starts_with(
        "For the target video, at 0.00 seconds into the target video, \
         <Picture 1> (from [Shot 1]) is fully referenced.\n\n\
         integrated_multimodal_description: [Shot 1]"
    ));
    assert!(!i2va.effective_prompt.contains("audio: N/A"));
    assert!(!i2va.effective_prompt.contains("overall_soundscape"));

    // FL2VA: emits verbatim upstream first+last alignment line with Shot N and S.SS duration.
    let fl2va = MinimaxH3Request::from_payload(
        &json!({
            "prompt": "[Shot 1] Opens umbrella. [Shot 2] At 00:04.000, steps into frame.",
            "first_frame": "first.png",
            "last_frame": "last.png",
            "duration_s": 8
        }),
        "generate",
        &inputs,
    )
    .unwrap();
    assert!(fl2va.effective_prompt.starts_with(
        "How the reference pictures align with the target video \u{2014} \
         Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; \
         Picture 2 (from Shot 2) aligns with the 8.00-second mark of the target video.\n\n\
         integrated_multimodal_description: [Shot 1]"
    ));
    assert!(!fl2va.effective_prompt.contains("audio: N/A"));
    assert!(!fl2va.effective_prompt.contains("overall_soundscape"));

    // L2VA: emits verbatim upstream last-frame alignment line with S.SS duration.
    let l2va = MinimaxH3Request::from_payload(
        &json!({
            "prompt": "[Shot 1] Glass tips off counter and shatters on wood.",
            "last_frame": "last.png",
            "duration_s": 6
        }),
        "generate",
        &inputs,
    )
    .unwrap();
    assert!(l2va.effective_prompt.starts_with(
        "How the reference pictures align with the target video \u{2014} \
         <Picture 1> (from [Shot 1]) aligns with the 6.00-second mark of the target video.\n\n\
         integrated_multimodal_description: [Shot 1]"
    ));
    assert!(!l2va.effective_prompt.contains("audio: N/A"));
    assert!(!l2va.effective_prompt.contains("overall_soundscape"));

    // Ref2VA with prose audio NEVER forces `overall_soundscape:\nN/A`.
    let staged_ref = make_staged(&[
        ("prompt.references.0.file", MediaKind::Image, "/spool/hero.png"),
    ]);
    let ref2va = MinimaxH3Request::from_payload(
        &json!({
            "prompt": {
                "text": "<Hero> stands on the sea wall as waves crashing on rocks echo below.",
                "references": [
                    { "key": "Hero", "type": "image", "file": "prompt.references.0.file" }
                ]
            }
        }),
        "generate",
        &staged_ref,
    )
    .unwrap();
    assert!(ref2va.effective_prompt.contains("subject_definitions:"));
    assert!(ref2va.effective_prompt.contains("detailed_description:"));
    assert!(ref2va.effective_prompt.contains("non_diegetic_music:\nN/A"));
    assert!(!ref2va.effective_prompt.contains("overall_soundscape:\nN/A"));
    assert!(!ref2va.effective_prompt.contains("overall_soundscape: N/A"));
    assert!(!ref2va.effective_prompt.contains("audio: N/A"));
}

#[test]
fn minimax_h3_orbit_routing_is_strict_and_rejects_heuristics() {
    assert!(is_orbit_request("_/orbit", "generate"));
    assert!(is_orbit_request("orbit:app", "generate"));
    assert!(is_orbit_request("h3:app", "orbit"));
    assert!(is_orbit_request("", "orbit"));

    // String/payload heuristics MUST NEVER hijack non-orbit apps or entrypoints.
    assert!(!is_orbit_request("acme/orbital-cam", "generate"));
    assert!(!is_orbit_request("h3:app", "turn"));
    assert!(!is_orbit_request("h3:app", "turntable"));
    assert!(!is_orbit_request("h3:app", "orb360"));
    assert!(!is_orbit_request("h3:app", "orbit_preview"));

    let staged = StagedInputs::new();
    let (non_orbit_req, _) = parse_minimax_h3_wire_request(
        "generate",
        &json!({"prompt": "smooth camera arc around a lighthouse"}),
        &staged,
        "acme/orbital-cam",
    )
    .expect("acme/orbital-cam calling generate must route as standard H3, not orbit");
    assert!(matches!(non_orbit_req, MinimaxH3PreparedRequest::Standard(_)));

    let hijack_err = parse_minimax_h3_wire_request(
        "generate",
        &json!({"prompt": "cat", "orbit": true}),
        &staged,
        "h3:app",
    )
    .expect_err("payload `orbit: true` must not hijack generate into orbit");
    assert!(hijack_err.contains("unknown field"), "got: {hijack_err}");

    let (orbit_by_id, _) = parse_minimax_h3_wire_request(
        "generate",
        &json!({"image": {"asset": "img0"}, "prompt": "turn"}),
        &staged,
        "_/orbit",
    )
    .expect("_/orbit catalog ID must route to Orbit");
    assert!(matches!(orbit_by_id, MinimaxH3PreparedRequest::Orbit(_)));
}

#[test]
fn minimax_h3_plate_edit_probes_24fps_frame_count_during_prepare() {
    let inline_video = |num_frames: usize, fps: f64| MediaSource::InlineVideo {
        width: 64,
        height: 64,
        rgb_frames: Vec::new(),
        num_frames,
        fps,
        audio_stereo: None,
    };

    // 5 s plate (120 frames @ 24 fps, or 150 frames @ 30 fps) plans <= 124 frames, NOT 362!
    let v5_24 = inline_video(120, 24.0);
    assert_eq!(resolve_plate_default_frames(Some(&v5_24)), (5, H3_MIN_FRAMES));
    let v5_30 = inline_video(150, 30.0);
    assert_eq!(resolve_plate_default_frames(Some(&v5_30)), (5, H3_MIN_FRAMES));

    // 8 s plate (192 frames @ 24 fps) aligns to 192 frames (8 s); 20 s clamps to 362 (15 s).
    let v8 = inline_video(192, 24.0);
    assert_eq!(resolve_plate_default_frames(Some(&v8)), (8, 192));
    let v20 = inline_video(480, 24.0);
    assert_eq!(resolve_plate_default_frames(Some(&v20)), (H3_MAX_DURATION_S, H3_MAX_FRAMES));

    // Very short (2 s) plate clamps to H3's trained 5 s (124-frame) minimum; unprobed falls back to 362.
    let v2 = inline_video(48, 24.0);
    assert_eq!(resolve_plate_default_frames(Some(&v2)), (5, H3_MIN_FRAMES));
    assert_eq!(resolve_plate_default_frames(None), (H3_MAX_DURATION_S, H3_MAX_FRAMES));

    // `refresh_plate_frames_from_media` shrinks an unprobed plate edit from 362 -> 124 frames
    // (and shrinks `denoise_geometry().frames` for Stage-2 admission) once the 5 s plate resolves.
    let mut edit_req = MinimaxH3Request::from_payload(
        &json!({
            "plate": "plate_5s.mp4",
            "edit": "vfx_edit",
            "prompt": "Add gentle snowfall."
        }),
        "edit",
        &StagedInputs::new(),
    )
    .unwrap();
    assert_eq!(edit_req.num_frames, H3_MAX_FRAMES);
    edit_req.guide_video = Some(v5_24.clone());
    edit_req.refresh_plate_frames_from_media();
    assert_eq!(edit_req.duration_s, 5);
    assert!(edit_req.num_frames <= H3_MIN_FRAMES);
    assert_eq!(
        MinimaxH3PreparedRequest::Standard(Box::new(edit_req))
            .denoise_geometry()
            .frames,
        H3_MIN_FRAMES
    );

    // Explicit `duration_s` is preserved even when the plate probes shorter.
    let mut explicit_req = MinimaxH3Request::from_payload(
        &json!({
            "plate": "plate_5s.mp4",
            "edit": "vfx_edit",
            "prompt": "Add gentle snowfall.",
            "duration_s": 8
        }),
        "edit",
        &StagedInputs::new(),
    )
    .unwrap();
    explicit_req.guide_video = Some(v5_24);
    explicit_req.refresh_plate_frames_from_media();
    assert_eq!(explicit_req.duration_s, 8);
    assert_eq!(explicit_req.num_frames, frames_for_duration(8).unwrap());
}

#[test]
fn minimax_h3_plugin_warm_session_key_and_validate_before_load_invariants() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::shared(dir.path().join("store")).unwrap();
    let make_ckpt = |tag: &[u8], comp_names: &[&str]| -> Arc<Checkpoint> {
        let obj = store.put_bytes(tag).unwrap();
        let comps: Vec<Component> = comp_names
            .iter()
            .map(|name| Component {
                name: (*name).into(),
                class: ClassRef::new("test", "1", "Comp"),
                config: Config::default(),
                tensors: vec![TfTensor {
                    key: "w".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![1],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 2,
                    }),
                }],
                assets: BTreeMap::new(),
                ..Default::default()
            })
            .collect();
        let header = Header::new(vec![obj], None, comps, Metadata::new()).unwrap();
        let href = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        Arc::new(store.checkpoint_by_digest(&href.sha256).unwrap())
    };

    let fl2va_only = make_ckpt(b"fl2va-01", &["transformer", "vae"]);
    let ref2va_only = make_ckpt(b"ref2va-2", &["ref2va", "vae"]);
    let audio_ck = make_ckpt(b"audio-03", &["audio_vae"]);
    let pdd8_ck = make_ckpt(b"pdd8--04", &["lora"]);
    let orb360_ck = make_ckpt(b"orb36-05", &["lora"]);

    let make_weights = |primary: Arc<Checkpoint>,
                        audio_vae: Option<Arc<Checkpoint>>,
                        pdd8: Option<Arc<Checkpoint>>,
                        extra: &[(&str, Arc<Checkpoint>)]| {
        let mut w = WeightSlots::new();
        w.insert_checkpoint("primary", Arc::clone(&primary), Some("transformer".into()));
        w.insert_checkpoint("transformer", Arc::clone(&primary), Some("transformer".into()));
        w.insert_checkpoint("vae", primary, Some("vae".into()));
        if let Some(a) = audio_vae {
            w.insert_checkpoint("audio_vae", a, Some("audio_vae".into()));
        }
        if let Some(p) = pdd8 {
            w.insert_checkpoint("pdd8", p, None);
        }
        for (k, ck) in extra {
            w.insert_checkpoint(*k, Arc::clone(ck), None);
        }
        w
    };

    let plugin = MinimaxH3Plugin::new();
    let meta = PrepareMeta::default();
    let gen_fl2va = plugin
        .prepare_wire("generate", json!({"prompt": "wind over alpine ridge", "turbo": true}), &meta)
        .unwrap();
    let gen_fl2va_no_turbo = plugin
        .prepare_wire("generate", json!({"prompt": "wind over alpine ridge", "turbo": false}), &meta)
        .unwrap();
    let gen_ref2va = plugin
        .prepare_wire(
            "generate",
            json!({
                "prompt": {
                    "text": "subject <r:hero> walking",
                    "references": [{"kind": "image", "file": {"asset": "r1"}, "label": "hero"}]
                },
                "turbo": false
            }),
            &meta,
        )
        .unwrap();
    let edit_plate = plugin
        .prepare_wire(
            "edit",
            json!({
                "prompt": "add falling cherry blossoms",
                "edit": "vfx_edit",
                "plate": {"asset": "v0"},
                "turbo": false
            }),
            &meta,
        )
        .unwrap();
    let upscale_req = plugin
        .prepare_wire("upscale", json!({"video": {"asset": "v0"}, "resolution": "1080p"}), &meta)
        .unwrap();
    let orbit_req = plugin
        .prepare_wire(
            "orbit",
            json!({"image": {"asset": "img0"}, "prompt": "smooth 360 orbit"}),
            &meta,
        )
        .unwrap();

    // P1-2a: When `audio_vae` IS bound, FL2VA `generate` and `upscale` produce identical WarmSessionKeySpec.
    let w_audio = make_weights(
        Arc::clone(&fl2va_only),
        Some(Arc::clone(&audio_ck)),
        Some(Arc::clone(&pdd8_ck)),
        &[],
    );
    let k_gen_audio = ModelPlugin::warm_session_key(&plugin, &gen_fl2va, &w_audio, InferenceProfile::Fast).unwrap();
    let k_up_audio = ModelPlugin::warm_session_key(&plugin, &upscale_req, &w_audio, InferenceProfile::Fast).unwrap();
    assert_eq!(k_gen_audio, k_up_audio);
    assert!(!k_gen_audio.extra_flags.contains_key("require_audio_vae"));

    // P1-2b: When `audio_vae` is NOT bound, `generate` ("1") vs `upscale` ("0") disambiguate cleanly.
    let w_no_audio = make_weights(Arc::clone(&fl2va_only), None, Some(Arc::clone(&pdd8_ck)), &[]);
    let k_gen_no = ModelPlugin::warm_session_key(&plugin, &gen_fl2va, &w_no_audio, InferenceProfile::Fast).unwrap();
    let k_up_no = ModelPlugin::warm_session_key(&plugin, &upscale_req, &w_no_audio, InferenceProfile::Fast).unwrap();
    assert_ne!(k_gen_no, k_up_no);
    assert_eq!(k_gen_no.extra_flags.get("require_audio_vae").map(String::as_str), Some("1"));
    assert_eq!(k_up_no.extra_flags.get("require_audio_vae").map(String::as_str), Some("0"));

    // P1-1: `requested_trunk` stays distinct from `effective_trunk`.
    let k_ref_fb = ModelPlugin::warm_session_key(&plugin, &gen_ref2va, &w_audio, InferenceProfile::Fast).unwrap();
    assert_eq!(k_ref_fb.extra_flags.get("effective_trunk").map(String::as_str), Some("Fl2va"));
    assert_eq!(k_ref_fb.extra_flags.get("requested_trunk").map(String::as_str), Some("Ref2va"));

    // P2-1: `validate_before_load` fails fast on missing pdd8, plate LoRA, orb360 LoRA, or upscale trunk.
    let w_no_pdd8 = make_weights(Arc::clone(&fl2va_only), Some(Arc::clone(&audio_ck)), None, &[]);
    assert!(ModelPlugin::validate_before_load(&plugin, &gen_fl2va, &w_no_pdd8).is_err());
    assert!(ModelPlugin::validate_before_load(&plugin, &gen_fl2va_no_turbo, &w_no_pdd8).is_ok());
    let plate_err = ModelPlugin::validate_before_load(&plugin, &edit_plate, &w_audio)
        .expect_err("edit plate without bound adapter must fail fast");
    assert!(plate_err.to_string().contains("vfx_edit"));
    assert!(ModelPlugin::validate_before_load(&plugin, &orbit_req, &w_audio).is_err());

    let w_orbit_ok = make_weights(
        Arc::clone(&fl2va_only),
        Some(Arc::clone(&audio_ck)),
        Some(Arc::clone(&pdd8_ck)),
        &[("orbit.models.lora", Arc::clone(&orb360_ck))],
    );
    assert!(ModelPlugin::validate_before_load(&plugin, &orbit_req, &w_orbit_ok).is_ok());

    let w_ref2va_only = make_weights(
        Arc::clone(&ref2va_only),
        Some(Arc::clone(&audio_ck)),
        Some(Arc::clone(&pdd8_ck)),
        &[],
    );
    let up_err = ModelPlugin::validate_before_load(&plugin, &upscale_req, &w_ref2va_only)
        .expect_err("upscale without FL2VA transformer must fail fast");
    assert!(up_err.to_string().contains("transformer"));
    assert!(ModelPlugin::validate_before_load(&plugin, &upscale_req, &w_audio).is_ok());

    // Sanity check `h3_trunk_need_set` returns None when no side-file AdaLN index is present.
    assert!(h3_trunk_need_set(&fl2va_only, "transformer").unwrap().is_none());
    let parsed_orbit = OrbitRequest::from_payload(
        &json!({"image": {"asset": "img0"}, "prompt": "orbit"}),
        "orbit",
        &StagedInputs::new(),
    )
    .unwrap();
    assert_eq!(parsed_orbit.prompt, "orbit");
    let orbit_retired_err = OrbitRequest::from_payload(
        &json!({"image": {"asset": "img0"}, "instructions": "orbit"}),
        "orbit",
        &StagedInputs::new(),
    )
    .expect_err("OrbitRequest must refuse retired `instructions`");
    assert!(orbit_retired_err.contains("retired"), "got: {orbit_retired_err}");
}

#[test]
fn h3_reference_memo_lru_eviction_key_sensitivity_and_non_finite_guard() {
    let make_key = |vae: &str, width: u32, pixels: &[u8]| H3ReferenceMemoKey {
        vae_identity: vae.to_owned(),
        device_kind: "cuda",
        encoder_dtype: "bf16",
        num_frames: 1,
        height: 64,
        width,
        v_channels: 24,
        seed: 42,
        pixels_sha256: sha256_digest(pixels),
    };

    let mut memo = H3ReferenceMemo::new(2, 32);
    let k1 = make_key("vae_a:vae", 64, &[1, 2, 3]);
    let k2 = make_key("vae_a:vae", 64, &[4, 5, 6]);
    let k3 = make_key("vae_b:vae", 64, &[1, 2, 3]);
    let k4 = make_key("vae_a:vae", 96, &[1, 2, 3]);

    assert!(memo.get(&k1).is_none());
    assert_eq!(memo.stats(), (0, 1));

    // Non-finite latents must never enter the memo.
    memo.insert(k1.clone(), [1, 24, 1, 2, 2], vec![0.0, f32::NAN, 1.0, 2.0]);
    assert_eq!(memo.len(), 0);
    assert_eq!(memo.total_bytes(), 0);

    memo.insert(k1.clone(), [1, 24, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    memo.insert(k2.clone(), [1, 24, 1, 2, 2], vec![5.0, 6.0, 7.0, 8.0]);
    assert_eq!(memo.len(), 2);
    assert_eq!(memo.total_bytes(), 32);

    assert_eq!(memo.get(&k1), Some(([1, 24, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0])));
    assert!(memo.get_if_present(&k3).is_none());
    assert_eq!(memo.stats(), (1, 1));
    assert!(memo.get(&k4).is_none());
    assert_eq!(memo.stats(), (1, 2));

    // Inserting k3 evicts LRU k2 while retaining MRU k1.
    memo.insert(k3.clone(), [1, 24, 1, 2, 2], vec![9.0, 10.0, 11.0, 12.0]);
    assert_eq!(memo.len(), 2);
    assert_eq!(memo.total_bytes(), 32);
    assert!(memo.get_if_present(&k2).is_none());
    assert_eq!(
        memo.get_if_present(&k1),
        Some(([1, 24, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]))
    );
    assert_eq!(
        memo.get_if_present(&k3),
        Some(([1, 24, 1, 2, 2], vec![9.0, 10.0, 11.0, 12.0]))
    );
}

#[test]
fn minimax_h3_staged_string_and_object_refs_match_in_arrays_and_maps_and_reject_invalid() {
    use cozy_plugin_spec::SchemaError;
    use strassen_model::ModelError;

    let d1 = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let d2 = "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let staged = make_staged(&[
        (d1, MediaKind::Image, "/spool/hero.png"),
        (d2, MediaKind::Image, "/spool/prop.png"),
    ]);
    let (plugin, meta) = (MinimaxH3Plugin::new(), PrepareMeta::default());

    // 1. Array container: staged strings vs typed objects vs typeless objects parse identically.
    let arr_str = json!({ "prompt": { "text": "<Image 1> holds <Image 2>.", "references": [d1, d2] } });
    let arr_obj = json!({ "prompt": { "text": "<Image 1> holds <Image 2>.", "references": [
        { "type": "image", "file": d1 }, { "type": "image", "file": d2 }
    ] } });
    let arr_bare = json!({ "prompt": { "text": "<Image 1> holds <Image 2>.", "references": [
        { "file": d1 }, { "file": d2 }
    ] } });
    let (r_as, r_ao, r_ab) = (
        MinimaxH3Request::from_payload(&arr_str, "generate", &staged).unwrap(),
        MinimaxH3Request::from_payload(&arr_obj, "generate", &staged).unwrap(),
        MinimaxH3Request::from_payload(&arr_bare, "generate", &staged).unwrap(),
    );
    assert_eq!((&r_as.references, &r_as.effective_prompt), (&r_ao.references, &r_ao.effective_prompt));
    assert_eq!((&r_as.references, &r_as.effective_prompt), (&r_ab.references, &r_ab.effective_prompt));
    assert_eq!((r_as.references.len(), r_as.qwen3vl_mode_str(), r_as.target_trunk()), (2, "ref2va", MinimaxH3Variant::Ref2va));

    // 2. Map container: staged strings vs objects preserve exact key names, order, and Ref2VA routing.
    let map_str = json!({ "prompt": { "text": "<Hero> carries <Lantern>.", "references": { "Hero": d1, "Lantern": d2 } } });
    let map_obj = json!({ "prompt": { "text": "<Hero> carries <Lantern>.", "references": {
        "Hero": { "type": "image", "file": d1 }, "Lantern": { "type": "image", "file": d2 }
    } } });
    let (r_ms, r_mo) = (
        MinimaxH3Request::from_payload(&map_str, "generate", &staged).unwrap(),
        MinimaxH3Request::from_payload(&map_obj, "generate", &staged).unwrap(),
    );
    assert_eq!((&r_ms.references, &r_ms.effective_prompt), (&r_mo.references, &r_mo.effective_prompt));
    assert!(r_ms.effective_prompt.contains("<Hero>") && r_ms.effective_prompt.contains("<Lantern>"));
    assert_eq!((r_ms.qwen3vl_mode_str(), r_ms.target_trunk()), ("ref2va", MinimaxH3Variant::Ref2va));

    // 3. Full `ModelPlugin::prepare` + `resolve_staged_prepared` routes strings identically to objects.
    let mut p_str = ModelPlugin::prepare(&plugin, "generate", map_str, &meta).unwrap();
    let mut p_obj = ModelPlugin::prepare(&plugin, "generate", map_obj, &meta).unwrap();
    assert!(p_str.text_pre_encode.is_none());
    assert_eq!((&p_str.variant_override, &p_str.geometry), (&p_obj.variant_override, &p_obj.geometry));
    assert_eq!(p_str.features.get("qwen3vl_mode"), Some(&json!("ref2va")));
    assert_eq!(p_str.features.get("trunk"), Some(&json!("transformer_ref")));
    ModelPlugin::resolve_staged_prepared(&plugin, &mut p_str, &staged).unwrap();
    ModelPlugin::resolve_staged_prepared(&plugin, &mut p_obj, &staged).unwrap();
    let (MinimaxH3PreparedRequest::Standard(rs), MinimaxH3PreparedRequest::Standard(ro)) = (
        p_str.request.downcast_ref::<MinimaxH3PreparedRequest>().unwrap(),
        p_obj.request.downcast_ref::<MinimaxH3PreparedRequest>().unwrap(),
    ) else { panic!("expected Standard") };
    assert_eq!((&rs.references, &rs.effective_prompt), (&ro.references, &ro.effective_prompt));

    // 4. Staged kind mismatch on bare string ref fails explicitly instead of misdecoding.
    let mut p_bad = ModelPlugin::prepare(&plugin, "generate", arr_str, &meta).unwrap();
    let wrong_kind = make_staged(&[(d1, MediaKind::Video, "/spool/c.mp4"), (d2, MediaKind::Image, "/spool/p.png")]);
    let mismatch = ModelPlugin::resolve_staged_prepared(&plugin, &mut p_bad, &wrong_kind).unwrap_err();
    assert!(matches!(mismatch, ModelError::Schema(SchemaError::StagedMediaKindMismatch { .. })));

    // 5. Empty strings and `null` map entries are skipped consistently with `PromptInput` schema,
    //    while unresolved non-empty IDs and malformed types still error strictly!
    for skipped_only in [
        json!({ "prompt": { "text": "x", "references": [""] } }),
        json!({ "prompt": { "text": "x", "references": ["   "] } }),
        json!({ "prompt": { "text": "x", "references": { "Hero": "" } } }),
        json!({ "prompt": { "text": "x", "references": { "Hero": null } } }),
    ] {
        let req = MinimaxH3Request::from_payload(&skipped_only, "generate", &staged)
            .unwrap_or_else(|e| panic!("expected skipped ref for {skipped_only}, got err: {e}"));
        assert!(req.references.is_empty(), "expected 0 refs for {skipped_only}");
    }
    let mixed_arr = MinimaxH3Request::from_payload(&json!({ "prompt": { "text": "<Image 1>", "references": ["", d1] } }), "generate", &staged).unwrap();
    let mixed_map = MinimaxH3Request::from_payload(&json!({ "prompt": { "text": "<Hero>", "references": { "Skip": null, "Blank": " ", "Hero": d1 } } }), "generate", &staged).unwrap();
    assert_eq!((mixed_arr.references.len(), mixed_map.references.len()), (1, 1));
    let mut p_unresolved = ModelPlugin::prepare(
        &plugin, "generate", json!({ "prompt": { "text": "<Hero>", "references": { "Hero": "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc" } } }), &meta,
    ).unwrap();
    assert!(ModelPlugin::resolve_staged_prepared(&plugin, &mut p_unresolved, &staged).is_err());

    for bad in [
        json!({ "prompt": { "text": "x", "references": [123] } }),
        json!({ "prompt": { "text": "x", "references": [null] } }),
        json!({ "prompt": { "text": "x", "references": ["data:image/png;base64,AA=="] } }),
        json!({ "prompt": { "text": "x", "references": [{}] } }),
        json!({ "prompt": { "text": "x", "references": { "Hero": 42 } } }),
        json!({ "prompt": { "text": "x", "references": "not-a-container" } }),
    ] {
        assert!(MinimaxH3Request::from_payload(&bad, "generate", &staged).is_err(), "expected Err for {bad}");
    }
}

#[test]
fn minimax_h3_guide_window_matches_across_admission_decode_vae_and_packing() {
    use strassen_model::plugin::DryRunOptions;
    use crate::plugin::resolve_h3_dry_run_plan;
    use crate::plugin_video_exec::decode_video_source;
    use crate::plugin_video_req::H3GuideWindow;
    use crate::ref2va::{
        DeterministicNormalRng, GuideLatentInput, Ref2VaPackedPlan, VisualConditionLatent,
        pack_ref2va_noised_latents,
    };
    use crate::video_vae::{CLIP_LENGTH, TOKEN_DROP, TOKENS_CHUNK_SIZE, TemporalEncodePlan};
    use crate::{
        H3_AUDIO_CHANNELS, H3_AUDIO_SAMPLING_RATE, H3_FPS, H3_PATCH_SIZE,
        H3_VAE_SPATIAL_COMPRESSION, audio_latent_num_frames, video_latent_num_frames,
    };

    let (plugin, meta, slots) = (MinimaxH3Plugin::new(), PrepareMeta::default(), WeightSlots::new());
    let (w, h) = (64u32, 64u32);
    let (lh, lw) = (h / H3_VAE_SPATIAL_COMPRESSION, w / H3_VAE_SPATIAL_COMPRESSION);
    let cases = [
        ("20s_def_aud", 480usize, 24.0f64, None, true, H3_MAX_FRAMES, 107u32),
        ("20s_def_no_aud", 480, 24.0, None, false, H3_MAX_FRAMES, 107),
        ("20s_30fps_aud", 600, 30.0, None, true, H3_MAX_FRAMES, 107),
        ("8s_cap5s_aud", 192, 24.0, Some(5u32), true, H3_MIN_FRAMES, 37),
        ("8s_cap5s_no_aud", 192, 24.0, Some(5u32), false, H3_MIN_FRAMES, 37),
    ];

    for (label, src_frames, src_fps, explicit_dur, with_audio, exp_target, exp_lat) in cases {
        let samples = (((src_frames as f64) / src_fps) * f64::from(H3_AUDIO_SAMPLING_RATE)).round() as usize;
        let guide = MediaSource::InlineVideo {
            width: w, height: h,
            rgb_frames: vec![128u8; src_frames * (w as usize) * (h as usize) * 3],
            num_frames: src_frames, fps: src_fps,
            audio_stereo: with_audio.then(|| (vec![0.1f32; samples], vec![-0.1f32; samples])),
        };
        let mut payload = json!({ "plate": "p.mp4", "edit": "vfx_edit", "prompt": "Snow.", "width": w, "height": h });
        if let Some(d) = explicit_dur { payload["duration_s"] = json!(d); }
        let mut prep = ModelPlugin::prepare(&plugin, "edit", payload, &meta).unwrap();
        let req_num_frames = {
            let MinimaxH3PreparedRequest::Standard(req) =
                prep.request.downcast_mut::<MinimaxH3PreparedRequest>().unwrap()
            else { panic!("expected Standard") };
            req.guide_video = Some(guide.clone());
            req.width = w;
            req.height = h;
            req.refresh_plate_frames_from_media();
            req.num_frames
        };
        let geom = prep.request.downcast_ref::<MinimaxH3PreparedRequest>().unwrap().denoise_geometry().with_text_tokens(4);
        prep.geometry = Some(geom);

        let gw = H3GuideWindow::resolve(
            req_num_frames,
            guide.probe_video_24fps_frame_count().map(|(c, _)| c),
            guide.probe_video_has_audio().unwrap(),
        );
        let target_aud_rows = (audio_latent_num_frames(exp_target) as usize) * (H3_AUDIO_CHANNELS as usize);
        let exp_guide_aud_rows = if with_audio { target_aud_rows } else { 0 };
        assert_eq!((gw.target_frames, gw.guide_frames, gw.guide_video_latents, gw.guide_audio_rows), (exp_target, exp_target, exp_lat, exp_guide_aud_rows), "{label}");
        assert_eq!(gw.target_video_latents, video_latent_num_frames(exp_target).unwrap(), "{label}");

        // Admission matches guide video latents AND guide audio rows.
        let adm = resolve_h3_dry_run_plan(SmArch::Sm89, &geom, &slots, Some(&prep), &DryRunOptions::default(), false).unwrap();
        assert_eq!(adm.geom.audio_tokens, target_aud_rows + exp_guide_aud_rows, "{label}");

        // Windowed decode trims video frames & stereo PCM to admitted cap before VAE encode.
        let decoded = decode_video_source(&guide, w, h, true, true, Some(gw.target_frames as usize)).unwrap();
        assert_eq!(decoded.num_frames, exp_target as usize, "{label}");
        let max_pcm = ((f64::from(exp_target) / f64::from(H3_FPS)) * f64::from(H3_AUDIO_SAMPLING_RATE)).round() as usize;
        assert_eq!(decoded.audio_stereo.as_ref().map(|(l, r)| (l.len(), r.len())), with_audio.then_some((max_pcm, max_pcm)), "{label}");

        // VAE temporal encode produces <= target latent frames (107 <= 107, 37 <= 37).
        let enc_plan = TemporalEncodePlan::build(decoded.num_frames, CLIP_LENGTH, TOKEN_DROP).unwrap();
        let vae_lat = enc_plan.num_clips * TOKENS_CHUNK_SIZE - enc_plan.token_drop;
        assert_eq!(vae_lat, exp_lat as usize, "{label}");

        // Ref2VA packing succeeds and matches admission token & audio row counts identically.
        let mut plan = Ref2VaPackedPlan::build(&[1u8; 4], &[], w, h, gw.target_frames, H3_PATCH_SIZE, 24 * (H3_PATCH_SIZE[1] * H3_PATCH_SIZE[2]) as usize, 32).unwrap();
        let guide_lat = vec![0.0f32; 24 * vae_lat * (lh as usize) * (lw as usize)];
        let guide_aud = with_audio.then(|| vec![0.0f32; gw.guide_audio_rows * 32]);
        let mut rng = DeterministicNormalRng::new(42);
        let (packed_rows, _) = pack_ref2va_noised_latents(
            &mut plan, &mut rng, &[], &[],
            Some(GuideLatentInput {
                video: VisualConditionLatent { shape: [1, 24, vae_lat, lh as usize, lw as usize], data: &guide_lat },
                audio_rows: guide_aud.as_deref(),
            }),
            &[], 24,
        ).expect("trimmed guide must pack cleanly");
        assert!(packed_rows > 0, "{label}");
        assert_eq!((plan.num_condition_audio_rows, plan.audio_indices.len(), plan.position_ids.len()), (exp_guide_aud_rows, adm.geom.audio_tokens, adm.geom.total_tokens), "{label}");
    }
}

#[test]
fn minimax_h3_retake_resolves_ref2va_mode_once_and_reformats_alignment_without_corrupting_prose() {
    use crate::plugin_video_req::{H3ExecutionMode, build_minimax_h3_qwen3vl_text_request};
    let empty = StagedInputs::new();

    // (a) Retake uses Ref2VA consistently across formatting, Qwen3-VL encoder, and trunk.
    for (ep, payload) in [
        ("retake", json!({ "prompt": "Replace glass with lantern.", "video": "c.mp4", "start_s": 1.0, "end_s": 3.0 })),
        ("generate", json!({ "prompt": "[summary]\nSteady hold.", "retake": [1.0, 3.0], "source_video": "c.mp4", "first_frame": "f.png" })),
    ] {
        let (prep, pre_enc) = parse_minimax_h3_wire_request(ep, &payload, &empty, "").unwrap();
        assert!(pre_enc.is_none());
        let MinimaxH3PreparedRequest::Standard(req) = prep else { panic!("expected Standard") };
        assert_eq!((req.execution_mode(), req.qwen3vl_mode_str(), req.target_trunk()), (H3ExecutionMode::Ref2va, "ref2va", MinimaxH3Variant::Ref2va));
        assert!(!req.effective_prompt.contains("integrated_multimodal_description:") && !req.effective_prompt.contains("For the target video, at 0.00 seconds"));
        assert!(req.effective_prompt.ends_with("non_diegetic_music:\nN/A"));
        let enc = build_minimax_h3_qwen3vl_text_request(req.effective_prompt.clone(), req.qwen3vl_mode_str(), Vec::new(), None);
        assert_eq!((enc.qwen3vl_mode.as_deref(), enc.prompt.as_str()), (Some("ref2va"), req.effective_prompt.as_str()));
    }

    // (b) Ordinary user prose starting with "For the target video," is preserved verbatim in encoder request.
    let prose = "For the target video, a dog runs across a snowy meadow.";
    let t2va = MinimaxH3Request::from_payload(&json!({ "prompt": prose, "duration_s": 5 }), "generate", &empty).unwrap();
    let enc_prose = build_minimax_h3_qwen3vl_text_request(t2va.effective_prompt.clone(), t2va.qwen3vl_mode_str(), Vec::new(), None);
    assert_eq!(enc_prose.qwen3vl_mode.as_deref(), Some("t2va"));
    assert_eq!(enc_prose.prompt, format!("integrated_multimodal_description: {prose}\n\nnon_diegetic_music: N/A"));

    // (c) Re-formatting an already-formatted FL2VA prompt updates frames/duration accurately
    //     (and strips the stale base alignment line when switching to Ref2VA retake).
    let fl8 = MinimaxH3Request::from_payload(
        &json!({ "prompt": "[Shot 1] Opens umbrella. [Shot 2] Steps under awning.", "first_frame": "f1.png", "last_frame": "f2.png", "duration_s": 8 }),
        "generate", &empty,
    ).unwrap();
    let fl12 = MinimaxH3Request::from_payload(
        &json!({ "prompt": fl8.effective_prompt, "first_frame": "f1.png", "last_frame": "f2.png", "duration_s": 12 }),
        "generate", &empty,
    ).unwrap();
    let enc12 = build_minimax_h3_qwen3vl_text_request(fl12.effective_prompt.clone(), fl12.qwen3vl_mode_str(), Vec::new(), None);
    assert_eq!(enc12.qwen3vl_mode.as_deref(), Some("fl2va"));
    assert!(enc12.prompt.contains("Shot 2) aligns with the 12.00-second mark") && !enc12.prompt.contains("8.00-second mark"));

    let ret = MinimaxH3Request::from_payload(
        &json!({ "prompt": fl12.effective_prompt, "video": "c.mp4", "start_s": 2.0, "end_s": 4.0 }),
        "retake", &empty,
    ).unwrap();
    let enc_ret = build_minimax_h3_qwen3vl_text_request(ret.effective_prompt.clone(), ret.qwen3vl_mode_str(), Vec::new(), None);
    assert_eq!(enc_ret.qwen3vl_mode.as_deref(), Some("ref2va"));
    assert!(enc_ret.prompt.starts_with("detailed_description:\n[Shot 1]") && !enc_ret.prompt.contains("aligns with"));
}

/// xs-282: the H3 wire parser takes `steps`, never Diffusers' `num_inference_steps`.
#[test]
fn minimax_h3_wire_takes_steps_not_num_inference_steps() {
    let empty = StagedInputs::new();
    for bad in [
        json!({ "prompt": "A fox crosses fresh snow.", "num_inference_steps": 30 }),
        json!({ "prompt": "A fox crosses fresh snow.", "steps": 30, "num_inference_steps": 30 }),
    ] {
        let err = parse_minimax_h3_wire_request("generate", &bad, &empty, "").unwrap_err();
        assert!(err.contains("num_inference_steps"), "{err}");
    }
    let (prep, _) =
        parse_minimax_h3_wire_request("generate", &json!({ "prompt": "A fox crosses fresh snow.", "steps": 30 }), &empty, "").unwrap();
    let MinimaxH3PreparedRequest::Standard(req) = prep else { panic!("expected Standard") };
    assert_eq!(req.steps, 30);
}
