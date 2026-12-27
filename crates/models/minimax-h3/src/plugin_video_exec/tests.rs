use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use cozy_model_catalog::models::minimax_h3::VideoCompositeMode;
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, InferenceProfile, LoraSet};
use strassen::author::{AuthorError, CheckpointWeightStore, MediaInfo, MediaKind};
use strassen::exec::ExecError;
use strassen::prelude::*;
use strassen_media::mux::{
    Mp4AudioConfig, Mp4Probe, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, ffmpeg_available,
    mux_rgb8_mp4_bytes,
};
use strassen_media::video_composite::VideoCompositeReport;
use strassen_model::tiled_vae::decode_tiled_distributed;
use strassen_model::{ModelError, WeightSlots};

use super::adapters::{
    BoundH3Plate, H3RequestAdapterBundle, is_orbit_bridge_kept_adapter,
    orbit_bridge_loras_without_orb360, resolve_h3_request_adapters,
};
use super::audio::{
    H3_AUDIO_DEFAULT_HOP, extract_h3_carried_audio_lead_in, sound_for_latents, with_source_sound,
};
use super::av_context::export_h3_av_context_sidecar;
use super::composite::over_its_source;
use super::pause_packet::H3PostDenoiseMeta;
use super::step_rows::{reference_image_vision_tokens, reference_video_vision_tokens};
use super::upscale::upscale_window_step_attention_policy;
use super::{
    H3_ADAPTER_BUNDLE_RESOURCE_KEY, H3DecodedMuxResult, H3InputPreparation, H3ResumePolicy, VideoFor,
    decode_all_reference_media, first_delivered_frame, h3_vae_latent_pixel_ranges, invalid_op,
    prepare_or_resume_h3_inputs, resolve_video_source_grid, ticks_before,
};
use crate::checkpoints::{H3ReferenceMemo, H3ReferenceMemoKey};
use crate::continuation::{
    AUDIO_TICKS, AVContext, AVContextAudio, AVContextVideo, CONTEXT_FRAMES, Carry, Rational,
};
use crate::orbit::{orbit_mp4_config, plan_bridged_loop, splice_bridged_rgb8_frames};
use crate::plates::{H3AdapterStack, PlateMode};
use crate::plugin_video_req::{
    H3ReferenceInput, MediaSource, MinimaxH3PreparedRequest, MinimaxH3Request, PickupRequest,
    h3_upscale_sparse_schedule,
};
use crate::ref2va::{
    H3_QWEN_VIDEO_SAMPLE_FPS, RefKind, clip_canvas_size, slice_trailing_stereo_audio_latent_ticks,
};
use crate::runner::H3DenoiseOutput;
use crate::{H3_AUDIO_SAMPLING_RATE, MinimaxH3Config, MinimaxH3Modulation};

#[test]
fn reference_video_admission_budget_matches_qwen3_vl_layout_rows() {
    let mut cfg = qwen_lm::qwen3_vl::Qwen3VlVisionConfig::default_layout_config();
    cfg.video_sample_fps = Some(H3_QWEN_VIDEO_SAMPLE_FPS);

    for (w, h, expected_rows_per_pair) in [(128u32, 128u32, 64usize), (512u32, 512u32, 256usize)] {
        for (frames, expected_pairs) in [(24u32, 1usize), (25u32, 2usize), (36u32, 2usize)] {
            let info = MediaInfo {
                kind: MediaKind::Video,
                width: w,
                height: h,
                frames,
                fps: 24.0,
                sample_fps: Some(H3_QWEN_VIDEO_SAMPLE_FPS as f32),
                frame_times: (0..frames).map(|i| f64::from(i) / 24.0).collect(),
                samples: 0,
                sample_rate: 0,
                channels: 3,
            };
            let layout = qwen_lm::qwen3_vl::vl_layout_with_config(&cfg, &info).unwrap();
            let layout_rows: usize = layout
                .pieces
                .iter()
                .filter_map(|p| match p {
                    strassen::author::MediaPiece::Span { rows, .. } => Some(*rows as usize),
                    _ => None,
                })
                .sum();
            let admission_rows = reference_video_vision_tokens(w, h, frames as usize, 24.0);
            assert_eq!(admission_rows, expected_pairs * expected_rows_per_pair);
            assert_eq!(
                admission_rows, layout_rows,
                "admission row budget must match Qwen3-VL layout rows for {w}x{h} {frames}f @ 24fps"
            );
        }
    }
}

#[test]
fn a_pickup_hears_its_sound_from_the_first_delivered_frame_on() {
    use cozy_plugin_spec::ModelInputs as _;
    let input = cozy_model_catalog::models::minimax_h3::GenerateInput::from_wire_value(json!({"prompt": {"text": "She sings on."}})).unwrap();
    let Ok(MinimaxH3PreparedRequest::Standard(mut req)) = crate::plugin_video_req::prepare_generate_request(&input, (None, None)) else { panic!() };
    assert_eq!(first_delivered_frame(&req, Carry::NONE, false, None), 0);
    for frames in CONTEXT_FRAMES {
        let carried = Carry::new(frames, true).unwrap();
        let pickup = |joined| crate::plugin_video_req::PickupRequest { take_video: None, start_s: 4.0, carry_frames: frames, carry_audio: true, joined };
        req.pickup = Some(pickup(false));
        assert_eq!(first_delivered_frame(&req, carried, false, None), frames as usize);
        // One frame before the cut, for the sound to cross over.
        req.pickup = Some(pickup(true));
        let first = first_delivered_frame(&req, carried, false, None);
        assert_eq!(first, frames as usize - 1);
        let (tick, silence) = ticks_before(first);
        let heard_at = (tick * 800 + silence) as f64 / 32_000.0;
        assert!(silence < 800 && (heard_at - first as f64 / 24.0).abs() < 1.0 / 32_000.0, "{frames}: {heard_at}");
    }
    assert_eq!(ticks_before(0), (0, 0));
}

#[test]
fn latents_without_sound_go_on_with_their_takes_to_the_sample() {
    let dir = tempfile::tempdir().unwrap();
    // Eight seconds that rise from 200 to 3,000 Hz: one sample earlier or later is far off everywhere.
    let rate = f64::from(H3_AUDIO_SAMPLING_RATE);
    let sweep = |at: usize| {
        let t = at as f64 / rate;
        (0.4 * (std::f64::consts::TAU * (200.0 * t + 175.0 * t * t)).sin()) as f32
    };
    let left: Vec<f32> = (0..8 * H3_AUDIO_SAMPLING_RATE as usize).map(sweep).collect();
    let right: Vec<f32> = left.iter().map(|v| -0.5 * v).collect();
    let take = dir.path().join("take.mp4");
    let mut config = Mp4StreamWriterConfig::new(&take, 64, 64).with_fps(24).with_preset("ultrafast");
    config.audio = Mp4AudioConfig { sample_rate: H3_AUDIO_SAMPLING_RATE, bitrate_kbps: 192 };
    let mut writer = Mp4StreamWriter::start(config, Some((&left, &right))).unwrap();
    writer.push_rgb8_chunk(&vec![90; 64 * 64 * 3 * 192], 192).unwrap();
    writer.finish().unwrap();

    let manifest = r#"{"model_manifest":"sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#;
    let video = AVContextVideo { shape: [1, 24, 12, 4, 4], data: vec![0.0; 24 * 12 * 16] };
    let mut latents = AVContext::new(Some(video), None, Rational::from_int(0), manifest).unwrap();
    for start_s in [8.0, 6.25] {
        let pickup = PickupRequest { take_video: Some(MediaSource::Staged(take.clone())), start_s, carry_frames: 22, carry_audio: true, joined: true };
        let (l, r) = sound_for_latents(&latents, Some(&pickup), H3_AUDIO_DEFAULT_HOP).unwrap().unwrap();
        assert_eq!((l.len(), r.len()), (5 * 32_000, 5 * 32_000), "at {start_s} s");
        let from = (start_s * rate) as usize - l.len();
        for (i, (l, r)) in l.iter().zip(&r).enumerate() {
            let was = sweep(from + i);
            assert!((l - was).abs() < 0.01 && (r + 0.5 * was).abs() < 0.01, "at {start_s} s, sample {i}: {l} and {r}, was {was}");
        }
    }

    let pickup = PickupRequest { take_video: Some(MediaSource::Staged(take)), start_s: 8.0, carry_frames: 22, carry_audio: true, joined: true };
    latents.audio = Some(AVContextAudio { shape: [2 * AUDIO_TICKS, 32], data: vec![0.0; 2 * AUDIO_TICKS * 32] });
    assert_eq!(sound_for_latents(&latents, Some(&pickup), H3_AUDIO_DEFAULT_HOP).unwrap(), None, "they have their own");
}

#[test]
fn an_edit_laid_over_its_source_leaves_no_latents_to_go_on_from() {
    use cozy_plugin_spec::ModelInputs as _;
    let input = cozy_model_catalog::models::minimax_h3::GenerateInput::from_wire_value(json!({"prompt": {"text": "A kite over a beach."}})).unwrap();
    let Ok(MinimaxH3PreparedRequest::Standard(mut req)) = crate::plugin_video_req::prepare_generate_request(&input, (None, None)) else {
        panic!("expected Standard request");
    };
    (req.width, req.height) = (128, 128);
    let video: Mp4Probe = serde_json::from_value(json!({
        "width": 128, "height": 128, "fps_num": 24, "fps_den": 1, "frame_count": 124, "duration_secs": null, "has_audio": false, "time_base": [1, 24], "metadata": {},
    })).unwrap();
    let laid_over: VideoCompositeReport = serde_json::from_value(json!({
        "bypassed": false, "frames_processed": 124, "input_src_dims": [256, 256], "input_gen_dims": [128, 128], "output_dims": [256, 256], "measure_dims": [128, 128],
        "active_region": {"x": 0, "y": 0, "width": 256, "height": 256}, "mean_edited_fraction": 0.2, "median_changed_fraction": 0.2, "median_still_fraction": 0.7,
        "median_global_lab_shift": 0.0, "median_global_chroma_shift": 0.0, "median_still_half_residual_de": 0.0, "median_edge_corr": 1.0,
        "mean_ring_lab_shift": [0.0, 0.0, 0.0], "peak_frame_chunk_bytes": 0, "elapsed_ms": 0,
    })).unwrap();
    let left_as_it_is = VideoCompositeReport { bypassed: true, ..laid_over.clone() };
    let mut decoded = H3DecodedMuxResult {
        mp4_bytes: vec![], video, num_frames: 124, seams: vec![], sound_warning: None, composite_warning: None, composite_report: None,
        video_ncthw_f32: vec![0.5; 24 * 37 * 8 * 8], f_lat: 37, h_lat: 8, w_lat: 8,
    };
    let sample = H3DenoiseOutput { target_video_f32: vec![], target_audio_f32: vec![], target_audio_rows: 0, target_audio_cols: 32 };
    let meta = H3PostDenoiseMeta { effective_num_frames: 124, deliver_end_frame: 124, ..Default::default() };
    for (report, there) in [(None, true), (Some(left_as_it_is), true), (Some(laid_over), false)] {
        decoded.composite_report = report;
        let (latents, _) = export_h3_av_context_sidecar(&MinimaxH3Config::fl2va(), &req, &H3RequestAdapterBundle::default(), &sample, &decoded, &meta).unwrap();
        assert_eq!(latents.is_some(), there, "{:?}", decoded.composite_report.as_ref().map(|report| report.bypassed));
    }
}

#[test]
fn a_source_sound_that_cant_be_added_costs_the_sound_and_not_the_video() {
    let dir = tempfile::tempdir().unwrap();
    let (video, source) = (dir.path().join("video.mp4"), dir.path().join("source.mkv"));
    let picture = ["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=160x96:r=24:d=1"];
    let sound = ["-f", "lavfi", "-i", "sine=d=1", "-c:a", "aac"];
    for (args, out) in [(&picture[..], &video), (&[&picture[..], &sound].concat(), &source)] {
        assert!(std::process::Command::new("ffmpeg").args(args).arg(out).status().unwrap().success());
    }
    let (with_sound, warning) = with_source_sound(video.clone(), &source, 1.0, false, &BTreeMap::new());
    assert_eq!(warning, None);
    assert!(Mp4Reader::probe(&with_sound).unwrap().has_audio);

    let mut unknown_codec = fs::read(&source).unwrap();
    let at = unknown_codec.windows(5).position(|name| name == b"A_AAC").unwrap();
    unknown_codec[at..at + 5].copy_from_slice(b"A_XYZ");
    let log = dir.path().join("log");
    let to_log = tracing_subscriber::fmt().with_writer(Arc::new(fs::File::create(&log).unwrap())).finish();
    tracing::subscriber::with_default(to_log, || {
        for broken in [&unknown_codec[..], b"no video"] {
            fs::write(&source, broken).unwrap();
            let (kept, warning) = with_source_sound(video.clone(), &source, 1.0, false, &BTreeMap::new());
            assert_eq!(kept, video);
            assert_eq!(Mp4Reader::probe(&kept).unwrap().frame_count, Some(24));
            assert_eq!(warning.as_deref(), Some("the source's sound couldn't be added, so it's missing here"));
        }
    });
    let said = fs::read_to_string(&log).unwrap();
    assert_eq!(said.matches("the source's sound couldn't be added: ").count(), 2, "{said}");
    assert!(said.contains("ffprobe failed on the source"), "{said}");
    assert!(!said.contains(dir.path().to_str().unwrap()), "{said}");
}

/// The edit is kept if it can't be laid over its source, and its take says why it isn't, or that most of the picture is the source again.
#[test]
fn an_edit_is_kept_and_says_what_became_of_it_over_its_source() {
    let dir = tempfile::tempdir().unwrap();
    let made = |name: &str, size: &str, filter: &str| {
        let out = dir.path().join(name);
        let picture = format!("testsrc2=s={size}:r=24:d=1,lutrgb=r=60+val*0.35:g=60+val*0.35:b=60+val*0.35,{filter}");
        assert!(std::process::Command::new("ffmpeg").args(["-y", "-loglevel", "error", "-f", "lavfi", "-i", &picture]).arg(&out).status().unwrap().success());
        out
    };
    let source = made("source.mp4", "320x192", "null");
    let writer = Mp4StreamWriterConfig::new(dir.path().join("any.mp4"), 320, 192).with_fps(24).with_preset("ultrafast");
    let over = |edit: &Path, source: &Path, mode| over_its_source(edit.to_path_buf(), source, mode, &writer, None);

    let darker = made("darker.mp4", "320x192", "lutrgb=r=val*0.8:g=val*0.8:b=val*0.8");
    let (path, report, said) = over(&darker, &source, VideoCompositeMode::Auto);
    assert!(path != darker && !report.bypassed && report.mean_edited_fraction < 0.5, "{report:?}");
    let again = format!("about {:.0}% of the picture is the source video again. ", (1.0 - report.mean_edited_fraction) * 100.0);
    assert!(said.as_deref().is_some_and(|said| said.starts_with(&again)), "{said:?}, not {again:?}");

    let other_shape = made("tall.mp4", "192x320", "null");
    let (path, report, said) = over(&other_shape, &source, VideoCompositeMode::Auto);
    assert_eq!((path, report.bypassed), (other_shape.clone(), true));
    assert_eq!(said.as_deref(), Some("the edit isn't laid over the source video, as the two have different shapes"));

    let broken = dir.path().join("broken.mp4");
    fs::write(&broken, b"no video").unwrap();
    let log = dir.path().join("log");
    let to_log = tracing_subscriber::fmt().with_writer(Arc::new(fs::File::create(&log).unwrap())).finish();
    let (path, report, said) = tracing::subscriber::with_default(to_log, || {
        over(&darker, &source, VideoCompositeMode::On);
        over(&other_shape, &source, VideoCompositeMode::Auto);
        over(&darker, &broken, VideoCompositeMode::On)
    });
    assert_eq!(path, darker);
    assert_eq!(Mp4Reader::probe(&path).unwrap().frame_count, Some(24));
    assert_eq!(said.as_deref(), Some("the edit couldn't be laid over the source video, so it's here as H3 made it"));
    let (why, folder) = (report.bypass_reason.unwrap(), dir.path().to_str().unwrap());
    assert!(why.contains("the source") && !why.contains(folder), "{why}");
    // Its log lines name no file, and no number of a video.
    let lines = fs::read_to_string(&log).unwrap();
    let said: Vec<_> = lines.lines().filter_map(|line| line.split_once("minimax_h3::plugin_video_exec::composite: ")).map(|(_, said)| said).collect();
    assert_eq!(said, [
        "an edit is laid over its source", "an edit isn't laid over its source, as it doesn't suit it",
        "an edit couldn't be laid over its source (media runtime error)",
    ], "{lines}");
}

#[test]
fn tile_oom_after_partial_output_resets_mp4_writer_and_retries_once_without_duplication() {
    use strassen_media::tiling::CausalTemporalDecodePlan;
    use strassen_model::tiled_vae::{SpatialBlendMode, TiledVaeOomPolicy, TiledVaePlan};
    use strassen_model::{HostAuthorSession, LocalRunHarness};

    if !ffmpeg_available() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let mp4_path = tmp.path().join("retry_test.mp4");
    let mut mp4_cfg = Mp4StreamWriterConfig::new(&mp4_path, 64, 64).with_preset("ultrafast");
    mp4_cfg.fps = 24;
    mp4_cfg.audio = Mp4AudioConfig { sample_rate: H3_AUDIO_SAMPLING_RATE, bitrate_kbps: 128 };
    let temporal = CausalTemporalDecodePlan::with_params(12, 17, 4, 3).unwrap();
    let total_frames = temporal.output_frames; // 39 frames across 2 temporal windows
    let audio_len = ((total_frames as f64 / 24.0) * H3_AUDIO_SAMPLING_RATE as f64).round() as usize;
    let left: Vec<f32> = (0..audio_len).map(|i| (i as f32 * 0.05).sin() * 0.25).collect();
    let right: Vec<f32> = (0..audio_len).map(|i| (i as f32 * 0.07).cos() * 0.25).collect();
    let writer_slot = Some(Mp4StreamWriter::start(mp4_cfg.clone(), Some((&left, &right))).unwrap());

    let latent_shape = [1usize, 3, 12, 4, 4];
    let z = vec![0.1_f32; latent_shape.iter().product()];
    let plan = TiledVaePlan {
        pix_h: 64,
        pix_w: 64,
        out_channels: 3,
        spatial_ratio: 16,
        tile_size_px: None,
        min_overlap_px: 0,
        blend_mode: SpatialBlendMode::EndpointRamp,
        tile_batch_size: 1,
        temporal: Some(temporal),
        pixel_mean: [0.5; 3],
        pixel_std: [0.5; 3],
    };
    let oom = TiledVaeOomPolicy {
        max_retries: 1,
        ..Default::default()
    };

    let mut harness = LocalRunHarness::new();
    let mut host = HostAuthorSession::open_cpu(
        Arc::clone(&harness.engine),
        Arc::new(CheckpointWeightStore::new()),
    )
    .unwrap();
    let mut env = harness.env();
    let mp4_cfg_run = mp4_cfg.clone();
    let (frames_out, emitted_state, reset_count, window_calls, mut writer_slot) = host
        .run_request(&mut env, 1, move |req| {
            Box::pin(async move {
                let mut st = (0usize, 0usize, 0usize, writer_slot);
                let frames = decode_tiled_distributed(
                    req,
                    Some(plan),
                    Some(oom),
                    true,
                    DType::Bf16,
                    Some((&z, latent_shape)),
                    &mut st,
                    |s| {
                        s.0 = 0;
                        s.1 += 1;
                        drop(s.3.take());
                        s.3 = Some(
                            Mp4StreamWriter::start(mp4_cfg_run.clone(), Some((&left, &right)))
                                .map_err(|e| invalid_op("Mp4StreamWriter::start", e))?,
                        );
                        Ok(())
                    },
                    |s, ch| {
                        s.0 += ch.num_frames;
                        s.3.as_mut()
                            .unwrap()
                            .push_rgb8_chunk_owned(ch.data, ch.num_frames)
                            .map_err(|e| invalid_op("push_rgb8_chunk_owned", e))
                    },
                    async |_, s, _, sh| {
                        s.2 += 1;
                        // Window 1 succeeds and streams partial frames; window 2 injects typed OOM!
                        if s.2 == 2 {
                            return Err(AuthorError::Exec(ExecError::OutOfMemory {
                                location: "h3_vit_tile_window_1".into(),
                                requested_bytes: 512 << 20,
                                available_bytes: 128 << 20,
                                short: strassen::Shortage::of(strassen::Memory::Gpu, strassen::ShortAt::Step),
                            }));
                        }
                        let ot = sh[2] * 4;
                        HostTensor::from_f32(&vec![0.0_f32; sh[0] * 3 * ot * 64 * 64], [sh[0], 3, ot, 64, 64])
                    },
                )
                .await?;
                Ok((frames, st.0, st.1, st.2, st.3))
            })
        })
        .expect("single retry after typed tile OOM must succeed");

    assert_eq!(window_calls, 4, "window 0 + OOM window 1 + retried windows 0..2");
    assert_eq!(reset_count, 1, "must reset writer state once on OOM");
    assert_eq!(frames_out, total_frames);
    assert_eq!(emitted_state, total_frames);

    let writer = writer_slot.take().unwrap();
    let summary = writer.finish().unwrap();
    assert_eq!(
        summary.frames_written, total_frames,
        "restarted Mp4StreamWriter must emit exact frames with zero partial-attempt duplication"
    );
    assert_eq!(summary.audio_samples_written, audio_len);
    let probe = Mp4Reader::probe(&mp4_path).unwrap();
    assert_eq!(probe.frame_count, Some(total_frames as u64));
    assert!(probe.has_audio);
}

#[test]
fn codex_64x64_reference_layout_sizing_matches_qwen3_vl_min_pixels() {
    // 64x64 input upscales to `min_pixels = 65_536` (256x256 -> 64 merged tokens, NOT 4!).
    assert_eq!(reference_image_vision_tokens(64, 64), 64);
    assert_eq!(reference_video_vision_tokens(64, 64, 24, 24.0), 64);
    assert_eq!(reference_video_vision_tokens(64, 64, 25, 24.0), 128);
}

#[test]
fn reference_memo_keys_distinguish_checkpoint_dtype_geometry_seed_and_pixels() {
    let mut memo = H3ReferenceMemo::default_bounded();
    let base = H3ReferenceMemoKey {
        vae_identity: "sha256:vae-a".to_owned(),
        device_kind: "cuda",
        encoder_dtype: "fp16",
        num_frames: 24,
        height: 768,
        width: 1344,
        v_channels: 24,
        seed: 42,
        pixels_sha256: [1u8; 32],
    };
    memo.insert(base.clone(), [1, 24, 6, 48, 84], vec![1.25; 8]);
    assert!(memo.get(&base).is_some(), "exact key must hit");

    let mut diff_vae = base.clone();
    diff_vae.vae_identity = "sha256:vae-b".to_owned();
    assert!(memo.get(&diff_vae).is_none(), "distinct checkpoint must miss");

    let mut diff_dtype = base.clone();
    diff_dtype.encoder_dtype = "bf16";
    assert!(memo.get(&diff_dtype).is_none(), "distinct dtype must miss");

    let mut diff_seed = base.clone();
    diff_seed.seed = 43;
    assert!(memo.get(&diff_seed).is_none(), "distinct seed must miss");

    let mut diff_pix = base.clone();
    diff_pix.pixels_sha256 = [2u8; 32];
    assert!(memo.get(&diff_pix).is_none(), "distinct pixels must miss");
}

#[test]
fn minimax_h3_error_preserves_typed_oom_and_cancellation_for_image_decode_retry() {
    let oom = crate::MinimaxH3Error::Author(strassen::author::AuthorError::Exec(
        strassen::exec::ExecError::OutOfMemory {
            location: "h3_image_tile".to_owned(),
            requested_bytes: 512 << 20,
            available_bytes: 128 << 20,
            short: strassen::Shortage::of(strassen::Memory::Gpu, strassen::ShortAt::Step),
        },
    ));
    let ae = oom.into_author_error("h3_image_vae_decode");
    assert!(matches!(
        ae,
        strassen::author::AuthorError::Exec(strassen::exec::ExecError::OutOfMemory { .. })
    ));
    let me = crate::MinimaxH3Error::Author(ae).into_model_error();
    assert!(matches!(
        me,
        ModelError::Strassen(ref err) if strassen_model::is_vram_oom_error(err)
    ));

    let cancel = crate::MinimaxH3Error::Author(strassen::author::AuthorError::Cancelled);
    assert!(matches!(
        cancel.into_author_error("h3_image_vae_decode"),
        strassen::author::AuthorError::Cancelled
    ));
    let cancel_m = crate::MinimaxH3Error::Author(strassen::author::AuthorError::Cancelled)
        .into_model_error();
    assert!(matches!(cancel_m, ModelError::Cancelled));
}

#[test]
fn video_for_reference_and_guide_resolve_identical_downscale_only_768p_grids() {
    for (src_w, src_h, expected) in [
        (3840, 2160, (1344, 768)),
        (1920, 1080, (1344, 768)),
        (1280, 720, (1280, 704)),
        (640, 480, (640, 480)),
        (1080, 1920, (768, 1344)),
        (64, 64, (64, 64)),
    ] {
        let ref_grid = resolve_video_source_grid(src_w, src_h, VideoFor::Reference).unwrap();
        let guide_canvas = clip_canvas_size(src_w, src_h).unwrap();
        let guide_grid = resolve_video_source_grid(
            src_w,
            src_h,
            VideoFor::Guide(guide_canvas.width, guide_canvas.height),
        )
        .unwrap();
        assert_eq!(ref_grid, expected, "Reference grid mismatch for {src_w}x{src_h}");
        assert_eq!(guide_grid, ref_grid, "Guide vs Reference mismatch for {src_w}x{src_h}");
    }
}

#[test]
fn a_trunk_with_adaln_weights_and_tables_computes_turbos_modulation_from_the_weights() {
    use cozy_model_catalog::models::minimax_h3::GenerateInput;
    use cozy_plugin_spec::ModelInputs as _;
    use strassen_model::EntrypointPrepareHints;
    use tensorfs::format::{
        Body, COZY_ARCH_LORA, COZY_ARCH_MINIMAX_H3_DIT, ClassRef, Component, ComponentV2, Config,
        Dtype, GROUP_PINNED_SHARED, GroupKind, GroupMeta, Header, Location, Metadata, Tensor,
    };
    use tensorfs::store::Store;

    use crate::plugin_video_req::prepare_generate_request;

    let dir = tempfile::tempdir().unwrap();
    let store = Store::shared(dir.path().join("store")).unwrap();
    let checkpoint = |name: &str, arch: &str, config: Value, tensors: &[(&str, &[u64])]| {
        let config: Config = serde_json::from_value(config).unwrap();
        let mut sorted_tensors: Vec<(&str, &[u64])> = tensors.to_vec();
        sorted_tensors.sort_by(|a, b| a.0.cmp(b.0));
        let (mut bytes, mut listed) = (Vec::new(), Vec::new());
        for (key, shape) in sorted_tensors {
            let length = 4 * shape.iter().product::<u64>();
            let at = Location { chunk: 0, offset: bytes.len() as u64, length };
            bytes.resize(bytes.len() + (length as usize).next_multiple_of(4096), 0u8);
            listed.push(Tensor { key: key.into(), dtype: Dtype::F32, shape: shape.to_vec(), body: Body::Data(at) });
        }
        let n_tensors = listed.len();
        let class = ClassRef::new("test", "1", name);
        let component = Component { name: name.into(), class, config, tensors: listed, ..Default::default() };
        let chunk = store.put_bytes(&bytes).unwrap();
        let groups = BTreeMap::from([(
            GROUP_PINNED_SHARED,
            GroupMeta {
                kind: GroupKind::PinnedShared,
                aligned_bytes: chunk.length,
            },
        )]);
        let header = Header::new_v2(
            vec![chunk],
            None,
            vec![ComponentV2 {
                component,
                arch: arch.into(),
                groups,
                tensor_groups: vec![GROUP_PINNED_SHARED; n_tensors],
            }],
            Metadata::new(),
        )
        .unwrap();
        let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        Arc::new(store.checkpoint_by_digest(&header.sha256).unwrap())
    };
    // One block of width 4, with tables for the first timestep only.
    let first = crate::pdd::format_f32_hex(1.0).unwrap();
    let make_cfg = |modulation: MinimaxH3Modulation| {
        let mut val = serde_json::to_value(MinimaxH3Config {
            num_layers: 1,
            hidden_size: 4,
            attention_head_dim: 8,
            num_attention_heads: 1,
            rope_freq_dim: 1,
            modulation,
            ..MinimaxH3Config::fl2va()
        })
        .unwrap();
        val.as_object_mut().unwrap().insert(
            "table_keys".into(),
            serde_json::json!({
                "final_normalization": [{"index": 0, "timestep": first}],
                "block_modulation": [{"index": 0, "timestep": first, "modality": "video"}],
            }),
        );
        val
    };
    let weights: (&str, &[u64]) = ("transformer_blocks.0.adaln_proj.linear.weight", &[24, 4]);
    let tables: [(&str, &[u64]); 2] =
        [("transformer_blocks.0.adaln_proj.table", &[1, 6, 4]), ("norm_out.table", &[1, 2, 4])];
    let whole = checkpoint(
        "transformer",
        COZY_ARCH_MINIMAX_H3_DIT,
        make_cfg(MinimaxH3Modulation::Full),
        &[weights, tables[0], tables[1]],
    );
    let pruned = checkpoint(
        "transformer",
        COZY_ARCH_MINIMAX_H3_DIT,
        make_cfg(MinimaxH3Modulation::AdalnPruned),
        &tables,
    );
    let turbo = checkpoint("fl2va_turbo", COZY_ARCH_LORA, serde_json::json!({}), &[
        ("proj_out.weight", &[8, 2, 4]),
        ("proj_out.bias", &[8, 2]),
        ("audio_proj_out.weight", &[8, 2, 4]),
        ("audio_proj_out.bias", &[8, 2]),
        ("transformer_blocks.0.attn.to_q.lora_A.weight", &[1, 4]),
        ("transformer_blocks.0.attn.to_q.lora_B.weight", &[8, 1]),
    ]);

    for (trunk, with_turbo, uses_tables) in
        [(&whole, true, false), (&whole, false, true), (&pruned, true, true), (&pruned, false, true)]
    {
        let mut slots = WeightSlots::new();
        slots.insert_checkpoint("primary", Arc::clone(trunk), None);
        slots.insert_checkpoint("pdd8", Arc::clone(&turbo), None);
        let input = serde_json::json!({"prompt": {"text": "A tram."}, "turbo": with_turbo});
        let request = prepare_generate_request(&GenerateInput::from_wire_value(input).unwrap(), (None, None));
        let hints = EntrypointPrepareHints::typed("generate").with_prepared_state(request.unwrap());
        let resolved = resolve_h3_request_adapters(&hints, &slots, None).unwrap().unwrap();
        let bundle = Arc::clone(&resolved.resources[H3_ADAPTER_BUNDLE_RESOURCE_KEY]);
        let bundle = bundle.downcast::<H3RequestAdapterBundle>().unwrap();
        assert_eq!(
            bundle.adaln_tables.is_some(),
            uses_tables,
            "pruned: {}, turbo: {with_turbo}",
            Arc::ptr_eq(trunk, &pruned)
        );
    }
}

#[test]
fn bound_h3_plate_push_strips_plate_prefixes_for_tensors_and_module_alphas() {
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor};

    let dir = tempfile::tempdir().unwrap();
    let store = tensorfs::store::Store::shared(dir.path()).unwrap();

    let mut base_bytes = vec![0u8; 4096 * 2];
    let base_chunk = store.put_bytes(&base_bytes).unwrap();
    let make_t = |key: &str, dtype: Dtype, shape: Vec<u64>, offset: u64, length: u64| Tensor {
        key: key.into(),
        dtype,
        shape,
        body: Body::Data(Location { chunk: 0, offset, length }),
    };
    let primary_comp = Component {
        name: "transformer_ref".into(),
        class: ClassRef::new("cozy", "1", "MiniMaxH3Transformer3DModel"),
        config: Config::new(),
        tensors: vec![
            make_t("transformer_blocks.0.attn.to_q.weight", Dtype::BF16, vec![2, 2], 0, 8),
            make_t("transformer_blocks.0.attn.to_k.weight", Dtype::BF16, vec![2, 2], 4096, 8),
        ],
        ..Default::default()
    };
    let primary_hdr = Header::new(vec![base_chunk], None, vec![primary_comp], Metadata::new()).unwrap();
    let primary_id = store.put_bytes(&primary_hdr.to_cbor().unwrap()).unwrap();
    let primary_ck = store.checkpoint_by_digest(&primary_id.sha256).unwrap();

    base_bytes.fill(0);
    for (i, v) in [1.0f32, 2.0].into_iter().enumerate() {
        base_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in [3.0f32, 4.0].into_iter().enumerate() {
        base_bytes[4096 + i * 4..4096 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    let plate_chunk = store.put_bytes(&base_bytes).unwrap();
    let mut plate_cfg = Config::new();
    plate_cfg.insert(
        "modules".into(),
        json!({
            "plates.minimax_h3.transformer_blocks.0.attn.to_q": { "alpha": 4.0 },
            "h3_plate.transformer_blocks.0.attn.to_k": { "alpha": 6.0 }
        }),
    );
    let plate_comp = Component {
        name: "transformer".into(),
        class: ClassRef::new("peft", "1", "Adapter"),
        config: plate_cfg,
        tensors: vec![
            make_t("plates.minimax_h3.transformer_blocks.0.attn.to_q.lora_A.weight", Dtype::F32, vec![1, 2], 0, 8),
            make_t("plates.minimax_h3.transformer_blocks.0.attn.to_q.lora_B.weight", Dtype::F32, vec![2, 1], 4096, 8),
            make_t("h3_plate.transformer_blocks.0.attn.to_k.lora_A.weight", Dtype::F32, vec![1, 2], 0, 8),
            make_t("h3_plate.transformer_blocks.0.attn.to_k.lora_B.weight", Dtype::F32, vec![2, 1], 4096, 8),
        ],
        ..Default::default()
    };
    let plate_hdr = Header::new(vec![plate_chunk], None, vec![plate_comp], Metadata::new()).unwrap();
    let plate_id = store.put_bytes(&plate_hdr.to_cbor().unwrap()).unwrap();
    let plate_ck = store.checkpoint_by_digest(&plate_id.sha256).unwrap();

    let bound = BoundH3Plate {
        mode: PlateMode::VfxEdit,
        checkpoint: &plate_ck,
        primary: &primary_ck,
    };
    let mut stack = H3AdapterStack::new();
    bound.push(&mut stack).expect("plate prefixes must strip cleanly and match transformer_ref");
    let set = stack.into_lora_set();
    let dq = set.deltas_for("transformer_blocks.0.attn.to_q");
    let dk = set.deltas_for("transformer_blocks.0.attn.to_k");
    assert_eq!(dq.len(), 1);
    assert_eq!(dk.len(), 1);
    assert_eq!(dq[0].effective_scale, PlateMode::VfxEdit.default_strength() * 4.0);
    assert_eq!(dk[0].effective_scale, PlateMode::VfxEdit.default_strength() * 6.0);
}

#[test]
fn h3_vae_latent_pixel_ranges_aligns_to_17_frame_clips_and_stays_in_bounds() {
    for (pix_n, lat_n, exact_full_cover) in [
        (120usize, 37usize, true),
        (124, 37, true),
        (168, 47, false),
        (288, 82, false),
        (362, 107, true),
    ] {
        let ranges = h3_vae_latent_pixel_ranges(pix_n, lat_n);
        assert_eq!(ranges.len(), lat_n);
        for (t, &(f0, f1)) in ranges.iter().enumerate() {
            assert!(
                f0 < f1 && f1 <= pix_n,
                "out-of-bounds range [{f0}, {f1}) at t={t} for {pix_n}->{lat_n}"
            );
            let base = (t / 5) * 17;
            let r = t % 5;
            if base + 17 <= pix_n {
                // Full unpadded 17-frame clip must hit exact `[1, 4, 4, 4, 4]` phase boundaries!
                let expected = if r == 0 {
                    (base, base + 1)
                } else {
                    (base + 1 + (r - 1) * 4, base + 1 + r * 4)
                };
                assert_eq!((f0, f1), expected, "exact 17-frame clip phase mismatch at t={t} for {pix_n}->{lat_n}");
            }
        }
        // Spot-check clip-1 anchor reset at `t = 5` -> exact pixel frame `[17, 18)`.
        assert_eq!(ranges[0], (0, 1));
        assert_eq!(ranges[4], (13, 17));
        assert_eq!(ranges[5], (17, 18));
        assert_eq!(ranges[6], (18, 22));
        if exact_full_cover {
            assert_eq!(ranges[lat_n - 1].1, pix_n);
        }
    }
    // Specific final-clip clamping check for padded `120 -> 37` (clip 7 starts at 119; t=36 padded with frame 119):
    let r120 = h3_vae_latent_pixel_ranges(120, 37);
    assert_eq!(r120[35], (119, 120));
    assert_eq!(r120[36], (119, 120));
    // Exact `17n + 5` partition checks for `124 -> 37` and `362 -> 107`:
    let r124 = h3_vae_latent_pixel_ranges(124, 37);
    assert_eq!(r124[35], (119, 120));
    assert_eq!(r124[36], (120, 124));
    let r362 = h3_vae_latent_pixel_ranges(362, 107);
    assert_eq!(r362[105], (357, 358));
    assert_eq!(r362[106], (358, 362));
}

#[test]
fn carried_audio_5s_lead_in_alignment_and_trailing_40_tick_slicing() {
    let sr = H3_AUDIO_SAMPLING_RATE as usize; // 32_000
    let hop = H3_AUDIO_DEFAULT_HOP; // 800 (40 ticks/sec)
    let a_ch = 32usize;

    // 1. Source clip >= 5 s (8 s = 256_000 samples), seam at 6.5 s (208_000):
    //    extracts exact 5.0 s (160_000 samples = 200 ticks) ending at 208_000.
    let total = 8 * sr;
    let left: Vec<f32> = (0..total).map(|i| i as f32).collect();
    let right: Vec<f32> = (0..total).map(|i| -(i as f32)).collect();
    let seam = (6 * sr + sr / 2) as isize; // 208_000
    let (wl, wr) = extract_h3_carried_audio_lead_in(&left, &right, seam, hop);
    assert_eq!(wl.len(), 5 * sr);
    assert_eq!(wr.len(), 5 * sr);
    assert_eq!(wl.len() / hop, 200);
    assert_eq!(wl[0], (seam as usize - 5 * sr) as f32);
    assert_eq!(*wl.last().unwrap(), (seam as usize - 1) as f32);
    assert_eq!(*wr.last().unwrap(), -((seam as usize - 1) as f32));

    // 2. Source clip < 5 s and > 1 s (2.5 s = 80_000 samples, exact multiple of hop):
    //    extracts full 2.5 s (100 ticks) ending at seam.
    let seam_25 = (2 * sr + sr / 2) as isize; // 80_000
    let (wl25, _) = extract_h3_carried_audio_lead_in(&left[..80_000], &right[..80_000], seam_25, hop);
    assert_eq!(wl25.len(), 80_000);
    assert_eq!(wl25.len() / hop, 100);
    assert_eq!(wl25[0], 0.0);
    assert_eq!(*wl25.last().unwrap(), 79_999.0);

    // 3. Non-hop-aligned seam (1.2625 s = 40_400 samples): left-pads 400 zeros to 40_800
    //    (51 ticks) so the final sample lands at exact seam 40_399 with zero phase shift!
    let seam_odd = 40_400isize;
    let (wl_odd, _) = extract_h3_carried_audio_lead_in(&left[..40_400], &right[..40_400], seam_odd, hop);
    assert_eq!(wl_odd.len(), 40_800);
    assert_eq!(wl_odd.len() % hop, 0);
    assert!(wl_odd[..400].iter().all(|&v| v == 0.0));
    assert_eq!(wl_odd[400], 0.0);
    assert_eq!(wl_odd[401], 1.0);
    assert_eq!(*wl_odd.last().unwrap(), 40_399.0);

    // 4. Short clip < 1 s (0.5 s = 16_000 samples): left-pads 16_000 zeros to 32_000 (40 ticks)
    //    ending at seam 15_999.
    let seam_short = (sr / 2) as isize;
    let (wl_short, _) = extract_h3_carried_audio_lead_in(&left[..sr / 2], &right[..sr / 2], seam_short, hop);
    assert_eq!(wl_short.len(), sr);
    assert!(wl_short[..sr / 2].iter().all(|&v| v == 0.0));
    assert_eq!(wl_short[sr / 2], 0.0);
    assert_eq!(wl_short[sr / 2 + 1], 1.0);
    assert_eq!(*wl_short.last().unwrap(), (sr / 2 - 1) as f32);

    // 5. `slice_trailing_stereo_audio_latent_ticks` keeps exact trailing 40 ticks for BOTH L & R.
    let src_ticks = 200usize;
    let mut packed = Vec::with_capacity(2 * src_ticks * a_ch);
    for ch in 0..2usize {
        for t in 0..src_ticks {
            for c in 0..a_ch {
                packed.push((ch * 10_000 + t * 100 + c) as f32);
            }
        }
    }
    let trailing = slice_trailing_stereo_audio_latent_ticks(packed, a_ch, AUDIO_TICKS);
    assert_eq!(trailing.len(), 2 * AUDIO_TICKS * a_ch);
    // Channel 0 first kept tick = 160, last kept tick = 199.
    assert_eq!(trailing[0], (160 * 100) as f32);
    assert_eq!(trailing[(AUDIO_TICKS - 1) * a_ch], (199 * 100) as f32);
    // Channel 1 first kept tick = 160, last kept tick = 199.
    let ch1 = AUDIO_TICKS * a_ch;
    assert_eq!(trailing[ch1], (10_000 + 160 * 100) as f32);
    assert_eq!(trailing[ch1 + (AUDIO_TICKS - 1) * a_ch], (10_000 + 199 * 100) as f32);
}

#[test]
fn a_multi_window_upscale_runs_sol_from_the_step_that_one_window_does() {
    use strassen::SmArch;
    use crate::runner::H3DitBlockSpec;

    let make_spec = |policy: AttentionPolicy| H3DitBlockSpec {
        segments: Vec::new(),
        // Multi-window upscale executes 1-evaluation passes (`s_idx = 0, total_steps = 1`).
        step_idx: 0,
        total_steps: 1,
        global_seq_len: 133_200,
        protected_prefix: 128,
        attn_policy: policy,
        outlier_key_blocks: vec![false; 50],
        sequence_parallel: false,
        ff_stripes: 1,
        fold_norm_weights: false,
    };

    // Fast upscale (`1 + rest`): step 0 dense, steps 1 & 2 Sol block-sparse (with 0/1 dense).
    let fast_base = AttentionPolicy::from_sparse_schedule(
        h3_upscale_sparse_schedule(InferenceProfile::Fast),
        InferenceProfile::Fast,
        SmArch::Sm120,
    );
    let s0 = make_spec(upscale_window_step_attention_policy(&fast_base, 0, 3));
    assert_eq!(s0.block_attention_approx(0), Approx::Int8Dense);
    assert_eq!(s0.block_attention_approx(10), Approx::Int8Dense);

    for step_idx in [1usize, 2usize] {
        let sp = make_spec(upscale_window_step_attention_policy(&fast_base, step_idx, 3));
        assert_eq!(sp.block_attention_approx(0), Approx::Int8Dense);
        assert_eq!(sp.block_attention_approx(1), Approx::Int8Dense);
        for block in [10, 45, 48, 49] {
            assert_eq!(
                sp.block_attention_approx(block),
                Approx::sol_block_sparse(128, fast_base.tau),
                "multi-window upscale Fast step {step_idx} must run Sol sparse on block {block}"
            );
        }
    }

    // Aggressive upscale (`0 + all, tau = 1.75`): ALL steps run Sol block-sparse!
    let agg_base = AttentionPolicy::from_sparse_schedule(
        h3_upscale_sparse_schedule(InferenceProfile::Aggressive),
        InferenceProfile::Aggressive,
        SmArch::Sm120,
    );
    for step_idx in 0..3 {
        let sp = make_spec(upscale_window_step_attention_policy(&agg_base, step_idx, 3));
        assert_eq!(
            sp.block_attention_approx(10),
            Approx::sol_block_sparse(128, agg_base.tau),
            "multi-window upscale Aggressive step {step_idx} must run Sol sparse"
        );
    }

    // Quality upscale: stays Exact on all steps.
    let qual_base = AttentionPolicy::from_sparse_schedule(
        h3_upscale_sparse_schedule(InferenceProfile::Quality),
        InferenceProfile::Quality,
        SmArch::Sm120,
    );
    for step_idx in 0..3 {
        let sp = make_spec(upscale_window_step_attention_policy(&qual_base, step_idx, 3));
        assert_eq!(sp.block_attention_approx(10), Approx::Exact);
    }
}

#[test]
fn orbit_bridged_splice_drops_duplicate_endpoint_strips_orb360_lora_and_uses_standard_mp4_preset() {
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};

    // 1. Bridged splice geometry: synthetic 362-frame turn where frame 356 best matches frame 0,
    //    plus a 121-frame 5 s bridge starting at frame[326] and ending at frame[0].
    let (w, h) = (16usize, 16usize);
    let fb = w * h * 3;
    let turn_frames = 362usize;
    let mut turn_rgb = vec![0u8; turn_frames * fb];
    for i in 0..turn_frames {
        let val = if i == 0 || i == 356 {
            200u8
        } else {
            ((i * 7) % 180) as u8
        };
        turn_rgb[i * fb..(i + 1) * fb].fill(val);
    }
    let slices: Vec<&[u8]> = (0..turn_frames)
        .map(|i| &turn_rgb[i * fb..(i + 1) * fb])
        .collect();
    let plan = plan_bridged_loop(&slices, w, h).expect("plan bridged loop");
    assert_eq!(plan.turn_frame, 356);
    // round(356 / 12) = 30 -> start = 326, span = 30, arc = round(360 * 30 / 356) = 30
    assert_eq!(plan.bridge_start_frame, 326);
    assert_eq!(plan.bridge_span_frames, 30);
    assert_eq!(plan.arc_degrees, 30);

    let bridge_frames = 121usize;
    let mut bridge_rgb = vec![0u8; bridge_frames * fb];
    for j in 0..bridge_frames {
        let val = if j == bridge_frames - 1 {
            200u8 // matches frame 0!
        } else {
            (10 + j) as u8
        };
        bridge_rgb[j * fb..(j + 1) * fb].fill(val);
    }

    let (spliced, out_count, seam_psnr_db) = splice_bridged_rgb8_frames(
        &turn_rgb,
        turn_frames,
        &bridge_rgb,
        bridge_frames,
        w,
        h,
        &plan,
    )
    .expect("splice bridged RGB8 frames");
    assert_eq!(out_count, plan.turn_frame, "output frame count must equal turn_frame (start + span)");
    assert_eq!(spliced.len(), out_count * fb);
    // Prefix 0..bridge_start_frame comes verbatim from turn_rgb.
    assert_eq!(
        &spliced[..plan.bridge_start_frame * fb],
        &turn_rgb[..plan.bridge_start_frame * fb]
    );
    // Bridge tail picks 0..span match `bridged_frame_picks` and drop duplicate endpoint frame 120.
    let picks = crate::orbit::bridged_frame_picks(plan.bridge_span_frames, bridge_frames).unwrap();
    assert!(
        *picks.last().unwrap() < bridge_frames - 1,
        "bridge splice must drop duplicate closing frame {} (last pick = {})",
        bridge_frames - 1,
        picks.last().unwrap()
    );
    for (offset, &pick) in picks.iter().enumerate() {
        let dst_idx = plan.bridge_start_frame + offset;
        assert_eq!(
            &spliced[dst_idx * fb..(dst_idx + 1) * fb],
            &bridge_rgb[pick * fb..(pick + 1) * fb]
        );
    }
    assert_eq!(seam_psnr_db, 99.0, "exact closing frame match with frame 0 yields 99 dB PSNR");

    // 2. ORB360 LoRA stripping for bridge shot: preserves PDD-8 Turbo AND caller LoRAs, removes orb360:*.
    let mk_adapter = |name: &str| {
        LoraAdapter::from_layers(
            name,
            LoraFormat::DiffusersLora,
            1.0,
            vec![LoraLayerDelta::new(
                "transformer_blocks.0.attn.to_q",
                4,
                4,
                1,
                1.0,
                vec![0.1; 4],
                vec![0.1; 4],
                None,
                LoraFormat::DiffusersLora,
            )
            .unwrap()],
        )
    };
    let turn_loras = LoraSet::empty()
        .with_adapter(mk_adapter("minimax-h3-pdd8-ref2va:abc123"))
        .with_adapter(mk_adapter("orb360:deadbeef"))
        .with_adapter(mk_adapter("caller:cafebabe:style"));
    let bridge_loras = orbit_bridge_loras_without_orb360(&turn_loras);
    let bridge_names: Vec<&str> = bridge_loras.adapters().iter().map(|a| a.name.as_str()).collect();
    assert_eq!(
        bridge_names,
        vec!["minimax-h3-pdd8-ref2va:abc123", "caller:cafebabe:style"]
    );

    // 3. Single-pass Orbit MP4 config uses standard `"medium"` preset (NOT `"ultrafast"`),
    //    GOP=1 all-intra, and exact Orbit metadata JSON.
    let cfg = orbit_mp4_config("/tmp/orbit_single_pass.mp4", 768, 768);
    assert_eq!(cfg.preset, "medium");
    assert_eq!(cfg.keyframe_interval, Some(1));
    assert_eq!(
        cfg.metadata.get("comment").map(String::as_str),
        Some(r#"{"orbit":{"degrees":360,"direction":"cw","loops":true}}"#)
    );
}

#[test]
fn orbit_bridged_keeps_unshared_lora_set_preserves_caller_loras_and_skips_resume_on_pass2() {
    use cozy_model_catalog::models::orbit::OrbitInput;
    use cozy_plugin_spec::ModelInputs as _;
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};
    use strassen_model::{EntrypointPrepareHints, HostAuthorSession, InvokeMeta, LocalRunHarness};
    use tensorfs::format::{
        Body, COZY_ARCH_LORA, COZY_ARCH_MINIMAX_H3_DIT, ClassRef, Component, ComponentV2, Config,
        Dtype, GROUP_PINNED_SHARED, GroupKind, GroupMeta, Header, Location, Metadata, Tensor,
    };
    use tensorfs::store::Store;

    use crate::plugin_video_req::prepare_orbit_request;

    // 1. `resolve_h3_request_adapters` for Orbit MUST return an unshared `Arc<LoraSet>`
    //    (strong_count == 1) so `cozy-runtime::lora_slots::append_caller_loras` (`Arc::get_mut`)
    //    succeeds when a caller passes custom LoRAs.
    let dir = tempfile::tempdir().unwrap();
    let tfs_store = Store::shared(dir.path().join("store")).unwrap();
    let make_ck = |name: &str, arch: &str, config: Value, tensors: &[(&str, &[u64])]| {
        let config: Config = serde_json::from_value(config).unwrap();
        let mut sorted: Vec<(&str, &[u64])> = tensors.to_vec();
        sorted.sort_by(|a, b| a.0.cmp(b.0));
        let (mut bytes, mut listed) = (Vec::new(), Vec::new());
        for (key, shape) in sorted {
            let length = 4 * shape.iter().product::<u64>();
            let at = Location { chunk: 0, offset: bytes.len() as u64, length };
            bytes.resize(bytes.len() + (length as usize).next_multiple_of(4096), 0u8);
            listed.push(Tensor {
                key: key.into(),
                dtype: Dtype::F32,
                shape: shape.to_vec(),
                body: Body::Data(at),
            });
        }
        let n_tensors = listed.len();
        let comp = Component {
            name: name.into(),
            class: ClassRef::new("test", "1", name),
            config,
            tensors: listed,
            ..Default::default()
        };
        let chunk = tfs_store.put_bytes(&bytes).unwrap();
        let groups = BTreeMap::from([(
            GROUP_PINNED_SHARED,
            GroupMeta {
                kind: GroupKind::PinnedShared,
                aligned_bytes: chunk.length,
            },
        )]);
        let hdr = Header::new_v2(
            vec![chunk],
            None,
            vec![ComponentV2 {
                component: comp,
                arch: arch.into(),
                groups,
                tensor_groups: vec![GROUP_PINNED_SHARED; n_tensors],
            }],
            Metadata::new(),
        )
        .unwrap();
        let id = tfs_store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        Arc::new(tfs_store.checkpoint_by_digest(&id.sha256).unwrap())
    };
    let cfg_val = serde_json::to_value(MinimaxH3Config {
        num_layers: 1,
        hidden_size: 4,
        attention_head_dim: 8,
        num_attention_heads: 1,
        rope_freq_dim: 1,
        ..MinimaxH3Config::ref2va()
    })
    .unwrap();
    let ref_trunk = make_ck(
        "transformer_ref",
        COZY_ARCH_MINIMAX_H3_DIT,
        cfg_val,
        &[("transformer_blocks.0.attn.to_q.weight", &[8, 4])],
    );
    let ref_turbo = make_ck(
        "ref2va_turbo",
        COZY_ARCH_LORA,
        json!({}),
        &[
            ("proj_out.weight", &[8, 2, 4]),
            ("proj_out.bias", &[8, 2]),
            ("audio_proj_out.weight", &[8, 2, 4]),
            ("audio_proj_out.bias", &[8, 2]),
            ("transformer_blocks.0.attn.to_q.lora_A.weight", &[1, 4]),
            ("transformer_blocks.0.attn.to_q.lora_B.weight", &[8, 1]),
        ],
    );
    let orb_lora = make_ck(
        "lora",
        COZY_ARCH_LORA,
        json!({}),
        &[
            ("transformer_blocks.0.attn.to_q.lora_A.weight", &[1, 4]),
            ("transformer_blocks.0.attn.to_q.lora_B.weight", &[8, 1]),
        ],
    );
    let mut wslots = WeightSlots::new();
    wslots.insert_checkpoint("primary", ref_trunk, None);
    wslots.insert_checkpoint("pdd8", ref_turbo, None);
    wslots.insert_checkpoint("invoke_source.lora", orb_lora, None);
    let orbit_in = OrbitInput::from_wire_value(json!({
        "prompt": {
            "text": "<hero>",
            "references": [{ "key": "hero", "type": "image", "file": "sha256:hero" }]
        },
        "loop_mode": "bridged"
    }))
    .unwrap();
    let prep = prepare_orbit_request(&orbit_in, (None, None)).unwrap();
    let hints = EntrypointPrepareHints::typed("orbit").with_prepared_state(prep);
    let mut resolved = resolve_h3_request_adapters(&hints, &wslots, None)
        .expect("resolve orbit adapters")
        .expect("fresh resolution");
    assert_eq!(
        Arc::strong_count(&resolved.loras),
        1,
        "ResolvedRequestAdapters.loras must have strong_count == 1 for append_caller_loras Arc::get_mut"
    );
    assert!(
        Arc::get_mut(&mut resolved.loras).is_some(),
        "Arc::get_mut on Orbit resolved LoraSet must succeed"
    );

    // 2. Live `Request::with_filtered_loras` / `swap_request_loras` strips ONLY `orb360:*`,
    //    preserves both PDD-8 Turbo AND caller LoRAs during Pass 2, and unconditionally
    //    restores the original 3-adapter stack on both `Ok` and `Err`.
    let weight_store = Arc::new(CheckpointWeightStore::new());
    weight_store
        .insert_f32("model", "transformer_blocks.0.attn.to_q.weight", [4, 4], &[0.0f32; 16])
        .unwrap();
    let mk_ad = |name: &str| {
        LoraAdapter::from_layers(
            name,
            LoraFormat::DiffusersLora,
            1.0,
            vec![LoraLayerDelta::new(
                "transformer_blocks.0.attn.to_q",
                4,
                4,
                1,
                1.0,
                vec![0.1; 4],
                vec![0.1; 4],
                None,
                LoraFormat::DiffusersLora,
            )
            .unwrap()],
        )
    };
    let initial_set = Arc::new(
        LoraSet::empty()
            .with_adapter(mk_ad("minimax-h3-pdd8-ref2va:abc123"))
            .with_adapter(mk_ad("orb360:deadbeef"))
            .with_adapter(mk_ad("caller:cafebabe:style")),
    );
    let mut harness = LocalRunHarness::new();
    let mut host = HostAuthorSession::open_cpu(
        Arc::clone(&harness.engine),
        Arc::clone(&weight_store),
    )
    .unwrap();
    let mut env = harness
        .env()
        .with_loras(initial_set)
        .with_invoke_meta(InvokeMeta {
            resume_checkpoint: Some(Arc::from(vec![0xDE, 0xAD, 0xBE, 0xEF])),
            ..Default::default()
        });

    let active_names = |store: &CheckpointWeightStore| -> Vec<String> {
        store
            .adapter_stack()
            .into_iter()
            .flat_map(|(_, ov)| {
                ov.loras
                    .adapters()
                    .iter()
                    .map(|a| a.name.clone())
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let full_expected = vec![
        "minimax-h3-pdd8-ref2va:abc123".to_owned(),
        "orb360:deadbeef".to_owned(),
        "caller:cafebabe:style".to_owned(),
    ];
    let bridge_expected = vec![
        "minimax-h3-pdd8-ref2va:abc123".to_owned(),
        "caller:cafebabe:style".to_owned(),
    ];

    let store_ref = Arc::clone(&weight_store);
    let full_expected_inner = full_expected.clone();
    let bridge_expected_inner = bridge_expected.clone();
    let test_cfg = MinimaxH3Config {
        text_dim: 4,
        ..MinimaxH3Config::fl2va()
    };
    host.run_request(&mut env, 1, move |req| {
        Box::pin(async move {
            assert_eq!(active_names(&store_ref), full_expected_inner);

            // 2a. Ok path: strips orb360, keeps PDD-8 + caller LoRA, then restores full stack.
            let seen_ok = req
                .with_filtered_loras(is_orbit_bridge_kept_adapter, async |_| {
                    Ok(active_names(&store_ref))
                })
                .await
                .expect("with_filtered_loras Ok");
            assert_eq!(seen_ok, bridge_expected_inner);
            assert_eq!(active_names(&store_ref), full_expected_inner);

            // 2b. Err path: restores full stack unconditionally even when bridge fails.
            let mut seen_err_inner = Vec::new();
            let err = req
                .with_filtered_loras(is_orbit_bridge_kept_adapter, async |_| {
                    seen_err_inner = active_names(&store_ref);
                    Err::<(), _>(invalid_op("synthetic_bridge_failure", "boom"))
                })
                .await
                .unwrap_err();
            assert!(err.to_string().contains("boom"));
            assert_eq!(seen_err_inner, bridge_expected_inner);
            assert_eq!(active_names(&store_ref), full_expected_inner);

            // 3. `H3ResumePolicy::NON_RESUMABLE` (`allow_resume = false, allow_yield = false`):
            //    Pass 1 (`allow_resume = true`) attempts to unpack `req.resume_checkpoint()`,
            //    while Pass 2 (`allow_resume = false`) ignores Pass 1's checkpoint and decodes fresh!
            assert!(!H3ResumePolicy::NON_RESUMABLE.allow_resume);
            assert!(!H3ResumePolicy::NON_RESUMABLE.allow_yield);
            assert!(H3ResumePolicy::RESUMABLE.allow_resume);
            assert!(H3ResumePolicy::RESUMABLE.allow_yield);

            let bridge_req = MinimaxH3Request::for_orbit_bridge(
                &crate::orbit::build_orbit_bridge_prompt(30),
                vec![10u8; 64 * 64 * 3],
                vec![200u8; 64 * 64 * 3],
                64,
                64,
                5,
                99,
                true,
                InferenceProfile::Fast,
            )
            .unwrap();
            let pass1_resume_err = prepare_or_resume_h3_inputs(
                req,
                &test_cfg,
                &bridge_req,
                InferenceProfile::Fast,
                H3ResumePolicy::RESUMABLE.allow_resume,
            )
            .err()
            .expect("allow_resume=true must read invalid resume_checkpoint bytes");
            assert!(
                matches!(
                    pass1_resume_err,
                    AuthorError::InvalidOp { ref op, .. } if op.contains("unpack_step_checkpoint")
                ),
                "unexpected error: {pass1_resume_err}"
            );
            let pass2_prep = prepare_or_resume_h3_inputs(
                req,
                &test_cfg,
                &bridge_req,
                InferenceProfile::Fast,
                H3ResumePolicy::NON_RESUMABLE.allow_resume,
            )
            .expect("allow_resume=false must ignore Pass 1 resume_checkpoint and prepare fresh");
            match pass2_prep {
                H3InputPreparation::Fresh(fresh) => {
                    assert!(fresh.decoded_first.is_some());
                    assert!(fresh.decoded_last.is_some());
                    assert!(fresh.decoded_refs.is_empty());
                }
                H3InputPreparation::Resumed(_) => {
                    panic!("Pass 2 with allow_resume=false must never enter Resumed state");
                }
            }
            Ok(())
        })
    })
    .expect("HostAuthorSession run_request must succeed");
    assert_eq!(active_names(&weight_store), full_expected);
}

#[test]
fn metadata_first_decode_all_reference_media_bounds_plate_opening_to_frame0_and_probes_video() {
    if !ffmpeg_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let plate_path = dir.path().join("plate.mp4");
    let ref_vid_path = dir.path().join("ref_vid.mp4");
    let ref_img_path = dir.path().join("ref_img.png");

    // Plate clip: frame 0 bright red (240, 16, 16), frames 1..24 bright blue (16, 16, 240).
    let (pw, ph) = (128u32, 96u32);
    let fb = (pw as usize) * (ph as usize) * 3;
    let mut plate_rgb = vec![0u8; 24 * fb];
    for px in plate_rgb[..fb].chunks_exact_mut(3) {
        px.copy_from_slice(&[240, 16, 16]);
    }
    for px in plate_rgb[fb..].chunks_exact_mut(3) {
        px.copy_from_slice(&[16, 16, 240]);
    }
    let plate_cfg = Mp4StreamWriterConfig::new(&plate_path, pw, ph)
        .with_fps(24)
        .with_preset("ultrafast");
    let _ = mux_rgb8_mp4_bytes(plate_cfg, &plate_rgb, 24, None, true).unwrap();

    let ref_vid_cfg = Mp4StreamWriterConfig::new(&ref_vid_path, 96, 64)
        .with_fps(24)
        .with_preset("ultrafast");
    let _ = mux_rgb8_mp4_bytes(ref_vid_cfg, &vec![80u8; 12 * 96 * 64 * 3], 12, None, true).unwrap();

    let png = strassen_media::image::encode_png_rgb(&vec![40u8; 160 * 96 * 3], 160, 96).unwrap();
    fs::write(&ref_img_path, &png).unwrap();

    let plate_src = MediaSource::Staged(plate_path);
    let refs = vec![
        H3ReferenceInput {
            kind: RefKind::Image,
            source: MediaSource::PlateOpening,
            has_audio: None,
            lends_voice: false,
            is_edit: true,
        },
        H3ReferenceInput {
            kind: RefKind::Image,
            source: MediaSource::Staged(ref_img_path),
            has_audio: None,
            lends_voice: false,
            is_edit: false,
        },
        H3ReferenceInput {
            kind: RefKind::Video,
            source: MediaSource::Staged(ref_vid_path),
            has_audio: Some(false),
            lends_voice: false,
            is_edit: false,
        },
    ];

    // Missing plate_src must fail loudly.
    assert!(decode_all_reference_media(&refs, None, pw, ph, 512).is_err());

    let decoded = decode_all_reference_media(&refs, Some(&plate_src), pw, ph, 512).unwrap();
    assert_eq!(decoded.len(), 3);
    assert_eq!((decoded[0].kind, decoded[0].num_frames, decoded[0].width, decoded[0].height), (RefKind::Image, 1, 128, 96));
    // Frame 0 is red (R >> B), proving PlateOpening decoded frame 0, not later blue frames.
    let center = ((48 * 128) + 64) * 3;
    assert!(
        decoded[0].rgb_frames[center] > decoded[0].rgb_frames[center + 2] + 100,
        "PlateOpening pixel {:?} should be red frame 0",
        &decoded[0].rgb_frames[center..center + 3]
    );
    assert_eq!((decoded[1].kind, decoded[1].num_frames, decoded[1].width, decoded[1].height), (RefKind::Image, 1, 160, 96));
    assert_eq!((decoded[2].kind, decoded[2].num_frames, decoded[2].width, decoded[2].height), (RefKind::Video, 12, 96, 64));
}
