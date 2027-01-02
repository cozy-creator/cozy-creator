use std::collections::BTreeMap;
use std::fs;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use cozy_model_catalog::models::minimax_h3::VideoCompositeMode;
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, InferenceProfile};
use strassen::author::{AuthorError, CheckpointWeightStore, MediaInfo, MediaKind};
use strassen::exec::ExecError;
use strassen::prelude::*;
use strassen_media::mux::{
    Mp4AudioConfig, Mp4Probe, Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, VideoColorRange,
    ffmpeg_available, mux_rgb8_mp4_bytes,
};
use strassen_media::video_composite::VideoCompositeReport;
use strassen_model::tiled_vae::decode_tiled_distributed;
use strassen_model::{ModelError, WeightSlots};

use super::adapters::{
    BoundH3Plate, H3RequestAdapterBundle, finish_h3_adapter_resolution, resolve_h3_request_adapters,
};
use super::audio::{
    H3_AUDIO_DEFAULT_HOP, decode_audio_source_range, extract_h3_carried_audio_lead_in,
    locked_audio_clip_window, locked_audio_deliver_offset_s, sound_for_latents, with_source_sound,
};
use super::av_context::export_h3_av_context_sidecar;
use super::composite::H3CompositeSink;
use super::pause_packet::H3PostDenoiseMeta;
use super::step_rows::{reference_image_vision_tokens, reference_video_vision_tokens};
use super::upscale::upscale_window_step_attention_policy;
use super::{
    DecodedRefMedia, H3_ADAPTER_BUNDLE_RESOURCE_KEY, H3DecodedMuxResult, VideoFor,
    decode_all_reference_media, first_delivered_frame, h3_vae_latent_pixel_ranges, has_margins_to_cut,
    invalid_op, locked_sound, resolve_pickup_locked_audio_pcm, resolve_video_source_grid,
    slice_h3_delivered_audio, ticks_before,
};
use crate::checkpoints::{H3ReferenceMemo, H3ReferenceMemoKey};
use crate::continuation::{
    AUDIO_TICKS, AVContext, AVContextAudio, AVContextVideo, CONTEXT_FRAMES, Carry, Rational,
};
use crate::plates::{H3AdapterStack, PlateMode};
use crate::plugin_video_req::{
    H3ReferenceInput, MediaSource, MinimaxH3PreparedRequest, PickupRequest, h3_upscale_sparse_schedule,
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
    // Regression (`cr-710`): `head == 0` on retake or joined pickup must never underflow.
    assert_eq!(first_delivered_frame(&req, Carry::NONE, true, None), 0);
    req.pickup = Some(crate::plugin_video_req::PickupRequest {
        take_video: None,
        start_s: 4.0,
        carry_frames: 22,
        carry_audio: true,
        joined: true,
    });
    assert_eq!(first_delivered_frame(&req, Carry::NONE, false, None), 0);
    req.pickup = None;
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

/// After a take of 5 s: a new line begins with the new part, a song that the take has already goes on where it is, and a sound of the take's
/// that's over by then says so. H3 hears it, and the video gets it, at the same place.
#[test]
fn a_new_sound_begins_with_the_part_and_the_takes_own_goes_on() {
    use cozy_plugin_spec::ModelInputs as _;
    if !ffmpeg_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let rate = f64::from(H3_AUDIO_SAMPLING_RATE);
    // It rises from 200 Hz: every moment of it sounds like no other.
    let sweep = |t: f64| if t < 0.0 { 0.0 } else { 0.4 * (std::f64::consts::TAU * (200.0 * t + 100.0 * t * t)).sin() };
    let made = |name: &str, args: &[&str]| {
        let path = dir.path().join(name);
        assert!(std::process::Command::new("ffmpeg").args(["-y", "-loglevel", "error", "-f", "lavfi", "-i"]).args(args).arg(&path).status().unwrap().success());
        path
    };
    let sound = |name: &str, seconds: u32| made(name, &[&format!("aevalsrc='0.4*sin(2*PI*(200*t+100*t*t))|0.4*sin(2*PI*(200*t+100*t*t))':s=32000:d={seconds}"), "-c:a", "pcm_f32le"]);
    let (line, song) = (sound("line.wav", 3), sound("song.wav", 12));
    let part = made("part.mp4", &["testsrc2=s=160x96:r=24:d=5", "-pix_fmt", "yuv420p"]);

    let input = cozy_model_catalog::models::minimax_h3::GenerateInput::from_wire_value(json!({"prompt": {"text": "She sings on."}})).unwrap();
    let Ok(MinimaxH3PreparedRequest::Standard(mut req)) = crate::plugin_video_req::prepare_generate_request(&input, (None, None)) else { panic!() };
    (req.hear_source_audio, req.generate_audio) = (true, false);
    req.pickup = Some(PickupRequest { take_video: None, start_s: 5.0, carry_frames: 22, carry_audio: true, joined: true });
    let (first_delivered, head) = (first_delivered_frame(&req, Carry::new(22, true).unwrap(), false, None), 22);
    // The sound, where in the take it began, and where in it the new part begins: before 0 there's silence.
    for (source, began_s, at) in [(&line, None, Some(0.0)), (&song, Some(0.0), Some(5.0)), (&song, Some(2.0), Some(3.0)), (&song, Some(5.0), Some(0.0)), (&line, Some(0.0), None)] {
        req.references = vec![H3ReferenceInput {
            kind: RefKind::Audio, source: MediaSource::Staged(source.clone()), has_audio: Some(true), lends_voice: false, is_edit: false, preserve_white_margin: false, began_s,
        }];
        let goes_on_at = req.sound_goes_on_at();
        // Before a new sound, H3 hears the take's own.
        assert_eq!(req.replaces_carried_sound(), goes_on_at.is_some(), "{began_s:?}");
        let window = (goes_on_at.map_or(0.0, |at| locked_audio_clip_window(at, head).0), 15.0);
        let decoded = decode_all_reference_media(&req.references, None, 160, 96, 512, Some(window), None).unwrap();
        let (tick, heard, _) = locked_sound(&req.references[0], &decoded[0], goes_on_at, first_delivered, head, 124).unwrap().unwrap();
        let offset = locked_audio_deliver_offset_s(goes_on_at, head, first_delivered);
        let (video, warning) = with_source_sound(part.clone(), source, offset, 5.0, true, &BTreeMap::new());
        let got = strassen_media::video::decode_audio_file_stereo_f32_range(&video, H3_AUDIO_SAMPLING_RATE, None, Some(5.0)).map_or_else(|_| vec![], |(left, _)| left);
        let Some(at) = at else {
            assert_eq!(warning.as_deref(), Some(super::audio::SOUND_OVER));
            assert!(heard.iter().chain(&got).all(|sample| sample.abs() < 1e-3));
            continue;
        };
        assert_eq!(warning, None, "{began_s:?}");
        // From the first delivered frame on, both have the same, to half a sample.
        let begins = if goes_on_at.is_some() { at - 1.0 / 24.0 } else { 0.0 };
        let from = first_delivered as f64 / 24.0 - tick as f64 / 40.0;
        for n in (0..2 * 32_000).step_by(97) {
            let (t, h) = (n as f64 / rate, (from * rate).round() as usize + n);
            let want = sweep(begins + t);
            assert!((f64::from(heard[h]) - want).abs() < 0.08, "heard, {began_s:?} at {t}: {} for {want}", heard[h]);
            assert!((f64::from(got[n]) - want).abs() < 0.08, "delivered, {began_s:?} at {t}: {} for {want}", got[n]);
        }
    }
    // Without a pickup, as in a retake, a locked sound is the only one.
    req.pickup = None;
    assert!(req.replaces_carried_sound());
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
        latent_snapback: None, video_ncthw_f32: vec![0.5; 24 * 37 * 8 * 8], f_lat: 37, h_lat: 8, w_lat: 8,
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
    let (with_sound, warning) = with_source_sound(video.clone(), &source, 0.0, 1.0, false, &BTreeMap::new());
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
            let (kept, warning) = with_source_sound(video.clone(), &source, 0.0, 1.0, false, &BTreeMap::new());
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
    let stream_over = |edit_mp4: &Path, source: &Path, mode, tag: &str| {
        let decoded = Mp4Reader::read_video_frames_rgb8(edit_mp4, 0, None).unwrap();
        let sub = dir.path().join(tag);
        fs::create_dir_all(&sub).unwrap();
        let out_mp4 = sub.join("minimax-h3-out.mp4");
        let writer = Mp4StreamWriterConfig::new(&out_mp4, decoded.width, decoded.height)
            .with_fps(24)
            .with_preset("ultrafast");
        let mut sink = H3CompositeSink::start(source, mode, &writer, None).unwrap();
        let frame_bytes = decoded.width as usize * decoded.height as usize * 3;
        // Stream in 6-frame chunks just like tiled GPU VAE windows (4 × 6 = 24 frames).
        for start in (0..decoded.frame_count).step_by(6) {
            let end = (start + 6).min(decoded.frame_count);
            sink.push_chunk(strassen_media::tiling::Rgb8FrameChunk {
                num_frames: end - start,
                width: decoded.width as usize,
                height: decoded.height as usize,
                data: decoded.data[start * frame_bytes..end * frame_bytes].to_vec(),
            })
            .unwrap();
        }
        let res = sink.finish(decoded.frame_count).unwrap();
        (out_mp4, res)
    };

    let darker = made("darker.mp4", "320x192", "lutrgb=r=val*0.8:g=val*0.8:b=val*0.8");
    let (bypass_path, (path, report, said)) =
        stream_over(&darker, &source, VideoCompositeMode::Auto, "darker_auto");
    assert!(path != bypass_path && !report.bypassed && report.mean_edited_fraction < 0.5, "{report:?}");
    let again = format!("about {:.0}% of the picture is the source video again. ", (1.0 - report.mean_edited_fraction) * 100.0);
    assert!(said.as_deref().is_some_and(|said| said.starts_with(&again)), "{said:?}, not {again:?}");

    let other_shape = made("tall.mp4", "192x320", "null");
    let (bypass_path, (path, report, said)) =
        stream_over(&other_shape, &source, VideoCompositeMode::Auto, "tall_auto");
    assert_eq!((path, report.bypassed), (bypass_path, true));
    assert_eq!(said.as_deref(), Some("the edit isn't laid over the source video, as the two have different shapes"));

    let broken = dir.path().join("broken.mp4");
    fs::write(&broken, b"no video").unwrap();
    let log = dir.path().join("log");
    let to_log = tracing_subscriber::fmt().with_writer(Arc::new(fs::File::create(&log).unwrap())).finish();
    let (bypass_path, (path, report, said)) = tracing::subscriber::with_default(to_log, || {
        stream_over(&darker, &source, VideoCompositeMode::On, "log_on");
        stream_over(&other_shape, &source, VideoCompositeMode::Auto, "log_bypass");
        stream_over(&darker, &broken, VideoCompositeMode::On, "log_broken")
    });
    assert_eq!(path, bypass_path);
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

    // Mid-stream corrupt/truncated source (`moov` intact via `+faststart`, `mdat` corrupted after
    // the first ~13 frames): even in `VideoCompositeMode::On`, `H3CompositeSink` recovers cleanly
    // from the compact `for_keeping()` fallback MP4 instead of losing the finished render.
    let faststart_src = dir.path().join("faststart_corrupt.mp4");
    assert!(
        std::process::Command::new("ffmpeg")
            .args([
                "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=s=320x192:r=24:d=1,lutrgb=r=60+val*0.35:g=60+val*0.35:b=60+val*0.35",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
            ])
            .arg(&faststart_src)
            .status()
            .unwrap()
            .success()
    );
    let mut raw_bytes = fs::read(&faststart_src).unwrap();
    let corrupt_from = (raw_bytes.len() * 60) / 100;
    raw_bytes[corrupt_from..].fill(0xFF);
    fs::write(&faststart_src, &raw_bytes).unwrap();
    assert_eq!(
        Mp4Reader::probe_frame_times(&faststart_src).unwrap().1.len(),
        24,
        "faststart fixture must keep all 24 frame timestamps in moov so failure happens mid-stream"
    );
    let (bypass_path, (path, report, said)) =
        stream_over(&darker, &faststart_src, VideoCompositeMode::On, "midstream_corrupt_on");
    assert_eq!(path, bypass_path);
    assert!(report.bypassed, "mid-stream corrupt source in On mode must fall back: {report:?}");
    assert!(!bypass_path.with_file_name("minimax-h3-composited.mp4").exists());
    assert_eq!(Mp4Reader::probe(&path).unwrap().frame_count, Some(24));
    assert_eq!(said.as_deref(), Some("the edit couldn't be laid over the source video, so it's here as H3 made it"));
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
    use cozy_model_catalog::models::minimax_h3::{GenerateInput, UpscaleInput};
    use cozy_plugin_spec::ModelInputs as _;
    use strassen_model::EntrypointPrepareHints;
    use tensorfs::format::{
        Body, COZY_ARCH_LORA, COZY_ARCH_MINIMAX_H3_DIT, ClassRef, Component, ComponentV2, Config,
        Dtype, GROUP_PINNED_SHARED, GroupKind, GroupMeta, Header, Location, Metadata, Tensor,
    };
    use tensorfs::store::Store;

    use crate::plugin_video_req::{prepare_generate_request, prepare_upscale_request};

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
        let resolved = resolve_h3_request_adapters(&hints, &slots, &mut strassen_model::HeldAdapters::new(None, &mut || {})).unwrap().unwrap();
        let bundle = Arc::clone(&resolved.resources[H3_ADAPTER_BUNDLE_RESOURCE_KEY]);
        let bundle = bundle.downcast::<H3RequestAdapterBundle>().unwrap();
        assert_eq!(
            bundle.adaln_tables.is_some(),
            uses_tables,
            "pruned: {}, turbo: {with_turbo}",
            Arc::ptr_eq(trunk, &pruned)
        );
    }

    // An edit's own LoRA runs at the strength asked for, else at 1, and is left out at 0. The next edit keeps it only at the same one.
    let edited = checkpoint("transformer_ref", COZY_ARCH_MINIMAX_H3_DIT, make_cfg(MinimaxH3Modulation::Full), &[
        weights, tables[0], tables[1], ("transformer_blocks.0.attn.to_q.weight", &[8, 4]),
    ]);
    let own = checkpoint("transformer", COZY_ARCH_LORA, serde_json::json!({}), &[
        ("transformer_blocks.0.attn.to_q.lora_A.weight", &[1, 4]),
        ("transformer_blocks.0.attn.to_q.lora_B.weight", &[8, 1]),
    ]);
    let edit = |mode: PlateMode, strength: Option<f64>, fingerprint: Option<Vec<String>>| {
        let mut slots = WeightSlots::new();
        slots.insert_checkpoint("primary", Arc::clone(&edited), None);
        slots.insert_checkpoint(format!("invoke_source.{}", mode.as_str()), Arc::clone(&own), None);
        let asked: BTreeMap<String, f64> = strength.map(|strength| (mode.as_str().to_owned(), strength)).into_iter().collect();
        slots.insert_resource(strassen_model::INVOKE_STRENGTHS_RESOURCE_KEY, Arc::new(asked));
        let input = serde_json::json!({"prompt": {"text": "A tram."}, "turbo": false});
        let MinimaxH3PreparedRequest::Standard(mut request) = prepare_generate_request(&GenerateInput::from_wire_value(input).unwrap(), (None, None)).unwrap() else { unreachable!() };
        request.plate = Some(mode);
        let hints = EntrypointPrepareHints::typed("edit").with_prepared_state(MinimaxH3PreparedRequest::Standard(request));
        let mut gone = false;
        let mut let_go = || gone = true;
        let resolved = resolve_h3_request_adapters(&hints, &slots, &mut strassen_model::HeldAdapters::new(fingerprint, &mut let_go)).unwrap();
        (resolved, gone)
    };
    for mode in [PlateMode::VfxEdit, PlateMode::CharacterSwap] {
        let mut kept: Vec<(f64, Vec<String>)> = Vec::new();
        for (asked, applied) in [(None, 1.0), (Some(0.7), 0.7), (Some(0.0), 0.0)] {
            let resolved = edit(mode, asked, None).0.unwrap();
            let scales: Vec<f32> = resolved.loras.deltas_for("transformer_blocks.0.attn.to_q").iter().map(|delta| delta.effective_scale).collect();
            assert_eq!(scales, if applied == 0.0 { vec![] } else { vec![applied as f32] }, "{mode:?} {asked:?}");
            let bundle = Arc::clone(&resolved.resources[H3_ADAPTER_BUNDLE_RESOURCE_KEY]).downcast::<H3RequestAdapterBundle>().unwrap();
            let receipt = bundle.plate_adapter_receipt.clone().unwrap();
            assert_eq!((receipt["strength"].as_f64().unwrap() as f32, receipt["targets"].as_u64()), (applied as f32, Some(u64::from(applied != 0.0))));
            assert_eq!(bundle.applied_names.len(), usize::from(applied != 0.0));
            for (other, fingerprint) in &kept {
                let (next, gone) = edit(mode, asked, Some(fingerprint.clone()));
                assert!(next.is_some() && gone, "{asked:?} took the weights merged at {other}");
            }
            assert!(edit(mode, asked, Some(resolved.fingerprint.clone())).0.is_none(), "{asked:?} once more");
            kept.push((applied, resolved.fingerprint));
        }
        assert!(edit(mode, Some(1.0), Some(kept[0].1.clone())).0.is_none(), "1 is what it runs at anyway");
    }

    // An upscale's LoRA serves every size, and every start if it has a table of its own steps: the next upscale keeps it as it is.
    // One that doesn't goes before another is read (cr-704).
    for own_steps in [true, false] {
        let mut config = serde_json::json!({});
        if own_steps {
            config["table_keys"] = make_cfg(MinimaxH3Modulation::Full)["table_keys"].clone();
        }
        let lora = checkpoint("fl2va_regenerate", COZY_ARCH_LORA, config, &[
            ("transformer_blocks.0.attn.to_q.lora_A.weight", &[1, 4]),
            ("transformer_blocks.0.attn.to_q.lora_B.weight", &[8, 1]),
        ]);
        let mut slots = WeightSlots::new();
        slots.insert_checkpoint("primary", Arc::clone(&pruned), None);
        slots.insert_checkpoint("regenerate_lora", lora, None);
        let upscale = |to: &str, denoise: f64, fingerprint: Option<Vec<String>>| {
            let input = UpscaleInput::from_wire_value(serde_json::json!({"video": {"file": "clip"}, "to": to, "denoise": denoise})).unwrap();
            let hints = EntrypointPrepareHints::typed("upscale").with_prepared_state(prepare_upscale_request(&input).unwrap());
            let mut gone = false;
            let mut let_go = || gone = true;
            let resolved = resolve_h3_request_adapters(&hints, &slots, &mut strassen_model::HeldAdapters::new(fingerprint, &mut let_go)).unwrap();
            (resolved, gone)
        };
        let (first, gone) = upscale("1440p", 0.7, None);
        let first = first.unwrap();
        assert!(!gone && first.loras.len() == 1);
        for (to, denoise) in [("1440p", 0.7), ("1080p", 0.7), ("1440p", 0.8)] {
            let (next, gone) = upscale(to, denoise, Some(first.fingerprint.clone()));
            let another = denoise != 0.7 && !own_steps;
            assert_eq!((next.is_some(), gone), (another, another), "{to}, denoise {denoise}, own steps: {own_steps}");
        }
    }
}

/// Through a run's own request: Turbo never reads the model's output layers, so a run says what it left out of a LoRA.
#[test]
fn a_loras_output_layers_are_left_out_under_turbo_and_the_run_says_so() {
    use strassen::SmArch;
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
    use strassen::engine::Engine;

    let store = Arc::new(CheckpointWeightStore::new());
    for module in ["proj_in", "proj_out", "audio_proj_out"] {
        store.insert_f32("model", &format!("{module}.weight"), [2, 2], &[0.0; 4]).unwrap();
    }
    let mut host = strassen_model::HostAuthorSession::open_cpu(Engine::cpu(SmArch::Sm89), store).unwrap().with_default_slot("model");
    let mut harness = strassen_model::LocalRunHarness::new();
    let mut said = |loras: &[&[&str]]| {
        let layer = |m: &&str| LoraLayerDelta::new(*m, 2, 2, 1, 1.0, vec![1.0; 2], vec![1.0; 2], None, LoraFormat::StandardLora).unwrap();
        let set = loras.iter().enumerate().fold(LoraSet::empty(), |set, (i, modules)| {
            set.with_adapter(LoraAdapter::from_layers(format!("lora {i}"), LoraFormat::StandardLora, 1.0, modules.iter().map(layer).collect()))
        });
        let mut env = harness.env().with_loras(Arc::new(set));
        host.run_request(&mut env, 1, |req| {
            Box::pin(async move { super::adapters::turbo_leaves_out(&req.host_resource::<LoraSet>(strassen_model::LORAS_RESOURCE_KEY).unwrap()) })
        })
    };
    assert_eq!(said(&[]).unwrap(), None);
    assert_eq!(said(&[&["proj_in"]]).unwrap(), None);
    for loras in [&[&["proj_in", "proj_out"][..]][..], &[&["proj_in"], &["proj_in", "audio_proj_out"]]] {
        assert!(said(loras).unwrap().unwrap().contains("output layers was left out"));
    }
    let refused = said(&[&["proj_in"], &["proj_out", "audio_proj_out"]]).unwrap_err().to_string();
    assert!(refused.contains("Turn Turbo off"), "{refused}");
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
        strength: 1.0,
    };
    let mut stack = H3AdapterStack::new();
    bound.push(&mut stack).expect("plate prefixes must strip cleanly and match transformer_ref");
    let set = stack.into_lora_set().unwrap();
    let dq = set.deltas_for("transformer_blocks.0.attn.to_q");
    let dk = set.deltas_for("transformer_blocks.0.attn.to_k");
    assert_eq!(dq.len(), 1);
    assert_eq!(dk.len(), 1);
    assert_eq!(dq[0].effective_scale, PlateMode::VfxEdit.default_strength() * 4.0);
    assert_eq!(dk[0].effective_scale, PlateMode::VfxEdit.default_strength() * 6.0);
}

#[test]
fn bound_h3_plate_push_loads_comfyui_kohya_fused_qkv_swiglu_and_handles_curves_lokr_and_self_suppression() {
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor};

    use crate::checkpoints::load_upscale_2k_overlay_from_checkpoint;
    use crate::pdd::{AdalnPrunedHostTables, AdalnTableLayout, MODALITY_VIDEO_TAG};
    use crate::plates::{H3AdapterKind, load_h3_adapter_safetensors};

    let dir = tempfile::tempdir().unwrap();
    let store = tensorfs::store::Store::shared(dir.path()).unwrap();

    let make_t = |key: &str, dtype: Dtype, shape: Vec<u64>, offset: u64, length: u64| Tensor {
        key: key.into(),
        dtype,
        shape,
        body: Body::Data(Location { chunk: 0, offset, length }),
    };
    let build_f32_ck = |comp_name: &str, tensors_spec: &[(&str, Vec<u64>, Vec<f32>)]| {
        let mut blob = Vec::new();
        let mut tf_tensors = Vec::with_capacity(tensors_spec.len());
        for (key, shape, vals) in tensors_spec {
            let aligned = blob.len().next_multiple_of(4096);
            blob.resize(aligned, 0);
            let offset = blob.len() as u64;
            for v in vals {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            tf_tensors.push(make_t(key, Dtype::F32, shape.clone(), offset, (vals.len() * 4) as u64));
        }
        let chunk = store.put_bytes(&blob).unwrap();
        let comp = Component {
            name: comp_name.into(),
            class: ClassRef::new("peft", "1", "Adapter"),
            config: Config::new(),
            tensors: tf_tensors,
            ..Default::default()
        };
        let hdr = Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap();
        let id = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        store.checkpoint_by_digest(&id.sha256).unwrap()
    };

    let primary_bytes = vec![0u8; 4096 * 5];
    let primary_chunk = store.put_bytes(&primary_bytes).unwrap();
    let primary_comp = Component {
        name: "transformer_ref".into(),
        class: ClassRef::new("cozy", "1", "MiniMaxH3Transformer3DModel"),
        config: Config::new(),
        tensors: vec![
            make_t("transformer_blocks.0.attn.to_q.weight", Dtype::BF16, vec![2, 2], 0, 8),
            make_t("transformer_blocks.0.attn.to_k.weight", Dtype::BF16, vec![2, 2], 4096, 8),
            make_t("transformer_blocks.0.attn.to_v.weight", Dtype::BF16, vec![2, 2], 4096 * 2, 8),
            make_t("transformer_blocks.0.ff.net.0.proj.weight", Dtype::BF16, vec![4, 2], 4096 * 3, 16),
            make_t("transformer_blocks.0.ff.net.2.weight", Dtype::BF16, vec![2, 4], 4096 * 4, 16),
        ],
        ..Default::default()
    };
    let primary_hdr = Header::new(vec![primary_chunk], None, vec![primary_comp], Metadata::new()).unwrap();
    let primary_id = store.put_bytes(&primary_hdr.to_cbor().unwrap()).unwrap();
    let primary_ck = store.checkpoint_by_digest(&primary_id.sha256).unwrap();

    // 1. Unconverted ComfyUI (`diffusion_model.blocks.0.attn.qkv_proj`, `mlp.fc1`) +
    //    Kohya (`lora_unet_blocks_0_mlp_fc2`) plate checkpoint.
    let plate_ck = build_f32_ck(
        "lora",
        &[
            ("diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", vec![1, 2], vec![1.0, 2.0]),
            (
                "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight",
                vec![6, 1],
                vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            ),
            ("diffusion_model.blocks.0.mlp.fc1.lora_A.weight", vec![1, 2], vec![1.0, 1.0]),
            ("diffusion_model.blocks.0.mlp.fc1.lora_B.weight", vec![4, 1], vec![1.0, 2.0, 3.0, 4.0]),
            ("lora_unet_blocks_0_mlp_fc2.lora_down.weight", vec![1, 4], vec![1.0, 0.0, 0.0, 1.0]),
            ("lora_unet_blocks_0_mlp_fc2.lora_up.weight", vec![2, 1], vec![7.0, 8.0]),
        ],
    );
    let bound = BoundH3Plate {
        mode: PlateMode::CharacterSwap,
        checkpoint: &plate_ck,
        primary: &primary_ck,
        strength: 1.0,
    };
    let mut stack = H3AdapterStack::new();
    bound
        .push(&mut stack)
        .expect("ComfyUI/Kohya fused qkv_proj, mlp.fc1, and lora_unet_ plate must load cleanly");
    let set = stack.into_lora_set().unwrap();
    assert_eq!(set.deltas_for("transformer_blocks.0.attn.to_q")[0].up, [10.0, 20.0].as_slice());
    assert_eq!(set.deltas_for("transformer_blocks.0.attn.to_k")[0].up, [30.0, 40.0].as_slice());
    assert_eq!(set.deltas_for("transformer_blocks.0.attn.to_v")[0].up, [50.0, 60.0].as_slice());
    // SwiGLU half-swap: [1, 2, 3, 4] -> [3, 4, 1, 2].
    assert_eq!(
        set.deltas_for("transformer_blocks.0.ff.net.0.proj")[0].up,
        [3.0, 4.0, 1.0, 2.0].as_slice()
    );
    assert_eq!(set.deltas_for("transformer_blocks.0.ff.net.2")[0].up, [7.0, 8.0].as_slice());

    // 2. LoKr plate & LoKr-only Regenerate-2K checkpoints must fail loudly with `Error::Unsupported`.
    let lokr_plate_ck = build_f32_ck(
        "lora",
        &[
            ("diffusion_model.blocks.0.mlp.fc2.lokr_w1.weight", vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            ("diffusion_model.blocks.0.mlp.fc2.lokr_w2.weight", vec![1, 2], vec![2.0, 3.0]),
        ],
    );
    let mut lokr_stack = H3AdapterStack::new();
    let lokr_plate_err = BoundH3Plate {
        mode: PlateMode::VfxEdit,
        checkpoint: &lokr_plate_ck,
        primary: &primary_ck,
        strength: 1.0,
    }
    .push(&mut lokr_stack)
    .unwrap_err();
    assert!(
        matches!(lokr_plate_err, strassen::Error::Unsupported(_))
            && lokr_plate_err.to_string().contains("LoKr"),
        "expected Unsupported LoKr plate error, got {lokr_plate_err:?}"
    );

    let mut small_cfg = MinimaxH3Config::fl2va();
    small_cfg.num_layers = 1;
    small_cfg.hidden_size = 2;
    let layout = AdalnTableLayout::new(vec![0.0_f32], vec![(0, MODALITY_VIDEO_TAG)]).unwrap();

    let lokr_reg_ck = build_f32_ck(
        "fl2va_regenerate",
        &[
            ("diffusion_model.blocks.0.mlp.fc2.lokr_w1.weight", vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            ("diffusion_model.blocks.0.mlp.fc2.lokr_w2.weight", vec![1, 2], vec![2.0, 3.0]),
        ],
    );
    let lokr_reg_err = load_upscale_2k_overlay_from_checkpoint(&lokr_reg_ck, &small_cfg, &layout)
        .err()
        .expect("LoKr-only fl2va_regenerate must fail loudly, never silently return None");
    assert!(
        matches!(lokr_reg_err, strassen::Error::Unsupported(_))
            && lokr_reg_err.to_string().contains("LoKr"),
        "expected Unsupported LoKr upscale error, got {lokr_reg_err:?}"
    );

    // 3. Same-overlay self-curve suppression in `load_upscale_2k_overlay_from_checkpoint`:
    //    when `fl2va_regenerate` carries pre-baked `norm_out.table` + `adaln_proj.table` AND
    //    its own `adaln_curve`, curves must NOT be re-emitted (`base + 2 * curve`).
    let self_baked_reg_ck = build_f32_ck(
        "fl2va_regenerate",
        &[
            ("norm_out.table", vec![1, 2, 2], vec![0.0; 4]),
            ("transformer_blocks.0.adaln_proj.table", vec![1, 6, 2], vec![11.0; 12]),
            ("transformer_blocks.0.adaln_curve.table", vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            ("transformer_blocks.0.adaln_curve.lora_A.weight", vec![1, 2], vec![1.0, 0.0]),
            ("transformer_blocks.0.adaln_curve.lora_B.weight", vec![36, 1], vec![2.0; 36]),
        ],
    );
    let reg_ov =
        load_upscale_2k_overlay_from_checkpoint(&self_baked_reg_ck, &small_cfg, &layout).unwrap();
    assert!(reg_ov.adaln_tables.is_some());
    assert!(
        reg_ov.adaln_curves.is_none(),
        "self-baked fl2va_regenerate overlay must suppress its own adaln_curves"
    );

    // 4. `PrecomputedAdalnTables::apply_adaln_curves` vs `AdalnPrunedHostTables::with_adaln_curves`
    //    parity & `finish_h3_adapter_resolution` baking curves once into `AdalnPrunedHostTables`.
    let curve_bytes = strassen_model::encode_f32_safetensors(
        &BTreeMap::new(),
        &[
            ("adaln_t_table", &[2, 2][..], &[1.0f32, 0.0, 0.0, 1.0][..]),
            ("blocks.0.adaln_proj.linear.lora_A.weight", &[1, 2][..], &[1.0f32, 0.0][..]),
            ("blocks.0.adaln_proj.linear.lora_B.weight", &[36, 1][..], &[2.0f32; 36][..]),
        ],
        1 << 20,
    )
    .unwrap();
    let curve_loaded =
        load_h3_adapter_safetensors("curve_only", H3AdapterKind::User, &curve_bytes, 0.5).unwrap();
    let mut curve_stack = H3AdapterStack::new();
    curve_stack.push(curve_loaded);
    let curve_parts = curve_stack.into_parts();
    assert!(curve_parts.has_adaln_curves());

    let base_tables = Arc::new(
        AdalnPrunedHostTables::new(layout, 2, vec![0.0; 4], vec![vec![10.0; 12]]).unwrap(),
    );
    let curves_arc = Arc::new(curve_parts.adaln_curves);
    let parity_layout = AdalnTableLayout::new(
        vec![0.0_f32, 0.25_f32, 1.0_f32],
        vec![(0, 0), (1, 1), (2, 2)],
    )
    .unwrap();
    let parity_base_rows = vec![10.0_f32; 3 * 12];
    let pruned_parity = AdalnPrunedHostTables::new(
        parity_layout,
        2,
        vec![0.0; 3 * 4],
        vec![parity_base_rows.clone()],
    )
    .unwrap()
    .with_adaln_curves(&curves_arc)
    .unwrap();
    let mut precomputed_parity = crate::runner::PrecomputedAdalnTables {
        hidden_size: 2,
        timestep_to_idx: BTreeMap::from([
            (crate::runner::canonical_f32_bits(0.0), 0),
            (crate::runner::canonical_f32_bits(0.25), 1),
            (crate::runner::canonical_f32_bits(1.0), 2),
        ]),
        norm_out_f32: vec![0.0; 3 * 4],
        pair_to_row: BTreeMap::from([((0, 0), 0), ((1, 1), 1), ((2, 2), 2)]),
        block_rows_f32: vec![parity_base_rows],
    };
    precomputed_parity.apply_adaln_curves(&curves_arc).unwrap();
    for (t, tag) in [(0.0_f32, 0u8), (0.25, 1), (1.0, 2)] {
        assert_eq!(
            precomputed_parity.lookup_block_row(0, t, tag).unwrap(),
            pruned_parity.lookup_block_row(0, t, tag).unwrap(),
            "PrecomputedAdalnTables and AdalnPrunedHostTables curve parity mismatch at t={t}, tag={tag}"
        );
    }

    let resolved = finish_h3_adapter_resolution(
        vec!["curve_test".into()],
        Arc::new(curve_parts.lora_set),
        Some(curves_arc),
        H3RequestAdapterBundle {
            adaln_tables: Some(base_tables),
            ..Default::default()
        },
        &small_cfg,
    )
    .unwrap()
    .unwrap();
    let bundle = resolved.resources[H3_ADAPTER_BUNDLE_RESOURCE_KEY]
        .downcast_ref::<H3RequestAdapterBundle>()
        .unwrap();
    // Curve delta = 0.5 * (2.0 * 1.0) = +1.0 added onto base 10.0 -> 11.0!
    assert!(bundle.adaln_curves.is_none(), "baked curves must not be double-applied");
    let baked_row = bundle
        .adaln_tables
        .as_ref()
        .unwrap()
        .lookup_block_row(0, 0.0, MODALITY_VIDEO_TAG)
        .unwrap();
    assert!(baked_row.iter().all(|&v| (v - 11.0).abs() < 1e-6), "got {baked_row:?}");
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
        for (t, &Range { start: f0, end: f1 }) in ranges.iter().enumerate() {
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
        assert_eq!(ranges[0], 0..1);
        assert_eq!(ranges[4], 13..17);
        assert_eq!(ranges[5], 17..18);
        assert_eq!(ranges[6], 18..22);
        if exact_full_cover {
            assert_eq!(ranges[lat_n - 1].end, pix_n);
        }
    }
    // Specific final-clip clamping check for padded `120 -> 37` (clip 7 starts at 119; t=36 padded with frame 119):
    let r120 = h3_vae_latent_pixel_ranges(120, 37);
    assert_eq!(r120[35], 119..120);
    assert_eq!(r120[36], 119..120);
    // Exact `17n + 5` partition checks for `124 -> 37` and `362 -> 107`:
    let r124 = h3_vae_latent_pixel_ranges(124, 37);
    assert_eq!(r124[35], 119..120);
    assert_eq!(r124[36], 120..124);
    let r362 = h3_vae_latent_pixel_ranges(362, 107);
    assert_eq!(r362[105], 357..358);
    assert_eq!(r362[106], 358..362);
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
            preserve_white_margin: false,
            began_s: None,
        },
        H3ReferenceInput {
            kind: RefKind::Image,
            source: MediaSource::Staged(ref_img_path),
            has_audio: None,
            lends_voice: false,
            is_edit: false,
            preserve_white_margin: false,
            began_s: None,
        },
        H3ReferenceInput {
            kind: RefKind::Video,
            source: MediaSource::Staged(ref_vid_path),
            has_audio: Some(false),
            lends_voice: false,
            is_edit: false,
            preserve_white_margin: false,
            began_s: None,
        },
    ];

    // Missing plate_src must fail loudly.
    assert!(decode_all_reference_media(&refs, None, pw, ph, 512, None, None).is_err());

    let decoded = decode_all_reference_media(&refs, Some(&plate_src), pw, ph, 512, None, None).unwrap();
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

    // Of the clip that's edited no more is read than the film is long; another one is whole.
    for (is_edit, frames) in [(true, 6), (false, 12)] {
        let clip = H3ReferenceInput { is_edit, ..refs[2].clone() };
        assert_eq!(decode_all_reference_media(&[clip], None, pw, ph, 512, None, Some(6)).unwrap()[0].num_frames, frames);
    }
}

#[test]
fn locked_audio_offsets_by_pickup_window_without_restarting_at_zero() {
    let sr = H3_AUDIO_SAMPLING_RATE as usize; // 32_000
    // 30 s ramp where sample value == sample index so any 0:00 restart is immediately obvious.
    let total = 30 * sr;
    let left: Vec<f32> = (0..total).map(|i| i as f32).collect();
    let right: Vec<f32> = (0..total).map(|i| -(i as f32)).collect();
    let inline = MediaSource::InlineAudio {
        left,
        right,
        sample_rate: H3_AUDIO_SAMPLING_RATE,
    };

    // Segment 2 pickup at frame 294 (`start_s = 12.25 s`), carrying 22 frames (`22/24 s`).
    let pick_joined = PickupRequest {
        take_video: None,
        start_s: 294.0 / 24.0,
        carry_frames: 22,
        carry_audio: true,
        joined: true,
    };
    let (clip_start_s, lead_pad) = locked_audio_clip_window(pick_joined.start_s, 22);
    assert_eq!(lead_pad, 0);
    assert!((clip_start_s - (272.0 / 24.0)).abs() < 1e-9);
    // Delivered mux offset backs up by 1 frame (splice overlap) from `start_s`: `(293/24) s`.
    let deliver_off_joined = locked_audio_deliver_offset_s(Some(pick_joined.start_s), 22, 21);
    assert!((deliver_off_joined - (293.0 / 24.0)).abs() < 1e-9);
    // Unjoined pickup delivers starting right at `start_s = 294/24 s`.
    let deliver_off_unjoined = locked_audio_deliver_offset_s(Some(pick_joined.start_s), 22, 22);
    assert!((deliver_off_unjoined - (294.0 / 24.0)).abs() < 1e-9);
    // Non-pickup starts at 0.0 s.
    assert_eq!(locked_audio_deliver_offset_s(None, 0, 0), 0.0);
    // Very early pickup (`start_s = 10/24 < 22/24`) decodes from 0.0 s and left-pads 12 frames.
    let pick_early = PickupRequest {
        take_video: None,
        start_s: 10.0 / 24.0,
        carry_frames: 22,
        carry_audio: true,
        joined: true,
    };
    let (early_start, early_pad) = locked_audio_clip_window(pick_early.start_s, 22);
    assert_eq!(early_start, 0.0);
    assert_eq!(early_pad, 16_000); // 12/24 s * 32_000 = 16_000 samples

    // `decode_audio_source_range` slices exact segment-2 window instead of restarting at 0:00.
    let (seg2_l, seg2_r) = decode_audio_source_range(&inline, clip_start_s, 13.0).unwrap();
    let expected_start_sample = (clip_start_s * f64::from(H3_AUDIO_SAMPLING_RATE)).round() as usize;
    assert_eq!(seg2_l[0], expected_start_sample as f32);
    assert_eq!(seg2_r[0], -(expected_start_sample as f32));
    assert_eq!(seg2_l.len(), 13 * sr);

    // Seeking past EOF of a valid shorter track returns 1-hop silence instead of panicking.
    let (past_l, past_r) = decode_audio_source_range(&inline, 45.0, 5.0).unwrap();
    assert_eq!((past_l.len(), past_r.len()), (H3_AUDIO_DEFAULT_HOP, H3_AUDIO_DEFAULT_HOP));
    assert!(past_l.iter().all(|&v| v == 0.0) && past_r.iter().all(|&v| v == 0.0));

    // `decode_all_reference_media` offsets locked `<Audio 1>` while keeping `lends_voice` refs at 0.0 s!
    let refs = vec![
        H3ReferenceInput {
            kind: RefKind::Audio,
            source: inline.clone(),
            has_audio: Some(true),
            lends_voice: false,
            is_edit: false,
            preserve_white_margin: false,
            began_s: None,
        },
        H3ReferenceInput {
            kind: RefKind::Audio,
            source: inline,
            has_audio: Some(true),
            lends_voice: true,
            is_edit: false,
            preserve_white_margin: false,
            began_s: None,
        },
    ];
    let decoded = decode_all_reference_media(&refs, None, 1344, 768, 512, Some((12.0, 5.0)), None).unwrap();
    assert_eq!(decoded[0].audio_start_s, 12.0);
    assert_eq!(decoded[0].audio_stereo.as_ref().unwrap().0[0], (12 * sr) as f32);
    assert_eq!(decoded[1].audio_start_s, 0.0);
    assert_eq!(decoded[1].audio_stereo.as_ref().unwrap().0[0], 0.0);
}

#[test]
fn with_source_sound_respects_nonzero_start_s_on_later_segments() {
    if !ffmpeg_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let video = dir.path().join("seg2.mp4");
    let source = dir.path().join("track.wav");
    // 1 s video, 3 s audio: first 1.5 s silent, second 1.5 s strong 440 Hz tone!
    assert!(
        std::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=160x96:r=24:d=1"])
            .arg(&video)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        std::process::Command::new("ffmpeg")
            .args([
                "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                "aevalsrc=0.4*sin(2*PI*440*t)*gte(t\\,1.5)|0.4*sin(2*PI*440*t)*gte(t\\,1.5):s=32000:d=3.0",
                "-ac", "2", "-c:a", "pcm_s16le",
            ])
            .arg(&source)
            .status()
            .unwrap()
            .success()
    );

    // Segment 1 (`start_s = 0.0`, `1.0 s`) gets the silent first second.
    let (seg1, warn1) = with_source_sound(video.clone(), &source, 0.0, 1.0, false, &BTreeMap::new());
    assert_eq!(warn1, None);
    let pcm1 = Mp4Reader::read_audio_stereo_f32(&seg1, 32_000, None, None).unwrap();
    let rms1 = (pcm1.left.iter().map(|v| v * v).sum::<f32>() / pcm1.left.len().max(1) as f32).sqrt();
    assert!(rms1 < 0.01, "segment 1 (0..1s) should be silent, got rms={rms1}");

    // Segment 2 (`start_s = 1.75`, `1.0 s`) gets the 440 Hz tone instead of restarting at 0:00!
    let (seg2, warn2) = with_source_sound(video, &source, 1.75, 1.0, false, &BTreeMap::new());
    assert_eq!(warn2, None);
    let pcm2 = Mp4Reader::read_audio_stereo_f32(&seg2, 32_000, None, None).unwrap();
    let rms2 = (pcm2.left.iter().map(|v| v * v).sum::<f32>() / pcm2.left.len().max(1) as f32).sqrt();
    assert!(rms2 > 0.20, "segment 2 (1.75..2.75s) must carry the 440 Hz tone, got rms={rms2}");
}

#[test]
fn slice_h3_delivered_audio_separates_joined_splice_and_unjoined_continuation_contracts() {
    let make_pcm = |n: usize| -> (Vec<f32>, Vec<f32>) {
        let l: Vec<f32> = (0..n).map(|i| (i + 1) as f32).collect();
        let r: Vec<f32> = (0..n).map(|i| -((i + 1) as f32)).collect();
        (l, r)
    };

    // 1. Standalone 362-frame clip (`splice = None`, `export_av_context = false`):
    //    `audio_ticks(362) = 603 -> 482_400` samples, video = `482_667` -> pads 267-sample sub-tick tail.
    let (l362, r362) = make_pcm(603 * 800);
    let meta362 = H3PostDenoiseMeta {
        effective_num_frames: 362,
        deliver_start_frame: 0,
        deliver_end_frame: 362,
        carried_frames: 0,
        carried_audio: false,
        entry_audio_offset: Rational::ZERO,
        splice: None,
        retake_warnings: Vec::new(),
    };
    let (standalone_l, standalone_r) =
        slice_h3_delivered_audio(&l362, &r362, &meta362, false, 0, false);
    assert_eq!((standalone_l.len(), standalone_r.len()), (482_667, 482_667));
    assert_eq!(standalone_l[0], 1.0);
    assert_eq!(standalone_l[482_399], 482_400.0);
    assert!(
        standalone_l[482_400..].iter().all(|&v| v == 0.0),
        "standalone 267-sample sub-tick tail must zero-pad cleanly"
    );

    // 2. Unjoined 3-segment `ContinuationPlan` chain (`362 + 289 + 289 = 940` frames, `splice = None`):
    //    Seg 1 exporting unjoined audio does NOT zero-pad (no 8.33 ms silence dropout before Seg 2);
    //    Seg 2 (`entry = -1/3`, exporting) starts 266 samples early (`29_067..414_400`);
    //    Seg 3 (`entry = -1/3`, final) pads only the final 267-sample tail (`29_067..414_667`).
    //    Sum = `482_400 + 385_333 + 385_600 = 1_253_333 == round(940 * 32000 / 24)` exact!
    let (u1_l, _) = slice_h3_delivered_audio(&l362, &r362, &meta362, true, 22, true);
    assert_eq!(u1_l.len(), 482_400, "unjoined exporting Seg 1 must not pad a silence dropout");
    let (l311, r311) = make_pcm(518 * 800);
    let meta311_unjoined = H3PostDenoiseMeta {
        effective_num_frames: 311,
        deliver_start_frame: 22,
        deliver_end_frame: 311,
        carried_frames: 22,
        carried_audio: true,
        entry_audio_offset: Rational::from_ratio_const(-1, 3),
        splice: None,
        retake_warnings: Vec::new(),
    };
    let (u2_l, _) = slice_h3_delivered_audio(&l311, &r311, &meta311_unjoined, true, 22, true);
    assert_eq!(u2_l.len(), 385_333);
    assert_eq!(u2_l[0], 29_068.0);
    assert_eq!(*u2_l.last().unwrap(), 414_400.0);
    let (u3_l, _) = slice_h3_delivered_audio(&l311, &r311, &meta311_unjoined, false, 0, false);
    assert_eq!(u3_l.len(), 385_600);
    assert_eq!(u3_l[0], 29_068.0);
    assert_eq!(u3_l[385_332], 414_400.0);
    assert!(u3_l[385_333..].iter().all(|&v| v == 0.0));
    assert_eq!(u1_l.len() + u2_l.len() + u3_l.len(), 1_253_333);

    // 3. Joined 5-segment 60s shot (`splice = Some`): `align_context_rows` already shifted carried
    //    audio by `+entry_audio_offset`, so target tick `(5/3) * 21 = 35` (`sample 28_000`) ALWAYS
    //    matches video frame 21 across Seg 2 (`entry = 0`), Seg 3–5 (`entry = -1/3`), and after a
    //    124-frame (`exit = +1/3`) clip (`entry = +1/3`), with zero crossfade phase shift!
    let meta311_joined_base = H3PostDenoiseMeta {
        effective_num_frames: 311,
        deliver_start_frame: 21,
        deliver_end_frame: 311,
        carried_frames: 22,
        carried_audio: true,
        entry_audio_offset: Rational::ZERO,
        splice: Some(strassen_media::splice::SpliceAt {
            start_s: 294.0 / 24.0,
            end_s: None,
            overlap_s: 1.0 / 24.0,
        }),
        retake_warnings: Vec::new(),
    };
    for entry in [
        Rational::ZERO,
        Rational::from_ratio_const(-1, 3),
        Rational::from_ratio_const(1, 3),
    ] {
        let meta = H3PostDenoiseMeta { entry_audio_offset: entry, ..meta311_joined_base.clone() };
        let (sl, sr) = slice_h3_delivered_audio(&l311, &r311, &meta, true, 22, true);
        assert_eq!((sl.len(), sr.len()), (386_667, 386_667), "entry={entry}");
        assert_eq!(
            sl[0], 28_001.0,
            "joined splice must lock to exact frame 21 (sample 28_000) without entry_adj shift (entry={entry})"
        );
        assert_eq!(sl[386_399], 414_400.0);
        assert!(sl[386_400..].iter().all(|&v| v == 0.0));
    }

    // 4. Joined retake (`deliver = [21..180)`, `entry = -1/3`): exact `[28_000..240_000)` = `212_000` samples.
    let meta_retake = H3PostDenoiseMeta {
        effective_num_frames: 219,
        deliver_start_frame: 21,
        deliver_end_frame: 180,
        carried_frames: 22,
        carried_audio: true,
        entry_audio_offset: Rational::from_ratio_const(-1, 3),
        splice: Some(strassen_media::splice::SpliceAt {
            start_s: 4.0,
            end_s: Some(10.0),
            overlap_s: 1.0 / 24.0,
        }),
        retake_warnings: Vec::new(),
    };
    let (rt_l, _) = slice_h3_delivered_audio(&l311, &r311, &meta_retake, false, 0, false);
    assert_eq!(rt_l.len(), 212_000);
    assert_eq!(rt_l[0], 28_001.0);
    assert_eq!(*rt_l.last().unwrap(), 240_000.0);
}

#[test]
fn locked_video_ref_pickup_audio_seeks_to_pickup_window_and_matches_delivery_offset() {
    if !ffmpeg_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let ref_video = dir.path().join("ref_video.mp4");
    // 3 s reference video: silent 0.0..1.5 s, loud stereo 440 Hz tone 1.5..3.0 s.
    assert!(
        std::process::Command::new("ffmpeg")
            .args([
                "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=s=160x96:r=24:d=3.0",
                "-f", "lavfi", "-i",
                "aevalsrc=0.4*sin(2*PI*440*t)*gte(t\\,1.5)|0.4*sin(2*PI*440*t)*gte(t\\,1.5):s=32000:d=3.0",
                "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-b:a", "192k",
            ])
            .arg(&ref_video)
            .status()
            .unwrap()
            .success()
    );

    let input = H3ReferenceInput {
        kind: RefKind::Video,
        source: MediaSource::Staged(ref_video.clone()),
        has_audio: Some(true),
        lends_voice: false,
        is_edit: false,
        preserve_white_margin: false,
        began_s: None,
    };
    // Stage 1 decoded `<Video 1>` starting at `0:00` (silent opening second).
    let dr = DecodedRefMedia {
        kind: RefKind::Video,
        width: 160,
        height: 96,
        num_frames: 24,
        fps: 24.0,
        rgb_frames: vec![0; 24 * 160 * 96 * 3],
        audio_stereo: Some((vec![0.0; 32_000], vec![0.0; 32_000])),
        audio_start_s: 0.0,
    };
    // Pickup at `start_s = 2.5 s` with `head = 22` frames (`~0.9167 s`) -> clip window starts at `~1.583 s`,
    // squarely inside the 440 Hz tone!
    let pick = PickupRequest {
        take_video: None,
        start_s: 2.5,
        carry_frames: 22,
        carry_audio: true,
        joined: true,
    };
    let (pcm_l, pcm_r) = resolve_pickup_locked_audio_pcm(&input, &dr, pick.start_s, 22, 39)
        .unwrap()
        .expect("locked <Video 1> on pickup must resolve stereo PCM");
    assert_eq!(pcm_l.len(), pcm_r.len());
    let first_sec = pcm_l.len().min(32_000);
    let rms = (pcm_l[..first_sec].iter().map(|v| v * v).sum::<f32>() / first_sec as f32).sqrt();
    assert!(
        rms > 0.15,
        "locked <Video 1> Stage 3 pickup audio must seek to ~1.58s tone instead of restarting at 0:00 (got rms={rms})"
    );
    // Stage 6 delivery offset matches `pickup.start_s - 1/24` cleanly.
    let deliver_off = locked_audio_deliver_offset_s(Some(pick.start_s), 22, 21);
    assert!((deliver_off - (2.5 - 1.0 / 24.0)).abs() < 1e-6);
}

#[test]
fn bypassed_streaming_composite_encodes_keeping_once_with_retry_and_stays_splice_compatible() {
    if !ffmpeg_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let source_path = dir.path().join("source.mp4");
    let out_mp4 = dir.path().join("minimax-h3-out.mp4");
    let (w, h) = (320u32, 192u32);
    let n_frames = 48usize;
    let frame_bytes = w as usize * h as usize * 3;
    let src_rgb: Vec<u8> = (0..n_frames)
        .flat_map(|f| {
            (0..h as usize).flat_map(move |y| {
                (0..w as usize).flat_map(move |x| {
                    [
                        ((x * 3 + f * 5) & 0xff) as u8,
                        ((y * 5 + f * 3) & 0xff) as u8,
                        (((x ^ y) + f * 7) & 0xff) as u8,
                    ]
                })
            })
        })
        .collect();
    let mut sw = Mp4StreamWriter::start(
        Mp4StreamWriterConfig::new(&source_path, w, h)
            .with_fps(24)
            .with_crf(8)
            .with_preset("ultrafast")
            .with_color_range(VideoColorRange::Limited),
        None,
    )
    .unwrap();
    sw.push_rgb8_chunk(&src_rgb, n_frames).unwrap();
    sw.finish().unwrap();

    // Global chromatic relight edit so `Auto` bypasses at EOF and delivers the compact
    // `for_keeping()` fallback MP4 encoded alongside the compositor (zero CRF 8 round-trip or
    // raw RGB8 scratch file!).
    let relit_rgb: Vec<u8> = src_rgb
        .chunks_exact(3)
        .flat_map(|px| {
            [
                (f32::from(px[2]) * 0.35) as u8,
                (f32::from(px[0]) * 0.35) as u8,
                (f32::from(px[1]) * 1.15 + 75.0).min(255.0) as u8,
            ]
        })
        .collect();
    let audio: Vec<f32> = (0..(n_frames * 32_000 / 24))
        .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 32_000.0).sin())
        .collect();

    let keeping_cfg = Mp4StreamWriterConfig::new(&out_mp4, w, h)
        .with_fps(24)
        .with_color_range(VideoColorRange::Limited)
        .with_metadata_tag("title", "gpu-worker minimax-h3")
        .for_keeping();
    let mut sink =
        H3CompositeSink::start(&source_path, VideoCompositeMode::Auto, &keeping_cfg, Some((&audio, &audio)))
            .unwrap();
    // Simulate a tiled-VAE OOM retry after 8 frames to confirm clean reset with zero duplication!
    sink.push_chunk(strassen_media::tiling::Rgb8FrameChunk {
        num_frames: 8,
        width: w as usize,
        height: h as usize,
        data: relit_rgb[..8 * frame_bytes].to_vec(),
    })
    .unwrap();
    sink.reset_for_retry().unwrap();

    for start in (0..n_frames).step_by(8) {
        let end = (start + 8).min(n_frames);
        sink.push_chunk(strassen_media::tiling::Rgb8FrameChunk {
            num_frames: end - start,
            width: w as usize,
            height: h as usize,
            data: relit_rgb[start * frame_bytes..end * frame_bytes].to_vec(),
        })
        .unwrap();
    }
    let (kept_path, report, warning) = sink.finish(n_frames).unwrap();
    assert!(report.bypassed, "global relight must Auto-bypass: {report:?}");
    assert!(warning.is_some());
    assert_eq!(kept_path, out_mp4);
    assert!(
        !out_mp4.with_file_name("minimax-h3-composited.mp4").exists(),
        "speculative composited MP4 must be deleted on Auto bypass"
    );
    let probe = Mp4Reader::probe(&kept_path).unwrap();
    assert_eq!((probe.width, probe.height, probe.frame_count), (w, h, Some(n_frames as u64)));
    assert!(probe.has_audio, "AAC audio must be written cleanly on direct bypass encode");
    assert_eq!(probe.color_range.as_deref(), Some("tv"));

    // Verify `splice_video` stream-copies the bypassed keeping MP4 (`encoded_again.is_none()`).
    let part_path = dir.path().join("part.mp4");
    let part_frames = 49usize;
    let part_rgb = vec![120u8; part_frames * frame_bytes];
    let part_audio = vec![0.1f32; part_frames * 32_000 / 24];
    let mut pw = Mp4StreamWriter::start(
        Mp4StreamWriterConfig::new(&part_path, w, h)
            .with_fps(24)
            .with_color_range(VideoColorRange::Limited)
            .for_splicing(),
        Some((&part_audio, &part_audio)),
    )
    .unwrap();
    pw.push_rgb8_chunk(&part_rgb, part_frames).unwrap();
    pw.finish().unwrap();

    let spliced_out = dir.path().join("spliced.mp4");
    let spliced = strassen_media::splice::splice_video(
        &kept_path,
        &part_path,
        &spliced_out,
        strassen_media::splice::SpliceAt {
            start_s: 2.0,
            end_s: None,
            overlap_s: 1.0 / 24.0,
        },
    )
    .unwrap();
    assert_eq!(
        spliced.encoded_again, None,
        "Auto-bypassed streaming composite MP4 must stay splice::WRITTEN-compatible (zero re-encode on subsequent joins)"
    );
}

#[test]
fn white_margins_stay_where_they_are_meant() {
    let base_ref = H3ReferenceInput {
        kind: RefKind::Image,
        source: MediaSource::InlineRgb { width: 64, height: 64, rgb: vec![255; 64 * 64 * 3] },
        has_audio: Some(false),
        lends_voice: false,
        is_edit: false,
        preserve_white_margin: false,
        began_s: None,
    };
    for cuts in [InferenceProfile::Quality, InferenceProfile::Fast, InferenceProfile::Aggressive] {
        assert!(has_margins_to_cut(cuts, &base_ref), "{cuts:?}");
    }
    assert!(!has_margins_to_cut(InferenceProfile::Exact, &base_ref));

    let orbit_white = H3ReferenceInput { preserve_white_margin: true, ..base_ref.clone() };
    assert!(
        !has_margins_to_cut(InferenceProfile::Fast, &orbit_white),
        "Orbit white-backdrop <Picture 1> must skip white-margin pruning"
    );

    let edit_ref = H3ReferenceInput { is_edit: true, ..base_ref };
    assert!(!has_margins_to_cut(InferenceProfile::Fast, &edit_ref));
}

#[test]
fn lossless_attention_pins_in_h3_block_attention_approx() {
    use strassen::SmArch;
    use strassen::adapter::{AttentionBackend, ModelWorkload};
    use strassen::kernels::QuantLane;
    use crate::plugin_video_req::h3_turbo_sparse_schedule;
    use crate::runner::H3DitBlockSpec;

    let make_spec = |policy: AttentionPolicy, step_idx: usize, global_seq_len: usize| {
        let mut outliers = vec![false; 50];
        outliers[45] = true;
        H3DitBlockSpec {
            segments: Vec::new(),
            step_idx,
            total_steps: 8,
            global_seq_len,
            protected_prefix: 128,
            attn_policy: policy,
            outlier_key_blocks: outliers,
            sequence_parallel: false,
            ff_stripes: 1,
            fold_norm_weights: false,
        }
    };

    // 1. Pinning any 16-bit lossless backend on a Fast Sol policy (where `dense_step_backend`
    //    was `Int8Mma`) updates `dense_step_backend` and forces `Approx::Exact` on all 50 blocks.
    let fast_sol = AttentionPolicy::from_sparse_schedule(
        h3_turbo_sparse_schedule(InferenceProfile::Fast),
        InferenceProfile::Fast,
        SmArch::Sm120,
    );
    assert_eq!(fast_sol.dense_step_backend, AttentionBackend::Int8Mma);
    for pin in [
        AttentionBackend::Auto,
        AttentionBackend::Cudnn,
        AttentionBackend::FlashAttention,
        AttentionBackend::Fp16Accum,
    ] {
        let pinned = fast_sol.clone().with_validated_backend(pin, SmArch::Sm120).unwrap();
        assert_eq!(pinned.dense_step_backend, pin);
        for step_idx in [0usize, 5usize] {
            let spec = make_spec(pinned.clone(), step_idx, 48_000);
            for blk in 0..50 {
                assert_eq!(
                    spec.block_attention_approx(blk),
                    Approx::Exact,
                    "lossless pin {pin:?} leaked non-Exact attention at step={step_idx} blk={blk}"
                );
            }
        }
    }

    // Even a manually constructed non-sparse lossless policy with stale `dense_step_backend = Int8Mma`
    // must never consult `dense_step_backend`.
    let stale_dense_backend = fast_sol.clone().with_backend(AttentionBackend::Cudnn);
    assert_eq!(stale_dense_backend.dense_step_backend, AttentionBackend::Int8Mma);
    let stale_spec = make_spec(stale_dense_backend, 0, 48_000);
    for blk in 0..50 {
        assert_eq!(stale_spec.block_attention_approx(blk), Approx::Exact);
    }

    // 2. Default non-sparse ImageDit (`Int8Mma`) keeps `Approx::Int8Dense` unchanged on 1 MP images
    //    (e.g. 1024 tokens), while an explicit lossless pin switches it to `Approx::Exact`.
    let img_pol = AttentionPolicy::from_table_for_lane(
        ModelWorkload::ImageDit,
        InferenceProfile::Quality,
        SmArch::Sm120,
        QuantLane::Int8ConvRot,
    );
    assert_eq!(img_pol.backend, AttentionBackend::Int8Mma);
    let short_spec = make_spec(img_pol.clone(), 0, 1024);
    assert_eq!(short_spec.block_attention_approx(0), Approx::Exact);
    assert_eq!(short_spec.block_attention_approx(1), Approx::Exact);
    assert_eq!(short_spec.block_attention_approx(45), Approx::Exact);
    assert_eq!(short_spec.block_attention_approx(10), Approx::Int8Dense);

    let pinned_img = img_pol
        .with_validated_backend(AttentionBackend::Cudnn, SmArch::Sm120)
        .unwrap();
    let short_pinned = make_spec(pinned_img, 0, 1024);
    for blk in 0..50 {
        assert_eq!(short_pinned.block_attention_approx(blk), Approx::Exact);
    }
}

#[test]
fn export_h3_av_context_sidecar_exports_on_audio_only_carried_context() {
    use cozy_plugin_spec::ModelInputs as _;
    let input = cozy_model_catalog::models::minimax_h3::GenerateInput::from_wire_value(
        json!({"prompt": {"text": "Ocean waves."}}),
    )
    .unwrap();
    let Ok(MinimaxH3PreparedRequest::Standard(mut req)) =
        crate::plugin_video_req::prepare_generate_request(&input, (None, None))
    else {
        panic!("expected Standard request");
    };
    (req.width, req.height) = (128, 128);
    req.export_av_context = true;
    req.successor_carry_frames = 22;
    req.successor_carry_audio = true;

    let video: Mp4Probe = serde_json::from_value(json!({
        "width": 128, "height": 128, "fps_num": 24, "fps_den": 1, "frame_count": 124,
        "duration_secs": null, "has_audio": true, "time_base": [1, 24], "metadata": {},
    }))
    .unwrap();
    let decoded = H3DecodedMuxResult {
        mp4_bytes: vec![],
        video,
        num_frames: 124,
        seams: vec![],
        sound_warning: None,
        composite_warning: None,
        composite_report: None,
        latent_snapback: None,
        video_ncthw_f32: vec![0.25; 24 * 37 * 8 * 8],
        f_lat: 37,
        h_lat: 8,
        w_lat: 8,
    };
    let n_aud = crate::continuation::audio_ticks(124) as usize;
    let sample = H3DenoiseOutput {
        target_video_f32: vec![],
        target_audio_f32: vec![0.1; 2 * n_aud * 32],
        target_audio_rows: 2 * n_aud,
        target_audio_cols: 32,
    };
    // Audio-only carried input (`carried_frames == 0`, `carried_audio == true`): head_frames() = 24,
    // delivered = 100, sample = 124 (`Carry::new(0, true)`).
    let meta = H3PostDenoiseMeta {
        effective_num_frames: 124,
        deliver_start_frame: 24,
        deliver_end_frame: 124,
        carried_frames: 0,
        carried_audio: true,
        ..Default::default()
    };
    let (latents, prov) = export_h3_av_context_sidecar(
        &MinimaxH3Config::fl2va(),
        &req,
        &H3RequestAdapterBundle::default(),
        &sample,
        &decoded,
        &meta,
    )
    .unwrap();
    assert!(prov.is_some());
    let bytes = latents.expect("audio-only carried context must export AVContext sidecar");
    let ctx = AVContext::decode_safetensors(&bytes).unwrap();
    assert_eq!(ctx.carry(), Carry::new(22, true).unwrap());
}
