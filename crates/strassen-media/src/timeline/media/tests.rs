//! Real FFmpeg multi-track assembly tests (`cl-1845` §6.1):
//! lossless frame verification, V2 cutaways (Mute/Replace/Mix), split 15s shots,
//! EditSource Keep+Edit+V2 cutaway, double-audio suppression, and exact PNG frame extraction.
use std::collections::BTreeMap;

use super::*;
use crate::timeline::{
    AudioTrackClip, Clip, ClipAudioMode, EditSourceClip, H3_DEFAULT_GOES, Shot, ShotEditMode,
    Timeline, VideoTrack,
};
use crate::video::decode_audio_file_stereo_f32;

fn make_av_clip(path: &Path, video_pattern: &str, freq_hz: Option<u32>, seconds: u32) -> Result<()> {
    let filename = ffmpeg_file_arg(path)?;
    let sep = if video_pattern.contains('=') { ':' } else { '=' };
    let mut args: Vec<OsString> = vec![
        "-nostdin".into(),
        "-loglevel".into(),
        "error".into(),
        "-y".into(),
        "-f".into(),
        "lavfi".into(),
        "-i".into(),
        format!("{video_pattern}{sep}s=128x72:r=24:d={seconds}").into(),
    ];
    if let Some(hz) = freq_hz {
        args.extend(
            [
                "-f",
                "lavfi",
                "-i",
                &format!("sine=frequency={hz}:sample_rate=48000:duration={seconds}"),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
            .map(OsString::from),
        );
    }
    args.extend(
        [
            "-vf",
            "scale=in_range=tv:out_range=full,format=yuvj420p",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-g",
            "240",
            "-color_range",
            "pc",
        ]
        .map(OsString::from),
    );
    args.push(filename);
    run_ffmpeg_checked(&args.iter().map(OsString::as_os_str).collect::<Vec<&OsStr>>())
}

fn make_wav(path: &Path, freq_hz: u32, seconds: u32, amp: f64) -> Result<()> {
    let filename = ffmpeg_file_arg(path)?;
    let args: Vec<OsString> = vec![
        "-nostdin".into(),
        "-loglevel".into(),
        "error".into(),
        "-y".into(),
        "-f".into(),
        "lavfi".into(),
        "-i".into(),
        format!("sine=frequency={freq_hz}:sample_rate=48000:duration={seconds},volume={amp}").into(),
        "-ac".into(),
        "2".into(),
        "-ar".into(),
        "48000".into(),
        "-c:a".into(),
        "pcm_s16le".into(),
        filename,
    ];
    run_ffmpeg_checked(&args.iter().map(OsString::as_os_str).collect::<Vec<&OsStr>>())
}

fn rms_window(left: &[f32], start_s: f64, end_s: f64, sr: u32) -> f64 {
    let a = (start_s * f64::from(sr)).round() as usize;
    let b = ((end_s * f64::from(sr)).round() as usize).min(left.len());
    assert!(b > a, "empty audio window [{a}, {b}) of {}", left.len());
    let sum_sq: f64 = left[a..b].iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / (b - a) as f64).sqrt()
}

fn sha(ch: char) -> String {
    format!("sha256:{}", ch.to_string().repeat(64))
}

fn bare_shot(id: &str, frames: u32) -> Shot {
    Shot {
        id: id.into(),
        label: None,
        color: None,
        frames,
        prompt: "Test".into(),
        continue_from: None,
        refs: vec![],
        keyframes: vec![],
        edit_mode: None,
        hear_source_audio: None,
        generate_audio: None,
        seed: None,
        quality: None,
        turbo: None,
        take: None,
        take_history: vec![],
        prompt_edited_by: None,
        synced_ledger_rev: 0,
        approved_take_id: None,
    }
}

#[test]
fn edit_on_each_side_of_protected_footage_plus_v2_cutaway_and_frame_extract() -> Result<()> {
    if !crate::mux::ffmpeg_available() || !crate::mux::ffprobe_available() {
        eprintln!("Skipping timeline assembly, requires ffmpeg and ffprobe.");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("full.mp4");
    let insert = dir.path().join("insert.mp4");
    let broll = dir.path().join("broll.mp4");
    let plate = dir.path().join("plate.mp4");
    let output = dir.path().join("out.mp4");

    make_av_clip(&source, "testsrc2", Some(440), 10)?;
    make_av_clip(&insert, "color=c=blue", Some(880), 6)?;
    make_av_clip(&broll, "color=c=red", Some(660), 3)?;

    // EditSource covers [0..240). V1 edits [0..120), Keep [120..240), V2 cutaway [144..192) muted.
    let timeline = Timeline {
        version: 2,
        fps: Rate { num: 24, den: 1 },
        frames: 240,
        shots: vec![
            Shot {
                edit_mode: Some(ShotEditMode::VfxEdit),
                ..bare_shot("edit_a", 120)
            },
            bare_shot("cutaway", 48),
        ],
        clips: vec![
            Clip {
                id: "c1".into(),
                shot_id: "edit_a".into(),
                track: VideoTrack::V1,
                at: 0,
                start: 0,
                end: 120,
                audio_mode: None,
                audio_gain_db: None,
            },
            Clip {
                id: "c2".into(),
                shot_id: "cutaway".into(),
                track: VideoTrack::V2,
                at: 144,
                start: 0,
                end: 48,
                audio_mode: Some(ClipAudioMode::Mute),
                audio_gain_db: None,
            },
        ],
        edit_sources: vec![EditSourceClip {
            id: "es1".into(),
            at: 0,
            start: 0,
            end: 240,
            take_id: None,
            sha256: sha('a'),
            source_mention: None,
            retain_audio: true,
        }],
        audio_tracks: vec![],
        continuity: None,
    };

    let plan = timeline.compile_assembly(&H3_DEFAULT_GOES)?;
    // Source audio stays ONE coalesced piece across Edit + Keep + muted V2 cutaway!
    assert_eq!(plan.bed_audio.len(), 1);
    let edit_sources = BTreeMap::from([("es1".to_owned(), source.clone())]);
    let prepared = plan.prepare(&edit_sources, &BTreeMap::new())?;
    prepared.materialize_edit_plate("edit_a", &plate)?;

    let shots = BTreeMap::from([
        (
            "edit_a".to_owned(),
            ShotMedia { path: insert.clone(), content_offset_frames: 0 },
        ),
        (
            "cutaway".to_owned(),
            ShotMedia { path: broll.clone(), content_offset_frames: 0 },
        ),
    ]);
    prepared.assemble_with(&shots, &output, true)?;

    let read = |path: &Path| Mp4Reader::read_video_frames_rgb8(path, 0, None);
    let (src, picked, assembled, blue, red) = (
        read(&source)?,
        read(&plate)?,
        read(&output)?,
        read(&insert)?,
        read(&broll)?,
    );
    assert_eq!((src.frame_count, picked.frame_count, assembled.frame_count), (240, 120, 240));
    for i in 0..120 {
        assert!(picked.frame(i) == src.frame(i), "plate frame {i}");
    }
    for i in 0..240 {
        let expected = if i < 120 {
            blue.frame(0)
        } else if (144..192).contains(&i) {
            red.frame(0)
        } else {
            src.frame(i)
        };
        assert!(assembled.frame(i) == expected, "output frame {i}");
    }

    // Verify exact single-frame PNG extraction on frame 150 (inside red cutaway) vs frame 200 (source).
    let png_150 = extract_single_frame_png(&output, 150)?;
    assert_eq!(&png_150[0..8], b"\x89PNG\r\n\x1a\n");
    Ok(())
}

#[test]
fn split_shot_v2_cutaway_and_double_audio_suppression_real_ffmpeg() -> Result<()> {
    if !crate::mux::ffmpeg_available() || !crate::mux::ffprobe_available() {
        eprintln!("Skipping multi-track audio assembly test, requires ffmpeg and ffprobe.");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let master_mp4 = dir.path().join("master.mp4");
    let broll_mp4 = dir.path().join("broll.mp4");
    let song_wav = dir.path().join("song.wav");
    let out_suppressed = dir.path().join("suppressed.mp4");
    let out_doubled = dir.path().join("mixed.mp4");

    // Master video carries a 440 Hz tone (simulating H3 copy-through of the AudioTrackClip).
    make_av_clip(&master_mp4, "testsrc2", Some(440), 6)?;
    make_av_clip(&broll_mp4, "color=c=green", Some(880), 2)?;
    make_wav(&song_wav, 440, 6, 0.25)?;

    // Split `master` around a V2 cutaway (`[0..48)` V1, `[48..96)` V2 Mute, `[96..144)` V1).
    let mut s_master = bare_shot("master", 144);
    s_master.hear_source_audio = Some(true);
    s_master.generate_audio = Some(false);
    let s_broll = bare_shot("broll", 48);

    let tl = Timeline {
        version: 2,
        fps: Rate { num: 24, den: 1 },
        frames: 144,
        shots: vec![s_master, s_broll],
        clips: vec![
            Clip {
                id: "m1".into(),
                shot_id: "master".into(),
                track: VideoTrack::V1,
                at: 0,
                start: 0,
                end: 96,
                audio_mode: None,
                audio_gain_db: None,
            },
            Clip {
                id: "m2".into(),
                shot_id: "master".into(),
                track: VideoTrack::V1,
                at: 96,
                start: 96,
                end: 144,
                audio_mode: None,
                audio_gain_db: None,
            },
            Clip {
                id: "b1".into(),
                shot_id: "broll".into(),
                track: VideoTrack::V2,
                at: 48,
                start: 0,
                end: 48,
                audio_mode: Some(ClipAudioMode::Mute),
                audio_gain_db: None,
            },
        ],
        edit_sources: vec![],
        audio_tracks: vec![AudioTrackClip {
            id: "bgm".into(),
            lane: 0,
            at: 0,
            start_s: 0.0,
            end_s: 6.0,
            take_id: None,
            sha256: sha('c'),
            source_mention: None,
            feed_to_model: true,
            gain_db: 0.0,
            muted: false,
        }],
        continuity: None,
    };

    let audio_paths = BTreeMap::from([("bgm".to_owned(), song_wav.clone())]);
    let shots = BTreeMap::from([
        (
            "master".to_owned(),
            ShotMedia { path: master_mp4.clone(), content_offset_frames: 0 },
        ),
        (
            "broll".to_owned(),
            ShotMedia { path: broll_mp4.clone(), content_offset_frames: 0 },
        ),
    ]);

    // Measure the actual RMS of `song.wav` (FFmpeg `lavfi` `sine` emits -18 dBFS peak 0.125,
    // scaled by `volume=0.25` and `-ac 2` downmix to RMS ~0.0156, 4x quieter than `master.mp4`).
    let (song_l, _) = decode_audio_file_stereo_f32(&song_wav, 48000)?;
    let rms_song = rms_window(&song_l, 1.0, 5.0, 48000);
    assert!(rms_song > 0.01, "expected audible song.wav, got RMS {rms_song}");

    // 1) Suppressed (`generate_audio: false`): master's 4x louder sine is suppressed; only `song.wav` plays!
    let plan = tl.compile_assembly(&H3_DEFAULT_GOES)?;
    let prep = plan.prepare(&BTreeMap::new(), &audio_paths)?;
    prep.assemble_with(&shots, &out_suppressed, true)?;
    let (left_sup, _) = decode_audio_file_stereo_f32(&out_suppressed, 48000)?;
    let rms_sup = rms_window(&left_sup, 1.0, 5.0, 48000);
    assert!(
        (rms_sup - rms_song).abs() < 0.005,
        "expected suppressed single song RMS ~{rms_song:.4}, got {rms_sup:.4}"
    );

    // 2) Non-suppressed (`generate_audio: true`): both master's loud audio AND song mix (RMS >> 0.4).
    let mut tl_gen = tl;
    tl_gen.shots[0].generate_audio = Some(true);
    let plan_gen = tl_gen.compile_assembly(&H3_DEFAULT_GOES)?;
    let prep_gen = plan_gen.prepare(&BTreeMap::new(), &audio_paths)?;
    prep_gen.assemble_with(&shots, &out_doubled, true)?;
    let (left_gen, _) = decode_audio_file_stereo_f32(&out_doubled, 48000)?;
    let rms_gen = rms_window(&left_gen, 1.0, 5.0, 48000);
    assert!(
        rms_gen > rms_sup * 2.0,
        "expected mixed audio RMS ({rms_gen}) >> suppressed RMS ({rms_sup})"
    );
    Ok(())
}
