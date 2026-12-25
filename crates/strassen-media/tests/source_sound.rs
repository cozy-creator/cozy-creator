//! `mux_video_with_source_audio` on clips FFmpeg makes here.
#![cfg(feature = "ffmpeg")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use strassen_media::{Mp4Reader, mux_video_with_source_audio};

/// The sources' sound, never the same twice, so where it is can be measured.
const SOUND: &str = "0.4*sin(2*PI*(180*t+31*t*t))"; // `sound_at`

fn sound_at(t: f64) -> f64 {
    if t < 0.0 { 0.0 } else { 0.4 * (std::f64::consts::TAU * (180.0 * t + 31.0 * t * t)).sin() }
}

fn run(program: &str, args: &[&str]) -> String {
    let out = Command::new(program).args(args).output().unwrap();
    assert!(out.status.success(), "{program} {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

fn ffmpeg(args: &[&str], out: &Path) {
    run("ffmpeg", &[&["-y", "-loglevel", "error", "-nostdin"], args, &[out.to_str().unwrap()]].concat());
}

/// A picture of `picture_s` with a sound of `sound_s`, in the channels `channels` names.
fn clip(dir: &Path, name: &str, picture_s: f64, sound_s: f64, channels: &str) -> PathBuf {
    let out = dir.join(name);
    let count = channels.split('+').count();
    // Only the first two sound, so that they come through a mix as they are.
    let exprs: Vec<&str> = (0..count).map(|i| if i < 2 { SOUND } else { "0" }).collect();
    let codec = if name.ends_with(".mov") { "pcm_s16le" } else { "aac" };
    ffmpeg(
        &["-f", "lavfi", "-i", &format!("testsrc2=s=160x96:r=30:d={picture_s}"),
          "-f", "lavfi", "-i", &format!("aevalsrc=exprs='{}':s=48000:d={sound_s}:c={channels}", exprs.join("|")),
          "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", codec, "-b:a", "192k"],
        &out,
    );
    out
}

/// A finished video, without sound.
fn video(dir: &Path, seconds: f64) -> PathBuf {
    let out = dir.join("video.mp4");
    ffmpeg(&["-f", "lavfi", "-i", &format!("testsrc2=s=160x96:r=24:d={seconds}"), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"], &out);
    out
}

/// The left channel, and how far it is from `sound_at(t + from)` around second `t`: 0 is the same, 1 is
/// silence. An encoder's lead-in or a clock in milliseconds may move it by up to 15 ms.
fn heard(path: &Path, from: f64, t: f64) -> (Vec<f32>, f64) {
    let left = Mp4Reader::read_audio_stereo_f32(path, 48_000, None, None).unwrap().left;
    let at = (t * 48_000.0) as usize;
    let off = |late_s: f64| -> f64 {
        let (mut apart, mut whole) = (0.0, 0.0);
        for i in (at..at + 40_800).step_by(97) {
            let wanted = sound_at(i as f64 / 48_000.0 + from - late_s);
            apart += (f64::from(left[i]) - wanted).powi(2);
            whole += wanted.powi(2);
        }
        (apart / whole).sqrt()
    };
    let off = (-150..=150).map(|tenths| off(f64::from(tenths) / 10_000.0)).fold(f64::INFINITY, f64::min);
    (left, off)
}

fn layout(path: &Path) -> String {
    let args = ["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name,channels", "-of", "csv=p=0"];
    run("ffprobe", &[&args[..], &[path.to_str().unwrap()]].concat()).trim().to_owned()
}

#[test]
fn the_sources_sound_stays_where_it_was_against_the_picture() {
    let dir = tempfile::tempdir().unwrap();
    let (made, out) = (clip(dir.path(), "made.mp4", 6.0, 6.0, "FL+FR"), dir.path().join("out.mp4"));
    let video = video(dir.path(), 3.0);
    let picture = Mp4Reader::read_video_frames_rgb8(&video, 0, None).unwrap();
    // FFmpeg reads the clocks of these files in different ways. An `.mpg` has a codec of its own.
    for kind in ["mp4", "mkv", "ts", "mpg"] {
        for (sound_late_s, start_s) in [(0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (1.0, 2.0), (-0.4, 0.0), (-0.4, 2.0)] {
            let name = format!("{kind}, sound {sound_late_s} s late, from {start_s} s");
            let (source, clip) = (dir.path().join(format!("source.{kind}")), made.to_str().unwrap());
            let (picture_by, sound_by) = (f64::max(-sound_late_s, 0.0).to_string(), f64::max(sound_late_s, 0.0).to_string());
            let codecs: &[&str] = if kind == "mpg" { &["-fps_mode", "passthrough", "-c:v", "mpeg2video", "-q:v", "3", "-c:a", "mp2", "-b:a", "384k"] } else { &["-c", "copy"] };
            ffmpeg(&[&["-itsoffset", &picture_by, "-i", clip, "-itsoffset", &sound_by, "-i", clip, "-map", "0:v", "-map", "1:a"], codecs].concat(), &source);
            let picture_from_s = Mp4Reader::probe(&source).unwrap().picture_from_s;
            assert!((picture_from_s - f64::max(-sound_late_s, 0.0)).abs() < 0.05, "{name}: {picture_from_s}");

            assert!(mux_video_with_source_audio(&video, &source, &out, start_s, 3.0, false, &BTreeMap::new()).unwrap(), "{name}");
            let from = start_s - sound_late_s;
            let (left, off) = heard(&out, from, 1.5);
            assert!(off < 0.25, "{name}: {off} off");
            let silent = ((-from - 0.05).max(0.0) * 48_000.0) as usize;
            assert!(left[..silent].iter().all(|v| v.abs() < 0.01), "{name}: something before the sound");
            assert!((left.len() as f64 / 48_000.0 - 3.0).abs() < 0.05, "{name}: {} samples", left.len());
            assert_eq!(Mp4Reader::read_video_frames_rgb8(&out, 0, None).unwrap(), picture, "{name}");
        }
    }
}

#[test]
fn sound_of_another_length_leaves_the_video_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let (video, out) = (video(dir.path(), 3.0), dir.path().join("out.mp4"));
    // A pause that goes on past the video's end isn't filled: it could be an hour, held in memory.
    for (sound_s, pauses, lasts) in [(2.0, false, 2.0), (6.0, false, 3.0), (6.0, true, 2.0)] {
        let mut source = clip(dir.path(), "source.mp4", 6.0, sound_s, "FL+FR");
        if pauses {
            let paused = dir.path().join("paused.mp4");
            ffmpeg(&["-i", source.to_str().unwrap(), "-af", "asetpts='if(lt(T,2),PTS,PTS+60/TB)'", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k"], &paused);
            source = paused;
        }
        assert!(mux_video_with_source_audio(&video, &source, &out, 0.0, 3.0, false, &BTreeMap::new()).unwrap());
        assert_eq!(Mp4Reader::probe(&out).unwrap().frame_count, Some(72), "{sound_s}");
        let (left, off) = heard(&out, 0.0, 1.0);
        assert!((left.len() as f64 / 48_000.0 - lasts).abs() < 0.05 && off < 0.25, "{sound_s}: {} samples, {off} off", left.len());
    }

    let silent = self::video(dir.path(), 6.0);
    let (source, none) = (dir.path().join("silent.mp4"), dir.path().join("none.mp4"));
    std::fs::rename(silent, &source).unwrap();
    let video = self::video(dir.path(), 3.0);
    assert!(!mux_video_with_source_audio(&video, &source, &none, 0.0, 3.0, false, &BTreeMap::new()).unwrap());
    assert!(!none.exists());
}

#[test]
fn a_sound_file_goes_under_the_video_from_its_start() {
    let dir = tempfile::tempdir().unwrap();
    let (video, made, out) = (video(dir.path(), 3.0), clip(dir.path(), "made.mp4", 6.0, 6.0, "FL+FR"), dir.path().join("out.mp4"));
    let cover = dir.path().join("cover.jpg");
    ffmpeg(&["-i", made.to_str().unwrap(), "-frames:v", "1"], &cover);
    // The first has a cover, which FFmpeg counts as a picture.
    for (name, args) in [("a.m4a", &["-i", cover.to_str().unwrap(), "-map", "0:a", "-map", "1:v", "-c", "copy", "-disposition:v", "attached_pic"][..]), ("a.mp3", &["-vn", "-b:a", "192k"]), ("a.wav", &["-vn"])] {
        let source = dir.path().join(name);
        ffmpeg(&[&["-i", made.to_str().unwrap()], args].concat(), &source);
        assert!(mux_video_with_source_audio(&video, &source, &out, 0.0, 3.0, false, &BTreeMap::new()).unwrap(), "{name}");
        let (left, off) = heard(&out, 0.0, 1.5);
        assert!((left.len() as f64 / 48_000.0 - 3.0).abs() < 0.05 && off < 0.25, "{name}: {} samples, {off} off", left.len());
    }
}

#[test]
fn a_layout_aac_cant_take_is_mixed_to_stereo_and_others_stay() {
    let dir = tempfile::tempdir().unwrap();
    let (video, out) = (video(dir.path(), 3.0), dir.path().join("out.mp4"));
    let over_head = "FL+FR+FC+LFE+BL+BR+TFL+TFR+TBL+TBR"; // 5.1.4
    for (channels, lossless, wanted) in [
        (over_head, false, "aac,2"),
        (over_head, true, "alac,2"),
        ("FL+FR+FC+LFE+BL+BR", false, "aac,6"),
        ("FC", false, "aac,1"),
        ("FC", true, "alac,2"),
    ] {
        let source = clip(dir.path(), "source.mov", 3.0, 3.0, channels);
        assert!(mux_video_with_source_audio(&video, &source, &out, 0.0, 3.0, lossless, &BTreeMap::new()).unwrap(), "{channels}");
        assert_eq!(layout(&out), wanted, "{channels}");
        if wanted != "aac,6" {
            let (left, off) = heard(&out, 0.0, 1.5);
            assert!(off < 0.25, "{channels}: {off} off");
            let loud = (left[48_000..96_000].iter().map(|v| v * v).sum::<f32>() / 48_000.0).sqrt();
            assert!((loud / (0.4 * std::f32::consts::FRAC_1_SQRT_2) - 1.0).abs() < 0.05, "{channels}, lossless {lossless}: {loud}");
        }
    }
}

#[test]
fn a_track_that_cant_be_decoded_is_an_error_and_the_video_stays_whole() {
    let dir = tempfile::tempdir().unwrap();
    let (video, source) = (video(dir.path(), 3.0), clip(dir.path(), "source.mkv", 3.0, 3.0, "FL+FR"));
    let bytes = std::fs::read(&source).unwrap();
    let at = bytes.windows(5).position(|name| name == b"A_AAC").unwrap();
    std::fs::write(&source, [&bytes[..at], b"A_XYZ", &bytes[at + 5..]].concat()).unwrap();
    let before = std::fs::read(&video).unwrap();
    for lossless in [false, true] {
        mux_video_with_source_audio(&video, &source, &dir.path().join("out.mp4"), 0.0, 3.0, lossless, &BTreeMap::new()).unwrap_err();
    }
    assert_eq!(std::fs::read(&video).unwrap(), before);
}

#[test]
fn the_video_carries_nothing_of_the_source_but_its_sound() {
    let dir = tempfile::tempdir().unwrap();
    let (video, made) = (video(dir.path(), 3.0), clip(dir.path(), "made.mp4", 6.0, 6.0, "FL+FR"));
    let (named, source, out) = (dir.path().join("named.txt"), dir.path().join("source.mp4"), dir.path().join("out.mp4"));
    std::fs::write(&named, ";FFMETADATA1\ntitle=Theirs\ncomment=Theirs\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=4000\ntitle=Theirs\n").unwrap();
    let track = ["-metadata:s:a", "title=Theirs", "-metadata:s:a", "handler_name=Theirs", "-metadata:s:a", "language=deu"];
    ffmpeg(&[&["-i", made.to_str().unwrap(), "-i", named.to_str().unwrap(), "-map", "0", "-map_metadata", "1", "-map_chapters", "1", "-c", "copy"][..], &track].concat(), &source);
    let told = |path: &Path| run("ffprobe", &["-v", "error", "-show_chapters", "-show_streams", "-show_format", path.to_str().unwrap()]);
    let was = told(&source);
    assert!(was.contains("[CHAPTER]") && was.contains("handler_name=Theirs") && was.contains("=deu"), "{was}");

    let ours = BTreeMap::from([("title".to_owned(), "Ours".to_owned())]);
    assert!(mux_video_with_source_audio(&video, &source, &out, 0.0, 3.0, false, &ours).unwrap());
    let now = told(&out);
    assert!(now.contains("title=Ours"), "{now}");
    assert!(!["[CHAPTER]", "Theirs", "=deu"].iter().any(|theirs| now.contains(theirs)), "{now}");
    let bytes = std::fs::read(&out).unwrap();
    assert!(!bytes.windows(6).any(|text| text == b"Theirs"));
}
