//! A source's sound, put under a video and read for a model, on clips FFmpeg makes here.
#![cfg(feature = "ffmpeg")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use strassen_media::fit::FrameFit;
use strassen_media::timeline::materialize_audio_slice;
use strassen_media::video::{decode_video_file_packed_rgb8_with_audio, decode_video_file_resampled_rgb8};
use strassen_media::{MediaError, Mp4Reader, mux_video_with_source_audio};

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

/// `made` again, its sound starting `sound_late_s` after its picture, or before it. FFmpeg reads the clocks
/// of these kinds in different ways. An `.mpg` has a codec of its own.
fn shifted(made: &Path, kind: &str, sound_late_s: f64) -> PathBuf {
    let (source, clip) = (made.with_file_name(format!("source.{kind}")), made.to_str().unwrap());
    let (picture_by, sound_by) = (f64::max(-sound_late_s, 0.0).to_string(), f64::max(sound_late_s, 0.0).to_string());
    let codecs: &[&str] = if kind == "mpg" { &["-fps_mode", "passthrough", "-c:v", "mpeg2video", "-q:v", "3", "-c:a", "mp2", "-b:a", "384k"] } else { &["-c", "copy"] };
    ffmpeg(&[&["-itsoffset", &picture_by, "-i", clip, "-itsoffset", &sound_by, "-i", clip, "-map", "0:v", "-map", "1:a"], codecs].concat(), &source);
    let picture_from_s = Mp4Reader::probe(&source).unwrap().picture_from_s;
    assert!((picture_from_s - f64::max(-sound_late_s, 0.0)).abs() < 0.05, "{kind}, {sound_late_s}: {picture_from_s}");
    source
}

/// How far `left` is from `sound_at(t + from)` around second `t`: 0 is the same, 1 is silence. An encoder's
/// lead-in or a clock in milliseconds may move it by up to 15 ms.
fn apart(left: &[f32], from: f64, t: f64) -> f64 {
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
    (-150..=150).map(|tenths| off(f64::from(tenths) / 10_000.0)).fold(f64::INFINITY, f64::min)
}

/// The left channel of `path`, and how far `apart` it is.
fn heard(path: &Path, from: f64, t: f64) -> (Vec<f32>, f64) {
    let left = Mp4Reader::read_audio_stereo_f32(path, 48_000, None, None).unwrap().left;
    let off = apart(&left, from, t);
    (left, off)
}

fn layout(path: &Path) -> String {
    let args = ["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name,channel_layout", "-of", "csv=p=0"];
    run("ffprobe", &[&args[..], &[path.to_str().unwrap()]].concat()).trim().to_owned()
}

#[test]
fn the_sources_sound_stays_where_it_was_against_the_picture() {
    let dir = tempfile::tempdir().unwrap();
    let (made, out) = (clip(dir.path(), "made.mp4", 6.0, 6.0, "FL+FR"), dir.path().join("out.mp4"));
    let video = video(dir.path(), 3.0);
    let picture = Mp4Reader::read_video_frames_rgb8(&video, 0, None).unwrap();
    for kind in ["mp4", "mkv", "ts", "mpg"] {
        for (sound_late_s, start_s) in [(0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (1.0, 2.0), (-0.4, 0.0), (-0.4, 2.0)] {
            let name = format!("{kind}, sound {sound_late_s} s late, from {start_s} s");
            let source = shifted(&made, kind, sound_late_s);
            assert!(mux_video_with_source_audio(&video, &source, &out, start_s, 3.0, false, &BTreeMap::new()).unwrap(), "{name}");
            let from = start_s - sound_late_s;
            let (left, off) = heard(&out, from, 1.5);
            assert!(off < 0.25, "{name}: {off} off");
            // A model hears it where the video has it, within the millisecond that an `.mkv`'s clock ticks in.
            let hears = Mp4Reader::read_audio_stereo_f32(&source, 48_000, Some(start_s), Some(3.0)).unwrap().left;
            let differ = |shift: usize| -> f32 {
                let pairs = (60_000..130_000).step_by(7).map(|i| (left[i], hears[i + shift - 48]));
                let (apart, whole) = pairs.fold((0.0f32, 0.0f32), |(apart, whole), (a, b)| (apart + (a - b).powi(2), whole + b * b));
                (apart / whole).sqrt()
            };
            let least = (0..=96).map(differ).fold(f32::INFINITY, f32::min);
            assert!(least < 0.05, "{name}: {least} off what a model hears");
            let silent = ((-from - 0.05).max(0.0) * 48_000.0) as usize;
            assert!(left[..silent].iter().all(|v| v.abs() < 0.01), "{name}: something before the sound");
            assert!((left.len() as f64 / 48_000.0 - 3.0).abs() < 0.05, "{name}: {} samples", left.len());
            assert_eq!(Mp4Reader::read_video_frames_rgb8(&out, 0, None).unwrap(), picture, "{name}");
        }
    }
}

#[test]
fn a_model_hears_the_sound_where_it_is_against_the_picture() {
    let dir = tempfile::tempdir().unwrap();
    let made = clip(dir.path(), "made.mp4", 6.0, 6.0, "FL+FR");
    for kind in ["mp4", "mkv", "ts", "mpg"] {
        for sound_late_s in [0.0, 1.0, -0.4] {
            let source = shifted(&made, kind, sound_late_s);
            for from_s in [0.0, 2.0] {
                let name = format!("{kind}, sound {sound_late_s} s late, from {from_s} s");
                let seen = decode_video_file_resampled_rgb8(&source, 24, from_s, 72, Some(48_000), FrameFit::Stretch, |w, h| Ok::<_, MediaError>((w, h))).unwrap();
                let left = seen.audio_stereo.unwrap().0;
                assert_eq!((seen.num_frames, left.len()), (72, 144_000), "{name}");
                let off = apart(&left, from_s - sound_late_s, 1.5);
                assert!(off < 0.25, "{name}: {off} off");
            }
            let whole = decode_video_file_packed_rgb8_with_audio(&source, Some(48_000)).unwrap();
            let off = apart(&whole.audio.unwrap().left, -sound_late_s, 1.5);
            assert!(off < 0.25, "{kind}, sound {sound_late_s} s late, whole: {off} off");
        }
    }

    // An encoder fed with little sound: its packets lie far from the picture's of the same moment.
    let sparse = dir.path().join("sparse.ts");
    let beep = "0.5*sin(2*PI*880*t)*between(t,3,3.3)";
    ffmpeg(&["-f", "lavfi", "-i", "testsrc=s=320x180:r=24:d=5", "-f", "lavfi", "-i", &format!("aevalsrc=exprs='{beep}|{beep}':s=48000:d=5"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"], &sparse);
    let left = decode_video_file_packed_rgb8_with_audio(&sparse, Some(48_000)).unwrap().audio.unwrap().left;
    let beeps = left.iter().position(|v| v.abs() > 0.1).unwrap() as f64 / 48_000.0;
    assert!((beeps - 3.0).abs() < 0.015, "the beep comes at {beeps} s");

    // Two parts of 3 s in one file, the second's clock some seconds ahead: its frames come in a row, and so
    // does the sound. The second part starts with its encoder's lead-in.
    for jump_s in [30, 5] {
        let part = |name: &str, args: &[&str]| {
            let out = dir.path().join(name);
            ffmpeg(&[&["-i", made.to_str().unwrap(), "-t", "3", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-b:a", "192k"], args].concat(), &out);
            std::fs::read(out).unwrap()
        };
        let joined = dir.path().join("joined.ts");
        std::fs::write(&joined, [part("1.ts", &[]), part("2.ts", &["-ss", "3", "-output_ts_offset", &(3 + jump_s).to_string()])].concat()).unwrap();
        let whole = decode_video_file_packed_rgb8_with_audio(&joined, Some(48_000)).unwrap();
        let left = whole.audio.unwrap().left;
        assert!(whole.frame_count == 180 && left.len().abs_diff(288_000) < 4_800, "{jump_s}: {} frames, {} samples", whole.frame_count, left.len());
        let (first, second) = (apart(&left, 0.0, 1.5), apart(&left, -1024.0 / 48_000.0, 4.0));
        assert!(first < 0.25 && second < 0.25, "{jump_s}: {first} and {second} off");
    }
}

/// Models were tuned on what FFmpeg gives: a clip whose sound starts with its picture is read as ever.
#[test]
fn an_ordinary_clips_sound_is_what_ffmpeg_gives_to_the_bit() {
    let dir = tempfile::tempdir().unwrap();
    for (name, channels) in [("two.mp4", "FL+FR"), ("two.mov", "FL+FR"), ("one.mp4", "FC")] {
        let source = clip(dir.path(), name, 4.0, 4.0, channels);
        let stereo = if channels == "FC" { "pan=stereo|c0=c0|c1=c0" } else { "aformat=channel_layouts=stereo" };
        for rate in [48_000, 32_000] {
            for start_s in [None, Some(1.2345)] {
                let raw = dir.path().join("plain.f32");
                let seek = start_s.map(|s: f64| s.to_string());
                let mut args: Vec<&str> = seek.iter().flat_map(|s| ["-ss", s]).collect();
                let hz = rate.to_string();
                args.extend(["-i", source.to_str().unwrap(), "-t", "2.1", "-vn", "-af", stereo, "-ar", &hz, "-f", "f32le"]);
                ffmpeg(&args, &raw);
                let read = Mp4Reader::read_audio_stereo_f32(&source, rate, start_s, Some(2.1)).unwrap();
                let read: Vec<u8> = read.left.iter().zip(&read.right).flat_map(|(l, r)| [l.to_le_bytes(), r.to_le_bytes()]).flatten().collect();
                assert!(read == std::fs::read(&raw).unwrap(), "{name} at {rate} Hz from {start_s:?}");
            }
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
    // Two have a cover, which FFmpeg counts as a picture.
    let covered = |codec| ["-i", cover.to_str().unwrap(), "-map", "0:a", "-map", "1:v", "-c:v", "copy", "-disposition:v", "attached_pic", "-c:a", codec];
    for (name, args) in [("a.m4a", &covered("copy")[..]), ("a.mp3", &covered("libmp3lame")[..]), ("a.wav", &["-vn"][..])] {
        let source = dir.path().join(name);
        ffmpeg(&[&["-i", made.to_str().unwrap()], args].concat(), &source);
        assert!(mux_video_with_source_audio(&video, &source, &out, 0.0, 3.0, false, &BTreeMap::new()).unwrap(), "{name}");
        let (left, off) = heard(&out, 0.0, 1.5);
        assert!((left.len() as f64 / 48_000.0 - 3.0).abs() < 0.05 && off < 0.25, "{name}: {} samples, {off} off", left.len());
        let hears = Mp4Reader::read_audio_stereo_f32(&source, 48_000, None, Some(3.0)).unwrap().left;
        assert!(apart(&hears, 0.0, 1.5) < 0.25 && hears[..960].iter().any(|v| v.abs() > 0.1), "{name}: not from its start");
    }
}

#[test]
fn a_layout_every_player_knows_stays_and_others_are_mixed_to_stereo() {
    let dir = tempfile::tempdir().unwrap();
    let (video, out) = (video(dir.path(), 3.0), dir.path().join("out.mp4"));
    for (channels, lossless, wanted) in [
        ("FC", false, "aac,mono"),
        ("FC", true, "alac,stereo"),
        ("FL+FR", false, "aac,stereo"),
        ("FL+FR+BL+BR", false, "aac,stereo"),
        ("FL+FR+FC+LFE+BL+BR", false, "aac,5.1"),
        ("FL+FR+FC+LFE+SL+SR", false, "aac,5.1"),
        ("FL+FR+FC+LFE+BC+SL+SR", false, "aac,stereo"),
        ("FL+FR+FC+LFE+BL+BR+SL+SR", false, "aac,7.1"),
        ("FL+FR+FC+LFE+BL+BR+FLC+FRC", false, "aac,stereo"),
        // 5.1.4: FFmpeg writes it as AAC from some version on.
        ("FL+FR+FC+LFE+BL+BR+TFL+TFR+TBL+TBR", false, "aac,stereo"),
        ("FL+FR+FC+LFE+BL+BR+TFL+TFR+TBL+TBR", true, "alac,stereo"),
    ] {
        let source = clip(dir.path(), "source.mov", 3.0, 3.0, channels);
        assert!(mux_video_with_source_audio(&video, &source, &out, 0.0, 3.0, lossless, &BTreeMap::new()).unwrap(), "{channels}");
        assert_eq!(layout(&out), wanted, "{channels}");
        // The reader mixes the others to stereo itself, whose loudness differs.
        if !wanted.ends_with(".1") {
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

/// Sound read from a point is what's there in the film, from its first sample on, also where a key frame stands right there.
#[test]
fn sound_read_from_a_key_frame_is_whole_from_its_first_sample() {
    let dir = tempfile::tempdir().unwrap();
    let (made, film) = (clip(dir.path(), "made.mp4", 6.0, 6.0, "FL+FR"), dir.path().join("film.mp4"));
    ffmpeg(&["-i", made.to_str().unwrap(), "-c:v", "libx264", "-preset", "ultrafast", "-g", "30", "-c:a", "copy"], &film);
    let all = Mp4Reader::read_audio_stereo_f32(&film, 48_000, None, None).unwrap().left;
    for from_s in [0.0, 0.04, 1.0, 2.0, 2.5, 3.0, 4.0] {
        let there = &all[(from_s * 48_000.0) as usize..][..48_000];
        let wrong = |read: &[f32]| {
            assert!(read.len().abs_diff(48_000) < 48, "from {from_s} s: {} samples", read.len());
            read.iter().zip(there).filter(|(read, there)| (*read - *there).abs() > 0.02).count()
        };
        let read = Mp4Reader::read_audio_stereo_f32(&film, 48_000, Some(from_s), Some(1.0)).unwrap().left;
        assert!(wrong(&read) < 5, "from {from_s} s: {} samples are wrong", wrong(&read));
        for silence_s in [0.0, 0.5] {
            let slice = dir.path().join(format!("{from_s}-{silence_s}.wav"));
            materialize_audio_slice(&film, from_s, from_s + 1.0, silence_s, &slice).unwrap();
            let heard = Mp4Reader::read_audio_stereo_f32(&slice, 48_000, None, None).unwrap().left;
            let wrong = wrong(&heard[(silence_s * 48_000.0) as usize..]);
            assert!(wrong < 5, "a slice from {from_s} s behind {silence_s} s: {wrong} samples are wrong");
        }
    }
}
