//! `splice_video` on clips FFmpeg makes here.
#![cfg(feature = "ffmpeg")]

use std::path::{Path, PathBuf};
use std::process::Command;

use strassen_media::{Mp4Reader, Mp4StreamWriter, Mp4StreamWriterConfig, SpliceAt, Spliced, splice_video};

const RED: [f64; 3] = [220.0, 30.0, 40.0];
/// One sound for a whole video, never the same twice: a gap, a click or a drift can't hide in it.
const SOUND: &str = "0.4*sin(2*PI*(180*t+31*t*t))"; // `sound_at`

fn ffmpeg(args: &[&str], out: &Path) {
    let run = Command::new("ffmpeg").args(["-y", "-loglevel", "error"]).args(args).arg(out).output().unwrap();
    assert!(run.status.success(), "{args:?}: {}", String::from_utf8_lossy(&run.stderr));
}

struct Clip<'a> {
    rate: &'a str,
    size: &'a str,
    seconds: f64,
    /// `setparams` of its frames, `None` for a clip with no colour tags.
    tags: Option<&'a str>,
    channels: usize,
}

fn sound_at(t: f64) -> f64 {
    0.4 * (std::f64::consts::TAU * (180.0 * t + 31.0 * t * t)).sin()
}

const HD: Clip = Clip { rate: "30", size: "320x720", seconds: 6.0, tags: Some("colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"), channels: 2 };

fn clip(dir: &Path, name: &str, clip: &Clip) -> PathBuf {
    let out = dir.join(name);
    let Clip { rate, size, seconds, .. } = clip;
    let video = format!("testsrc2=s={size}:r={rate}:d={seconds}");
    let sound = format!("aevalsrc=exprs='{}':s=48000:d={seconds}", vec![SOUND; clip.channels].join("|"));
    let tags = clip.tags.map_or("setparams=colorspace=unknown".into(), |tags| format!("setparams={tags}"));
    // An odd size needs whole-size chroma.
    let odd = size.ends_with('9');
    let filter = format!("scale={},setsar=1,format={},{tags}", size.replace('x', ":"), if odd { "yuv444p" } else { "yuv420p" });
    let mut args = vec!["-f", "lavfi", "-i", &video];
    if clip.channels > 0 {
        args.extend(["-f", "lavfi", "-i", &sound, "-c:a", "aac", "-b:a", "192k"]);
    }
    args.extend(["-vf", &filter, "-c:v", "libx264", "-preset", "ultrafast", "-crf", "10"]);
    ffmpeg(&args, &out);
    out
}

/// What a model hands over: red, 24 fps, its own size, and `SOUND` at 32 kHz as it goes from `from_s`.
fn part(dir: &Path, seconds: f64, from_s: f64) -> PathBuf {
    let out = dir.join("part.mp4");
    let mut writer = Mp4StreamWriter::start(Mp4StreamWriterConfig::new(&out, 672, 384).for_splicing()).unwrap();
    let frames = (seconds * 24.0).round() as usize;
    writer.push_rgb8_chunk(&RED.map(|c| c as u8).repeat(672 * 384 * frames), frames).unwrap();
    let heard: Vec<f32> = (0..frames * 32_000 / 24).map(|i| sound_at(from_s + i as f64 / 32_000.0) as f32).collect();
    writer.push_audio_stereo_f32(&heard, &heard).unwrap();
    writer.finish().unwrap();
    out
}

/// Each frame of `video`: how far it is from the source's at its place, and its middle's mean colour.
fn frames(source: &Path, video: &Path) -> Vec<(f64, [f64; 3])> {
    let read = |path: &Path| Mp4Reader::read_video_frames_rgb8(path, 0, None).unwrap();
    let (source, video) = (read(source), read(video));
    // An odd size loses its last row and column.
    assert_eq!((source.width & !1, source.height & !1), (video.width, video.height));
    let (from, to) = (source.width as usize * 3, video.width as usize * 3);
    (0..video.frame_count)
        .map(|i| {
            let frame = video.frame(i).unwrap();
            let off = source.frame(i).map_or(f64::INFINITY, |own| {
                let rows = own.chunks_exact(from).zip(frame.chunks_exact(to));
                rows.flat_map(|(own, row)| own.iter().zip(row)).map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / frame.len() as f64
            });
            let mut mean = [0.0; 3];
            let middle = &frame[frame.len() / 3 / 3 * 3..][..frame.len() / 9 / 3 * 3];
            for pixel in middle.chunks_exact(3) {
                (0..3).for_each(|c| mean[c] += f64::from(pixel[c]) / (middle.len() / 3) as f64);
            }
            (off, mean)
        })
        .collect()
}

fn red(mean: [f64; 3]) -> bool {
    mean.iter().zip(RED).all(|(got, want)| (got - want).abs() < 4.0)
}

/// The largest step away from `SOUND`, in full scale.
fn off_sound(video: &Path) -> f64 {
    let heard = Mp4Reader::read_audio_stereo_f32(video, 48_000, None, None).unwrap().left;
    let edge = 2_400; // AAC starts and ends softly.
    heard[..heard.len() - edge]
        .iter()
        .enumerate()
        .skip(edge)
        .map(|(i, heard)| (sound_at(i as f64 / 48_000.0) - f64::from(*heard)).abs())
        .fold(0.0, f64::max)
}

fn splice(dir: &Path, source: &Path, seconds: f64, at: SpliceAt) -> (PathBuf, Spliced) {
    let (part, out) = (part(dir, seconds, at.start_s - at.overlap_s), dir.join("out.mp4"));
    let spliced = splice_video(source, &part, &out, at).unwrap();
    (out, spliced)
}

#[test]
fn a_retake_changes_only_its_own_time() {
    let dir = tempfile::tempdir().unwrap();
    let sd = Clip { size: "720x576", rate: "25", tags: None, channels: 1, ..HD };
    for (name, made) in [
        ("30", HD),
        ("30 untagged", Clip { tags: None, ..HD }),
        ("29.97", Clip { rate: "30000/1001", ..HD }),
        ("23.976", Clip { rate: "24000/1001", ..HD }),
        ("25 untagged SD, mono", sd),
        ("60 silent", Clip { rate: "60", channels: 0, ..HD }),
        ("24, full range as H3 writes", Clip { rate: "24", tags: Some("colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=pc"), ..HD }),
        ("odd size", Clip { size: "853x479", tags: None, ..HD }),
    ] {
        let source = clip(dir.path(), "source.mp4", &made);
        let was = Mp4Reader::probe(&source).unwrap();
        let (out, spliced) = splice(dir.path(), &source, 2.5, SpliceAt { start_s: 2.0 + 2.0 / 24.0, end_s: Some(4.5), overlap_s: 1.0 / 24.0 });
        let now = &spliced.video;
        assert_eq!((now.width, now.height), (was.width & !1, was.height & !1), "{name}");
        assert_eq!((now.fps_num, now.fps_den), (was.fps_num, was.fps_den), "{name}");
        assert_eq!(now.frame_count, was.frame_count, "{name}");
        assert_eq!(now.color_space.as_deref().is_some_and(|space| space == "bt709"), was.height >= 720, "{name}: {now:?}");
        assert_eq!(now.color_range.as_deref(), was.color_range.as_deref().or(Some("tv")), "{name}");

        let (from, to) = ((50.0 / 24.0 * was.fps()).round() as usize, (4.5 * was.fps()).round() as usize);
        assert_eq!(spliced.seams, [from as u32, to as u32], "{name}");
        let most = if made.size.ends_with('9') { 3.0 } else { 1.5 }; // Its chroma is halved.
        for (i, (off, mean)) in frames(&source, &out).into_iter().enumerate() {
            assert_eq!(red(mean), (from..to).contains(&i), "{name}: frame {i} is {mean:?}");
            assert!((from..to).contains(&i) || off < most, "{name}: frame {i} is {off} off the source's");
        }
        let heard = Mp4Reader::read_audio_stereo_f32(&out, 48_000, None, None).unwrap().left;
        assert!((heard.len() as f64 / 48_000.0 - was.duration_secs.unwrap()).abs() < 0.03, "{name}: {} samples", heard.len());
        if made.channels > 0 {
            let off = off_sound(&out);
            assert!(off < 0.05, "{name}: its sound is {off} off");
        } else {
            assert!(heard[..97_000].iter().chain(&heard[219_000..]).all(|v| v.abs() < 0.01), "{name}");
            assert!(heard[100_000..210_000].iter().any(|v| v.abs() > 0.3), "{name}");
        }
    }
}

#[test]
fn a_pickup_keeps_the_source_up_to_it_and_ends_with_the_new_part() {
    let dir = tempfile::tempdir().unwrap();
    for (name, rate, frame) in [("30", "30", 100), ("23.976", "24000/1001", 80), ("29.97 from its end", "30000/1001", 180)] {
        let source = clip(dir.path(), "source.mp4", &Clip { rate, seconds: 6.006, ..HD });
        let was = Mp4Reader::probe(&source).unwrap();
        let start_s = frame as f64 / was.fps();
        let overlap_s = 1.0 / 24.0;
        let (out, spliced) = splice(dir.path(), &source, 2.0 + overlap_s, SpliceAt { start_s, end_s: None, overlap_s });
        assert_eq!(spliced.seams, [frame as u32], "{name}");
        assert_eq!((spliced.video.fps_num, spliced.video.fps_den), (was.fps_num, was.fps_den), "{name}");
        let end = spliced.video.duration_secs.unwrap();
        assert!((end - start_s - 2.0).abs() < 0.05, "{name}: {end} s");
        let made = frames(&source, &out);
        assert!((made.len() as f64 - (start_s + 2.0) * was.fps()).abs() <= 1.0, "{name}: {} frames", made.len());
        for (i, (off, mean)) in made.into_iter().enumerate() {
            assert_eq!(red(mean), i >= frame, "{name}: frame {i} is {mean:?}");
            assert!(i >= frame || off < 1.5, "{name}: frame {i} is {off} off the source's");
        }
        let off = off_sound(&out);
        assert!(off < 0.05, "{name}: its sound is {off} off");
    }
}

/// A phone's clip: its frames come unevenly, and slow down in the dark.
#[test]
fn a_clip_with_a_changing_rate_keeps_its_frame_times() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("phone.mp4");
    ffmpeg(
        &["-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=5",
          "-vf", "settb=1/90000,setpts='(if(lt(N,60),N/30,if(lt(N,90),2+(N-60)/15,4+(N-90)/30))+0.004*mod(N*7,5)/5)/TB'",
          "-fps_mode", "passthrough", "-enc_time_base", "1:90000", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "10", "-pix_fmt", "yuv420p"],
        &source,
    );
    let times = Mp4Reader::video_frame_times(&source).unwrap();
    assert_eq!(times.len(), 150);
    let (out, spliced) = splice(dir.path(), &source, 2.5, SpliceAt { start_s: 1.5, end_s: Some(4.0), overlap_s: 0.0 });
    let kept = Mp4Reader::video_frame_times(&out).unwrap();
    assert_eq!(kept.len(), times.len());
    assert!(times.iter().zip(&kept).all(|(was, now)| (was - now).abs() < 1e-3));
    let half = 0.5 / spliced.video.fps();
    for (i, (_, mean)) in frames(&source, &out).into_iter().enumerate() {
        assert_eq!(red(mean), times[i] >= 1.5 - half && times[i] < 4.0 - half, "frame {i} at {}", times[i]);
    }
}

#[test]
fn untagged_colours_are_read_by_their_size_and_tags_win() {
    let dir = tempfile::tempdir().unwrap();
    let encode = |name: &str, size: &str, matrix: &str, tags: &str| {
        let out = dir.path().join(name);
        let filter = format!("format=rgb24,scale=out_color_matrix={matrix}:out_range=tv,format=yuv420p,setparams=colorspace={tags}");
        ffmpeg(&["-f", "lavfi", "-i", &format!("color=c=0xDC1E28:s={size}:d=0.2"), "-vf", &filter, "-c:v", "libx264", "-crf", "5"], &out);
        let frame = Mp4Reader::read_video_frames_rgb8(&out, 0, Some(1)).unwrap();
        [frame.data[0], frame.data[1], frame.data[2]].map(f64::from)
    };
    assert!(red(encode("hd.mp4", "1280x720", "bt709", "unknown")));
    assert!(red(encode("sd.mp4", "720x576", "smpte170m", "unknown")));
    assert!(red(encode("tagged-hd.mp4", "1280x720", "smpte170m", "smpte170m")));
    assert!(red(encode("tagged-sd.mp4", "720x576", "bt709", "bt709")));
}
