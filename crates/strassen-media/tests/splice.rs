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

#[derive(Clone, Copy)]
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

/// `clip` again, its picture starting `by` seconds after its sound.
fn late_picture(clip: &Path, by: &str, name: &str, coded: &[&str]) -> PathBuf {
    let (out, clip) = (clip.with_file_name(name), clip.to_str().unwrap());
    ffmpeg(&[&["-i", clip, "-itsoffset", by, "-i", clip, "-map", "1:v", "-map", "0:a"][..], coded].concat(), &out);
    let late = Mp4Reader::probe(&out).unwrap().picture_from_s;
    assert!((late - by.parse::<f64>().unwrap()).abs() < 1e-3, "{name}: {late}");
    out
}

/// What a model hands over: red, 24 fps, its own size, and `SOUND` at 32 kHz as it goes from `from_s`.
fn part(dir: &Path, seconds: f64, from_s: f64) -> PathBuf {
    let out = dir.join("part.mp4");
    let frames = (seconds * 24.0).round() as usize;
    let heard: Vec<f32> = (0..frames * 32_000 / 24).map(|i| sound_at(from_s + i as f64 / 32_000.0) as f32).collect();
    let config = Mp4StreamWriterConfig::new(&out, 672, 384).for_splicing();
    let mut writer = Mp4StreamWriter::start(config, Some((&heard, &heard))).unwrap();
    writer.push_rgb8_chunk(&RED.map(|c| c as u8).repeat(672 * 384 * frames), frames).unwrap();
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

/// The largest step away from `SOUND`, in full scale. It is read from the picture's start on, by the file's
/// own clock: a whole read may be a sample off that.
fn off_sound(video: &Path) -> f64 {
    let from_s = Mp4Reader::probe(video).unwrap().picture_from_s;
    let heard = Mp4Reader::read_audio_stereo_f32(video, 48_000, Some(0.0), None).unwrap().left;
    let edge = 2_400; // AAC starts and ends softly.
    heard[..heard.len() - edge]
        .iter()
        .enumerate()
        .skip(edge)
        .map(|(i, heard)| (sound_at(from_s + i as f64 / 48_000.0) - f64::from(*heard)).abs())
        .fold(0.0, f64::max)
}

fn splice(dir: &Path, source: &Path, seconds: f64, at: SpliceAt) -> (PathBuf, Spliced) {
    let from_s = Mp4Reader::probe(source).unwrap().picture_from_s + at.start_s - at.overlap_s;
    let (part, out) = (part(dir, seconds, from_s), dir.join("out.mp4"));
    let spliced = splice_video(source, &part, &out, at).unwrap();
    (out, spliced)
}

#[test]
fn a_retake_changes_only_its_own_time() {
    let dir = tempfile::tempdir().unwrap();
    let sd = Clip { size: "720x576", rate: "25", tags: None, channels: 1, ..HD };
    let (ntsc, silent) = (Clip { rate: "30000/1001", ..HD }, Clip { rate: "60", channels: 0, ..HD });
    let full = Clip { rate: "24", tags: Some("colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=pc"), ..HD };
    // Up to 4.5 s, or to the end: past it, as H3 asks, whose last frame may start later than the source's.
    for (name, made, to_the_end) in [
        ("30", HD, false),
        ("30 untagged", Clip { tags: None, ..HD }, false),
        ("29.97", ntsc, false),
        ("23.976", Clip { rate: "24000/1001", ..HD }, false),
        ("25 untagged SD, mono", sd, false),
        ("60 silent", silent, false),
        ("24, full range as H3 writes", full, false),
        ("odd size", Clip { size: "853x479", tags: None, ..HD }, false),
        ("30, to its end", HD, true),
        ("29.97, to its end", ntsc, true),
        ("24, to its end", full, true),
        ("60 silent, to its end", silent, true),
        ("30, a picture that starts late in an .mpg", HD, false),
    ] {
        let mut source = clip(dir.path(), "source.mp4", &made);
        if name.ends_with(".mpg") {
            // Both end at 6 s. Less its encoder's lead-in, the sound is `SOUND` from the file's start on.
            let picture = ["-t", "6", "-fps_mode", "passthrough", "-c:v", "mpeg2video", "-q:v", "2"];
            let sound = ["-af", "atrim=start_sample=481", "-c:a", "mp2", "-b:a", "384k"];
            source = late_picture(&source, "0.2", "source.mpg", &[&picture[..], &sound].concat());
        }
        let was = Mp4Reader::probe(&source).unwrap();
        let end_s = if to_the_end { 6.0 + 1.0 / 24.0 } else { 4.5 };
        let at = SpliceAt { start_s: 50.0 / 24.0, end_s: Some(end_s), overlap_s: 1.0 / 24.0 };
        let (out, spliced) = splice(dir.path(), &source, end_s - at.start_s + 2.0 / 24.0, at);
        let now = &spliced.video;
        assert_eq!((now.width, now.height), (was.width & !1, was.height & !1), "{name}");
        assert_eq!((now.fps_num, now.fps_den), (was.fps_num, was.fps_den), "{name}");
        assert_eq!(now.frame_count, was.frame_count, "{name}");
        assert_eq!(now.color_space.as_deref().is_some_and(|space| space == "bt709"), was.height >= 720, "{name}: {now:?}");
        assert_eq!(now.color_range.as_deref(), was.color_range.as_deref().or(Some("tv")), "{name}");

        let from = (50.0 / 24.0 * was.fps()).round() as usize;
        let to = if to_the_end { was.frame_count.unwrap() as usize } else { (4.5 * was.fps()).round() as usize };
        let seams = [from as u32, to as u32];
        assert_eq!(spliced.seams, seams[..if to_the_end { 1 } else { 2 }], "{name}");
        let most = if made.size.ends_with('9') { 3.0 } else { 1.5 }; // Its chroma is halved.
        for (i, (off, mean)) in frames(&source, &out).into_iter().enumerate() {
            assert_eq!(red(mean), (from..to).contains(&i), "{name}: frame {i} is {mean:?}");
            assert!((from..to).contains(&i) || off < most, "{name}: frame {i} is {off} off the source's");
        }
        let heard = Mp4Reader::read_audio_stereo_f32(&out, 48_000, None, None).unwrap().left;
        let lasts = was.duration_secs.unwrap();
        assert!((heard.len() as f64 / 48_000.0 - lasts).abs() < 0.03, "{name}: {} samples", heard.len());
        if made.channels > 0 {
            let off = off_sound(&out);
            assert!(off < 0.05, "{name}: its sound is {off} off");
        } else {
            let after = if to_the_end { heard.len() } else { 219_000 };
            assert!(heard[..97_000].iter().chain(&heard[after..]).all(|v| v.abs() < 0.01), "{name}");
            assert!(heard[100_000..210_000].iter().any(|v| v.abs() > 0.3), "{name}");
        }
    }
}

#[test]
fn a_pickup_keeps_the_source_up_to_it_and_ends_with_the_new_part() {
    let dir = tempfile::tempdir().unwrap();
    for (name, file, rate, frame) in [
        ("30", "source.mp4", "30", 100),
        ("23.976", "source.mp4", "24000/1001", 80),
        ("29.97 from its end", "source.mp4", "30000/1001", 180),
        // FFmpeg's MKV starts with its sound encoder's lead-in, some 20 ms before the picture.
        ("30, a clock in milliseconds", "source.mkv", "30", 100),
        ("30, a picture that starts late", "whole.mp4", "30", 100),
    ] {
        let mut source = clip(dir.path(), file, &Clip { rate, seconds: 6.006, ..HD });
        if file == "whole.mp4" {
            source = late_picture(&source, "0.4", "source.mp4", &["-c", "copy"]);
        }
        let was = Mp4Reader::probe(&source).unwrap();
        let start_s = frame as f64 / was.fps();
        let overlap_s = 1.0 / 24.0;
        let (out, spliced) = splice(dir.path(), &source, 2.0 + overlap_s, SpliceAt { start_s, end_s: None, overlap_s });
        assert_eq!(spliced.seams, [frame as u32], "{name}");
        let (now, exact) = (&spliced.video, file.ends_with("mp4"));
        assert!(!exact || (now.fps_num, now.fps_den) == (was.fps_num, was.fps_den), "{name}: {now:?}");
        assert!((now.fps() - was.fps()).abs() < 0.01, "{name}: {} fps", now.fps());
        let end = spliced.video.duration_secs.unwrap();
        assert!((end - start_s - 2.0).abs() < 0.05, "{name}: {end} s");
        let made = frames(&source, &out);
        assert!(made.len().abs_diff(((start_s + 2.0) * was.fps()).round() as usize) <= 1, "{name}: {} frames", made.len());
        for (i, (off, mean)) in made.into_iter().enumerate() {
            assert_eq!(red(mean), i >= frame, "{name}: frame {i} is {mean:?}");
            assert!(i >= frame || off < 1.5, "{name}: frame {i} is {off} off the source's");
        }
        // Milliseconds are too coarse to place a sound by.
        let off = if exact { off_sound(&out) } else { 0.0 };
        assert!(off < 0.05, "{name}: its sound is {off} off");
    }
}

/// The most memory an FFmpeg that `work` starts holds, in KB: the kernel's own high-water mark. And how it got there, and whose it was
/// (cr-811: once 762 MB, unexplained).
#[cfg(target_os = "linux")]
fn peak_kb(work: impl FnOnce() + Send) -> (u64, String) {
    let began = std::time::Instant::now();
    let (tell, told) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let working = scope.spawn(move || {
            tell.send(std::fs::canonicalize("/proc/thread-self").unwrap().join("children")).unwrap();
            work();
        });
        let (children, mut peak, mut rise) = (told.recv().unwrap(), 0, String::new());
        while !working.is_finished() {
            for child in std::fs::read_to_string(&children).unwrap().split_whitespace() {
                let status = std::fs::read_to_string(format!("/proc/{child}/status")).unwrap_or_default();
                // Until it is FFmpeg, a child has this process's memory.
                let Some(status) = status.strip_prefix("Name:\tffmpeg\n") else { continue };
                let held = status.lines().find_map(|line| line.strip_prefix("VmHWM:")?.trim().strip_suffix(" kB")?.parse().ok());
                let held = held.unwrap_or(0);
                if held > peak + peak / 4 {
                    let read = |what: &str| std::fs::read_to_string(what).unwrap_or_default();
                    let (command, own) = (read(&format!("/proc/{child}/cmdline")).replace('\0', " "), read("/proc/self/status"));
                    let own = own.lines().find(|line| line.starts_with("VmHWM:")).unwrap_or_default();
                    rise += &format!("\n{:?}: {held} KB, process {child}, this one's own {own}, {command}", began.elapsed());
                }
                peak = peak.max(held);
            }
            std::thread::yield_now();
        }
        working.join().unwrap();
        (peak, rise)
    })
}

#[cfg(target_os = "linux")]
#[test]
fn a_retake_late_in_a_long_clip_holds_no_more_frames_than_an_early_one() {
    let dir = tempfile::tempdir().unwrap();
    let source = clip(dir.path(), "source.mp4", &Clip { size: "640x360", seconds: 40.0, channels: 0, ..HD });
    let peak = |start_s: f64| {
        let part = part(dir.path(), 2.0, start_s);
        let at = SpliceAt { start_s, end_s: Some(start_s + 2.0), overlap_s: 0.0 };
        peak_kb(|| drop(splice_video(&source, &part, &dir.path().join("out.mp4"), at).unwrap()))
    };
    let ((early, _), (late, rise)) = (peak(2.0), peak(36.0));
    let frame = 640 * 360 * 3 / 2 / 1024;
    assert!(early > 0 && late < early + 100 * frame, "{early} KB, then {late} KB: {} frames more{rise}", late.saturating_sub(early) / frame);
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

/// The hash of each of `video`'s sound packets.
fn sound_packets(video: &Path) -> Vec<String> {
    let args = ["-v", "error", "-select_streams", "a:0", "-show_data_hash", "md5", "-show_entries", "packet=data_hash", "-of", "csv=p=0"];
    let said = Command::new("ffprobe").args(args).arg(video).output().unwrap();
    String::from_utf8(said.stdout).unwrap().lines().map(|line| line.trim_end_matches(',').to_owned()).collect()
}

/// With four parts put behind it, the first second is as it was written, bit for bit, and the sound goes on over every join. A video
/// written another way is encoded anew once, and then no more. (Of a part under 2 s, FFmpeg 6.1's `acrossfade` answers no sound at all.)
#[test]
fn what_is_there_already_is_not_encoded_again() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.mp4");
    // Different in every frame, so that a frame that's lost, doubled or encoded again shows.
    let picture: Vec<u8> = (0..24usize).flat_map(|f| (0..384usize).flat_map(move |y| (0..672usize).flat_map(move |x| [(x + 7 * f) as u8, (y * 3 + 5 * f) as u8, ((x * y) >> 6) as u8]))).collect();
    let heard: Vec<f32> = (0..32_000).map(|i| sound_at(f64::from(i) / 32_000.0) as f32).collect();
    // As films were written before: with a key frame in 250 frames.
    let (sparse, earlier) = (dir.path().join("sparse.mp4"), dir.path().join("earlier.mp4"));
    let before = |config: Mp4StreamWriterConfig| config.with_keyframe_interval(250);
    for config in [
        Mp4StreamWriterConfig::new(&first, 672, 384).for_keeping(),
        before(Mp4StreamWriterConfig::new(&sparse, 672, 384).for_keeping()),
        before(Mp4StreamWriterConfig::new(&earlier, 672, 384).with_preset("ultrafast")),
    ] {
        let mut writer = Mp4StreamWriter::start(config, Some((&heard, &heard))).unwrap();
        writer.push_rgb8_chunk(&picture, 24).unwrap();
        writer.finish().unwrap();
    }
    let (made, other) = (clip(dir.path(), "made.mp4", &Clip { rate: "24", size: "672x384", seconds: 1.0, ..HD }), dir.path().join("other.mp4"));
    ffmpeg(&["-i", made.to_str().unwrap(), "-c:v", "libx264", "-preset", "medium", "-c:a", "copy"], &other);
    for (source, once) in [(&first, 0), (&sparse, 0), (&earlier, 0), (&other, 1)] {
        let read = |path: &Path| Mp4Reader::read_video_frames_rgb8(path, 0, None).unwrap();
        let mut film = source.clone();
        let (mut kept, mut kept_sound) = (read(source), sound_packets(source));
        for joins in 1..=4u32 {
            let out = dir.path().join(format!("{joins}.mp4"));
            let overlap_s = 1.0 / 24.0;
            let start = 2 * joins - 1;
            let part = part(dir.path(), 2.0 + overlap_s, f64::from(start) - overlap_s);
            let spliced = splice_video(&film, &part, &out, SpliceAt { start_s: f64::from(start), end_s: None, overlap_s }).unwrap();
            assert_eq!((spliced.video.frame_count, spliced.seams), (Some(u64::from(24 * (start + 2))), vec![24 * start]));
            assert_eq!(spliced.encoded_again.is_some(), joins == once, "{joins}: {:?}", spliced.encoded_again);
            if joins == once {
                (kept, kept_sound) = (read(&out), sound_packets(&out));
            }
            film = out;
        }
        let whole = read(&film);
        for i in 0..24 {
            assert!(whole.frame(i).unwrap() == kept.frame(i).unwrap(), "frame {i} was encoded again");
        }
        // All but the few at its end, which the next part's sound goes into.
        let first = kept_sound.len() * 3 / 4;
        let packets = sound_packets(&film);
        let same = packets.iter().zip(&kept_sound).take_while(|(now, then)| now == then).count();
        assert!(first > 20 && same >= first, "the sound was encoded again: {same} of {} packets are the same, of {} now, from {once} on", kept_sound.len(), packets.len());
        let own: Vec<_> = (24..whole.frame_count).map(|i| whole.frame(i).unwrap()).collect();
        assert!(own.iter().all(|frame| red([0, 1, 2].map(|c| f64::from(frame[frame.len() / 6 * 3 + c])))), "each part is the part's own");
        assert!(off_sound(&film) < 0.05, "{:.3}: the sound has a gap, a click or a drift", off_sound(&film));
        let flags = Command::new("ffprobe").args(["-v", "error", "-select_streams", "v:0", "-show_entries", "packet=flags", "-of", "csv=p=0"]).arg(&film).output().unwrap();
        let keys: Vec<usize> = String::from_utf8(flags.stdout).unwrap().lines().enumerate().filter(|(_, flags)| flags.starts_with('K')).map(|(at, _)| at).collect();
        assert!(keys.len() >= 9 && keys.windows(2).all(|two| two[1] - two[0] <= 24), "a key frame a second: {keys:?}");
        let times = Command::new("ffprobe").args(["-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0"]).arg(&film).output().unwrap();
        let mut times: Vec<f64> = String::from_utf8(times.stdout).unwrap().lines().map(|line| line.trim_end_matches(',').parse().unwrap()).collect();
        times.sort_by(f64::total_cmp);
        assert!(times.iter().enumerate().all(|(i, time)| (time - i as f64 / 24.0).abs() < 1e-4), "a frame isn't at its time: {times:?}");
        let packets = Command::new("ffprobe").args(["-v", "error", "-show_entries", "packet=stream_index,dts", "-of", "csv=p=0"]).arg(&film).output().unwrap();
        let mut last = [i64::MIN; 2];
        for line in String::from_utf8(packets.stdout).unwrap().lines() {
            let (stream, dts) = line.trim_end_matches(',').split_once(',').unwrap();
            let (stream, dts): (usize, i64) = (stream.parse().unwrap(), dts.parse().unwrap());
            assert!(dts > last[stream], "{line}: the packets go back in time");
            last[stream] = dts;
        }
    }
}
