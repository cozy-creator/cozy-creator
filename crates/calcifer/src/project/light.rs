//! A light copy of a video that a browser plays badly or not at all, which the Timeline's player shows in its place (cl-1948): one larger than
//! `MOST`, one brought in whose key frames lie far apart, or one in a format browsers don't have. Kept as a thumbnail is, in `.thumbs/`. What's
//! rendered, cut or exported reads the file itself.
use std::{
    ffi::OsStr,
    io::{BufRead as _, BufReader},
    path::Path,
    process::Child,
    sync::{Condvar, Mutex},
};

use cozy_runtime::strassen_media::mux::key_frame_args;
use serde_json::Value;

use crate::tools::Media;

/// The pixels a picture may have: 4K loses frames where no graphics card decodes it, 1440p and less don't.
const MOST: u64 = 2560 * 1440;
/// The longer and the shorter side of a copy.
const SIDES: (u32, u32) = (1920, 1080);
/// The seconds from one key frame to the next. To show a moment, a player decodes all from the key frame before it.
const KEYS_APART_S: f64 = 4.0;
/// How much of it is looked at for its key frames.
const LOOKED_AT: &str = "%+60";

/// What a copy is made by.
#[derive(Debug, PartialEq)]
pub(super) struct Needs {
    pub fps: f64,
    /// More light than an ordinary picture has (`HDR`).
    pub hdr: bool,
}

/// The transfer functions of HDR: PQ, and HLG as phones film in.
const HDR: [&str; 2] = ["smpte2084", "arib-std-b67"];

/// An HDR picture as Chrome's player shows it on an ordinary screen: what's brighter than paper is pressed in under white. The numbers are
/// fitted to its pictures. `zscale` writes light for a dark room, `rule` turns that into how video is written otherwise.
fn to_sdr() -> String {
    let rule = "65535*if(lt(pow(val/65535,2.4),0.018),4.5*pow(val/65535,2.4),1.099*pow(val/65535,1.08)-0.099)";
    format!("zscale=t=linear:npl=260,format=gbrpf32le,tonemap=reinhard:desat=0:peak=3.85,zscale=p=bt709:t=bt709:m=gbr:r=pc,format=gbrp16le,lutrgb=r='{rule}':g='{rule}':b='{rule}'")
}

/// The programs by which a copy is made, one after the other, for whoever has to end that at once.
#[derive(Default)]
pub(super) struct Making(Mutex<(bool, Option<Child>)>, Mutex<bool>, Condvar);

impl Making {
    pub(super) fn end(&self) {
        let mut at = self.0.lock().expect("a copy's program");
        at.0 = true;
        if let Some(child) = at.1.as_mut() { let _ = child.kill(); }
    }

    /// `end`, and until all of it is over (`over`).
    pub(super) fn end_and_wait(&self) {
        self.end();
        let over = self.1.lock().expect("a copy's end");
        drop(self.2.wait_while(over, |over| !*over));
    }

    pub(super) fn over(&self) {
        *self.1.lock().expect("a copy's end") = true;
        self.2.notify_all();
    }

    pub(super) fn ended(&self) -> bool { self.0.lock().expect("a copy's program").0 }

    /// Runs `command` to its end, which comes with Cozy's own at the latest: what it wrote. `line` is told each line of it meanwhile.
    fn run(&self, command: &mut Media, mut line: impl FnMut(&str)) -> Result<String, String> {
        let (stdout, stderr, _tie) = {
            let mut at = self.0.lock().expect("a copy's program");
            if at.0 { return Err("it was ended".into()) }
            let (mut child, tie) = command.tied().map_err(|e| e.to_string())?;
            let pipes = (child.stdout.take().expect("piped"), child.stderr.take().expect("piped"), tie);
            at.1 = Some(child);
            pipes
        };
        let said = std::thread::spawn(move || std::io::read_to_string(stderr).unwrap_or_default());
        let mut wrote = String::new();
        for one in BufReader::new(stdout).lines().map_while(Result::ok) {
            line(&one);
            wrote.push_str(&one);
            wrote.push('\n');
        }
        let child = self.0.lock().expect("a copy's program").1.take();
        let status = child.expect("it runs").wait().map_err(|e| e.to_string())?;
        let said = said.join().unwrap_or_default();
        if status.success() { Ok(wrote) } else { Err(said.lines().next().unwrap_or("it ended").to_owned()) }
    }
}

fn read(making: &Making, ffprobe: &Path, source: &Path, args: &[&str]) -> Result<String, String> {
    making.run(Media::new(ffprobe).args(["-v", "error"]).args(args).input(source), |_| ())
}

/// Whether the video at `source` needs one: None, it's played as it is. `ours`: a run made it, and its key frames are as Cozy puts them.
pub(super) fn needed(making: &Making, ffprobe: &Path, source: &Path, ours: bool) -> Result<Option<Needs>, String> {
    let shown = "stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,color_transfer:stream_disposition=attached_pic:format=format_name";
    let said: Value = serde_json::from_str(&read(making, ffprobe, source, &["-show_entries", shown, "-of", "json"])?).map_err(|e| e.to_string())?;
    let streams = said["streams"].as_array().map(Vec::as_slice).unwrap_or_default();
    let of = |kind: &str| streams.iter().find(|stream| stream["codec_type"] == kind && stream["disposition"]["attached_pic"] != 1);
    let text = |value: &Value| value.as_str().unwrap_or_default().to_owned();
    let video = of("video").ok_or("it has no video")?;
    let fps = text(&video["avg_frame_rate"]).split_once('/').and_then(|(frames, seconds)| Some(frames.parse::<f64>().ok()? / seconds.parse::<f64>().ok()?));
    let needs = Needs { fps: fps.filter(|fps| fps.is_finite() && *fps > 0.0).unwrap_or(24.0), hdr: HDR.contains(&text(&video["color_transfer"]).as_str()) };

    let (container, codec, pixels) = (text(&said["format"]["format_name"]), text(&video["codec_name"]), text(&video["pix_fmt"]));
    let (mp4, webm) = (container.contains("mp4"), container.contains("webm"));
    // What every browser has. One that has more gets a copy it could do without.
    let plays = match codec.as_str() {
        "h264" => mp4 && matches!(pixels.as_str(), "yuv420p" | "yuvj420p"),
        "vp8" | "vp9" | "av1" => (mp4 || webm) && pixels == "yuv420p",
        _ => false,
    };
    let sounds = of("audio").is_none_or(|sound| matches!(sound["codec_name"].as_str(), Some("aac" | "mp3" | "opus" | "vorbis" | "flac")));
    let large = video["width"].as_u64().unwrap_or(0) * video["height"].as_u64().unwrap_or(0) > MOST;
    if !plays || !sounds || large {
        return Ok(Some(needs));
    }
    if ours {
        return Ok(None);
    }
    let packets = read(making, ffprobe, source, &["-select_streams", "V:0", "-read_intervals", LOOKED_AT, "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0"])?;
    let (mut key, mut last, mut apart) = (None, 0.0_f64, 0.0_f64);
    for (at, flags) in packets.lines().filter_map(|line| line.split_once(',')) {
        let Ok(at) = at.parse::<f64>() else { continue };
        last = last.max(at);
        if flags.starts_with('K') {
            apart = apart.max(at - key.unwrap_or(at));
            key = Some(at);
        }
    }
    Ok((apart.max(last - key.unwrap_or(0.0)) > KEYS_APART_S).then_some(needs))
}

/// Makes it at `out`, each frame at the time it has in `source`. `frame` is told how many are made.
pub(super) fn copy(making: &Making, ffmpeg: &Path, source: &Path, needs: &Needs, out: &Path, frame: &dyn Fn(u64)) -> Result<(), String> {
    let (long, short) = SIDES;
    let fit = format!("scale='min(iw,if(gte(iw,ih),{long},{short}))':'min(ih,if(gte(iw,ih),{short},{long}))':force_original_aspect_ratio=decrease:force_divisible_by=2");
    // Half the cores, and those at the lowest priority: who plays the film meanwhile keeps theirs.
    let threads = (std::thread::available_parallelism().map_or(2, usize::from) / 2).max(1).to_string();
    let made = |look: &str| {
        let mut run = Media::new(ffmpeg);
        run.args(["-y", "-v", "error", "-nostdin", "-nostats", "-progress", "pipe:1", "-threads", &threads]).input(source);
        run.args(["-map", "0:V:0", "-map", "0:a:0?", "-sn", "-dn", "-vf", look, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]).args(key_frame_args(needs.fps));
        run.args(["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-threads", &threads, "-f", "mp4"]).arg(AsRef::<OsStr>::as_ref(out));
        let count = |line: &str| if let Some(count) = line.strip_prefix("frame=").and_then(|count| count.trim().parse().ok()) { frame(count) };
        making.run(&mut run, count).map(drop)
    };
    let plain = format!("{fit},format=yuv420p");
    if needs.hdr {
        let bt709 = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709";
        let made = made(&format!("{fit},{},{bt709}", to_sdr()));
        // Not every ffmpeg has `zscale`, and not every film says its colors in full: then it's made as it is, which looks pale.
        if made.is_ok() || making.ended() { return made }
    }
    made(&plain)
}

/// Of the video at `source`: the second from which ffmpeg takes the frame that a player shows at second `at`, and the filters by which that
/// looks as it does there, the next for where the first don't work.
pub(super) fn shown(ffprobe: &Path, source: &Path, at: f64) -> Result<(f64, Vec<String>), String> {
    let alone = Making::default();
    let said: Value = serde_json::from_str(&read(&alone, ffprobe, source, &["-select_streams", "V:0", "-show_entries", "stream=color_transfer:format=start_time", "-of", "json"])?).map_err(|e| e.to_string())?;
    let start: f64 = said["format"]["start_time"].as_str().and_then(|start| start.parse().ok()).unwrap_or(0.0);
    let hdr = said["streams"][0]["color_transfer"].as_str().is_some_and(|transfer| HDR.contains(&transfer));
    // From the key frame before it on, each frame's own time: they needn't be evenly long, as a phone's aren't.
    let near = format!("{:.6}%{:.6}", (start + at - 1.0).max(0.0), start + at + 1.0);
    let times = read(&alone, ffprobe, source, &["-select_streams", "V:0", "-read_intervals", &near, "-show_entries", "packet=pts_time", "-of", "csv=p=0"])?;
    let times: Vec<f64> = times.lines().filter_map(|time| time.trim_end_matches(',').parse().ok()).collect();
    // The last that began by then. A sound can begin before the first of them.
    let begins = times.iter().copied().filter(|time| *time <= start + at + 1e-4).fold(f64::NAN, f64::max).max(times.iter().copied().fold(f64::INFINITY, f64::min));
    if !begins.is_finite() { return Err("it has no picture there".into()) }
    // Pixels that aren't square are drawn so.
    let square = "scale=iw*sar:ih,setsar=1".to_owned();
    let looks = if hdr { vec![format!("{},{square},format=rgb24", to_sdr()), square] } else { vec![square] };
    Ok(((begins - start - 5e-4).max(0.0), looks))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Which videos get one, and that it's the same film: as long, upright, its moments where they were, with a key frame a second.
    #[test]
    #[ignore = "requires ffmpeg and ffprobe on PATH"]
    fn only_a_video_a_browser_plays_badly_gets_a_light_copy() {
        let dir = tempfile::tempdir().unwrap();
        let (ffmpeg, ffprobe) = (Path::new("ffmpeg"), Path::new("ffprobe"));
        let made = |name: &str, size: &str, args: &[&str]| {
            let at = dir.path().join(name);
            let picture = format!("testsrc2=s={size}:r=24:d=10");
            let done = std::process::Command::new(ffmpeg).args(["-v", "error", "-y", "-f", "lavfi", "-i", &picture, "-f", "lavfi", "-i", "sine=d=10"]).args(args).arg(&at).output().unwrap();
            assert!(done.status.success(), "{name}: {}", String::from_utf8_lossy(&done.stderr));
            at
        };
        let (h264, often) = (["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac"], ["-g", "24"]);
        let with = |more: &[&'static str]| [&h264[..], more].concat();
        for (name, size, args, ours, wanted) in [
            ("often.mp4", "320x180", with(&often), false, false),
            ("seldom.mp4", "320x180", with(&["-g", "250", "-sc_threshold", "0"]), false, true),
            ("seldom-ours.mp4", "320x180", with(&["-g", "250", "-sc_threshold", "0"]), true, false),
            ("large-ours.mp4", "3840x2160", with(&often), true, true),
            ("ten-bit.mp4", "320x180", [&["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p10le", "-c:a", "aac"][..], &often].concat(), false, true),
            ("phones-hdr.mp4", "320x180", [&["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p10le", "-vf", "setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc", "-c:a", "aac"][..], &often]
                .concat(), false, true),
            ("other.avi", "320x180", vec!["-c:v", "mpeg4", "-c:a", "pcm_s16le"], false, true),
            ("raw-sound.mov", "320x180", [&["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le"][..], &often].concat(), false, true),
        ] {
            let source = made(name, size, &args);
            let needs = needed(&Making::default(), ffprobe, &source, ours).unwrap();
            assert_eq!(needs.is_some(), wanted, "{name}");
            let Some(needs) = needs else { continue };
            let out = dir.path().join(format!("{name}-light.mp4"));
            let frames = std::cell::Cell::new(0);
            copy(&Making::default(), ffmpeg, &source, &needs, &out, &|made| frames.set(made)).unwrap();
            assert_eq!((frames.get(), needed(&Making::default(), ffprobe, &out, false).unwrap()), (240, None), "{name}");
            if needs.hdr {
                let colors = read(&Making::default(), ffprobe, &out, &["-select_streams", "V:0", "-show_entries", "stream=color_transfer,color_primaries", "-of", "csv=p=0"]).unwrap();
                assert_eq!(colors.trim(), "bt709,bt709", "{name}");
            }
            assert_eq!(needs.hdr, name == "phones-hdr.mp4");
            let times = |at: &Path| read(&Making::default(), ffprobe, at, &["-select_streams", "V:0", "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0"]).unwrap()
                .lines().filter_map(|at| at.trim_end_matches(',').parse::<f64>().ok()).collect::<Vec<_>>();
            let (was, is) = (times(&source), times(&out));
            assert!(was.len() == is.len() && was.iter().zip(&is).all(|(was, is)| (was - is).abs() < 0.002), "{name}: {was:?} {is:?}");
        }
    }

    /// Ended from elsewhere, it ends at once and says so, and nothing begins after that.
    #[test]
    #[ignore = "requires ffmpeg and ffprobe on PATH"]
    fn a_light_copy_ends_when_its_told_to() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("long.mp4");
        assert!(std::process::Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=24:d=60", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]).arg(&source).status().unwrap().success());
        let (making, told) = (Making::default(), std::cell::Cell::new(0));
        let copied = copy(&making, Path::new("ffmpeg"), &source, &Needs { fps: 24.0, hdr: false }, &dir.path().join("light.mp4"), &|_| { told.set(told.get() + 1); making.end(); });
        assert!(copied.is_err() && making.ended() && told.get() < 20, "{}", told.get());
        assert!(needed(&making, Path::new("ffprobe"), &source, false).is_err());
    }
}
