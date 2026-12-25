//! Source-frame intervals, rational frame rate, exact timestamps, and photographic evidence.
//! No time resampling in either pass.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use strassen_media::timeline::Rate;
use strassen_media::{
    Mp4Reader, Rational, detect_shot_cuts, ffmpeg_input_args, ffmpeg_passthrough_args,
};

const MAX_FRAMES: usize = 3600;
const MAX_SHOTS: usize = 12;
const LONG_SHOT_SECS: f64 = 4.0;
const EXTENDED_SHOT_SECS: f64 = 9.0;

#[derive(Debug, Clone)]
pub(crate) struct SourceMedia {
    pub(crate) fps: Rate,
    pub(crate) total_frames: u32,
    pub(crate) duration_s: f64,
    pub(crate) has_audio: bool,
    pub(crate) shots: Vec<Shot>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct Shot {
    /// Zero-based, end-exclusive display frames. Seconds are relative to the first picture.
    pub(crate) first: u32,
    pub(crate) end: u32,
    pub(crate) start_s: f64,
    pub(crate) end_s: f64,
    pub(crate) sample_frames: Vec<u32>,
    pub(crate) sample_times_s: Vec<f64>,
    #[serde(skip_serializing)]
    pub(crate) stills: Vec<PathBuf>,
}

/// Format non-negative seconds as canonical `MM:SS.mmm` using integer millisecond rounding
/// so values like `59.9999` carry cleanly to `01:00.000` instead of `00:60.000`.
pub(crate) fn format_timestamp_mmss_mmm(seconds: f64) -> String {
    let clamped = if seconds.is_finite() && seconds > 0.0 {
        seconds
    } else {
        0.0
    };
    let total_ms = (clamped * 1000.0).round() as u64;
    let mins = total_ms / 60_000;
    let secs = (total_ms % 60_000) / 1_000;
    let millis = total_ms % 1_000;
    format!("{mins:02}:{secs:02}.{millis:03}")
}

/// Round non-negative seconds to exact millisecond precision (`f64` with 3 fractional digits).
pub(crate) fn round_ms_secs(seconds: f64) -> f64 {
    if !seconds.is_finite() || seconds <= 0.0 {
        return 0.0;
    }
    (seconds * 1000.0).round() / 1000.0
}

/// Reduce a rational frame rate `(num, den)` into a validated [`Rate`].
pub(crate) fn reduce_rate(num: u32, den: u32) -> Result<Rate, String> {
    if num == 0 || den == 0 {
        return Err("Video has an invalid or zero frame rate.".into());
    }
    let reduced = Rational::new(i64::from(num), i64::from(den)).map_err(|e| e.to_string())?;
    let r_num = u32::try_from(reduced.num()).map_err(|_| "Frame rate numerator overflow.")?;
    let r_den = u32::try_from(reduced.den()).map_err(|_| "Frame rate denominator overflow.")?;
    if r_num == 0 || r_den == 0 {
        return Err("Video has an invalid reduced frame rate.".into());
    }
    Ok(Rate {
        num: r_num,
        den: r_den,
    })
}

/// Select representative frame indices within half-open `[first, end)`.
/// - Shots `<= 4s`: 3 stills (15%, 50%, 85%).
/// - Shots `4s < d <= 9s`: 5 evenly-spaced stills (10%, 30%, 50%, 70%, 90%).
/// - Shots `> 9s` (e.g., 15s single-pass shots): 7 timestamped stills starting at the opening
///   frame (`0%, 17%, 34%, 50%, 67%, 84%, 97%`) so early-frame absence of late bystanders,
///   mid-shot entrances, and late-frame identity anchoring are all observed directly.
pub(crate) fn sample_indices(first: u32, end: u32, shot_duration_s: f64) -> Vec<u32> {
    if first >= end {
        return Vec::new();
    }
    let percents: &[u64] = if shot_duration_s > EXTENDED_SHOT_SECS {
        &[0, 17, 34, 50, 67, 84, 97]
    } else if shot_duration_s > LONG_SHOT_SECS {
        &[10, 30, 50, 70, 90]
    } else {
        &[15, 50, 85]
    };
    let len = u64::from(end - first);
    let mut out = Vec::with_capacity(percents.len());
    for &percent in percents {
        let offset = ((len * percent) / 100) as u32;
        let idx = first + offset.min(end - first - 1);
        if out.last() != Some(&idx) {
            out.push(idx);
        }
    }
    out
}

fn decoder(path: &Path, filter: &str, frames: usize) -> Result<Command, String> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-nostdin", "-v", "error", "-xerror"])
        .args(["-threads", "1", "-filter_threads", "1"])
        .args(ffmpeg_input_args(path, false, true).map_err(|e| e.to_string())?)
        .args(["-map", "0:v:0", "-vf", filter])
        .args(["-frames:v", &frames.to_string()])
        .args(ffmpeg_passthrough_args())
        .args(["-threads", "1"])
        .stderr(Stdio::inherit());
    Ok(cmd)
}

pub(crate) fn inspect(
    path: &Path,
    dir: &Path,
    extract_stills: bool,
) -> Result<SourceMedia, String> {
    if !path.is_file() {
        return Err(format!("Expected a local video file at {}.", path.display()));
    }
    let probe = Mp4Reader::probe(path).map_err(|e| e.to_string())?;
    let duration = probe
        .duration_secs
        .filter(|&s| s > 0.0 && s <= 60.0)
        .ok_or("Expected a video with a known duration of at most 60 seconds.")?;
    let fps = reduce_rate(probe.fps_num, probe.fps_den)?;
    if probe.frame_count.is_some_and(|n| n > MAX_FRAMES as u64) {
        return Err(format!("Use at most {MAX_FRAMES} source frames."));
    }
    let path = std::path::absolute(path).map_err(|e| e.to_string())?;

    // One 48x32 RGB thumbnail per decoded picture. Read one extra to detect overflow
    // even when the container omits or under-reports frame count (under 16 MiB raw).
    let output = decoder(&path, "scale=48:32:flags=area", MAX_FRAMES + 1)?
        .args(["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
        .output()
        .map_err(|e| format!("Cannot run ffmpeg: {e}"))?;
    let (chunks, remainder) = output.stdout.as_chunks::<{ 48 * 32 * 3 }>();
    if !output.status.success()
        || !(1..=MAX_FRAMES).contains(&chunks.len())
        || !remainder.is_empty()
    {
        return Err(format!("Expected 1 to {MAX_FRAMES} frames."));
    }
    let frames: Vec<&[u8]> = chunks.iter().map(|c| c.as_slice()).collect();
    let total_frames =
        u32::try_from(frames.len()).map_err(|_| "Decoded frame count overflow.".to_owned())?;
    let mut times = Mp4Reader::video_frame_times(&path).map_err(|e| e.to_string())?;
    if times.len() != frames.len() {
        return Err("Video timestamps do not match decoded frame count.".into());
    }
    times.push(duration);
    if !times.windows(2).all(|t| t[0] < t[1]) {
        return Err("Expected strictly increasing presentation times and a valid end time.".into());
    }

    let mut cuts = detect_shot_cuts(&frames, 48, 32).map_err(|e| e.to_string())?;
    if cuts.len() >= MAX_SHOTS {
        return Err(format!("Use at most {MAX_SHOTS} shots."));
    }
    cuts.push(frames.len());

    let mut first = 0u32;
    let mut shots = Vec::new();
    let mut selected = Vec::new();
    for raw_end in cuts {
        let end = raw_end as u32;
        let start_s = times[first as usize];
        let end_s = times[end as usize];
        let sample_frames = sample_indices(first, end, end_s - start_s);
        let mut sample_times_s = Vec::with_capacity(sample_frames.len());
        let mut stills = Vec::with_capacity(sample_frames.len());
        for &n in &sample_frames {
            selected.push(n);
            let t = round_ms_secs(times[n as usize]);
            sample_times_s.push(t);
            if extract_stills {
                let ms = (times[n as usize] * 1000.0).round() as u64;
                stills.push(dir.join(format!("frame-{n:04}-{ms}ms.png")));
            }
        }
        shots.push(Shot {
            first,
            end,
            start_s,
            end_s,
            sample_frames,
            sample_times_s,
            stills,
        });
        first = end;
    }

    if extract_stills && !selected.is_empty() {
        // Select by the same decoded frame indices, even for variable-rate footage.
        let indices = selected
            .iter()
            .map(|i| format!("eq(n\\,{i})"))
            .collect::<Vec<_>>()
            .join("+");
        let longest = probe.width.max(probe.height).max(768);
        let scaled = |d: u32| (u64::from(d) * 768 / u64::from(longest)).max(1);
        let (w, h) = (scaled(probe.width), scaled(probe.height));
        let filter = format!("select={indices},scale={w}:{h}:flags=lanczos,setsar=1");
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let tmp = tempfile::tempdir_in(dir).map_err(|e| e.to_string())?;
        let status = decoder(&path, &filter, selected.len())?
            .current_dir(tmp.path())
            .args(["-start_number", "0", "-pix_fmt", "rgb24", "still-%03d.png"])
            .status()
            .map_err(|e| format!("Cannot extract stills: {e}"))?;
        if !status.success() {
            return Err(format!("FFmpeg still extraction failed ({status})."));
        }
        for (i, dest) in shots.iter().flat_map(|s| &s.stills).enumerate() {
            // Moving within the same directory tree stays atomic and portable across filesystems.
            fs::rename(tmp.path().join(format!("still-{i:03}.png")), dest)
                .map_err(|e| format!("Cannot save {}: {e}", dest.display()))?;
        }
    }

    Ok(SourceMedia {
        fps,
        total_frames,
        duration_s: duration,
        has_audio: probe.has_audio,
        shots,
    })
}
