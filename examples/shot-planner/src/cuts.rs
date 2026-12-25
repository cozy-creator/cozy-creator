//! Source-frame intervals and photographic evidence. No time resampling in either pass.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use strassen_media::{Mp4Reader, detect_shot_cuts, ffmpeg_input_args, ffmpeg_passthrough_args};

const MAX_FRAMES: usize = 3600;
const MAX_SHOTS: usize = 12;

#[derive(Debug, serde::Serialize)]
pub struct Shot {
    /// Zero-based, end-exclusive display frames. Seconds are relative to the first picture.
    pub first: usize,
    pub end: usize,
    pub start_s: f64,
    pub end_s: f64,
    pub stills: Vec<PathBuf>,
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

pub fn inspect(path: &Path, dir: &Path) -> Result<Vec<Shot>, String> {
    if !path.is_file() {
        return Err("Expected a local video file.".into());
    }
    let probe = Mp4Reader::probe(path).map_err(|e| e.to_string())?;
    let duration = probe
        .duration_secs
        .filter(|&s| s > 0.0 && s <= 60.0)
        .ok_or("Expected a video with a known duration of at most 60 seconds.")?;
    if probe.frame_count.is_some_and(|n| n > MAX_FRAMES as u64) {
        return Err(format!("Use at most {MAX_FRAMES} source frames."));
    }
    let path = path.canonicalize().map_err(|e| e.to_string())?;

    // One 48x32 RGB thumbnail per decoded picture. Read one extra to detect overflow
    // even when the container omits or under-reports frame count (under 16 MiB raw).
    let output = decoder(&path, "scale=48:32:flags=area", MAX_FRAMES + 1)?
        .args(["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
        .output()
        .map_err(|e| format!("Cannot run ffmpeg: {e}"))?;
    let chunks = output.stdout.chunks_exact(48 * 32 * 3);
    if !output.status.success()
        || !(1..=MAX_FRAMES).contains(&chunks.len())
        || !chunks.remainder().is_empty()
    {
        return Err(format!("Expected 1 to {MAX_FRAMES} frames."));
    }
    let frames: Vec<_> = chunks.collect();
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
    let mut first = 0;
    let mut shots = Vec::new();
    let mut selected = Vec::new();
    for end in cuts {
        let mut stills = Vec::new();
        for percent in [15, 50, 85] {
            let n = first + (end - first) * percent / 100;
            if selected.last() == Some(&n) {
                continue; // One- and two-frame shots have fewer distinct pictures.
            }
            selected.push(n);
            let ms = (times[n] * 1000.0).round() as u64;
            stills.push(dir.join(format!("frame-{n:04}-{ms}ms.png")));
        }
        shots.push(Shot {
            first,
            end,
            start_s: times[first],
            end_s: times[end],
            stills,
        });
        first = end;
    }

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
        // Linking within the same directory tree avoids overwriting an existing output.
        fs::hard_link(tmp.path().join(format!("still-{i:03}.png")), dest)
            .map_err(|e| format!("Cannot save {}: {e}", dest.display()))?;
    }
    Ok(shots)
}
