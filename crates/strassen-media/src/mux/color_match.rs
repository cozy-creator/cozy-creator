//! Match an aligned SDR edit to its source. Only small RGB probes enter Rust.
//! A single robust affine fit per channel avoids frame-to-frame grade flicker.
use super::{
    TempDirGuard, ffmpeg_file_arg, ffmpeg_input_args_capped, ffmpeg_passthrough_args, reject_if_symlink,
    run_ffmpeg_stdout_bounded_cancellable,
};
use crate::{MediaError, Result};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path, process::Command, sync::atomic::AtomicBool};

const MAX_PIXELS: u64 = 4096 * 4096;
const MAX_BYTES: u64 = 256 << 20;

/// A new video with the edited clip's dimensions, frame clock and audio.
pub struct MatchedVideo {
    pub mp4: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub fps: (u32, u32),
    pub frames: u32,
    pub has_audio: bool,
    pub measurement: Measurement,
}

/// Gains and offsets act on full-range BT.709 RGB bytes.
#[derive(Debug, Serialize)]
pub struct Measurement {
    pub gain: [f64; 3],
    pub offset: [f64; 3],
    pub stable_samples: usize,
    /// Predicted full-frame correction on matching samples held out from fitting, before masking or encoding.
    pub validation_mae_before: f64,
    pub validation_mae_after: f64,
    pub min_layout_correlation: f64,
    pub reference_center_fit: bool,
    pub masked: bool,
}

#[derive(Deserialize)]
struct Probe {
    streams: Vec<Stream>,
    frames: Vec<Frame>,
}

#[derive(Deserialize)]
struct Stream {
    codec_type: String,
    width: Option<u32>,
    height: Option<u32>,
    avg_frame_rate: String,
    time_base: String,
    sample_aspect_ratio: Option<String>,
    color_space: Option<String>,
    color_transfer: Option<String>,
    color_primaries: Option<String>,
    color_range: Option<String>,
    pix_fmt: Option<String>,
    #[serde(default)]
    side_data_list: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct Frame {
    media_type: String,
    width: Option<u32>,
    height: Option<u32>,
    best_effort_timestamp: Option<i64>,
    best_effort_timestamp_time: Option<String>,
}

#[derive(PartialEq)]
struct Shot {
    width: u32,
    height: u32,
    frames: u32,
    fps: (u32, u32),
    range: &'static str,
    audio_pts: Vec<String>,
}

fn rate(text: &str) -> Result<(u32, u32)> {
    text.split_once('/')
        .and_then(|(n, d)| Some((n.parse().ok()?, d.parse().ok()?)))
        .filter(|&(n, d)| n > 0 && d > 0)
        .ok_or_else(|| MediaError::Config("Expected a known video clock".into()))
}

fn input(cmd: &mut Command, path: &Path) -> Result<()> {
    reject_if_symlink(path)?;
    if !path.is_file() {
        return Err(MediaError::Config("Expected a regular video file".into()));
    }
    cmd.args(["-threads", "2"]).args(ffmpeg_input_args_capped(path, false, true, MAX_PIXELS)?);
    Ok(())
}

fn probe(path: &Path, mask: bool, cancel: &AtomicBool) -> Result<Shot> {
    let mut cmd = Command::new("ffprobe");
    cmd.args(["-v", "error", "-of", "json", "-show_entries",
        "stream=codec_type,width,height,sample_aspect_ratio,color_space,color_transfer,color_primaries,color_range,pix_fmt,avg_frame_rate,time_base:stream_side_data=rotation:frame=media_type,best_effort_timestamp,best_effort_timestamp_time,width,height"]);
    input(&mut cmd, path)?;
    let info: Probe = serde_json::from_slice(&run_ffmpeg_stdout_bounded_cancellable(
        cmd,
        4 << 20,
        Some(cancel),
        "probe color match input",
    )?)?;
    let mut videos = info.streams.iter().filter(|s| s.codec_type == "video");
    let Some(v) = videos.next() else {
        return Err(MediaError::Config("Missing video".into()));
    };
    let audio = info.streams.iter().filter(|s| s.codec_type == "audio").count();
    if videos.next().is_some() || audio > 1 || info.streams.len() != 1 + audio {
        return Err(MediaError::Config("Expected one video and at most one audio track".into()));
    }
    let (width, height) = (v.width.unwrap_or(0), v.height.unwrap_or(0));
    if !(64..=4096).contains(&width)
        || !(64..=4096).contains(&height)
        || width % 2 != 0
        || height % 2 != 0
        || !v.side_data_list.is_empty()
        || !matches!(v.sample_aspect_ratio.as_deref(), None | Some("1:1"))
    {
        return Err(MediaError::Geometry(
            "Expected an unrotated square-pixel video with even sides of 64 to 4096 pixels".into(),
        ));
    }
    if !mask
        && ([&v.color_space, &v.color_transfer, &v.color_primaries]
            .iter()
            .any(|c| c.as_deref() != Some("bt709"))
            || !matches!(v.pix_fmt.as_deref(), Some("yuv420p" | "yuvj420p")))
    {
        return Err(MediaError::Config("Expected 8-bit BT.709 SDR 4:2:0 inputs".into()));
    }
    let range = match v.color_range.as_deref() {
        Some("tv") => "tv",
        Some("pc") => "pc",
        None if mask => "auto",
        _ => {
            return Err(MediaError::Config("Missing or unsupported video color range".into()));
        }
    };
    let (n, d) = rate(&v.avg_frame_rate)?;
    let (num, den) = rate(&v.time_base)?;
    let mut frames = 0u32;
    for f in info.frames.iter().filter(|f| f.media_type == "video") {
        let Some(pts) = f.best_effort_timestamp else {
            return Err(MediaError::Config("Unknown frame timestamp".into()));
        };
        // A/V edits require a presentation clock, not merely equal nominal FPS.
        let actual = i128::from(pts) * i128::from(num) * i128::from(n);
        let expected = i128::from(frames) * i128::from(d) * i128::from(den);
        if f.width != v.width || f.height != v.height || actual != expected {
            return Err(MediaError::Config(
                "Expected a constant frame size and frame rate starting at zero".into(),
            ));
        }
        frames += 1;
    }
    if !(8..=4096).contains(&frames) {
        return Err(MediaError::Config("Match a single shot of 8 to 4096 frames".into()));
    }
    let audio_pts = info
        .frames
        .into_iter()
        .filter(|f| f.media_type == "audio")
        .map(|f| {
            f.best_effort_timestamp_time.ok_or_else(|| MediaError::Config("Missing audio timestamp".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    if audio == 1 && audio_pts.is_empty() {
        return Err(MediaError::Codec("No audio frames in the declared audio track".into()));
    }
    Ok(Shot { width, height, frames, fps: (n, d), range, audio_pts })
}

impl Shot {
    fn aligned(&self, other: &Shot, mask: bool) -> Result<()> {
        let (n, d) = self.fps;
        let (m, e) = other.fps;
        let x = self.width * other.height;
        let y = self.height * other.width;
        // Allow only the small aspect-ratio rounding of model canvas grids.
        // Only the reference thumbnails are fitted. Never crop the output.
        if self.frames != other.frames
            || u64::from(n) * u64::from(e) != u64::from(m) * u64::from(d)
            || x.abs_diff(y) * 100 > if mask { 0 } else { 2 * y }
        {
            return Err(MediaError::Geometry(
                "Frame count, frame rate or aspect ratio differs from the edit".into(),
            ));
        }
        Ok(())
    }
}

fn samples(path: &Path, shot: &Shot, w: usize, h: usize, count: usize, cancel: &AtomicBool) -> Result<Vec<u8>> {
    let selection = (0..count)
        .flat_map(|i| [4 * i + 1, 4 * i + 2])
        .map(|i| format!("eq(n,{})", i * shot.frames as usize / (4 * count)))
        .collect::<Vec<_>>()
        .join("+");
    let filter = format!(
        "select='{selection}',scale={w}:{h}:force_original_aspect_ratio=increase:flags=area:in_color_matrix=bt709:in_range={}:out_range=pc,format=rgb24,crop={w}:{h}",
        shot.range
    );
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-nostdin", "-v", "error", "-xerror", "-filter_threads", "2"]);
    input(&mut cmd, path)?;
    cmd.args(["-an", "-vf", &filter])
        .args(ffmpeg_passthrough_args())
        .args(["-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]);
    let size = w * h * 3 * count * 2;
    let data =
        run_ffmpeg_stdout_bounded_cancellable(cmd, size as u64, Some(cancel), "sample color match input")?;
    if data.len() != size {
        return Err(MediaError::Codec("Incomplete color samples".into()));
    }
    Ok(data)
}

type Pair = ([u8; 3], [u8; 3]);

fn fit(pairs: &[Pair], c: usize) -> Result<(f64, f64)> {
    let (mut a, mut b) = (1., 0.);
    // Iteratively reweight large residuals so wardrobe changes and movement
    // don't bias an otherwise consistent exposure or white balance shift.
    for _ in 0..12 {
        let (mut w, mut x, mut y, mut xy, mut xx) = (0., 0., 0., 0., 0.);
        for (u, v) in pairs {
            let (u, v) = (f64::from(u[c]), f64::from(v[c]));
            let z = 4. / (v - a * u - b).abs().max(4.);
            w += z;
            x += z * u;
            y += z * v;
            xy += z * u * v;
            xx += z * u * u;
        }
        let var = xx - x * x / w;
        if var < 625. * w {
            return Err(MediaError::Config("Not enough tonal range to estimate the grade".into()));
        }
        a = (xy - x * y / w) / var;
        b = (y - a * x) / w;
    }
    if !(0.75..=1.25).contains(&a) || b.abs() > 40. {
        return Err(MediaError::Config("Color change exceeds a reliable match".into()));
    }
    Ok((a, b))
}

fn measure(
    video: &Path,
    reference: &Path,
    out: &Shot,
    src: &Shot,
    masked: bool,
    cancel: &AtomicBool,
) -> Result<Measurement> {
    // Two distinct decoded frames per interval. The second never enters the fit.
    let count = 15.min(out.frames as usize / 4);
    let long = out.width.max(out.height);
    let w = (out.width * 504 / long) as usize;
    let h = (out.height * 504 / long) as usize;
    if w < 96 || h < 96 {
        return Err(MediaError::Geometry("Unsupported aspect ratio".into()));
    }
    let a = samples(video, out, w, h, count, cancel)?;
    let b = samples(reference, src, w, h, count, cancel)?;
    let mut train = vec![];
    let mut check = vec![];
    let mut corr = 1f64;
    let stride = w * h * 3;
    for (frame, (u, v)) in a.chunks_exact(stride).zip(b.chunks_exact(stride)).enumerate() {
        // Reject shifted or unrelated plates independently of the fit's inliers.
        let (mut p, mut x, mut y, mut xx, mut yy, mut xy) = (0., 0., 0., 0., 0., 0.);
        for row in (6..h - 6).step_by(4) {
            for col in (6..w - 6).step_by(4) {
                let i = 3 * (w * row + col);
                let luma = |rgb: &[u8]| {
                    0.2126 * f64::from(rgb[i]) + 0.7152 * f64::from(rgb[i + 1]) + 0.0722 * f64::from(rgb[i + 2])
                };
                let (s, t) = (luma(u), luma(v));
                p += 1.;
                x += s;
                y += t;
                xx += s * s;
                yy += t * t;
                xy += s * t;
                if frame % 2 == 0 && (col < w / 10 || col >= w - w / 10) {
                    continue;
                }
                let stable = |buf: &[u8]| {
                    (0..3).all(|c| {
                        let k = i + c;
                        (8..=247).contains(&buf[k])
                            && [k - 6, k + 6, k - 6 * w, k + 6 * w]
                                .iter()
                                .all(|&j| buf[j].abs_diff(buf[k]) <= 18)
                    })
                };
                if stable(u) && stable(v) && (0..3).all(|c| u[i + c].abs_diff(v[i + c]) <= 48) {
                    let pair = ([u[i], u[i + 1], u[i + 2]], [v[i], v[i + 1], v[i + 2]]);
                    if frame % 2 == 0 {
                        train.push(pair);
                    } else {
                        check.push(pair);
                    }
                }
            }
        }
        let denom = ((xx - x * x / p) * (yy - y * y / p)).sqrt();
        if denom <= 0. || !denom.is_finite() {
            return Err(MediaError::Config("Cannot align a flat frame".into()));
        }
        corr = corr.min((xy - x * y / p) / denom);
    }
    // Conservative screening for a single aligned shot. Keep the user’s edit unchanged on failure.
    if corr < 0.70 {
        return Err(MediaError::Config(format!("Shot layout differs from reference ({corr:.3})")));
    }
    if train.len() < 2500 || check.len() < 2500 {
        return Err(MediaError::Config("Too few matching background samples".into()));
    }
    let (mut gain, mut offset) = ([0.; 3], [0.; 3]);
    for c in 0..3 {
        (gain[c], offset[c]) = fit(&train, c)?;
    }
    let (mut before, mut after) = (0., 0.);
    for (u, v) in &check {
        for c in 0..3 {
            let (u, v) = (f64::from(u[c]), f64::from(v[c]));
            before += (u - v).abs();
            after += ((u * gain[c] + offset[c]).clamp(0., 255.) - v).abs();
        }
    }
    if after >= 0.9 * before || before - after < (3 * check.len()) as f64 {
        return Err(MediaError::Config("No reliable improvement on independent frames".into()));
    }
    let n = (3 * check.len()) as f64;
    Ok(Measurement {
        gain,
        offset,
        stable_samples: train.len(),
        validation_mae_before: before / n,
        validation_mae_after: after / n,
        min_layout_correlation: corr,
        reference_center_fit: out.width * src.height != out.height * src.width,
        masked,
    })
}

/// Estimate the grade on the common background and apply it once to the edit.
/// A white mask selects corrected pixels. It never selects original plate pixels.
pub fn apply(
    video: &Path,
    reference: &Path,
    mask: Option<&Path>,
    work_dir: &Path,
    cancel: &AtomicBool,
    mut phase: impl FnMut(&str),
) -> Result<MatchedVideo> {
    phase("Checking video alignment");
    let out = probe(video, false, cancel)?;
    let src = probe(reference, false, cancel)?;
    out.aligned(&src, false)?;
    let matte = mask.map(|file| probe(file, true, cancel)).transpose()?;
    if let Some(matte) = &matte {
        out.aligned(matte, true)?;
    }
    phase("Estimating color from corresponding frames");
    let measurement = measure(video, reference, &out, &src, mask.is_some(), cancel)?;
    phase("Applying color match");
    let temp = TempDirGuard::create_private(work_dir, "color")?;
    let output = temp.path().join("matched.mp4");
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-n",
        "-filter_complex_threads",
        "2",
        "-progress",
        "pipe:1",
    ]);
    input(&mut cmd, video)?;
    let to_rgb = format!("scale=in_color_matrix=bt709:in_range={}:out_range=pc,format=gbrp", out.range);
    let curves = ["r", "g", "b"]
        .iter()
        .enumerate()
        .map(|(c, name)| {
            format!("{name}='clip(val*{:.9}+({:.9})+0.5,0,255)'", measurement.gain[c], measurement.offset[c])
        })
        .collect::<Vec<_>>()
        .join(":");
    let transform = if let (Some(mask), Some(matte)) = (mask, matte) {
        input(&mut cmd, mask)?;
        format!(
            "[0:v]{to_rgb},split[raw][in];[in]lutrgb={curves}[graded];[1:v]scale={}:{}:in_range={}:out_range=pc,format=gray,format=gbrp[m];[raw][graded][m]maskedmerge",
            out.width, out.height, matte.range
        )
    } else {
        format!("[0:v]{to_rgb},lutrgb={curves}")
    };
    let graph = format!(
        "{transform},scale=in_range=pc:out_range={}:out_color_matrix=bt709,format=yuv420p[v]",
        out.range
    );
    cmd.args([
        "-filter_complex",
        &graph,
        "-map",
        "[v]",
        "-map",
        "0:a?",
        "-c:a",
        "copy",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "13",
        "-threads",
        "2",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_range",
        out.range,
        "-movflags",
        "+faststart",
        "-fs",
        &MAX_BYTES.to_string(),
    ])
    .args(ffmpeg_passthrough_args())
    .arg(ffmpeg_file_arg(&output)?);
    run_ffmpeg_stdout_bounded_cancellable(cmd, 4 << 20, Some(cancel), "encode color matched video")?;
    if fs::metadata(&output)?.len() > MAX_BYTES || probe(&output, false, cancel)? != out {
        return Err(MediaError::Codec(
            "Output too large or video geometry, color range, timing or audio changed".into(),
        ));
    }
    Ok(MatchedVideo {
        mp4: fs::read(output)?,
        width: out.width,
        height: out.height,
        fps: out.fps,
        frames: out.frames,
        has_audio: !out.audio_pts.is_empty(),
        measurement,
    })
}
