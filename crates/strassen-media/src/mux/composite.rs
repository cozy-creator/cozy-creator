//! Composite a selected region of two aligned exports. All offsets are on the
//! original presentation clock. There is no model-side padding or rate conversion.
use super::{
    Mp4StreamWriter, Mp4StreamWriterConfig, TempDirGuard, VideoColorRange, ffmpeg_file_arg,
    ffmpeg_input_args_capped, ffmpeg_passthrough_args, reject_if_symlink,
    run_ffmpeg_stdout_bounded_cancellable, spawn_stderr_drain,
};
use crate::{MediaError, Result, blend_outpaint_mask_rgb8};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{self, Read},
    path::Path,
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    thread::JoinHandle,
};

// Cap the decoders before ffprobe touches frame data. Output uses 4:2:0.
const MAX_SIDE: u32 = 4096;
fn input(path: &Path) -> Result<Vec<std::ffi::OsString>> {
    ffmpeg_input_args_capped(path, false, true, u64::from(MAX_SIDE).pow(2))
}

/// An optional fade on each side of a half-open selection. No fade spills outside it.
#[derive(Clone, Copy)]
pub struct Selection {
    pub start: usize,
    pub end: Option<usize>,
    pub fade: usize,
}

#[derive(Serialize)]
pub struct Summary {
    pub frames: usize,
    pub start_frame: usize,
    pub end_frame: usize,
    pub fade_frames: usize,
    pub selected_pixels: u64,
    pub preview: bool,
    pub audio_copied: bool,
}

#[derive(Deserialize)]
struct Probe {
    format: Format,
    streams: Vec<Stream>,
    frames: Vec<Frame>,
}
#[derive(Deserialize)]
struct Format {
    format_name: String,
    #[serde(default)]
    tags: std::collections::BTreeMap<String, String>,
}
#[derive(Deserialize)]
struct Stream {
    codec_name: String,
    codec_type: String,
    width: Option<u32>,
    height: Option<u32>,
    sample_aspect_ratio: Option<String>,
    color_range: Option<String>,
    color_space: Option<String>,
    color_transfer: Option<String>,
    color_primaries: Option<String>,
    avg_frame_rate: Option<String>,
    pix_fmt: Option<String>,
    #[serde(default)]
    side_data_list: Vec<SideData>,
}
#[derive(Deserialize)]
struct SideData {
    side_data_type: String,
}
#[derive(Deserialize)]
struct Frame {
    media_type: String,
    width: Option<u32>,
    height: Option<u32>,
    best_effort_timestamp_time: Option<String>,
}

struct Shot {
    width: u32,
    height: u32,
    frames: usize,
    rate: (u32, u32),
    range: VideoColorRange,
    audio_pts: Vec<String>,
    still: bool,
}

impl Shot {
    fn check_alignment(&self, input: &Self, what: &str) -> Result<()> {
        if self.width != input.width || self.height != input.height {
            return Err(MediaError::Geometry(format!(
                "{what} dimensions must match the source"
            )));
        }
        if !input.still {
            let ((n, d), (m, e)) = (self.rate, input.rate);
            if input.frames != self.frames
                || u64::from(n) * u64::from(e) != u64::from(m) * u64::from(d)
            {
                return Err(MediaError::Geometry(format!(
                    "{what} frame count and rate must match the source"
                )));
            }
        }
        Ok(())
    }
}

// Reopening an input for remux must not silently mix source revisions.
fn stamp(path: &Path) -> Result<(platform::durable::FileId, std::time::SystemTime)> {
    reject_if_symlink(path)?;
    Ok((
        platform::durable::FileId::at(path).map_err(io::Error::from)?,
        platform::durable::changed(path).map_err(io::Error::from)?,
    ))
}

/// Check actual frame timestamps. An average of 24 fps does not rule out a
/// shifted or variable-rate timeline. FFV1 in Matroska rounds to milliseconds.
fn probe(path: &Path, mask: bool, cancel: &AtomicBool) -> Result<Shot> {
    reject_if_symlink(path)?;
    if !fs::metadata(path)?.is_file() {
        return Err(MediaError::Config("expected an exported media file".into()));
    }
    let mut cmd = Command::new("ffprobe");
    const FIELDS: &str = concat!(
        "format=format_name:format_tags=major_brand:",
        "stream=codec_type,codec_name,width,height,pix_fmt,color_space,color_transfer,",
        "color_range,color_primaries,sample_aspect_ratio,avg_frame_rate:stream_side_data=side_data_type:",
        "frame=media_type,width,height,best_effort_timestamp_time"
    );
    cmd.args([
        "-v",
        "error",
        "-threads",
        "1",
        "-of",
        "json",
        "-show_entries",
        FIELDS,
    ])
    .args(input(path)?);
    let bytes = run_ffmpeg_stdout_bounded_cancellable(
        cmd,
        4 * 1024 * 1024,
        Some(cancel),
        "video timeline probe",
    )?;
    let mut info: Probe = serde_json::from_slice(&bytes)?;
    // An empty matte copies the source byte for byte. Never publish an MKV
    // or QuickTime movie under a new MP4 filename just because it uses H.264.
    if !mask
        && (!info.format.format_name.split(',').any(|name| name == "mp4")
            || info
                .format
                .tags
                .get("major_brand")
                .is_some_and(|b| b.trim() == "qt"))
    {
        return Err(MediaError::Config("use MP4 video exports".into()));
    }
    let mut tracks = info.streams.iter().filter(|s| s.codec_type == "video");
    let video = tracks
        .next()
        .ok_or_else(|| MediaError::Config("missing video stream".into()))?;
    let audio = !mask
        && info
            .streams
            .iter()
            .any(|s| s.codec_type == "audio" && s.codec_name == "aac");
    if tracks.next().is_some() || info.streams.len() != 1 + usize::from(audio) {
        return Err(MediaError::Config(
            "expected one picture stream and at most one AAC soundtrack".into(),
        ));
    }
    let (width, height) = (
        video.width.unwrap_or_default(),
        video.height.unwrap_or_default(),
    );
    if width == 0
        || height == 0
        || width % 2 != 0
        || height % 2 != 0
        || width > MAX_SIDE
        || height > MAX_SIDE
        || video
            .sample_aspect_ratio
            .as_deref()
            .is_some_and(|r| r != "1:1")
        // A vertical flip can have zero rotation. Reject the transform itself.
        || video
            .side_data_list
            .iter()
            .any(|s| s.side_data_type == "Display Matrix")
    {
        return Err(MediaError::Geometry(
            "use upright, square-pixel media with even dimensions up to 4096 per axis".into(),
        ));
    }
    let audio_pts = info
        .frames
        .iter()
        .filter(|f| f.media_type == "audio")
        .map(|f| {
            f.best_effort_timestamp_time
                .clone()
                .ok_or_else(|| MediaError::Config("audio timestamp missing".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    if audio && audio_pts.is_empty() {
        return Err(MediaError::Config("empty audio stream".into()));
    }
    info.frames.retain(|f| f.media_type == "video");
    let frames = info.frames.len();
    let still = mask && video.codec_name == "png" && frames == 1;
    if mask {
        if video.pix_fmt.as_deref() != Some("gray") || !(still || video.codec_name == "ffv1") {
            return Err(MediaError::Config(
                "mask must be a single 8-bit gray PNG or an aligned 8-bit gray FFV1 video".into(),
            ));
        }
    } else if video.codec_name != "h264"
        || !matches!(video.pix_fmt.as_deref(), Some("yuv420p" | "yuvj420p"))
        || video
            .color_primaries
            .as_deref()
            .is_some_and(|s| s != "bt709")
        || video.color_space.as_deref().is_some_and(|s| s != "bt709")
        || video
            .color_transfer
            .as_deref()
            .is_some_and(|s| s != "bt709")
    {
        return Err(MediaError::Config("use SDR BT.709 H.264 exports".into()));
    }
    let range = if video.color_range.as_deref() == Some("pc") {
        VideoColorRange::Full
    } else {
        VideoColorRange::Limited
    };
    let rate = if still {
        (1, 1)
    } else {
        video
            .avg_frame_rate
            .as_deref()
            .and_then(|s| s.split_once('/'))
            .and_then(|(n, d)| Some((n.parse::<u32>().ok()?, d.parse::<u32>().ok()?)))
            .filter(|&(n, d)| n > 0 && d > 0 && frames > 0)
            .ok_or_else(|| MediaError::Config("missing frames or frame rate".into()))?
    };
    for (i, frame) in info.frames.iter().enumerate() {
        let time = i as f64 * f64::from(rate.1) / f64::from(rate.0);
        if (frame.width, frame.height) != (Some(width), Some(height))
            || !still
                && !frame
                    .best_effort_timestamp_time
                    .as_deref()
                    .and_then(|t| t.parse::<f64>().ok())
                    .is_some_and(|t| (t - time).abs() <= 0.000501)
        {
            return Err(MediaError::Geometry(format!(
                "{} must have a fixed size and zero-based constant frame timing (frame {i})",
                path.display()
            )));
        }
    }
    Ok(Shot {
        width,
        height,
        frames,
        rate,
        range,
        audio_pts,
        still,
    })
}

/// A single bounded frame stream. Reap every child even on cancellation,
/// a truncated take, an invalid mask or a broken output pipe.
struct Decoder {
    child: Child,
    stderr: Option<JoinHandle<Vec<u8>>>,
    frame: Vec<u8>,
}

impl Decoder {
    fn start(path: &Path, pixels: usize, gray: bool) -> Result<Self> {
        let mut child = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-loglevel",
                "error",
                "-xerror",
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-noautorotate",
            ])
            .args(input(path)?)
            .args([
                "-map",
                "0:v:0",
                "-an",
                "-threads",
                "1",
                "-pix_fmt",
                if gray { "gray" } else { "rgb24" },
            ])
            .args(ffmpeg_passthrough_args())
            .args(["-f", "rawvideo", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stderr = child.stderr.take().map(spawn_stderr_drain);
        Ok(Self {
            child,
            stderr,
            frame: vec![0; pixels * if gray { 1 } else { 3 }],
        })
    }
    fn read(&mut self) -> Result<()> {
        self.child
            .stdout
            .as_mut()
            .expect("piped video")
            .read_exact(&mut self.frame)
            .map_err(|e| MediaError::Codec(format!("incomplete frame while decoding: {e}")))
    }
    fn finish(mut self) -> Result<()> {
        if self
            .child
            .stdout
            .as_mut()
            .expect("piped video")
            .read(&mut [0])?
            != 0
        {
            return Err(MediaError::Codec("unexpected trailing frames".into()));
        }
        let status = self.child.wait()?;
        let tail = self
            .stderr
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            return Err(MediaError::Codec(format!(
                "decode failed: {}",
                String::from_utf8_lossy(&tail)
            )));
        }
        Ok(())
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if let Some(h) = self.stderr.take() {
            let _ = self.child.kill();
            let _ = self.child.wait();
            let _ = h.join();
        }
    }
}

fn cancelled(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        Err(MediaError::Runtime("composite cancelled".into()))
    } else {
        Ok(())
    }
}

/// Render a new local file. The source is authoritative for dimensions, timing
/// and audio. Omitting the replacement previews the actual selection in pink.
pub fn apply(
    source: &Path,
    take: Option<&Path>,
    mask: &Path,
    output: &Path,
    selection: Selection,
    cancel: &AtomicBool,
) -> Result<Summary> {
    if output
        .extension()
        .is_none_or(|e| !e.eq_ignore_ascii_case("mp4"))
    {
        return Err(MediaError::Config("output must be a new .mp4 file".into()));
    }
    if fs::symlink_metadata(output).is_ok() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, "output already exists").into());
    }
    let pinned = [Some(source), take, Some(mask)]
        .into_iter()
        .flatten()
        .map(|p| stamp(p).map(|id| (p, id)))
        .collect::<Result<Vec<_>>>()?;
    let shot = probe(source, false, cancel)?;
    let Selection { start, end, fade } = selection;
    let end = end.unwrap_or(shot.frames);
    if end > shot.frames || start >= end || fade > (end - start) / 2 {
        return Err(MediaError::Config(format!(
            "invalid selection [{start},{end}) or fade {fade} for {} frames",
            shot.frames
        )));
    }
    let matte = probe(mask, true, cancel)?;
    shot.check_alignment(&matte, "mask")?;
    if let Some(path) = take {
        shot.check_alignment(&probe(path, false, cancel)?, "replacement")?
    }
    cancelled(cancel)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let tmp = TempDirGuard::create_private(parent, "composite")?;
    let silent = tmp.path().join("picture.mp4");
    let config = Mp4StreamWriterConfig::new(silent.clone(), shot.width, shot.height)
        .with_fps_rational(shot.rate.0, shot.rate.1)
        .with_color_range(shot.range)
        .with_crf(16)
        .with_preset("veryfast")
        .with_silent();
    let mut writer = Mp4StreamWriter::start(config)?;
    let pixels = (shot.width as usize) * (shot.height as usize);
    let mut original = Decoder::start(source, pixels, false)?;
    let mut generated = take.map(|p| Decoder::start(p, pixels, false)).transpose()?;
    let mut opacity = Decoder::start(mask, pixels, true)?;
    let mut alpha = vec![0u8; pixels];
    let mut selected_pixels = 0;
    for f in 0..shot.frames {
        cancelled(cancel)?;
        original.read()?;
        if let Some(ref mut r) = generated {
            r.read()?
        }
        if f == 0 || !matte.still {
            opacity.read()?
        }
        if !(start..end).contains(&f) {
            writer.push_rgb8_chunk(&original.frame, 1)?;
            continue;
        }
        let gain = (f - start + 1).min(end - f).min(fade + 1);
        for (dst, &m) in alpha.iter_mut().zip(&opacity.frame) {
            *dst = ((usize::from(m) * gain + fade.div_ceil(2)) / (fade + 1)) as u8;
            selected_pixels += u64::from(*dst > 0);
        }
        let result = if let Some(ref retake) = generated {
            blend_outpaint_mask_rgb8(&original.frame, &retake.frame, &alpha)?
        } else {
            let mut overlay = original.frame.clone();
            for (p, &m) in overlay.chunks_exact_mut(3).zip(&alpha) {
                for (channel, tint) in p.iter_mut().zip([255u32, 0, 150]) {
                    *channel =
                        ((u32::from(*channel) * (510 - u32::from(m)) + tint * u32::from(m) + 255)
                            / 510) as u8;
                }
            }
            overlay
        };
        writer.push_rgb8_chunk_owned(result, 1)?;
    }
    original.finish()?;
    if let Some(r) = generated {
        r.finish()?
    }
    opacity.finish()?;
    writer.finish()?;
    cancelled(cancel)?;
    let final_path = tmp.path().join("result.mp4");
    if selected_pixels == 0 {
        fs::copy(source, &final_path)?;
    } else if !shot.audio_pts.is_empty() {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-nostdin", "-loglevel", "error", "-n"])
            .args(input(&silent)?)
            .args(input(source)?)
            .args([
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
            ])
            .arg(ffmpeg_file_arg(&final_path)?);
        run_ffmpeg_stdout_bounded_cancellable(cmd, 0, Some(cancel), "copy source audio")?;
    } else {
        fs::rename(&silent, &final_path)?;
    }
    let actual = probe(&final_path, false, cancel)?;
    shot.check_alignment(&actual, "output")?;
    if shot.audio_pts != actual.audio_pts {
        return Err(MediaError::Codec("source audio timeline changed".into()));
    }
    for (path, before) in pinned {
        if stamp(path)? != before {
            return Err(MediaError::Config(format!(
                "{} changed during composition",
                path.display()
            )));
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&final_path, fs::Permissions::from_mode(0o600))?;
    }
    cancelled(cancel)?;
    // Publish only after successful finalization. A competing writer wins
    // without any truncation or replacement of its output.
    fs::hard_link(&final_path, output)?;
    Ok(Summary {
        frames: shot.frames,
        start_frame: start,
        end_frame: end,
        fade_frames: fade,
        selected_pixels,
        preview: take.is_none(),
        audio_copied: !shot.audio_pts.is_empty(),
    })
}
