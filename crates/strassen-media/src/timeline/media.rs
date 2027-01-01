//! Multi-track frame-accurate assembly, lossless edit plate materialization,
//! time-aligned audio slicing, and exact single-frame PNG extraction (`cl-1845` §2.4 & §4.2).
//!
//! All paths are caller-owned immutable snapshots (no shared temp dirs).
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::{
    AssemblyPlan, AudioLane, AudioPiece, AudioPieceSource, Rate, VideoPieceSource,
};
use crate::mux::{SOUND_AHEAD_S, ffmpeg_file_arg, key_frame_args, reject_if_symlink, run_ffmpeg_checked};
use crate::resize::{CropRegion, RoundingMode, crop_rgb_u8, resize_bilinear_rgb8};
use crate::{
    MediaError, Mp4Probe, Mp4Reader, Rational, Result, encode_png_rgb, ffmpeg_input_args,
    ffmpeg_passthrough_args,
};

/// 3 ms micro-ramp at 48 kHz (`144` samples) across non-contiguous hard-cut audio splices.
const SPLICE_RAMP_MS: f64 = 0.003;

/// Normalized `0..=1000` crop box applied at native resolution before `watch_shot` downscaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WatchFrameCrop {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl WatchFrameCrop {
    /// Validate `0..=1000` coordinates with minimum 50×50 box size staying strictly inside `0..=1000`.
    pub fn validate(self) -> std::result::Result<(), String> {
        if self.x > 1000 || self.y > 1000 {
            return Err("Crop x/y must be in 0..=1000.".into());
        }
        if !(50..=1000).contains(&self.width) || !(50..=1000).contains(&self.height) {
            return Err("Crop width/height must be in 50..=1000.".into());
        }
        if self.x.saturating_add(self.width) > 1000 || self.y.saturating_add(self.height) > 1000 {
            return Err("Crop box (x + width, y + height) must stay within 0..=1000.".into());
        }
        Ok(())
    }

    /// Resolve to pixel `(x, y, width, height)` inside an image of `img_w x img_h`.
    pub fn to_pixels(self, img_w: usize, img_h: usize) -> (usize, usize, usize, usize) {
        let px = ((self.x as u64 * img_w as u64) / 1000) as usize;
        let py = ((self.y as u64 * img_h as u64) / 1000) as usize;
        let pw = (((self.width as u64 * img_w as u64) + 500) / 1000).max(1) as usize;
        let ph = (((self.height as u64 * img_h as u64) + 500) / 1000).max(1) as usize;
        let x = px.min(img_w.saturating_sub(1));
        let y = py.min(img_h.saturating_sub(1));
        let w = pw.min(img_w.saturating_sub(x)).max(1);
        let h = ph.min(img_h.saturating_sub(y)).max(1);
        (x, y, w, h)
    }
}

/// Deterministic CPU audio diagnostics returned alongside `watch_shot` frames (`cl-1848`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioDiagnostics {
    pub has_audio: bool,
    pub audio_duration_s: f64,
    pub av_duration_delta_ms: i64,
    pub rms_db_per_s: Vec<f64>,
    pub silence_spans_s: Vec<[f64; 2]>,
    pub clipping_samples: u64,
    pub speech_energy_spans_s: Vec<[f64; 2]>,
}

/// Compute `AudioDiagnostics` purely from planar stereo PCM slices (`left`, `right`) at `sample_rate`.
pub fn compute_audio_diagnostics_from_pcm(
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
    video_duration_s: f64,
) -> AudioDiagnostics {
    let n = left.len().min(right.len());
    if n == 0 || sample_rate == 0 {
        return AudioDiagnostics {
            has_audio: false,
            audio_duration_s: 0.0,
            av_duration_delta_ms: -(video_duration_s.max(0.0) * 1000.0).round() as i64,
            rms_db_per_s: Vec::new(),
            silence_spans_s: if video_duration_s > 0.0 {
                vec![[0.0, (video_duration_s * 100.0).round() / 100.0]]
            } else {
                Vec::new()
            },
            clipping_samples: 0,
            speech_energy_spans_s: Vec::new(),
        };
    }

    let sr = sample_rate as usize;
    let audio_duration_s = n as f64 / f64::from(sample_rate);
    let av_duration_delta_ms = ((audio_duration_s - video_duration_s) * 1000.0).round() as i64;
    let mut clipping_samples = 0u64;
    for i in 0..n {
        if left[i].abs() >= 0.999 || right[i].abs() >= 0.999 {
            clipping_samples += 1;
        }
    }

    let sec_buckets = n.div_ceil(sr);
    let mut rms_db_per_s = Vec::with_capacity(sec_buckets);
    for b in 0..sec_buckets {
        let start = b * sr;
        let end = (start + sr).min(n);
        let mut sum_sq = 0.0f64;
        for i in start..end {
            let mono = 0.5 * (f64::from(left[i]) + f64::from(right[i]));
            sum_sq += mono * mono;
        }
        let rms = (sum_sq / (end - start).max(1) as f64).sqrt();
        let db = if rms <= 1e-5 {
            -96.0
        } else {
            (20.0 * rms.log10()).clamp(-96.0, 0.0)
        };
        rms_db_per_s.push((db * 10.0).round() / 10.0);
    }

    let win = (sr / 5).max(1);
    let win_s = win as f64 / f64::from(sample_rate);
    let mut silence_spans_s: Vec<[f64; 2]> = Vec::new();
    let mut speech_energy_spans_s: Vec<[f64; 2]> = Vec::new();
    let mut cur_silence: Option<f64> = None;
    let mut cur_speech: Option<f64> = None;

    let round2 = |v: f64| (v * 100.0).round() / 100.0;
    let num_windows = n.div_ceil(win);
    for w in 0..num_windows {
        let start = w * win;
        let end = (start + win).min(n);
        let t0 = w as f64 * win_s;
        let t1 = (end as f64 / f64::from(sample_rate)).min(audio_duration_s);
        let mut sum_sq = 0.0f64;
        for i in start..end {
            let mono = 0.5 * (f64::from(left[i]) + f64::from(right[i]));
            sum_sq += mono * mono;
        }
        let rms = (sum_sq / (end - start).max(1) as f64).sqrt();
        let db = if rms <= 1e-5 { -96.0 } else { 20.0 * rms.log10() };
        let is_silent = db < -45.0;
        let is_speech = db >= -32.0;

        match (cur_silence, is_silent) {
            (None, true) => cur_silence = Some(t0),
            (Some(s), false) => {
                silence_spans_s.push([round2(s), round2(t0)]);
                cur_silence = None;
            }
            _ => {}
        }
        match (cur_speech, is_speech) {
            (None, true) => cur_speech = Some(t0),
            (Some(s), false) => {
                speech_energy_spans_s.push([round2(s), round2(t0)]);
                cur_speech = None;
            }
            _ => {}
        }
        if w + 1 == num_windows {
            if let Some(s) = cur_silence.take() {
                silence_spans_s.push([round2(s), round2(t1)]);
            }
            if let Some(s) = cur_speech.take() {
                speech_energy_spans_s.push([round2(s), round2(t1)]);
            }
        }
    }

    AudioDiagnostics {
        has_audio: true,
        audio_duration_s: (audio_duration_s * 1000.0).round() / 1000.0,
        av_duration_delta_ms,
        rms_db_per_s,
        silence_spans_s,
        clipping_samples,
        speech_energy_spans_s,
    }
}

/// Extract exact 0-based `frame_idx` from `video_path` as an in-memory PNG via
/// `Mp4Reader::read_video_frames_at` (~5 ms CPU, respects color_space & non-square SAR).
pub fn extract_single_frame_png(video_path: &Path, frame_idx: usize) -> Result<Vec<u8>> {
    if !video_path.is_file() {
        return Err(MediaError::Config(format!(
            "No local video at {}",
            video_path.display()
        )));
    }
    let frames = BTreeSet::from([frame_idx]);
    let decoded = Mp4Reader::read_video_frames_at(video_path, &frames)?;
    if decoded.frame_count != 1 {
        return Err(MediaError::Geometry(format!(
            "Frame {frame_idx} could not be extracted from {} (decoded {} frame(s)).",
            video_path.display(),
            decoded.frame_count
        )));
    }
    encode_png_rgb(&decoded.data, decoded.width, decoded.height)
}

/// An RGB picture as PNG, its long edge at most `max_long_edge`.
fn png_within(mut rgb: Vec<u8>, mut w: usize, mut h: usize, max_long_edge: u32) -> Result<Vec<u8>> {
    let (long_edge, edge_cap) = (w.max(h), max_long_edge.max(64) as usize);
    if long_edge > edge_cap {
        let scale = edge_cap as f64 / long_edge as f64;
        let dst_w = ((w as f64 * scale).round() as usize).max(2);
        let dst_h = ((h as f64 * scale).round() as usize).max(2);
        rgb = resize_bilinear_rgb8(&rgb, w, h, dst_w, dst_h, RoundingMode::TiesToEven)?;
        (w, h) = (dst_w, dst_h);
    }
    encode_png_rgb(&rgb, w as u32, h as u32)
}

/// Picture file `path` as `extract_watch_frames_png` gives a film's frames, what's transparent on white.
pub fn watch_picture_png(path: &Path, max_long_edge: u32) -> Result<Vec<u8>> {
    let (w, h, rgb) = crate::image::decode_image_file_rgb(path)?;
    png_within(rgb, w as usize, h as usize, max_long_edge)
}

/// Extract sampled inspection frames for `watch_shot` (`cl-1848`):
/// decodes requested timestamps in one CPU pass via `Mp4Reader::read_video_frames_at`,
/// applies optional normalized `0..=1000` `crop` at native resolution first, downscales
/// to `max_long_edge` px (e.g. 768 px), and encodes each frame as PNG.
pub fn extract_watch_frames_png(
    video_path: &Path,
    timestamps_s: &[f64],
    max_long_edge: u32,
    crop: Option<WatchFrameCrop>,
) -> Result<Vec<(f64, Vec<u8>)>> {
    if !video_path.is_file() {
        return Err(MediaError::Config(format!(
            "No local video at {}",
            video_path.display()
        )));
    }
    if timestamps_s.is_empty() {
        return Err(MediaError::Config(
            "watch_shot requires at least one timestamp.".into(),
        ));
    }
    if let Some(c) = crop {
        c.validate().map_err(MediaError::Config)?;
    }
    let times = Mp4Reader::video_frame_times(video_path)?;
    if times.is_empty() {
        return Err(MediaError::Geometry(format!(
            "Video {} has no decodable frames.",
            video_path.display()
        )));
    }
    let mut index_set = BTreeSet::new();
    for &t in timestamps_s {
        if !t.is_finite() || t < 0.0 {
            return Err(MediaError::Config(format!(
                "Invalid watch timestamp {t}s."
            )));
        }
        let pos = times.partition_point(|&pt| pt <= t);
        let idx = if pos == 0 {
            0
        } else if pos >= times.len() {
            times.len() - 1
        } else if (times[pos] - t).abs() < (t - times[pos - 1]).abs() {
            pos
        } else {
            pos - 1
        };
        index_set.insert(idx);
    }
    let ordered_indices: Vec<usize> = index_set.iter().copied().collect();
    let decoded = Mp4Reader::read_video_frames_at(video_path, &index_set)?;
    if decoded.frame_count != ordered_indices.len() {
        return Err(MediaError::Geometry(format!(
            "Expected {} watch frames from {}, decoded {}.",
            ordered_indices.len(),
            video_path.display(),
            decoded.frame_count
        )));
    }
    let mut out = Vec::with_capacity(decoded.frame_count);
    for (slot, &frame_idx) in ordered_indices.iter().enumerate() {
        let mut rgb = decoded
            .frame(slot)
            .ok_or_else(|| MediaError::Geometry(format!("Missing decoded frame slot {slot}.")))?
            .to_vec();
        let mut w = decoded.width as usize;
        let mut h = decoded.height as usize;
        if let Some(c) = crop {
            let (cx, cy, cw, ch) = c.to_pixels(w, h);
            rgb = crop_rgb_u8(
                &rgb,
                w,
                h,
                CropRegion {
                    x: cx,
                    y: cy,
                    width: cw,
                    height: ch,
                },
            )?;
            w = cw;
            h = ch;
        }
        let png = png_within(rgb, w, h, max_long_edge)?;
        let actual_t = (times[frame_idx] * 1000.0).round() / 1000.0;
        out.push((actual_t, png));
    }
    Ok(out)
}

/// Pure-Rust CPU audio diagnostics for `watch_shot` (`cl-1848`): detects silent renders,
/// clipping samples, A/V duration drift, and active speech/sound spans.
pub fn analyze_audio_diagnostics(
    video_path: &Path,
    video_duration_s: f64,
) -> Result<AudioDiagnostics> {
    if !video_path.is_file() {
        return Err(MediaError::Config(format!(
            "No local video at {}",
            video_path.display()
        )));
    }
    let decoded = Mp4Reader::read_audio_stereo_f32(video_path, 16_000, None, None)?;
    Ok(compute_audio_diagnostics_from_pcm(
        &decoded.left,
        &decoded.right,
        decoded.sample_rate,
        video_duration_s,
    ))
}

/// Slice `[start_s, end_s)` from a time-aligned audio file into `output` (WAV PCM stereo 48 kHz)
/// for H3 `hear_source_audio` conditioning, optionally prepending `lead_silence_s` of silence so
/// the output WAV always starts at this shot's `t = 0`.
pub fn materialize_audio_slice(
    audio_path: &Path,
    start_s: f64,
    end_s: f64,
    lead_silence_s: f64,
    output: &Path,
) -> Result<()> {
    if !audio_path.is_file() {
        return Err(MediaError::Config(format!(
            "No local audio at {}",
            audio_path.display()
        )));
    }
    if !start_s.is_finite()
        || !end_s.is_finite()
        || !lead_silence_s.is_finite()
        || start_s < 0.0
        || end_s <= start_s
        || lead_silence_s < 0.0
    {
        return Err(MediaError::Config(format!(
            "Invalid audio slice range [{start_s}, {end_s}) with lead silence {lead_silence_s}s."
        )));
    }
    let dur = end_s - start_s;
    let lead_samples = (lead_silence_s * 48_000.0).round() as u64;
    let mut args: Vec<OsString> = ["-nostdin", "-v", "error", "-xerror", "-y"]
        .map(Into::into)
        .into();
    let ahead = start_s.min(SOUND_AHEAD_S);
    if start_s > ahead {
        args.extend(["-ss", &format!("{:.6}", start_s - ahead)].map(OsString::from));
    }
    args.extend(["-t", &format!("{:.6}", ahead + dur)].map(OsString::from));
    args.extend(ffmpeg_input_args(audio_path, false, true)?);
    let cut = format!("aresample=48000:first_pts=0,atrim=start={ahead:.6},asetpts=PTS-STARTPTS");
    if lead_samples > 0 {
        let filter = format!(
            "anullsrc=r=48000:cl=stereo,atrim=end_sample={lead_samples},asetpts=PTS-STARTPTS[lead];\
             [0:a:0]{cut},aformat=channel_layouts=stereo[src];\
             [lead][src]concat=n=2:v=0:a=1[out]"
        );
        args.extend(
            [
                "-vn",
                "-filter_complex",
                &filter,
                "-map",
                "[out]",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
            ]
            .map(OsString::from),
        );
    } else {
        args.extend(
            [
                "-vn",
                "-map",
                "0:a:0",
                "-af",
                &cut,
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
            ]
            .map(OsString::from),
        );
    }
    publish(output, |temp| {
        args.push(ffmpeg_file_arg(temp)?);
        run_ffmpeg_checked(&args.iter().map(OsString::as_os_str).collect::<Vec<&OsStr>>())
    })
}

/// Local rendered media file + frame offset for one concrete `Shot`.
#[derive(Debug, Clone)]
pub struct ShotMedia {
    pub path: PathBuf,
    /// Frame index inside `path` where this shot's editorial frame 0 begins
    /// (`0` for standalone/unjoined latent pickup; `out_frame` for joined video pickup).
    pub content_offset_frames: u32,
}

struct ProbedClip {
    path: PathBuf,
    meta: Mp4Probe,
    frames: u32,
    matches_clock: bool,
    audio_in_picture: bool,
}

impl ProbedClip {
    fn read(path: &Path, fps: Rate) -> Result<Self> {
        if !path.is_file() {
            return Err(MediaError::Config(format!(
                "No local video at {}",
                path.display()
            )));
        }
        let (meta, _, audio_in_picture) = Mp4Reader::probe_internal(path)?;
        let pts = Mp4Reader::video_frame_times(path)?;
        if pts.is_empty() || pts.len() > i32::MAX as usize {
            return Err(MediaError::Geometry("Invalid video frame count.".into()));
        }
        if !pts.windows(2).all(|t| t[0] < t[1]) {
            return Err(MediaError::Geometry(
                "Expected increasing video timestamps.".into(),
            ));
        }
        let frames = pts.len() as u32;
        let seconds = f64::from(fps.den) / f64::from(fps.num);
        let tick = f64::from(meta.time_base.0) / f64::from(meta.time_base.1.max(1));
        let tolerance = tick.min(seconds / 4.0) + 0.000_002;
        let matches_clock = meta.duration_secs.is_some_and(|duration| {
            pts.into_iter()
                .chain([duration])
                .enumerate()
                .all(|(n, time)| (time - n as f64 * seconds).abs() <= tolerance)
        });
        Ok(Self {
            path: path.to_owned(),
            meta,
            frames,
            matches_clock,
            audio_in_picture,
        })
    }

    fn check(&self, fps: Rate, end: u32) -> Result<()> {
        if end > self.frames {
            return Err(MediaError::Geometry(format!(
                "Requested through frame {end} (exclusive), but {} has only {} frames.",
                self.path.display(),
                self.frames
            )));
        }
        if !self.matches_clock {
            return Err(MediaError::Geometry(format!(
                "{} is not a constant {}/{} fps video. Conform it before editing.",
                self.path.display(),
                fps.num,
                fps.den
            )));
        }
        Ok(())
    }
}

pub struct Prepared {
    plan: AssemblyPlan,
    edit_sources: BTreeMap<String, ProbedClip>,
    audio_files: BTreeMap<String, PathBuf>,
    /// Zero when there are no edit sources; the first rendered shot fixes the canvas.
    pub width: u32,
    pub height: u32,
    pub warnings: Vec<String>,
}

impl AssemblyPlan {
    /// Validate and probe all resolved `edit_sources` (`edit_source_id -> PathBuf`) and
    /// `audio_files` (`audio_clip_id -> PathBuf`) before any paid model invocation or assembly.
    pub fn prepare(
        &self,
        edit_source_paths: &BTreeMap<String, PathBuf>,
        audio_clip_paths: &BTreeMap<String, PathBuf>,
    ) -> Result<Prepared> {
        let mut probed_sources = BTreeMap::new();
        for es in &self.edit_sources {
            let path = edit_source_paths.get(&es.id).ok_or_else(|| {
                MediaError::Config(format!("Missing resolved file for edit source `{}`.", es.id))
            })?;
            let clip = ProbedClip::read(path, self.fps)?;
            if es.end > clip.frames {
                return Err(MediaError::Geometry(format!(
                    "Edit source `{}` out {} exceeds the video's {} frames.",
                    es.id, es.end, clip.frames
                )));
            }
            probed_sources.insert(es.id.clone(), clip);
        }

        let mut audio_files = BTreeMap::new();
        for lane in &self.audio_lanes {
            for clip in &lane.clips {
                let path = audio_clip_paths.get(&clip.audio_clip_id).ok_or_else(|| {
                    MediaError::Config(format!(
                        "Missing resolved file for audio track clip `{}`.",
                        clip.audio_clip_id
                    ))
                })?;
                if !path.is_file() {
                    return Err(MediaError::Config(format!(
                        "No local audio file at {}.",
                        path.display()
                    )));
                }
                audio_files.insert(clip.audio_clip_id.clone(), path.clone());
            }
        }

        let (width, height) = self
            .edit_sources
            .first()
            .and_then(|es| probed_sources.get(&es.id))
            .map_or((0, 0), |s| (s.meta.width, s.meta.height));

        let mut run = Prepared {
            plan: self.clone(),
            edit_sources: probed_sources,
            audio_files,
            width,
            height,
            warnings: Vec::new(),
        };

        if run.original().is_none() {
            for es in &self.edit_sources {
                let clip = &run.edit_sources[&es.id];
                clip.check(self.fps, es.end)?;
                check_canvas(&clip.meta)?;
            }
            if !self.edit_sources.is_empty() && !self.required_shots.is_empty() {
                run.warnings.push(format!(
                    "Generated frames are fitted to the source canvas ({width} × {height})."
                ));
            }
        }
        if self.video_pieces.windows(2).any(|pair| {
            matches!(pair[0].source, VideoPieceSource::Shot { .. })
                && matches!(pair[1].source, VideoPieceSource::EditSource { .. })
        }) {
            run.warnings.push(
                "An edited or cutaway clip returns to original footage. Extend it if a replaced subject is still visible at the cut.".into(),
            );
        }

        Ok(run)
    }
}

fn check_canvas(meta: &Mp4Probe) -> Result<()> {
    if !meta.width.is_multiple_of(2)
        || !meta.height.is_multiple_of(2)
        || matches!(
            meta.color_transfer.as_deref(),
            Some("smpte2084" | "arib-std-b67")
        )
    {
        return Err(MediaError::Geometry(
            "Timeline encoding requires an even-sized SDR canvas.".into(),
        ));
    }
    Ok(())
}

fn color(meta: &Mp4Probe) -> (&str, &str) {
    let range = if meta.color_range.as_deref() == Some("pc") {
        "full"
    } else {
        "limited"
    };
    let matrix = match meta.color_space.as_deref() {
        Some("bt470bg" | "smpte170m") => "smpte170m",
        Some("bt2020nc" | "bt2020c") => "bt2020",
        Some(m @ ("bt709" | "smpte240m" | "fcc")) => m,
        _ => meta.untagged_colors(),
    };
    (range, matrix)
}

#[derive(Clone, Copy)]
struct VideoSlice<'a> {
    clip: &'a ProbedClip,
    start: u32,
    end: u32,
}

#[derive(Clone, Copy)]
struct AudioSlice<'a> {
    clip: Option<&'a ProbedClip>,
    start: u32,
    end: u32,
    gain_db: f64,
    fade_in: bool,
    fade_out: bool,
}

impl Prepared {
    /// Bypass both model and encoder when one untouched EditSource covers `[0, frames)`
    /// with no audio track lanes and no V2 mix.
    pub fn original(&self) -> Option<&Path> {
        if !self.plan.audio_lanes.is_empty() || !self.plan.v2_mix_audio.is_empty() {
            return None;
        }
        let [vp] = self.plan.video_pieces.as_slice() else {
            return None;
        };
        let VideoPieceSource::EditSource { edit_source_id } = &vp.source else {
            return None;
        };
        let clip = self.edit_sources.get(edit_source_id)?;
        let es = self
            .plan
            .edit_sources
            .iter()
            .find(|e| e.id == *edit_source_id)?;
        (es.retain_audio && vp.start == 0 && vp.end == clip.frames && self.plan.frames == clip.frames)
            .then_some(clip.path.as_path())
    }

    /// Materialize the exact lossless `[source_start, source_end)` plate MP4 for Edit shot `shot_id`.
    pub fn materialize_edit_plate(&self, shot_id: &str, output: &Path) -> Result<()> {
        let plate = self.plan.edit_plates.get(shot_id).ok_or_else(|| {
            MediaError::Config(format!("Shot `{shot_id}` is not an Edit shot."))
        })?;
        let clip = self.edit_sources.get(&plate.edit_source_id).ok_or_else(|| {
            MediaError::Config(format!("Missing edit source `{}`.", plate.edit_source_id))
        })?;
        let v = VideoSlice {
            clip,
            start: plate.source_start,
            end: plate.source_end,
        };
        let a = AudioSlice {
            clip: Some(clip),
            start: plate.source_start,
            end: plate.source_end,
            gain_db: 0.0,
            fade_in: false,
            fade_out: false,
        };
        encode_multi_track(
            &[v],
            &[a],
            &[],
            &[],
            &self.audio_files,
            &clip.meta,
            self.plan.fps,
            plate.source_end - plate.source_start,
            output,
            true,
        )
    }

    /// Assemble the final multi-track composite MP4 from rendered shot files (`shot_id -> ShotMedia`).
    pub fn assemble(&self, shots: &BTreeMap<String, ShotMedia>, output: &Path) -> Result<()> {
        self.assemble_with(shots, output, false)
    }

    /// Assemble the final multi-track composite MP4, optionally using lossless CRF 0 (for tests).
    pub fn assemble_with(
        &self,
        shots: &BTreeMap<String, ShotMedia>,
        output: &Path,
        lossless: bool,
    ) -> Result<()> {
        if let Some(original) = self.original() {
            return publish(output, |temp| {
                std::fs::copy(original, temp)?;
                Ok(())
            });
        }

        // Probe every referenced shot video once.
        let mut probed_shots: BTreeMap<String, (ProbedClip, u32)> = BTreeMap::new();
        for shot_id in &self.plan.required_shots {
            // Only shots referenced by video/audio pieces need files at assembly time.
            let referenced = self.plan.video_pieces.iter().any(|p| {
                matches!(&p.source, VideoPieceSource::Shot { shot_id: id } if id == shot_id)
            }) || self.plan.bed_audio.iter().chain(&self.plan.v2_mix_audio).any(|p| {
                matches!(&p.source, AudioPieceSource::Shot { shot_id: id } if id == shot_id)
            });
            if !referenced {
                continue;
            }
            let media = shots.get(shot_id).ok_or_else(|| {
                MediaError::Config(format!("Missing rendered video for shot `{shot_id}`."))
            })?;
            let clip = ProbedClip::read(&media.path, self.plan.fps)?;
            check_canvas(&clip.meta)?;
            probed_shots.insert(shot_id.clone(), (clip, media.content_offset_frames));
        }

        // Resolve video slices and choose canvas (first edit source, else first video piece).
        let mut video_slices = Vec::with_capacity(self.plan.video_pieces.len());
        for vp in &self.plan.video_pieces {
            let slice = match &vp.source {
                VideoPieceSource::EditSource { edit_source_id } => {
                    let clip = &self.edit_sources[edit_source_id];
                    clip.check(self.plan.fps, vp.end)?;
                    VideoSlice {
                        clip,
                        start: vp.start,
                        end: vp.end,
                    }
                }
                VideoPieceSource::Shot { shot_id } => {
                    let (clip, offset) = &probed_shots[shot_id];
                    let start = vp.start.checked_add(*offset).ok_or_else(|| {
                        MediaError::Geometry("Frame offset overflow.".into())
                    })?;
                    let end = vp.end.checked_add(*offset).ok_or_else(|| {
                        MediaError::Geometry("Frame offset overflow.".into())
                    })?;
                    clip.check(self.plan.fps, end)?;
                    VideoSlice { clip, start, end }
                }
            };
            video_slices.push(slice);
        }

        let canvas = self
            .plan
            .edit_sources
            .first()
            .and_then(|es| self.edit_sources.get(&es.id))
            .or_else(|| video_slices.first().map(|s| s.clip))
            .ok_or_else(|| MediaError::Config("No video for the output canvas.".into()))?;
        check_canvas(&canvas.meta)?;

        let resolve_audio_bus = |pieces: &[AudioPiece]| -> Result<Vec<AudioSlice<'_>>> {
            let mut out = Vec::with_capacity(pieces.len());
            for p in pieces {
                let slice = match &p.source {
                    AudioPieceSource::Silence => AudioSlice {
                        clip: None,
                        start: 0,
                        end: p.len(),
                        gain_db: 0.0,
                        fade_in: false,
                        fade_out: false,
                    },
                    AudioPieceSource::EditSource { edit_source_id } => {
                        let clip = &self.edit_sources[edit_source_id];
                        AudioSlice {
                            clip: Some(clip),
                            start: p.start,
                            end: p.end,
                            gain_db: p.gain_db,
                            fade_in: p.fade_in,
                            fade_out: p.fade_out,
                        }
                    }
                    AudioPieceSource::Shot { shot_id } => {
                        let (clip, offset) = &probed_shots[shot_id];
                        let start = p.start.checked_add(*offset).ok_or_else(|| {
                            MediaError::Geometry("Audio frame offset overflow.".into())
                        })?;
                        let end = p.end.checked_add(*offset).ok_or_else(|| {
                            MediaError::Geometry("Audio frame offset overflow.".into())
                        })?;
                        clip.check(self.plan.fps, end)?;
                        AudioSlice {
                            clip: Some(clip),
                            start,
                            end,
                            gain_db: p.gain_db,
                            fade_in: p.fade_in,
                            fade_out: p.fade_out,
                        }
                    }
                };
                out.push(slice);
            }
            Ok(out)
        };

        let bed_slices = resolve_audio_bus(&self.plan.bed_audio)?;
        let v2_mix_slices = resolve_audio_bus(&self.plan.v2_mix_audio)?;

        encode_multi_track(
            &video_slices,
            &bed_slices,
            &v2_mix_slices,
            &self.plan.audio_lanes,
            &self.audio_files,
            &canvas.meta,
            self.plan.fps,
            self.plan.frames,
            output,
            lossless,
        )
    }
}

fn publish(output: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    reject_if_symlink(output)?;
    if output.exists() {
        return Err(MediaError::Config(format!(
            "{} already exists.",
            output.display()
        )));
    }
    let dir = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    // As Calcifer names a clip that's being cut: one that a crash leaves is cleared away by that.
    let temp = tempfile::NamedTempFile::with_prefix_in(".cut-", dir)?;
    write(temp.path())?;
    Ok(platform::durable::put_once(temp.into_temp_path(), output)?)
}

#[allow(clippy::too_many_arguments)]
fn encode_multi_track(
    video: &[VideoSlice<'_>],
    bed_audio: &[AudioSlice<'_>],
    v2_mix_audio: &[AudioSlice<'_>],
    audio_lanes: &[AudioLane],
    audio_files: &BTreeMap<String, PathBuf>,
    canvas: &Mp4Probe,
    fps: Rate,
    total_frames: u32,
    output: &Path,
    lossless: bool,
) -> Result<()> {
    let mut args: Vec<OsString> = [
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-y",
        "-filter_complex_threads",
        "1",
    ]
    .map(Into::into)
    .into();
    let mut next_input = 0usize;
    let mut add_input = |args: &mut Vec<OsString>, path: &Path| -> Result<usize> {
        let idx = next_input;
        next_input += 1;
        args.extend(["-threads", "1"].map(OsString::from));
        args.extend(ffmpeg_input_args(path, false, true)?);
        Ok(idx)
    };

    let tick = format!("{}/{}", fps.den, fps.num);
    let (dst_range, dst_matrix) = color(canvas);
    let mut graph = Vec::new();
    let mut concat = String::new();
    let mut count = 0u32;

    for (i, piece) in video.iter().enumerate() {
        let inp = add_input(&mut args, &piece.clip.path)?;
        let (w, h) = (canvas.width, canvas.height);
        let meta = &piece.clip.meta;
        let (range, matrix) = color(meta);
        let fit = if (w, h) != (meta.width, meta.height) {
            let mismatch = (i64::from(w) * i64::from(meta.height)
                - i64::from(h) * i64::from(meta.width))
            .abs();
            if mismatch > 16 * (i64::from(w) + i64::from(h)) {
                return Err(MediaError::Geometry(format!(
                    "Video piece {} has a different aspect ratio from the canvas.",
                    i + 1
                )));
            }
            ":force_original_aspect_ratio=increase"
        } else {
            ""
        };
        graph.push(format!(
            "[{inp}:v:0]trim=start_frame={}:end_frame={},settb={tick},setpts=N,\
             scale={w}:{h}{fit}:flags=lanczos:in_range={range}:out_range={dst_range}:\
             in_color_matrix={matrix}:out_color_matrix={dst_matrix},crop={w}:{h},setsar=1,format=yuv420p[v{i}]",
            piece.start, piece.end
        ));
        concat.push_str(&format!("[v{i}]"));
        count += piece.end - piece.start;
    }
    graph.push(format!(
        "{concat}concat=n={}:v=1:a=0,settb={tick},setpts=N[video]",
        video.len()
    ));

    let mut map = vec!["-map".to_owned(), "[video]".to_owned()];

    let bed_has_audio = bed_audio
        .iter()
        .any(|p| p.clip.is_some_and(|c| c.meta.has_audio));
    let v2_has_audio = v2_mix_audio
        .iter()
        .any(|p| p.clip.is_some_and(|c| c.meta.has_audio));
    let lanes_have_audio = !audio_lanes.is_empty();

    // Zero-reencode `-c:a copy` fast path when a single untouched source covers `[0, frames)`
    // with unity gain and no extra audio buses.
    if !v2_has_audio
        && !lanes_have_audio
        && let [p] = bed_audio
        && let Some(clip) = p.clip
        && clip.audio_in_picture
        && p.start == 0
        && p.end == clip.frames
        && (p.gain_db).abs() <= 1e-9
        && !p.fade_in
        && !p.fade_out
        && clip.meta.picture_from_s == 0.0
        && clip
            .path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
    {
        let inp = add_input(&mut args, &clip.path)?;
        map.extend([
            "-map".into(),
            format!("{inp}:a:0"),
            "-c:a".into(),
            "copy".into(),
        ]);
    } else if bed_has_audio || v2_has_audio || lanes_have_audio {
        let rate = canvas.audio_sample_rate.unwrap_or(48000);
        let layout = if lanes_have_audio || canvas.audio_channels != Some(1) {
            "stereo"
        } else {
            "mono"
        };
        let cadence = Rational::new(fps.den.into(), fps.num.into())?
            .checked_mul(Rational::from_int(rate.into()))?;
        let samples_at = |n: u32| -> Result<i64> {
            Ok(cadence
                .checked_mul(Rational::from_int(n.into()))?
                .round_ties_to_even())
        };
        let total_samples = samples_at(total_frames)?;
        let ramp_samples = (SPLICE_RAMP_MS * f64::from(rate)).round().max(1.0) as i64;

        let mut mix_labels: Vec<String> = Vec::new();

        // Helper to emit a sample-exact concatenated bus (Bed Bus or V2 Overlay Bus).
        let mut emit_frame_bus =
            |tag: &str, bus: &[AudioSlice<'_>], graph: &mut Vec<String>| -> Result<()> {
                let mut bus_concat = String::new();
                let mut emitted = 0usize;
                let mut frame = 0u32;
                for (i, p) in bus.iter().enumerate() {
                    let end = frame + (p.end - p.start);
                    // Round cumulative endpoints exactly once across the entire output (0-sample drift).
                    let len = samples_at(end)? - samples_at(frame)?;
                    if len <= 0 {
                        frame = end;
                        continue;
                    }
                    let label = format!("{tag}_{i}");
                    if let Some(clip) = p.clip.filter(|c| c.meta.has_audio) {
                        let inp = add_input(&mut args, &clip.path)?;
                        let overflow = || MediaError::Geometry("Audio timestamp overflow.".into());
                        let offset =
                            (clip.meta.picture_from_s * f64::from(rate)).round() as i64;
                        let start = samples_at(p.start)?
                            .checked_add(offset)
                            .ok_or_else(overflow)?;
                        let stop = start.checked_add(len).ok_or_else(overflow)?;
                        let mut chain = format!(
                            "[{inp}:a:0]aresample={rate}:first_pts=0,aformat=channel_layouts={layout},\
                             apad=whole_len={stop},atrim=start_sample={start}:end_sample={stop},asetpts=PTS-STARTPTS"
                        );
                        if p.gain_db.abs() > 1e-6 {
                            chain.push_str(&format!(",volume={:.4}dB", p.gain_db));
                        }
                        let ns = ramp_samples.min(len / 4);
                        if ns > 0 {
                            if p.fade_in {
                                chain.push_str(&format!(",afade=t=in:ss=0:ns={ns}"));
                            }
                            if p.fade_out {
                                let out_start = len - ns;
                                chain.push_str(&format!(",afade=t=out:ss={out_start}:ns={ns}"));
                            }
                        }
                        chain.push_str(&format!("[{label}]"));
                        graph.push(chain);
                    } else {
                        graph.push(format!(
                            "anullsrc=r={rate}:cl={layout},atrim=end_sample={len},asetpts=PTS-STARTPTS[{label}]"
                        ));
                    }
                    bus_concat.push_str(&format!("[{label}]"));
                    emitted += 1;
                    frame = end;
                }
                if emitted == 0 {
                    return Ok(());
                }
                let out_label = format!("bus_{tag}");
                if emitted == 1 {
                    let single = bus_concat.trim_start_matches('[').trim_end_matches(']');
                    graph.push(format!("[{single}]anull[{out_label}]"));
                } else {
                    graph.push(format!(
                        "{bus_concat}concat=n={emitted}:v=0:a=1[{out_label}]"
                    ));
                }
                mix_labels.push(format!("[{out_label}]"));
                Ok(())
            };

        if bed_has_audio {
            emit_frame_bus("bed", bed_audio, &mut graph)?;
        }
        if v2_has_audio {
            emit_frame_bus("v2", v2_mix_audio, &mut graph)?;
        }

        // Emit each unmuted AudioTrackClip lane as a sample-exact full-length bus.
        for lane in audio_lanes {
            let mut lane_concat = String::new();
            let mut part_idx = 0usize;
            let mut cursor = 0i64;
            for clip in &lane.clips {
                let start_pos = samples_at(clip.at)?.min(total_samples);
                if start_pos > cursor {
                    let gap = start_pos - cursor;
                    let gl = format!("al{}_g{part_idx}", lane.lane);
                    graph.push(format!(
                        "anullsrc=r={rate}:cl={layout},atrim=end_sample={gap},asetpts=PTS-STARTPTS[{gl}]"
                    ));
                    lane_concat.push_str(&format!("[{gl}]"));
                    part_idx += 1;
                    cursor = start_pos;
                }
                let max_len = total_samples - cursor;
                if max_len <= 0 {
                    break;
                }
                let src_start = (clip.start_s * f64::from(rate)).round() as i64;
                let src_end = (clip.end_s * f64::from(rate)).round() as i64;
                let desired = (src_end - src_start).max(0).min(max_len);
                if desired <= 0 {
                    continue;
                }
                let stop = src_start + desired;
                let path = &audio_files[&clip.audio_clip_id];
                let inp = add_input(&mut args, path)?;
                let cl = format!("al{}_c{part_idx}", lane.lane);
                let mut chain = format!(
                    "[{inp}:a:0]aresample={rate}:first_pts=0,aformat=channel_layouts={layout},\
                     apad=whole_len={stop},atrim=start_sample={src_start}:end_sample={stop},asetpts=PTS-STARTPTS"
                );
                if clip.gain_db.abs() > 1e-6 {
                    chain.push_str(&format!(",volume={:.4}dB", clip.gain_db));
                }
                chain.push_str(&format!("[{cl}]"));
                graph.push(chain);
                lane_concat.push_str(&format!("[{cl}]"));
                part_idx += 1;
                cursor += desired;
            }
            if cursor < total_samples {
                let tail = total_samples - cursor;
                let tl = format!("al{}_t{part_idx}", lane.lane);
                graph.push(format!(
                    "anullsrc=r={rate}:cl={layout},atrim=end_sample={tail},asetpts=PTS-STARTPTS[{tl}]"
                ));
                lane_concat.push_str(&format!("[{tl}]"));
                part_idx += 1;
            }
            if part_idx > 0 {
                let lane_label = format!("bus_lane{}", lane.lane);
                if part_idx == 1 {
                    let single = lane_concat.trim_start_matches('[').trim_end_matches(']');
                    graph.push(format!("[{single}]anull[{lane_label}]"));
                } else {
                    graph.push(format!(
                        "{lane_concat}concat=n={part_idx}:v=0:a=1[{lane_label}]"
                    ));
                }
                mix_labels.push(format!("[{lane_label}]"));
            }
        }

        if mix_labels.len() == 1 {
            let single = mix_labels[0].trim_start_matches('[').trim_end_matches(']');
            graph.push(format!("[{single}]anull[audio]"));
        } else if mix_labels.len() > 1 {
            graph.push(format!(
                "{}amix=inputs={}:duration=first:normalize=0:dropout_transition=0,alimiter=limit=0.98[audio]",
                mix_labels.join(""),
                mix_labels.len()
            ));
        }
        if !mix_labels.is_empty() {
            map.extend(["-map", "[audio]", "-c:a", "aac", "-b:a", "192k"].map(String::from));
        }
    }

    args.extend(["-filter_complex".to_owned(), graph.join(";")].map(OsString::from));
    args.extend(map.into_iter().map(OsString::from));
    args.extend(ffmpeg_passthrough_args().map(OsString::from));
    let crf = if lossless { "0" } else { "14" };
    args.extend(
        [
            "-enc_time_base:v",
            &tick,
            "-threads",
            "2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            crf,
        ]
        .map(OsString::from),
    );
    args.extend(key_frame_args(fps.as_f64()).map(OsString::from));
    for (flag, tag) in [
        ("-colorspace", &canvas.color_space),
        ("-color_primaries", &canvas.color_primaries),
        ("-color_trc", &canvas.color_transfer),
        ("-color_range", &canvas.color_range),
    ] {
        if let Some(value) = tag.as_ref().filter(|s| s.as_str() != "gbr") {
            args.push(flag.into());
            args.push(value.into());
        }
    }
    args.extend(["-movflags", "+faststart", "-f", "mp4"].map(OsString::from));
    publish(output, |temp| {
        args.push(ffmpeg_file_arg(temp)?);
        run_ffmpeg_checked(&args.iter().map(OsString::as_os_str).collect::<Vec<&OsStr>>())?;
        let result = ProbedClip::read(temp, fps)?;
        result.check(fps, count)?;
        if result.frames != count
            || (result.meta.width, result.meta.height) != (canvas.width, canvas.height)
        {
            return Err(MediaError::Geometry(
                "Unexpected delivery length or dimensions.".into(),
            ));
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests;
