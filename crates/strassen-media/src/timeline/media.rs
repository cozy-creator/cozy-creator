//! Frame-select a plate and assemble the returned clips on the source canvas.
//! Paths are caller-owned immutable snapshots. The project verifies their digests.
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use super::{Kind, Plan, Rate};
use crate::mux::{ffmpeg_file_arg, reject_if_symlink, run_ffmpeg_checked};
use crate::{
    MediaError, Mp4Probe, Mp4Reader, Rational, Result, ffmpeg_input_args, ffmpeg_passthrough_args,
};

struct Clip {
    path: PathBuf,
    meta: Mp4Probe,
    frames: u32,
    matches_clock: bool,
    audio_in_picture: bool,
}

impl Clip {
    fn read(path: &Path, fps: Rate) -> Result<Self> {
        if !path.is_file() {
            return Err(MediaError::Config(format!("No local video at {}", path.display())));
        }
        let (meta, _, audio_in_picture) = Mp4Reader::probe_internal(path)?;
        let pts = Mp4Reader::video_frame_times(path)?;
        if pts.is_empty() || pts.len() > i32::MAX as usize {
            return Err(MediaError::Geometry("Invalid video frame count.".into()));
        }
        if !pts.windows(2).all(|t| t[0] < t[1]) {
            return Err(MediaError::Geometry("Expected increasing video timestamps.".into()));
        }
        // Drop per-frame metadata before probing the next window.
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
        Ok(Self { path: path.to_owned(), meta, frames, matches_clock, audio_in_picture })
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
    plan: Plan,
    source: Option<Clip>,
    /// Zero for generation without a source. The first generated result fixes that canvas.
    pub width: u32,
    pub height: u32,
    pub warnings: Vec<String>,
}

impl Plan {
    /// Check source coverage and clocks before any paid request. The caller resolves
    /// the pinned source from its own project, never a path in the timeline document.
    pub fn prepare(&self, source: Option<&Path>) -> Result<Prepared> {
        if self.source.is_some() != source.is_some() {
            return Err(MediaError::Config("Resolve exactly the timeline's pinned source.".into()));
        }
        let source = source.map(|p| Clip::read(p, self.fps)).transpose()?;
        let (width, height) = source.as_ref().map_or((0, 0), |s| (s.meta.width, s.meta.height));
        let mut run = Prepared { plan: self.clone(), source, width, height, warnings: vec![] };
        if let (Some(src), Some(pin)) = (&run.source, &self.source) {
            if pin.end > src.frames {
                return Err(MediaError::Geometry(format!(
                    "Source out {} exceeds the video's {} frames.",
                    pin.end, src.frames
                )));
            }
            if run.original().is_none() {
                src.check(self.fps, pin.end)?;
                check_canvas(&src.meta)?;
                if self.windows.iter().any(|w| w.kind != Kind::Keep) {
                    run.warnings.push(format!(
                        "Generated frames are fitted to the source canvas ({width} × {height}). The source soundtrack is retained over the source interval."
                    ));
                }
            }
        }
        if self
            .windows
            .windows(2)
            .any(|pair| pair[0].kind == Kind::Edit && pair[1].kind == Kind::Keep)
        {
            run.warnings.push("The edit returns to original footage. Extend it if a replaced person is still visible at the cut.".into());
        }
        Ok(run)
    }
}

fn check_canvas(meta: &Mp4Probe) -> Result<()> {
    if meta.width % 2 != 0
        || meta.height % 2 != 0
        || matches!(meta.color_transfer.as_deref(), Some("smpte2084" | "arib-std-b67"))
    {
        return Err(MediaError::Geometry(
            "Timeline encoding requires an even-sized SDR canvas.".into(),
        ));
    }
    Ok(())
}

// "format=yuv420p" alone compresses full-range sources to limited values.
// Restoring a tag after that conversion cannot restore the original pixels.
fn color(meta: &Mp4Probe) -> (&str, &str) {
    let range = if meta.color_range.as_deref() == Some("pc") { "full" } else { "limited" };
    let matrix = match meta.color_space.as_deref() {
        Some("bt470bg" | "smpte170m") => "smpte170m",
        Some("bt2020nc" | "bt2020c") => "bt2020",
        Some(m @ ("bt709" | "smpte240m" | "fcc")) => m,
        _ => meta.untagged_colors(),
    };
    (range, matrix)
}

#[derive(Clone, Copy)]
struct Piece<'a> {
    clip: &'a Clip,
    start: u32,
    end: u32,
}

impl Prepared {
    /// Bypass both the model and the encoder when the original take is the result.
    pub fn original(&self) -> Option<&Path> {
        let source = self.source.as_ref()?;
        let [w] = self.plan.windows.as_slice() else {
            return None;
        };
        (w.kind == Kind::Keep && w.result_start == 0 && w.result_end == source.frames)
            .then_some(source.path.as_path())
    }

    /// Materialize only the requested source frames, with no padding or adjacent footage.
    /// Let H3 infer its own latent padding from this exact plate.
    pub fn materialize(&self, index: usize, output: &Path) -> Result<()> {
        let w =
            self.plan.windows.get(index).filter(|w| w.kind == Kind::Edit).ok_or_else(|| {
                MediaError::Config("Only edit windows have an input plate.".into())
            })?;
        let (Some(clip), Some(start), Some(end)) = (&self.source, w.source_start, w.source_end)
        else {
            return Err(MediaError::Config("Missing edit source.".into()));
        };
        let plate = Piece { clip, start, end };
        encode(&[plate], &[plate], &clip.meta, self.plan.fps, output, true)
    }

    /// Supply one result per planned window, explicitly None for each kept interval.
    /// A missing or short child result is a hard error, never a return to the source.
    pub fn assemble(&self, results: &[Option<PathBuf>], output: &Path) -> Result<()> {
        self.assemble_with(results, output, false)
    }

    fn assemble_with(
        &self,
        results: &[Option<PathBuf>],
        output: &Path,
        lossless: bool,
    ) -> Result<()> {
        let windows = &self.plan.windows;
        if results.len() != windows.len()
            || results.iter().zip(windows).any(|(r, w)| r.is_some() != (w.kind != Kind::Keep))
        {
            return Err(MediaError::Config(
                "Supply a result for each generated or edited window only.".into(),
            ));
        }
        if let Some(original) = self.original() {
            return publish(output, |temp| {
                std::fs::copy(original, temp)?;
                Ok(())
            });
        }
        let clips = results
            .iter()
            .map(|p| p.as_deref().map(|p| Clip::read(p, self.plan.fps)).transpose())
            .collect::<Result<Vec<_>>>()?;
        let canvas = self
            .source
            .as_ref()
            .or_else(|| clips.first()?.as_ref())
            .ok_or_else(|| MediaError::Config("No video for the output canvas.".into()))?;
        check_canvas(&canvas.meta)?;
        let mut video = Vec::new();
        let mut audio = Vec::new();
        for (w, result) in windows.iter().zip(&clips) {
            if let Some(clip) = result {
                clip.check(self.plan.fps, w.result_end)?;
                check_canvas(&clip.meta)?;
            }
            let clip = result
                .as_ref()
                .or(self.source.as_ref())
                .ok_or_else(|| MediaError::Config("Missing source.".into()))?;
            let piece = Piece { clip, start: w.result_start, end: w.result_end };
            video.push(piece);
            // One continuous source audio interval across all edits. Never splice the
            // model's independently generated sound over a source-backed section.
            if w.kind == Kind::Generate {
                audio.push(piece);
            } else if let (Some(pin), Some(source)) = (&self.plan.source, &self.source)
                && w.start == pin.at
            {
                audio.push(Piece { clip: source, start: pin.start, end: pin.end });
            }
        }
        encode(&video, &audio, &canvas.meta, self.plan.fps, output, lossless)
    }
}

fn publish(output: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    reject_if_symlink(output)?;
    if output.exists() {
        return Err(MediaError::Config(format!("{} already exists.", output.display())));
    }
    let dir = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let temp = tempfile::NamedTempFile::new_in(dir)?;
    write(temp.path())?;
    temp.persist_noclobber(output).map_err(|e| e.error)?;
    Ok(())
}

/// Each segment has an independent decoder. Reusing a single FFmpeg split input
/// would buffer the rest of a long film while the first segment is consumed.
fn encode(
    video: &[Piece<'_>],
    audio: &[Piece<'_>],
    canvas: &Mp4Probe,
    fps: Rate,
    output: &Path,
    lossless: bool,
) -> Result<()> {
    let mut args: Vec<OsString> =
        ["-nostdin", "-v", "error", "-xerror", "-y", "-filter_complex_threads", "1"]
            .map(Into::into)
            .into();
    let mut add = |path: &Path| -> Result<()> {
        args.extend(["-threads", "1"].map(OsString::from));
        args.extend(ffmpeg_input_args(path, false, true)?);
        Ok(())
    };
    let tick = format!("{}/{}", fps.den, fps.num);
    let (dst_range, dst_matrix) = color(canvas);
    let mut graph = Vec::new();
    let mut concat = String::new();
    let mut count = 0u32;
    for (i, piece) in video.iter().enumerate() {
        add(&piece.clip.path)?;
        let (w, h) = (canvas.width, canvas.height);
        let meta = &piece.clip.meta;
        let (range, matrix) = color(meta);
        let fit = if (w, h) != (meta.width, meta.height) {
            // H3 rounds its native canvas to a 32-pixel grid. A different shot
            // orientation is not a sizing error to hide by cropping arbitrarily.
            let mismatch = (i64::from(w) * i64::from(meta.height)
                - i64::from(h) * i64::from(meta.width))
            .abs();
            if mismatch > 16 * (i64::from(w) + i64::from(h)) {
                return Err(MediaError::Geometry(format!(
                    "Window {} has a different aspect ratio from the source canvas.",
                    i + 1
                )));
            }
            ":force_original_aspect_ratio=increase"
        } else {
            ""
        };
        graph.push(format!(
            "[{i}:v:0]trim=start_frame={}:end_frame={},settb={tick},setpts=N,\
             scale={w}:{h}{fit}:flags=lanczos:in_range={range}:out_range={dst_range}:\
             in_color_matrix={matrix}:out_color_matrix={dst_matrix},crop={w}:{h},setsar=1,format=yuv420p[v{i}]",
            piece.start, piece.end
        ));
        concat.push_str(&format!("[v{i}]"));
        count += piece.end - piece.start;
    }
    graph.push(format!("{concat}concat=n={}:v=1:a=0,settb={tick},setpts=N[video]", video.len()));

    let mut map = vec!["-map".to_owned(), "[video]".to_owned()];
    if let [p] = audio
        && p.clip.audio_in_picture
        && p.start == 0
        && p.end == p.clip.frames
        && p.clip.meta.picture_from_s == 0.0
        && p.clip.path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
    {
        add(&p.clip.path)?;
        map.extend(["-map".into(), format!("{}:a:0", video.len()), "-c:a".into(), "copy".into()]);
    } else if audio.iter().any(|p| p.clip.meta.has_audio) {
        let rate = canvas.audio_sample_rate.unwrap_or(48000);
        let layout = if canvas.audio_channels == Some(1) { "mono" } else { "stereo" };
        let cadence = Rational::new(fps.den.into(), fps.num.into())?
            .checked_mul(Rational::from_int(rate.into()))?;
        let samples = |n: u32| -> Result<i64> {
            Ok(cadence.checked_mul(Rational::from_int(n.into()))?.round_ties_to_even())
        };
        let mut input = video.len();
        let mut concat = String::new();
        let mut frame = 0;
        for (i, p) in audio.iter().enumerate() {
            let end = frame + (p.end - p.start);
            // Round cumulative endpoints exactly once across the whole output.
            let len = samples(end)? - samples(frame)?;
            if p.clip.meta.has_audio {
                add(&p.clip.path)?;
                let overflow = || MediaError::Geometry("Audio timestamp overflow.".into());
                let offset = (p.clip.meta.picture_from_s * f64::from(rate)).round() as i64;
                let start = samples(p.start)?.checked_add(offset).ok_or_else(overflow)?;
                let stop = start.checked_add(len).ok_or_else(overflow)?;
                graph.push(format!(
                    "[{input}:a:0]aresample={rate}:first_pts=0,aformat=channel_layouts={layout},apad=whole_len={stop},atrim=start_sample={start}:end_sample={stop},asetpts=PTS-STARTPTS[a{i}]"
                ));
                input += 1;
            } else {
                graph.push(format!("anullsrc=r={rate}:cl={layout},atrim=end_sample={len}[a{i}]"));
            }
            concat.push_str(&format!("[a{i}]"));
            frame = end;
        }
        graph.push(format!("{concat}concat=n={}:v=0:a=1[audio]", audio.len()));
        map.extend(["-map", "[audio]", "-c:a", "aac", "-b:a", "192k"].map(String::from));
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
        let result = Clip::read(temp, fps)?;
        result.check(fps, count)?;
        if result.frames != count
            || (result.meta.width, result.meta.height) != (canvas.width, canvas.height)
        {
            return Err(MediaError::Geometry("Unexpected delivery length or dimensions.".into()));
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests;
