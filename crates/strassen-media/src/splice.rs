//! Puts a new part into a video, by time.

use std::ffi::{OsStr, OsString};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::mux::{
    Mp4Probe, Mp4Reader, comparable_path_key, ffmpeg_file_arg, ffmpeg_input_args,
    ffmpeg_passthrough_args, reject_if_symlink, run_ffmpeg_checked,
};
use crate::{MediaError, Result};

/// A cut half-way between two frames is at the later one, however the container's clock rounds them.
const TIE_S: f64 = 2e-5;

const SCALE: &str = "flags=lanczos+accurate_rnd+full_chroma_int";

/// Where a new part goes, in seconds from the source's first picture.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpliceAt {
    pub start_s: f64,
    /// Where the source goes on again, its length kept: past its end, the part runs to it. `None`: the
    /// video ends with the part.
    pub end_s: Option<f64>,
    /// How long the part starts before `start_s` and goes on after `end_s`. The picture cuts at those
    /// times, and the sound crosses over this long.
    pub overlap_s: f64,
}

/// A spliced file, and the frames its picture cuts at, in its own frames.
#[derive(Debug, Clone, PartialEq)]
pub struct Spliced {
    pub video: Mp4Probe,
    pub seams: Vec<u32>,
}

/// Write `source` with `part` put into it. What stays of the source keeps its size, frame times and
/// colours, and the part is fitted to them. Everything is encoded again, at a quality that hides it:
/// 8-bit H.264 and stereo AAC. The part's sound, if it has any, must last as long as its picture.
pub fn splice_video(source: &Path, part: &Path, output: &Path, at: SpliceAt) -> Result<Spliced> {
    reject_if_symlink(output)?;
    let output_key = comparable_path_key(output)?;
    if output_key == comparable_path_key(source)? || output_key == comparable_path_key(part)? {
        return Err(MediaError::Config(format!(
            "{} can't be spliced into itself",
            output.display()
        )));
    }
    let src = Mp4Reader::probe(source)?;
    let new = Mp4Reader::probe(part)?;
    let (duration, part_s) = (seconds(&src, source)?, seconds(&new, part)?);
    let half_frame = 0.5 / src.fps();
    let SpliceAt { start_s, end_s, overlap_s } = at;
    let after_start = end_s.is_none_or(|end| end > start_s);
    if !(overlap_s >= 0.0 && start_s >= overlap_s && start_s <= duration + half_frame && after_start)
        || start_s == 0.0 && end_s.is_none()
    {
        return Err(MediaError::Geometry(format!(
            "no part goes from {start_s:.3} s to {end_s:.3?} s, crossing over {overlap_s:.3} s, in a \
             video of {duration:.3} s"
        )));
    }
    let start = start_s.min(duration);
    let resumes = end_s.filter(|end| end + overlap_s < duration);
    let total = if end_s.is_some() { duration } else { start + part_s - overlap_s };

    let on_file = |time: f64| time + src.picture_from_s;
    let (from, to) = (on_file(start), resumes.map(on_file));
    let graph = [
        picture(&src, from, end_s.is_none().then_some(part_s), to, overlap_s),
        sound(&src, &new, from, to, on_file(total), overlap_s).unwrap_or_default(),
    ]
    .concat();
    let mut args: Vec<OsString> = ["-y", "-loglevel", "error", "-nostdin"].map(Into::into).into();
    args.extend(ffmpeg_input_args(source, false, true)?);
    args.extend(ffmpeg_input_args(part, false, true)?);
    if resumes.is_some() {
        // Read again for what follows the part: `split` would hold every frame before it in memory.
        // Its picture and sound both, as FFmpeg counts an MPEG file from the first stream in use.
        args.extend(ffmpeg_input_args(source, false, true)?);
    }
    args.extend(["-filter_complex", &graph, "-map", "[v]"].map(Into::into));
    args.extend(ffmpeg_passthrough_args().map(Into::into));
    let clock = format!("{}:{}", src.time_base.0, src.time_base.1);
    args.extend(["-enc_time_base", &clock, "-c:v", "libx264"].map(Into::into));
    args.extend(["-preset", "veryfast", "-crf", "14"].map(Into::into));
    if src.has_audio || new.has_audio {
        args.extend(["-map", "[a]", "-c:a", "aac", "-b:a", "192k"].map(Into::into));
    }
    args.extend(["-movflags", "+faststart"].map(Into::into));
    args.push(ffmpeg_file_arg(output)?);
    run_ffmpeg_checked(&args.iter().map(OsString::as_os_str).collect::<Vec<&OsStr>>())?;

    let video = Mp4Reader::probe(output)?;
    let seams = std::iter::once(start)
        .chain(resumes)
        .map(|time| (time * video.fps()).round() as u32)
        .collect();
    Ok(Spliced { video, seams })
}

fn seconds(probe: &Mp4Probe, path: &Path) -> Result<f64> {
    probe
        .duration_secs
        .filter(|duration| duration.is_finite() && *duration > 0.0)
        .ok_or_else(|| MediaError::Runtime(format!("{} has no length", path.display())))
}

/// The source, the part laid over it from `start` on, and the source again over that where it resumes. The
/// source has every frame there is, the part's last one held under any left over. One the video ends without
/// stops at `start`, and holds its own last frame under the part for `part_s`.
fn picture(src: &Mp4Probe, start: f64, part_s: Option<f64>, resumes: Option<f64>, overlap: f64) -> String {
    let early = 0.5 / src.fps() - TIE_S;
    let (w, h) = (src.width & !1, src.height & !1);
    let fill = src.untagged_colors();
    // RGB has no matrix, and is written as YUV here.
    let space = src.color_space.as_deref().filter(|space| *space != "gbr");
    let range = if src.color_range.as_deref() == Some("pc") { "full" } else { "limited" };
    let tags: String = [
        ("colorspace", space.is_some(), fill),
        ("color_primaries", src.color_primaries.is_some(), fill),
        ("color_trc", src.color_transfer.is_some(), fill),
        ("range", src.color_range.is_some(), "limited"),
    ]
    .into_iter()
    .filter(|(_, tagged, _)| !tagged)
    .map(|(tag, _, value)| format!("setparams={tag}={value},"))
    .collect();
    let matrix = match space.unwrap_or(fill) {
        "bt470bg" => "smpte170m",
        "bt2020nc" | "bt2020c" => "bt2020",
        other => other,
    };
    // Half a frame early, so that a cut lands on the nearest frame.
    let from = start - early;
    let ends = part_s.map_or(String::new(), |part_s| {
        format!(",trim=end={from:.9},tpad=stop_mode=clone:stop_duration={:.9}", part_s - overlap)
    });
    // A finer clock than the file's, so that `tpad`'s frames come evenly where that one ticks in milliseconds.
    let clean = format!(
        "settb=intb/90,{tags}scale=w={}:h={}:{SCALE}:in_range={range}:out_range={range},setsar=1,\
         crop=w={w}:h={h}:x=0:y=0,format=yuv420p",
        src.width, src.height
    );
    let (under, over) = match resumes {
        Some(end) => (
            "under",
            format!(
                ";[2:v]{clean},trim=start={:.9},scale=in_range={range}:out_range={range},format=yuva420p[after];\
                 [under][after]overlay=format=yuv420[v]",
                end - early
            ),
        ),
        None => ("v", String::new()),
    };
    format!(
        "[0:v]{clean}{ends}[source];\
         [1:v]scale=w={w}:h={h}:{SCALE}:out_color_matrix={matrix}:out_range={range},setsar=1,\
         format=yuva420p,settb=AVTB,setpts=PTS-STARTPTS+{:.9}/TB,trim=start={:.9},tpad=stop=-1:stop_mode=clone[part];\
         [source][part]overlay=format=yuv420:shortest=1[{under}]{over}",
        from - overlap,
        from - 1e-3,
    )
}

/// The sound of a video of `total` seconds, silent wherever a side has none.
fn sound(src: &Mp4Probe, new: &Mp4Probe, start: f64, resumes: Option<f64>, total: f64, overlap: f64) -> Option<String> {
    let rate = src.audio_sample_rate.or(new.audio_sample_rate)?;
    let track = |input: usize, probe: &Mp4Probe| {
        let track = if probe.has_audio {
            format!("[{input}:a]{},", probe.to_stereo())
        } else {
            "anullsrc=cl=stereo,atrim=end=0.1,".into()
        };
        format!("{track}aresample={rate}:async=1:first_pts=0,aformat=sample_fmts=fltp,apad=whole_dur=")
    };
    let crossed = (overlap * f64::from(rate)).round() as u32;
    let join = |a: &str, b: &str, out: &str| match crossed {
        0 => format!("[{a}][{b}]concat=n=2:v=0:a=1[{out}]"),
        _ => format!("[{a}][{b}]acrossfade=ns={crossed}:c1=tri:c2=tri[{out}]"),
    };
    let after = resumes.map_or(0.0, |_| overlap);
    let part_s = overlap + resumes.unwrap_or(total) - start + after;
    let kept = track(0, src);
    let part = format!(";{}{part_s:.9},atrim=end={part_s:.9}[new];", track(1, new));
    Some(match resumes {
        None => format!(
            ";{kept}{start:.9},atrim=end={start:.9}[before]{part}{}",
            join("before", "new", "a")
        ),
        Some(end) => format!(
            ";{kept}{start:.9},atrim=end={start:.9}[before];\
             {}{total:.9},atrim=start={end:.9},asetpts=PTS-STARTPTS[after]{part}{};{}",
            track(2, src),
            join("before", "new", "until"),
            join("until", "after", "a")
        ),
    })
}
