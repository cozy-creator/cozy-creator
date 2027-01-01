//! Puts a new part into a video, by time.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};

use crate::mux::{
    Mp4Probe, Mp4Reader, TempDirGuard, comparable_path_key, ffmpeg_file_arg, ffmpeg_input_args,
    ffmpeg_passthrough_args, key_frame_args, reject_if_symlink, run_ffmpeg_checked, run_ffmpeg_stdout_bounded,
};
use crate::{MediaError, Result, signs};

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
    /// Why all of a whole video was encoded again to put a part behind it. It's logged: a sentence from here, never an error's own, which
    /// can name a file.
    pub encoded_again: Option<&'static str>,
}

/// Write `source` with `part` put into it. What stays of the source keeps its size, frame times and
/// colours, and the part is fitted to them. The part's sound, if it has any, must last as long as its picture.
///
/// A part put behind a whole video that was written here (`WRITTEN`) leaves that one's picture and sound as they are, bit for bit,
/// however often that's done. Otherwise everything is encoded again, at a quality that hides it: 8-bit H.264 and stereo AAC.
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

    // Whatever keeps it from working, the way below does without.
    let mut encoded_again = None;
    if end_s.is_none() && (duration - start_s).abs() <= half_frame {
        match behind(source, part, output, (start, overlap_s), &src, &new) {
            Ok(Ok(video)) => return Ok(Spliced { seams: vec![(start * video.fps()).round() as u32], video, encoded_again }),
            Ok(Err(why)) => encoded_again = Some(why),
            Err(MediaError::Io(_)) => encoded_again = Some("a file couldn't be read or written"),
            Err(_) => encoded_again = Some("FFmpeg or FFprobe failed"),
        }
    }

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
    args.extend(["-filter_complex", &graph, "-map", "[v]"].map(Into::into));
    args.extend(ffmpeg_passthrough_args().map(Into::into));
    let clock = format!("{}:{}", src.time_base.0, src.time_base.1);
    args.extend(["-enc_time_base", &clock, "-c:v", "libx264"].map(Into::into));
    args.extend(["-preset", WRITTEN[0].0, "-crf", &WRITTEN[0].1.to_string()].map(Into::into));
    args.extend(key_frame_args(src.fps()).map(Into::into));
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
    Ok(Spliced { video, seams, encoded_again })
}

/// The frames `of` a video as one of its own, small and without sound: for a model that's to look at that part alone. It's made in memory:
/// what's cut of an encrypted project lies on no disk.
pub fn cut_to_look_at(source: &Path, of: std::ops::Range<usize>, side: u32) -> Result<Vec<u8>> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-loglevel", "error", "-nostdin"]).args(ffmpeg_input_args(source, true, true)?);
    let picture = format!(
        "select='gte(n\\,{})*lt(n\\,{})',setpts=PTS-STARTPTS,scale={side}:{side}:force_original_aspect_ratio=decrease:force_divisible_by=2",
        of.start,
        of.end.min(u32::MAX as usize)
    );
    cmd.args(["-an", "-vf", &picture]).args(ffmpeg_passthrough_args());
    cmd.args(["-c:v", "libx264", "-preset", WRITTEN[0].0, "-crf", "18", "-pix_fmt", "yuv420p"]);
    cmd.args(["-movflags", "+delay_moov+frag_keyframe+default_base_moof", "-f", "mp4", "pipe:1"]);
    run_ffmpeg_stdout_bounded(cmd, 256 << 20, "ffmpeg cut of a part")
}

/// The `libx264` preset and CRF that Cozy's videos are written with (`Mp4StreamWriterConfig::for_keeping`), and those a model's were until cr-696.
pub(crate) const WRITTEN: [(&str, u8); 2] = [("veryfast", 14), ("ultrafast", 18)];

/// Runs FFmpeg on `args`.
fn ffmpeg(args: Vec<OsString>) -> Result<()> {
    let args: Vec<OsString> = ["-y", "-loglevel", "error", "-nostdin"].map(Into::into).into_iter().chain(args).collect();
    run_ffmpeg_checked(&args.iter().map(OsString::as_os_str).collect::<Vec<&OsStr>>())
}

/// `entries` of stream `stream` of `path`, or of its first packet, as FFprobe says them.
fn says(path: &Path, stream: &str, entries: &str) -> Result<String> {
    let run = signs::output(
        Command::new("ffprobe")
            .args(["-v", "error", "-protocol_whitelist", "file", "-select_streams", stream, "-show_data_hash", "md5", "-show_entries", entries, "-read_intervals", "%+1", "-of", "csv=p=0"])
            .arg(ffmpeg_file_arg(path)?)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped()),
    )?;
    if !run.status.success() {
        return Err(MediaError::Runtime(format!("ffprobe failed on {} ({}): {}", path.display(), run.status, String::from_utf8_lossy(&run.stderr).trim())));
    }
    // A packet's line ends with a comma where it has side data.
    Ok(String::from_utf8_lossy(&run.stdout).lines().next().unwrap_or_default().trim_end_matches(',').to_owned())
}

/// `part`, which begins `overlap_s` before `start`, put behind all of `source`, whose packets are copied. Or why one file can't hold both:
/// `source` isn't written as the part is written here.
fn behind(
    source: &Path, part: &Path, output: &Path, (start, overlap_s): (f64, f64), src: &Mp4Probe, new: &Mp4Probe,
) -> Result<std::result::Result<Mp4Probe, &'static str>> {
    let (Some(had), Some(gets)) = (src.frame_count, new.frame_count) else { return Ok(Err("one of the two doesn't say how many frames it has")) };
    let fps = src.fps();
    let added = gets.saturating_sub((overlap_s * fps).round() as u64);
    let plain = src.picture_from_s.abs() < 1e-6 && src.rotation_deg == 0 && src.width.is_multiple_of(2) && src.height.is_multiple_of(2);
    if !plain || added == 0 || (new.fps() - fps).abs() > 1e-3 || (start * fps).round() as u64 != had {
        return Ok(Err("the video starts late, is turned, has an odd size, or other frames than its rate and length say, or the part has another rate"));
    }
    let dir = TempDirGuard::create_private(output.parent().filter(|dir| !dir.as_os_str().is_empty()).unwrap_or(Path::new(".")), "join")?;
    let (seen, picture, list) = (dir.path().join("had.mp4"), dir.path().join("part.mp4"), dir.path().join("list.txt"));
    let fill = src.untagged_colors();
    let tag = |tag: &Option<String>| tag.clone().unwrap_or_else(|| fill.to_owned());
    let (space, range) = (tag(&src.color_space), if src.color_range.as_deref() == Some("pc") { "full" } else { "limited" });
    let matrix = if space == "bt470bg" { "smpte170m" } else { &space };
    // Its pixels are square, said or not.
    let square = match says(source, "v:0", "stream=sample_aspect_ratio")?.as_str() {
        "1:1" => 1,
        "N/A" | "0:1" | "" => 0,
        _ => return Ok(Err("the video's pixels aren't square")),
    };
    let fitted = format!(
        "scale=w={}:h={}:{SCALE}:out_color_matrix={matrix}:out_range={range},setsar={square},format=yuv420p,\
         setparams=colorspace={space}:color_primaries={}:color_trc={}:range={range},trim=start={:.9},setpts=PTS-STARTPTS",
        src.width, src.height, tag(&src.color_primaries), tag(&src.color_transfer), (overlap_s - 0.5 / fps).max(0.0)
    );
    let write = |(preset, crf): (&str, u8), clock: &[&str], most: &[&str]| -> Result<()> {
        let mut args = ffmpeg_input_args(part, false, true)?;
        args.extend(["-an", "-vf", &fitted].iter().chain(clock).chain(most).map(Into::into));
        args.extend(["-c:v", "libx264", "-preset", preset, "-crf", &crf.to_string(), "-pix_fmt", "yuv420p"].map(Into::into));
        args.extend(key_frame_args(fps).map(Into::into));
        args.extend(["-video_track_timescale", &src.time_base.1.to_string()].map(Into::into));
        args.push(ffmpeg_file_arg(&picture)?);
        ffmpeg(args)
    };
    // The decoder is set up once, by the first part's headers. They name the encoder's clock too: the frame rate, or the file's own.
    let headers = |path: &Path| says(path, "v:0", "stream=codec_name,pix_fmt,time_base,extradata_hash");
    let (wanted, rate, tick) = (headers(source)?, format!("{}/{}", src.fps_num, src.fps_den), format!("{}:{}", src.time_base.0, src.time_base.1));
    let [passed, through] = ffmpeg_passthrough_args();
    let clocks = [&["-r", &rate][..], &[passed, through, "-enc_time_base", &tick]];
    let ways = WRITTEN.iter().flat_map(|way| clocks.map(|clock| (*way, clock)));
    let mut alike = None;
    for (way, clock) in ways {
        write(way, clock, &["-frames:v", "1"])?;
        if !wanted.is_empty() && headers(&picture)? == wanted {
            alike = Some((way, clock));
            break;
        }
    }
    let Some((way, clock)) = alike else { return Ok(Err("the video isn't encoded as Cozy encodes one")) };
    write(way, clock, &[])?;

    let quoted = |path: &Path| -> Result<String> {
        let path = std::path::absolute(path)?;
        let path = path.to_str().ok_or_else(|| MediaError::Config("a video's path isn't text".into()))?;
        Ok(format!("file 'file:{}'\n", path.replace('\'', r"'\''")))
    };
    // Its picture alone: a sound that begins with a packet to prime its decoder would move what follows.
    let mut args = ffmpeg_input_args(source, false, true)?;
    args.extend(["-map", "0:v:0", "-c", "copy", "-video_track_timescale", &src.time_base.1.to_string()].map(Into::into));
    args.push(ffmpeg_file_arg(&seen)?);
    ffmpeg(args)?;
    std::fs::write(&list, format!("{}duration {:.9}\n{}", quoted(&seen)?, had as f64 / fps, quoted(&picture)?))?;
    let mut args: Vec<OsString> = ["-f", "concat", "-safe", "0", "-i"].map(Into::into).into();
    args.push(ffmpeg_file_arg(&list)?);
    let sound = heard_behind(source, part, dir.path(), (start, overlap_s), src, new)?;
    if let Some((sound, from_s)) = &sound {
        args.extend(["-itsoffset", &format!("{from_s:.9}"), "-i"].map(Into::into));
        args.push(ffmpeg_file_arg(sound)?);
    }
    args.extend(ffmpeg_input_args(source, false, true)?);
    args.extend(["-map", "0:v:0"].map(Into::into));
    if sound.is_some() {
        args.extend(["-map", "1:a:0"].map(Into::into));
    }
    args.extend(["-map_metadata", if sound.is_some() { "2" } else { "1" }, "-c", "copy", "-movflags", "+faststart"].map(Into::into));
    args.push(ffmpeg_file_arg(output)?);
    ffmpeg(args)?;
    let video = Mp4Reader::probe(output)?;
    Ok(if video.frame_count == Some(had + added) { Ok(video) } else { Err("the film came out with another number of frames") })
}

/// The samples in an AAC packet.
const BLOCK: usize = 1024;

/// How many packets before the join the new sound's encoding begins. With fewer, a hard hit close to the join can come out worse.
const RUN_UP: usize = 16;

/// The sound of `behind`, and where it starts. `source`'s packets stay as they are up to a few before the join, and new ones go on from there.
/// Two neighbours make each block together, and an encoder that has just begun chooses otherwise: so the new ones begin `RUN_UP` earlier, and
/// those are left out.
fn heard_behind(source: &Path, part: &Path, dir: &Path, (start, overlap_s): (f64, f64), src: &Mp4Probe, new: &Mp4Probe) -> Result<Option<(PathBuf, f64)>> {
    if !src.has_audio && !new.has_audio {
        return Ok(None);
    }
    let whole = start + seconds(new, part)? - overlap_s;
    let graph = sound(src, new, start, None, whole, overlap_s).unwrap_or_default();
    let graph = graph.trim_start_matches(';');
    let encode = |graph: &str, out: &Path| -> Result<()> {
        let mut args = ffmpeg_input_args(source, false, true)?;
        args.extend(ffmpeg_input_args(part, false, true)?);
        args.extend(["-filter_complex", graph, "-map", "[a]", "-c:a", "aac", "-b:a", "192k"].map(Into::into));
        args.push(ffmpeg_file_arg(out)?);
        ffmpeg(args)
    };
    let rate = f64::from(src.audio_sample_rate.unwrap_or_default());
    let kept = (((start - overlap_s) * rate) as usize / BLOCK).saturating_sub(2);
    // How much of its first packet only primes the decoder: a packet's length, give or take what the file's clock rounds.
    let primes = says(source, "a:0", "packet=pts")?.parse::<i64>().ok().and_then(|from| usize::try_from(-from).ok());
    let alike = says(source, "a:0", "stream=codec_name,profile,channels")? == "aac,LC,2";
    let run_up = |primes: usize| RUN_UP.min(kept.saturating_sub(primes.div_ceil(BLOCK)));
    if let Some(primes) = primes.filter(|primes| alike && *primes > 0 && run_up(*primes) >= 2) {
        let run_up = run_up(primes);
        let (had, tail, joined) = (dir.join("had.aac"), dir.join("tail.aac"), dir.join("joined.aac"));
        let mut args = ffmpeg_input_args(source, false, true)?;
        args.extend(["-map", "0:a:0", "-c", "copy"].map(Into::into));
        args.push(ffmpeg_file_arg(&had)?);
        ffmpeg(args)?;
        let graph = graph.strip_suffix("[a]").unwrap_or(graph);
        encode(&format!("{graph}[all];[all]atrim=start_sample={},asetpts=PTS-STARTPTS[a]", (kept - run_up) * BLOCK - primes), &tail)?;
        let (had, tail) = (std::fs::read(had)?, std::fs::read(tail)?);
        if let (Some(had), Some(tail)) = (packets(&had), packets(&tail)) && had.len() > kept && tail.len() > run_up + 2 {
            std::fs::write(&joined, [&had[..=kept], &tail[run_up + 2..]].concat().concat())?;
            return Ok(Some((joined, -(primes as f64) / rate)));
        }
    }
    let out = dir.join("sound.m4a");
    encode(graph, &out)?;
    Ok(Some((out, 0.0)))
}

/// The packets of an ADTS stream; None: it's none.
fn packets(stream: &[u8]) -> Option<Vec<&[u8]>> {
    let (mut packets, mut rest) = (vec![], stream);
    while !rest.is_empty() {
        let length = match rest {
            [0xff, sync, _, a, b, c, ..] if sync & 0xf0 == 0xf0 => usize::from(a & 3) << 11 | usize::from(*b) << 3 | usize::from(c >> 5),
            _ => return None,
        };
        let packet = rest.get(..length).filter(|_| length > 7)?;
        packets.push(packet);
        rest = &rest[length..];
    }
    Some(packets)
}

fn seconds(probe: &Mp4Probe, path: &Path) -> Result<f64> {
    probe
        .duration_secs
        .filter(|duration| duration.is_finite() && *duration > 0.0)
        .ok_or_else(|| MediaError::Runtime(format!("{} has no length", path.display())))
}

/// The source, and the part laid over it from `start` to where it resumes. The source has every frame there
/// is, the part's last one held over any left over. One the video ends without stops at `start`, and holds
/// its own last frame under the part for `part_s`. The source is read once, so none of it can wait in memory
/// for a second reading (cr-811).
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
    // Beside the picture from there on. `enable` would go by the frame read last, which FFmpeg 6 may have from the part.
    let until = resumes.map_or(String::new(), |end| format!(":x='if(lt(t,{:.9}),0,W)'", end - early));
    format!(
        "[0:v]{clean}{ends}[source];\
         [1:v]scale=w={w}:h={h}:{SCALE}:out_color_matrix={matrix}:out_range={range},setsar=1,\
         format=yuva420p,settb=AVTB,setpts=PTS-STARTPTS+{:.9}/TB,trim=start={:.9},tpad=stop=-1:stop_mode=clone[part];\
         [source][part]overlay=format=yuv420:shortest=1{until}[v]",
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
            ";{kept}{total:.9},asplit[head][tail];[head]atrim=end={start:.9}[before];\
             [tail]atrim=start={end:.9},asetpts=PTS-STARTPTS[after]{part}{};{}",
            join("before", "new", "until"),
            join("until", "after", "a")
        ),
    })
}
