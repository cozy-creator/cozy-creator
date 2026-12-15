//! Read an existing project take. Exact frame indices come from the selected stream in
//! presentation order, including for variable-rate videos. Never submit model work.
use std::{
    fs,
    io::{self, BufRead, Read},
    path::PathBuf,
    sync::Arc,
};

use api::{
    calcifer::{
        inspect::{Audio, Inspect, Inspection, Motion, Sample},
        node::rev_of,
    },
    error::{Error, Kind},
};
use axum::{
    Json,
    extract::{Path as Route, Query, State},
};
use sha2::{Digest, Sha256};

use super::{folder, host::Host, nodes, thumbs, vault};
use crate::{
    api::{Api, Refusal},
    tools::Media,
};

const MAX_SAMPLES: usize = 32;
const MAX_FRAMES: usize = 60_000;
const MAX_SECONDS: f64 = 1_800.0;
const STDERR_LIMIT: usize = 256 * 1024;
const AUDIO_STDERR_LIMIT: usize = 1024 * 1024;
const PROGRESS_LIMIT: usize = 1024 * 1024;
const TIMESTAMPS_LIMIT: usize = 10 * 1024 * 1024;

fn invalid(message: impl Into<String>) -> Error {
    Error::new(Kind::Validation, "inspect_request", message.into()).next("cozy inspect --help")
}

fn media_error(message: impl Into<String>) -> Error {
    Error::new(Kind::Validation, "inspect_media", message.into())
}

fn failed(e: io::Error) -> Error {
    Error::new(
        Kind::Unavailable,
        "inspect_io",
        format!("Could not inspect the local take: {e}"),
    )
}

fn seconds(value: &str) -> Result<f64, Error> {
    let value = value.trim();
    value
        .strip_suffix('s')
        .unwrap_or(value)
        .parse::<f64>()
        .ok()
        .filter(|t| t.is_finite() && *t >= 0.0)
        .ok_or_else(|| {
            invalid("Give nonnegative source times in seconds, for example --at 0,1.5s,8.")
        })
}

enum Selection {
    At(Vec<f64>),
    Frame(usize),
    Spread(usize),
    Auto,
}

fn selection(req: &Inspect) -> Result<Selection, Error> {
    match (req.frame, req.at.as_deref(), req.frames) {
        (Some(n), None, None) => Ok(Selection::Frame(n)),
        (None, Some(text), None) => {
            let times: Vec<_> = text.split(',').map(seconds).collect::<Result<_, _>>()?;
            if times.len() > MAX_SAMPLES {
                return Err(invalid("Request at most 32 times."));
            }
            Ok(Selection::At(times))
        }
        (None, None, Some(n @ 1..=MAX_SAMPLES)) => Ok(Selection::Spread(n)),
        (None, None, Some(_)) => Err(invalid("Request 1 to 32 frames.")),
        (None, None, None) => Ok(Selection::Auto),
        _ => Err(invalid("Use only one of --at, --frame and --frames.")),
    }
}

pub(super) async fn inspect(
    State(api): State<Arc<Api>>,
    Route(id): Route<String>,
    Query(req): Query<Inspect>,
) -> Result<Json<Inspection>, Refusal> {
    let select = selection(&req).map_err(Refusal)?;
    // Wait for helpers and a decoder slot without holding an encrypted project open.
    let (ffmpeg, ffprobe) = Host::new(&api).ffmpeg().await.map_err(Refusal)?;
    let permit = thumbs::FFMPEGS
        .acquire()
        .await
        .expect("ffmpeg turns never close");
    let (root, access) = vault::admit_project_root(&api, &id)
        .await
        .map_err(Refusal)?;
    let _activity = api.projects.track_request(&api, &root);
    let project = api.projects.get(&api, &id)?;
    project.require_view().map_err(Refusal)?;
    let task = project.clone();
    let result = tokio::task::spawn_blocking(move || {
        let _access = access.here();
        let _permit = permit;
        let folder = &task.folder;
        let folder::NodeSnapshot {
            written,
            heads,
            lock,
            ..
        } = folder.node_snapshot()?;
        let (name, number) = nodes::named(&written, &req.take)?;
        let missing = || {
            Error::new(
                Kind::NotFound,
                "inspect_take_missing",
                format!("No completed take for {}.", req.take),
            )
            .next(format!("cozy get {name} --takes"))
        };
        let boxed = written.get(&name).ok_or_else(missing)?;
        let versions = &lock.asset(&name).ok_or_else(missing)?.versions;
        let view = nodes::view(boxed, &lock, folder);
        if number.is_none()
            && view.approved.is_none()
            && boxed.get("approved").is_some_and(|v| !v.is_null())
        {
            return Err(missing());
        }
        let version = match number.or(view.approved) {
            Some(n) => versions.iter().find(|v| v.number == n),
            None => versions.last(),
        }
        .ok_or_else(missing)?;
        let pin = format!("{name}.{}", version.number);
        let digest = version
            .main()
            .ok_or_else(|| media_error("This take has no media."))?;
        let unavailable = || {
            Error::new(
                Kind::Unavailable,
                "inspect_not_local",
                format!("{pin} has no readable local media. Inspection never fetches files."),
            )
            .next(format!("cozy get {pin} --full"))
        };
        let file = lock.files.get(digest).ok_or_else(unavailable)?;
        if !folder::valid_sha256(digest) || !folder.file_exists(&file.path) {
            return Err(unavailable());
        }
        let input = folder.path(&file.path).ok_or_else(unavailable)?;
        let source = vault::resolve_path(&input)?;
        let cache = vault::resolve_path(task.folder_root())?.join(thumbs::STORE);
        let mut answer = Inspection {
            take: pin,
            take_id: version.id.clone(),
            sha256: digest.clone(),
            rev: rev_of(&heads),
            duration_s: None,
            frames: None,
            samples: vec![],
            sheet: None,
            columns: None,
            motion: None,
            audio: None,
        };
        drop(lock);
        let review = Review {
            ffmpeg,
            ffprobe,
            source,
            cache,
            digest: folder::hex_of(&answer.sha256).to_owned(),
        };
        review.run(&req, select, &mut answer)?;
        Ok(answer)
    })
    .await
    .map_err(|e| Refusal(Error::internal("inspect_task", e.to_string())))?
    .map_err(Refusal)?;
    project.require_view().map_err(Refusal)?;
    Ok(Json(result))
}

struct Review {
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
    source: PathBuf,
    cache: PathBuf,
    digest: String,
}

fn read_bounded(pipe: impl Read, cap: usize) -> io::Result<Vec<u8>> {
    let mut data = Vec::new();
    pipe.take(cap as u64 + 1).read_to_end(&mut data)?;
    Ok(data)
}

fn ffmpeg_failed(err: &[u8]) -> Error {
    let reason = String::from_utf8_lossy(err);
    let message = reason
        .lines()
        .rev()
        .find(|s| !s.is_empty())
        .unwrap_or("could not decode this stream");
    media_error(format!(
        "Media inspection failed: {}",
        message.chars().take(256).collect::<String>()
    ))
}

// Bound subprocess output, including malformed inputs. Drain both pipes while the child runs.
fn capture_both(
    cmd: &mut Media,
    out_limit: usize,
    err_limit: usize,
) -> Result<(Vec<u8>, Vec<u8>), Error> {
    let mut child = cmd.piped().map_err(failed)?;
    let stderr = child.stderr.take().expect("piped stderr");
    let stdout = child.stdout.take().expect("piped stdout");
    let (out, err) = std::thread::scope(|scope| {
        let errors = scope.spawn(move || read_bounded(stderr, err_limit));
        let out = read_bounded(stdout, out_limit);
        if out.is_err() || out.as_ref().is_ok_and(|v| v.len() > out_limit) {
            let _ = child.kill();
        }
        let err = errors.join().expect("read diagnostics");
        (out, err)
    });
    let out = out.map_err(failed)?;
    let err = err.map_err(failed)?;
    let exceeded = out.len() > out_limit || err.len() > err_limit;
    if exceeded {
        let _ = child.kill();
    }
    let status = child.wait().map_err(failed)?;
    if exceeded {
        return Err(media_error(
            "Inspection exceeded its local analysis limit. Choose a shorter clip.",
        ));
    }
    if !status.success() {
        return Err(ffmpeg_failed(&err));
    }
    Ok((out, err))
}

fn capture(cmd: &mut Media, limit: usize, diagnostics: bool) -> Result<Vec<u8>, Error> {
    let (out, err) = capture_both(cmd, limit, STDERR_LIMIT)?;
    Ok(if diagnostics { err } else { out })
}

fn numeric(v: &serde_json::Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_str()?.parse().ok())
        .filter(|n| n.is_finite())
}

fn positive_seconds(v: &serde_json::Value) -> Option<f64> {
    numeric(v).filter(|n| *n > 0.0)
}

fn progress_seconds(progress: &str) -> Option<f64> {
    progress
        .lines()
        .rev()
        .find_map(|line| {
            line.strip_prefix("out_time_us=")
                .or_else(|| line.strip_prefix("out_time_ms="))
                .and_then(|v| v.trim().parse::<i64>().ok())
                .filter(|&us| us >= 0)
                .map(|us| us as f64 / 1_000_000.0)
        })
        .filter(|s| s.is_finite())
}

fn check_audio_duration(decoded_s: Option<f64>) -> Result<Option<f64>, Error> {
    if decoded_s.is_some_and(|s| s > MAX_SECONDS) {
        return Err(media_error(
            "Choose a clip of at most 30 minutes for local inspection.",
        ));
    }
    Ok(decoded_s.filter(|s| *s > 0.0))
}

impl Review {
    fn run(&self, req: &Inspect, select: Selection, answer: &mut Inspection) -> Result<(), Error> {
        let probe = capture(Media::new(&self.ffprobe)
            .args(["-v","error","-threads","1","-show_entries",
                "stream=codec_type,duration,sample_rate,channels,nb_frames:stream_disposition=attached_pic:format=duration","-of","json"])
            .input(&self.source), 256 * 1024, false)?;
        let info: serde_json::Value = serde_json::from_slice(&probe)
            .map_err(|_| media_error("Could not read stream metadata."))?;
        let streams = info["streams"]
            .as_array()
            .ok_or_else(|| media_error("This take has no media streams."))?;
        let video = streams
            .iter()
            .find(|s| s["codec_type"] == "video" && s["disposition"]["attached_pic"] != 1);
        let audio = streams.iter().find(|s| s["codec_type"] == "audio");
        if audio.is_none() && video.is_none() {
            return Err(media_error("No supported picture or sound in this take."));
        }
        let duration = positive_seconds(&info["format"]["duration"]);
        let video_duration = video.and_then(|s| positive_seconds(&s["duration"]));
        let audio_duration = audio.and_then(|s| positive_seconds(&s["duration"]));
        if duration
            .into_iter()
            .chain(video_duration)
            .chain(audio_duration)
            .any(|s| s > MAX_SECONDS)
        {
            return Err(media_error(
                "Choose a clip of at most 30 minutes for local inspection.",
            ));
        }
        if video
            .and_then(|s| numeric(&s["nb_frames"]))
            .is_some_and(|n| n > MAX_FRAMES as f64)
        {
            return Err(media_error(
                "Choose a take with no more than 60,000 frames.",
            ));
        }
        answer.duration_s = duration;
        let pictures =
            !matches!(select, Selection::Auto) || (!req.audio && !req.motion && video.is_some());
        if pictures || req.motion {
            if video.is_none() {
                return Err(media_error(
                    "No video stream to sample. For audio use --audio.",
                ));
            }
            let times = self.timestamps(video_duration.or(duration))?;
            answer.frames = Some(times.starts.len());
            answer.duration_s = times.end.or(duration);
            if pictures {
                let (samples, frames) = times.sample(select)?;
                let cols = frames.len().min(4);
                answer.sheet = Some(self.sheet(&frames, cols)?);
                answer.columns = Some(cols);
                answer.samples = samples;
            }
            if req.motion {
                answer.motion = Some(self.motion(&times)?);
            }
        }
        if req.audio || video.is_none() {
            let (audio_report, decoded_audio_s) = self.audio(audio)?;
            if answer.duration_s.is_none() {
                answer.duration_s = decoded_audio_s;
            }
            answer.audio = Some(audio_report);
        }
        Ok(())
    }

    // Stream presentation timestamps line-by-line so a missing/zero container duration header
    // cannot bypass the 30-minute or 60,000-frame limits before decoding finishes.
    fn timestamps(&self, duration: Option<f64>) -> Result<Times, Error> {
        let mut cmd = Media::new(&self.ffprobe);
        cmd.args([
            "-v",
            "error",
            "-threads",
            "1",
            "-select_streams",
            "V:0",
            "-show_frames",
            "-show_entries",
            "frame=media_type,width,height,pix_fmt,best_effort_timestamp_time,duration_time,pkt_duration_time",
            "-of",
            "compact=p=0:nk=0",
        ])
        .input(&self.source);
        let mut child = cmd.piped().map_err(failed)?;
        let stderr = child.stderr.take().expect("piped stderr");
        let stdout = child.stdout.take().expect("piped stdout");
        let mut builder = TimesBuilder::default();
        let (stream_res, err_res) = std::thread::scope(|scope| {
            let errors = scope.spawn(move || read_bounded(stderr, STDERR_LIMIT));
            let res = (|| -> Result<(), Error> {
                let mut reader = io::BufReader::new(stdout);
                let mut line = Vec::new();
                let mut seen = 0usize;
                loop {
                    line.clear();
                    let remaining = (TIMESTAMPS_LIMIT + 1).saturating_sub(seen);
                    let read = reader
                        .by_ref()
                        .take(remaining as u64)
                        .read_until(b'\n', &mut line)
                        .map_err(failed)?;
                    if read == 0 {
                        break;
                    }
                    seen += read;
                    if seen > TIMESTAMPS_LIMIT {
                        return Err(media_error(
                            "Inspection exceeded its local analysis limit. Choose a shorter clip.",
                        ));
                    }
                    let text = String::from_utf8_lossy(&line);
                    builder.push_line(text.trim_end_matches(['\r', '\n']))?;
                }
                Ok(())
            })();
            if res.is_err() {
                let _ = child.kill();
            }
            let err = errors.join().expect("read diagnostics");
            (res, err)
        });
        let status = child.wait().map_err(failed)?;
        let err = err_res.map_err(failed)?;
        stream_res?;
        if err.len() > STDERR_LIMIT {
            return Err(media_error(
                "Inspection exceeded its local analysis limit. Choose a shorter clip.",
            ));
        }
        if !status.success() {
            return Err(ffmpeg_failed(&err));
        }
        builder.finish(duration)
    }

    fn decoder(&self) -> Media {
        let mut cmd = Media::new(&self.ffmpeg);
        cmd.args([
            "-hide_banner",
            "-nostdin",
            "-nostats",
            "-filter_threads",
            "1",
            "-threads",
            "1",
        ])
        .input(&self.source);
        cmd
    }

    // Match the digest prefix used by purge::forget_derived. Render a new artifact in the same
    // vault and atomically replace it only after ffmpeg succeeds. Paths are never caller supplied.
    fn artifact(&self, key: &str, filter: &str, audio: bool) -> Result<PathBuf, Error> {
        let mut hasher = Sha256::new();
        hasher.update(format!(
            "inspect-v1/{key}/{}:{filter}",
            self.ffmpeg.display()
        ));
        if let Ok(meta) = self.ffmpeg.metadata() {
            hasher.update(format!("{}-{:?}", meta.len(), meta.modified().ok()));
        }
        let suffix = hex::encode(hasher.finalize());
        let dest = self
            .cache
            .join(format!("{}-inspect-{suffix}.png", self.digest));
        match fs::create_dir(&self.cache) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(failed(e)),
        }
        if !fs::symlink_metadata(&self.cache).map_err(failed)?.is_dir() {
            return Err(media_error(
                "The project preview store must be a local directory.",
            ));
        }
        if fs::symlink_metadata(&dest).is_ok_and(|m| m.is_file() && m.len() > 0) {
            return Ok(dest);
        }
        let temp = tempfile::Builder::new()
            .suffix(".png")
            .tempfile_in(&self.cache)
            .map_err(failed)?
            .into_temp_path();
        let mut cmd = self.decoder();
        cmd.args(["-v", "error", "-y"]);
        if audio {
            cmd.args([
                "-filter_complex_threads",
                "1",
                "-filter_complex",
                filter,
                "-map",
                "[wave]",
            ]);
        } else {
            cmd.args(["-map", "0:V:0", "-vf", filter]);
        }
        cmd.args(["-frames:v", "1", "-threads", "1", "-update", "1"])
            .arg(temp.as_os_str());
        capture(&mut cmd, 1024, false)?;
        if fs::metadata(&temp).map_err(failed)?.len() == 0 {
            return Err(media_error(
                "The decoder did not produce the requested picture.",
            ));
        }
        temp.persist(&dest).map_err(|e| failed(e.error))?;
        Ok(dest)
    }

    fn sheet(&self, frames: &[usize], columns: usize) -> Result<PathBuf, Error> {
        let pick = frames
            .iter()
            .map(|n| format!("eq(n,{n})"))
            .collect::<Vec<_>>()
            .join("+");
        let rows = frames.len().div_ceil(columns);
        let width = if frames.len() == 1 { 960 } else { 320 };
        let height = width * 9 / 16;
        let filter = format!(
            "select='{pick}',scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,tile={columns}x{rows}:nb_frames={}:padding=2",
            frames.len()
        );
        self.artifact("frames", &filter, false)
    }

    fn audio(&self, stream: Option<&serde_json::Value>) -> Result<(Audio, Option<f64>), Error> {
        let mut audio = Audio {
            present: stream.is_some(),
            channels: None,
            sample_rate: None,
            peak_dbfs: None,
            integrated_lufs: None,
            silence_s: None,
            waveform: None,
        };
        let Some(stream) = stream else {
            return Ok((audio, None));
        };
        audio.channels = numeric(&stream["channels"]).map(|n| n as u32);
        audio.sample_rate = numeric(&stream["sample_rate"]).map(|n| n as u32);
        // Cap decoded audio slightly past 30 minutes so missing or forged duration headers can
        // never decode unbounded streams, then reject if actual decoded time exceeds MAX_SECONDS.
        let decode_cap = format!("{:.3}", MAX_SECONDS + 1.0);
        let (progress, bytes) = capture_both(
            self.decoder().args([
                "-map",
                "0:a:0",
                "-t",
                &decode_cap,
                "-af",
                "silencedetect=noise=-50dB:d=0.25,ebur128=peak=sample:framelog=quiet",
                "-v",
                "info",
                "-progress",
                "pipe:1",
                "-f",
                "null",
                "-",
            ]),
            PROGRESS_LIMIT,
            AUDIO_STDERR_LIMIT,
        )?;
        let decoded_s =
            check_audio_duration(progress_seconds(&String::from_utf8_lossy(&progress)))?;
        let log = String::from_utf8_lossy(&bytes);
        let level = |label: &str| {
            log.lines()
                .rev()
                .find_map(|line| line.trim_start().strip_prefix(label))
                .and_then(|rest| rest.split_whitespace().next()?.parse::<f64>().ok())
                .filter(|n| n.is_finite())
        };
        audio.peak_dbfs = level("Peak:");
        audio.integrated_lufs = level("I:");
        audio.silence_s = Some(
            log.lines()
                .filter_map(|line| {
                    line.split_once("silence_duration:")?
                        .1
                        .split_whitespace()
                        .next()?
                        .parse::<f64>()
                        .ok()
                })
                .sum(),
        );
        // Bound both duration and sample rate before showwavespic buffers PCM for rendering.
        let wave_filter = format!(
            "[0:a:0]atrim=duration={MAX_SECONDS},aresample=8000,aformat=channel_layouts=mono,apad=whole_len=1200,showwavespic=s=1200x160:colors=0x49ddd2[wave]"
        );
        audio.waveform = Some(self.artifact("audio", &wave_filter, true)?);
        Ok((audio, decoded_s))
    }

    fn motion(&self, times: &Times) -> Result<Motion, Error> {
        const PIXELS: usize = 32 * 18;
        if times.starts.len() < 2 {
            return Err(media_error("Motion needs at least two frames."));
        }
        let raw = capture(
            self.decoder().args([
                "-v",
                "error",
                "-map",
                "0:V:0",
                "-vf",
                "scale=32:18:flags=area,format=gray",
                "-fps_mode",
                "passthrough",
                "-threads",
                "1",
                "-f",
                "rawvideo",
                "pipe:1",
            ]),
            times.starts.len() * PIXELS,
            false,
        )?;
        if raw.len() != times.starts.len() * PIXELS {
            return Err(media_error(
                "The decoded frame count changed during motion analysis.",
            ));
        }
        let mut changes = vec![0.0];
        for (a, b) in raw
            .chunks_exact(PIXELS)
            .zip(raw.chunks_exact(PIXELS).skip(1))
        {
            let sum: u32 = a
                .iter()
                .zip(b)
                .map(|(x, y)| u32::from(x.abs_diff(*y)))
                .sum();
            changes.push(sum as f64 / (255 * PIXELS) as f64);
        }
        let peak = (1..changes.len())
            .max_by(|&a, &b| changes[a].total_cmp(&changes[b]))
            .expect("two frames");
        let mean = changes.iter().sum::<f64>() / (changes.len() - 1) as f64;
        let cuts = (1..changes.len())
            .filter(|&i| {
                changes[i] > (mean * 3.0).max(0.12)
                    && changes[i] > changes[i - 1]
                    && changes.get(i + 1).is_none_or(|&v| v <= changes[i])
            })
            .take(32)
            .map(|i| times.starts[i])
            .collect();
        Ok(Motion {
            mean_change: mean,
            peak_frame: peak,
            peak_time_s: times.starts[peak],
            peak_change: changes[peak],
            possible_cuts_s: cuts,
        })
    }
}

struct Times {
    starts: Vec<f64>,
    end: Option<f64>,
}

#[derive(Default)]
struct TimesBuilder {
    starts: Vec<f64>,
    first: Option<f64>,
    last_pts: Option<f64>,
    last_duration: Option<f64>,
    layout: Option<(Option<String>, Option<String>, Option<String>)>,
}

fn layout_matches(
    prev: &(Option<String>, Option<String>, Option<String>),
    current: (Option<&str>, Option<&str>, Option<&str>),
) -> bool {
    prev.0.as_deref() == current.0
        && prev.1.as_deref() == current.1
        && prev.2.as_deref() == current.2
}

impl TimesBuilder {
    fn push_line(&mut self, line: &str) -> Result<(), Error> {
        if !(line.starts_with("media_type=video") || line.contains("best_effort_timestamp_time=")) {
            return Ok(());
        }
        // Reinitializing an ffmpeg filter resets select's n counter and drops partial tiles.
        // A sheet with plausible but wrong cells is worse than an explicit refusal.
        let prop = |key: &str| line.split('|').find_map(|v| v.strip_prefix(key));
        let current = (prop("width="), prop("height="), prop("pix_fmt="));
        match &self.layout {
            Some(prev) if !layout_matches(prev, current) => {
                return Err(media_error(
                    "The picture size or pixel format changes mid-stream. Inspect a constant-format clip.",
                ));
            }
            None => {
                self.layout = Some((
                    current.0.map(str::to_owned),
                    current.1.map(str::to_owned),
                    current.2.map(str::to_owned),
                ));
            }
            Some(_) => {}
        }
        let read = |field: &str| {
            line.split('|')
                .find_map(|item| item.strip_prefix(field))?
                .parse::<f64>()
                .ok()
                .filter(|value| value.is_finite())
        };
        let pts = read("best_effort_timestamp_time=")
            .ok_or_else(|| media_error("The video lacks a presentation timestamp."))?;
        if self.last_pts.is_some_and(|last| last >= pts) {
            return Err(media_error(
                "Frame timestamps are ambiguous. Cannot sample this take exactly.",
            ));
        }
        self.last_pts = Some(pts);
        let first = *self.first.get_or_insert(pts);
        let rel = ((pts - first) * 1_000_000.0).round() / 1_000_000.0;
        let frame_duration = read("duration_time=")
            .or_else(|| read("pkt_duration_time="))
            .filter(|s| *s > 0.0);
        if rel >= MAX_SECONDS || frame_duration.is_some_and(|d| rel + d > MAX_SECONDS) {
            return Err(media_error(
                "Choose a clip of at most 30 minutes for local inspection.",
            ));
        }
        if self.starts.len() >= MAX_FRAMES {
            return Err(media_error(
                "Choose a take with no more than 60,000 frames.",
            ));
        }
        self.starts.push(rel);
        self.last_duration = frame_duration;
        Ok(())
    }

    fn finish(self, duration: Option<f64>) -> Result<Times, Error> {
        let Some(&last) = self.starts.last() else {
            return Err(media_error("No decodable video frames."));
        };
        let duration = duration.filter(|s| *s > 0.0);
        if duration.is_some_and(|s| s > MAX_SECONDS) {
            return Err(media_error(
                "Choose a clip of at most 30 minutes for local inspection.",
            ));
        }
        let end = duration
            .filter(|&s| s > last)
            .or_else(|| self.last_duration.map(|d| last + d));
        if last >= MAX_SECONDS || end.is_some_and(|s| s > MAX_SECONDS) {
            return Err(media_error(
                "Choose a clip of at most 30 minutes for local inspection.",
            ));
        }
        Ok(Times {
            starts: self.starts,
            end,
        })
    }
}

impl Times {
    #[cfg(test)]
    fn read(lines: &str, duration: Option<f64>) -> Result<Self, Error> {
        let mut builder = TimesBuilder::default();
        for line in lines.lines() {
            builder.push_line(line)?;
        }
        builder.finish(duration)
    }

    fn sample(&self, selection: Selection) -> Result<(Vec<Sample>, Vec<usize>), Error> {
        let count = self.starts.len();
        let spread = |n: usize| {
            (0..n)
                .map(|i| (i * (count - 1) / (n - 1).max(1), None))
                .collect::<Vec<_>>()
        };
        let wanted = match selection {
            Selection::Auto => spread(count.min(6)),
            Selection::Spread(n) if n > count => {
                return Err(invalid(format!(
                    "Only {count} frames available. Request fewer samples."
                )));
            }
            Selection::Spread(n) => spread(n),
            Selection::Frame(i) if i >= count => {
                return Err(invalid(format!(
                    "Frame {i} is outside the take. Valid frame indices are 0 through {}.",
                    count - 1
                )));
            }
            Selection::Frame(i) => vec![(i, None)],
            Selection::At(times) => {
                let mut result = Vec::new();
                for t in times {
                    if self.end.map_or(t > self.starts[count - 1], |end| t >= end) {
                        return Err(invalid(format!(
                            "Time {t} s is outside the known presentation range."
                        )));
                    }
                    let i = self
                        .starts
                        .partition_point(|&time| time <= t)
                        .saturating_sub(1);
                    result.push((i, Some(t)));
                }
                result
            }
        };
        let mut frames: Vec<_> = wanted.iter().map(|(i, _)| *i).collect();
        frames.sort_unstable();
        frames.dedup();
        let samples = wanted
            .into_iter()
            .map(|(frame, requested_s)| Sample {
                requested_s,
                frame,
                time_s: self.starts[frame],
                cell: frames.binary_search(&frame).expect("selected frame"),
            })
            .collect();
        Ok((samples, frames))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variable_rate_offset_and_repeated_requests() {
        let times = Times::read("best_effort_timestamp_time=2.1|duration_time=0.1\nbest_effort_timestamp_time=2.2|duration_time=0.5\nbest_effort_timestamp_time=2.7|duration_time=0.25",None).unwrap();
        assert_eq!(times.starts, [0.0, 0.1, 0.6]);
        let (samples, frames) = times
            .sample(Selection::At(vec![0.6, 0.598, 0.11, 0.0]))
            .unwrap();
        assert_eq!(frames, [0, 1, 2]);
        assert_eq!(
            samples.iter().map(|s| s.cell).collect::<Vec<_>>(),
            [2, 1, 1, 0]
        );
        assert!(times.sample(Selection::At(vec![0.85])).is_err());
        assert!(times.sample(Selection::Frame(3)).is_err());
        assert!(times.sample(Selection::Spread(4)).is_err());
        assert_eq!(times.sample(Selection::Spread(2)).unwrap().1, [0, 2]);
    }

    #[test]
    fn refuse_ambiguous_pts_instead_of_guessing() {
        for text in [
            "",
            "best_effort_timestamp_time=N/A",
            "media_type=video|duration_time=0.2\nbest_effort_timestamp_time=1",
            "best_effort_timestamp_time=1\nbest_effort_timestamp_time=1",
            "best_effort_timestamp_time=0\nbest_effort_timestamp_time=1900",
            "width=160|best_effort_timestamp_time=0\nwidth=320|best_effort_timestamp_time=1",
        ] {
            assert!(Times::read(text, None).is_err());
        }
        for text in ["-1", "NaN", "", "inf", "5ms"] {
            assert!(seconds(text).is_err());
        }
        assert_eq!(seconds("0.125s").unwrap(), 0.125);
    }

    #[test]
    fn missing_or_zero_container_duration_enforces_30_minute_decode_guard() {
        // Zero and missing container duration headers must be treated as unknown rather than 0 s.
        assert_eq!(positive_seconds(&serde_json::json!(0)), None);
        assert_eq!(positive_seconds(&serde_json::json!("0.000000")), None);
        assert_eq!(positive_seconds(&serde_json::Value::Null), None);

        // Decoded timestamps exceeding 30 minutes must fail immediately during streaming decode
        // even when format.duration is missing (None) or zero (Some(0.0)).
        let over_limit_pts = "best_effort_timestamp_time=10.0|duration_time=0.5\nbest_effort_timestamp_time=1810.5|duration_time=0.5";
        for container_duration in [None, Some(0.0)] {
            assert!(Times::read(over_limit_pts, container_duration).is_err());
        }

        // Frame whose PTS + frame duration crosses 30 minutes must also be refused during streaming.
        let over_limit_tail = "best_effort_timestamp_time=0.0|duration_time=0.5\nbest_effort_timestamp_time=1799.5|duration_time=1.0";
        for container_duration in [None, Some(0.0)] {
            assert!(Times::read(over_limit_tail, container_duration).is_err());
        }

        // Streaming builder rejects the offending frame before accepting any later frames.
        let mut builder = TimesBuilder::default();
        builder
            .push_line("best_effort_timestamp_time=5.0|duration_time=0.5")
            .unwrap();
        assert!(
            builder
                .push_line("best_effort_timestamp_time=1805.0|duration_time=0.5")
                .is_err()
        );
        assert_eq!(builder.starts.len(), 1);

        // Decoded audio progress past 30 minutes must be refused even without container duration.
        let long_audio = "out_time_us=1800500000\nprogress=end\n";
        assert!(check_audio_duration(progress_seconds(long_audio)).is_err());
        let ok_audio = "out_time_us=1800000000\nprogress=end\n";
        assert_eq!(
            check_audio_duration(progress_seconds(ok_audio)).unwrap(),
            Some(1800.0)
        );
    }
}
