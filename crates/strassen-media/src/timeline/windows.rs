//! Multi-track editorial compiler, H3 frame-grid alignment helpers (fixing short-shot and
//! pickup rounding-down traps), and double-audio suppression planner (`cl-1845` §4).
use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use super::{
    Clip, ClipAudioMode, EditSourceClip, MAX_ASSEMBLY_PIECES, MAX_SHOT_FRAMES_H3, Rate, Shot, Timeline,
    VideoTrack, name_key,
};
use crate::{FrameGrid, MediaError, Result};

/// What a model makes in one go, and how the next go goes on from it. A model's package says it (`cl-1580`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Goes {
    pub fps: u32,
    /// The frames of one go, those carried into it included.
    pub grid: FrameGrid,
    /// How many frames of the go before are carried into the next.
    pub carries: u32,
}

impl Goes {
    /// None: with these numbers some shot would have a go its model can't make.
    pub fn new(fps: u32, grid: FrameGrid, carries: u32) -> Option<Self> {
        let goes = Self { fps, grid, carries };
        const MOST: u32 = 1 << 14;
        let adds = grid
            .max_frames
            .checked_sub(carries)
            .is_some_and(|adds| adds >= grid.stride);
        if fps == 0
            || grid.stride == 0
            || grid.offset > grid.max_frames
            || grid.max_frames > MOST
            || !adds
        {
            return None;
        }
        let made = |frames: u32| {
            let ends = goes.ends(frames, false);
            let starts = std::iter::once(0).chain(ends.iter().copied());
            starts.zip(&ends).enumerate().all(|(n, (start, &end))| {
                let made = (if n > 0 { carries } else { 0 })
                    + (end - start).next_multiple_of(if n > 0 { grid.stride } else { 1 });
                (grid.min_frames..=grid.max_frames).contains(&made)
                    && made % grid.stride == grid.offset % grid.stride
            })
        };
        (grid.max_frames + 1..=3 * grid.max_frames)
            .all(made)
            .then_some(goes)
    }

    /// The frames one go adds to what it goes on from: whole steps of the grid.
    const fn most_added(&self) -> u32 {
        (self.grid.max_frames - self.carries) / self.grid.stride * self.grid.stride
    }

    /// Where each go of a shot of `frames` ends: as few as fit, about as long as each other, and all
    /// but the last where the model can end one, so that the next takes over exactly what it left.
    pub fn ends(&self, frames: u32, continues: bool) -> Vec<u32> {
        let (step, added) = (self.grid.stride, self.most_added());
        let (offset, most) = if continues {
            (0, added)
        } else {
            (self.grid.offset, self.grid.max_frames)
        };
        let count = 1 + frames.saturating_sub(most).div_ceil(added);
        let mut ends = Vec::with_capacity(count as usize);
        let mut end = 0;
        for left in (2..=count).rev() {
            let (offset, most) = if end == 0 { (offset, most) } else { (0, added) };
            let rest = frames - end;
            let least = rest
                .saturating_sub((left - 1) * added)
                .saturating_sub(offset)
                .div_ceil(step);
            let even = (rest / left)
                .saturating_sub(offset)
                .saturating_add(step / 2)
                / step;
            end += even.max(least).min((most - offset) / step) * step + offset;
            ends.push(end);
        }
        ends.push(frames);
        ends
    }
}

/// Planned MiniMax-H3 frame budget and wire `duration_s` for one concrete `Shot` (`cl-1845` §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ShotFramePlan {
    /// Editorial frames requested (`shot.frames`).
    pub editorial_frames: u32,
    /// Carried context frames (`0` for standalone/edit; `22 | 39 | 56` for `continue_from`).
    pub carried_frames: u32,
    /// Total aligned frames H3 samples (`17n + 5`, in `grid.min_frames..=grid.max_frames`).
    pub total_model_frames: u32,
    /// New frames produced for this shot (`total_model_frames - carried_frames >= editorial_frames`).
    pub new_model_frames: u32,
    /// Tail padding frames discarded by `Clip` slicing (`new_model_frames - editorial_frames`).
    pub padded_frames: u32,
    /// True when this shot executes `_/minimax-h3/edit` (`duration_s` inferred from plate).
    pub is_edit: bool,
}

impl ShotFramePlan {
    /// Plan a standalone `_/minimax-h3/generate` shot (`1..=grid.max_frames`).
    pub fn for_standalone(editorial_frames: u32, goes: &Goes) -> Result<Self> {
        if editorial_frames == 0 || editorial_frames > goes.grid.max_frames {
            return Err(MediaError::Config(format!(
                "Standalone shot frames {editorial_frames} must be in 1..={}.",
                goes.grid.max_frames
            )));
        }
        let total = goes.grid.align_clamped(editorial_frames);
        Ok(Self {
            editorial_frames,
            carried_frames: 0,
            total_model_frames: total,
            new_model_frames: total,
            padded_frames: total - editorial_frames,
            is_edit: false,
        })
    }

    /// Plan a `continue_from` `_/minimax-h3/generate` shot (`1..=(grid.max_frames - carried_frames)`).
    /// Rounds new frames UP to a whole `grid.stride` (17) multiple and enforces `total >= grid.min_frames`,
    /// preventing `pickup_sample_frames` from rounding down (e.g. `240` frames -> `255` new frames -> `10.625 s`,
    /// never `10.0 s` which rounds down to `238 < 240`).
    pub fn for_continued(editorial_frames: u32, carried_frames: u32, goes: &Goes) -> Result<Self> {
        let max_new = goes.grid.max_frames.saturating_sub(carried_frames);
        if editorial_frames == 0 || editorial_frames > max_new {
            return Err(MediaError::Config(format!(
                "Continued shot frames {editorial_frames} exceeds max {max_new} ({} - {carried_frames} carried).",
                goes.grid.max_frames
            )));
        }
        if carried_frames == 0
            || carried_frames % goes.grid.stride != goes.grid.offset % goes.grid.stride
        {
            return Err(MediaError::Config(format!(
                "Carried frames {carried_frames} is not aligned to H3's {}n + {} grid.",
                goes.grid.stride, goes.grid.offset
            )));
        }
        let rounded_new = editorial_frames.div_ceil(goes.grid.stride) * goes.grid.stride;
        // Match H3's `GenerateInput.duration_s >= 5.0` minimum (7 chunks = 119 new frames on H3's
        // 17n+5 grid) so `binder::rows()` never clamps `duration_s` above `ShotTake.model_frames`.
        let min_new = (goes.grid.min_frames.saturating_sub(goes.grid.offset) / goes.grid.stride)
            * goes.grid.stride;
        let new_frames = rounded_new.max(min_new);
        let total = carried_frames.saturating_add(new_frames).max(goes.grid.min_frames);
        if total > goes.grid.max_frames {
            return Err(MediaError::Config(format!(
                "Aligned continued shot total {total} exceeds {}.",
                goes.grid.max_frames
            )));
        }
        let new_model_frames = total - carried_frames;
        debug_assert!(new_model_frames >= editorial_frames);
        Ok(Self {
            editorial_frames,
            carried_frames,
            total_model_frames: total,
            new_model_frames,
            padded_frames: new_model_frames - editorial_frames,
            is_edit: false,
        })
    }

    /// Plan an `_/minimax-h3/edit` shot (crops back to exact plate length `editorial_frames`).
    pub fn for_edit(editorial_frames: u32, goes: &Goes) -> Result<Self> {
        if editorial_frames == 0 || editorial_frames > goes.grid.max_frames {
            return Err(MediaError::Config(format!(
                "Edit shot frames {editorial_frames} must be in 1..={}.",
                goes.grid.max_frames
            )));
        }
        let total = goes.grid.align_clamped(editorial_frames);
        Ok(Self {
            editorial_frames,
            carried_frames: 0,
            total_model_frames: total,
            new_model_frames: editorial_frames,
            padded_frames: total - editorial_frames,
            is_edit: true,
        })
    }

    /// Plan a `Shot` according to whether it is an Edit shot, Continued shot, or Standalone shot.
    pub fn for_shot(shot: &Shot, goes: &Goes, is_edit: bool) -> Result<Self> {
        if is_edit {
            Self::for_edit(shot.frames, goes)
        } else if let Some(cf) = &shot.continue_from {
            Self::for_continued(shot.frames, cf.carried_frames, goes)
        } else {
            Self::for_standalone(shot.frames, goes)
        }
    }

    /// Exact wire `duration_s` to send to MiniMax-H3 (`None` for Edit shots, which infer length from `plate`):
    /// - Standalone: `(total_model_frames / fps).clamp(5.0, 15.0)` — guards `< 5.0 s` / `> 15.0 s` and aligns `1..=362`.
    /// - Continued: `(new_model_frames / fps).clamp(5.0, 15.0)` — matches H3 `5.0..=15.0` (`119 -> 5.0 s`) and prevents
    ///   `pickup_sample_frames` from rounding down!
    pub fn wire_duration_s(self, fps: u32) -> Option<f64> {
        if self.is_edit {
            return None;
        }
        let fps_f = f64::from(fps.max(1));
        if self.carried_frames > 0 {
            Some((f64::from(self.new_model_frames) / fps_f).clamp(5.0, 15.0))
        } else {
            Some((f64::from(self.total_model_frames) / fps_f).clamp(5.0, 15.0))
        }
    }
}

/// Source of one atomic video piece in the compiled multi-track delivery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VideoPieceSource {
    Shot { shot_id: String },
    EditSource { edit_source_id: String },
}

/// One coalesced video piece delivering `[start, end)` frames from `source` to `[at, at + len)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VideoPiece {
    pub source: VideoPieceSource,
    /// Output timeline start frame.
    pub at: u32,
    /// Local editorial start frame inside `source` (`content_offset_frames` is added at assembly for shots).
    pub start: u32,
    /// Local editorial end frame inside `source` (exclusive).
    pub end: u32,
}

impl VideoPiece {
    pub fn len(&self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}

/// Source of one atomic audio piece on the Bed Bus or V2 Mix Overlay Bus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AudioPieceSource {
    Shot { shot_id: String },
    EditSource { edit_source_id: String },
    Silence,
}

/// One coalesced audio piece on the Bed Bus or V2 Overlay Bus.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AudioPiece {
    pub source: AudioPieceSource,
    /// Output timeline start frame.
    pub at: u32,
    /// Local start frame inside `source` (0 for `Silence`).
    pub start: u32,
    /// Local end frame inside `source` (exclusive; `len` for `Silence`).
    pub end: u32,
    /// Gain in dB (`0.0` for unity).
    pub gain_db: f64,
    /// True when this piece was split at a non-contiguous hard-cut splice boundary at its start.
    pub fade_in: bool,
    /// True when this piece ends at a non-contiguous hard-cut splice boundary.
    pub fade_out: bool,
}

impl AudioPiece {
    pub fn len(&self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}

/// One unmuted time-aligned `AudioTrackClip` scheduled on an audio lane.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AudioLaneClip {
    pub audio_clip_id: String,
    pub sha256: String,
    pub at: u32,
    pub start_s: f64,
    pub end_s: f64,
    pub gain_db: f64,
}

/// One unmuted time-aligned audio lane (`0..4`) mixed into the final output.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AudioLane {
    pub lane: u8,
    pub clips: Vec<AudioLaneClip>,
}

/// Exact `[source_start, source_end)` plate specification for an Edit Shot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EditPlateSpec {
    pub shot_id: String,
    pub edit_source_id: String,
    pub sha256: String,
    pub source_start: u32,
    pub source_end: u32,
    pub timeline_at: u32,
}

/// Compiled multi-track editorial assembly plan (`V2 > V1 > EditSource` video + Bed Bus + V2 Mix + Audio lanes).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AssemblyPlan {
    pub fps: Rate,
    pub frames: u32,
    pub edit_sources: Vec<EditSourceClip>,
    pub edit_plates: BTreeMap<String, EditPlateSpec>,
    pub video_pieces: Vec<VideoPiece>,
    pub bed_audio: Vec<AudioPiece>,
    pub v2_mix_audio: Vec<AudioPiece>,
    pub audio_lanes: Vec<AudioLane>,
    /// Shot IDs required to assemble the final movie (in deterministic order).
    pub required_shots: Vec<String>,
    /// Planned H3 frame budgets per required shot.
    pub shot_plans: BTreeMap<String, ShotFramePlan>,
}

impl Timeline {
    /// Where a frame lies, to the tenth of a second.
    fn seconds(&self, frame: u32) -> f64 {
        (f64::from(frame) * f64::from(self.fps.den) / f64::from(self.fps.num) * 10.0).round() / 10.0
    }

    /// Compile the v2 timeline into a validated multi-track `AssemblyPlan` via an `O(C log C)`
    /// boundary sweep (`cl-1845` §4.2).
    pub fn compile_assembly(&self, goes: &Goes) -> Result<AssemblyPlan> {
        self.compile(goes, None)
    }

    /// What `only` these shots need to be made, whatever is missing elsewhere: no film can be put together of it.
    pub fn compile_shots(&self, goes: &Goes, only: &BTreeSet<String>) -> Result<AssemblyPlan> {
        self.compile(goes, Some(only))
    }

    fn compile(&self, goes: &Goes, only: Option<&BTreeSet<String>>) -> Result<AssemblyPlan> {
        self.validate()?;

        let shot_map: BTreeMap<String, &Shot> = self
            .shots
            .iter()
            .map(|s| (name_key(&s.id), s))
            .collect();

        let has_generated_clips = !self.clips.is_empty();
        if has_generated_clips && !self.fps.equals_int(goes.fps) {
            return Err(MediaError::Config(format!(
                "This model needs a timeline of {} fps.",
                goes.fps
            )));
        }

        // Map Edit shots to their exact EditSourceClip plates.
        let mut edit_plates: BTreeMap<String, EditPlateSpec> = BTreeMap::new();
        for clip in self.clips.iter().filter(|c| c.track == VideoTrack::V1) {
            let c_start = clip.at;
            let c_end = clip.end_at();
            if let Some(es) = self
                .edit_sources
                .iter()
                .find(|es| c_start >= es.at && c_end <= es.end_at())
            {
                let shot = shot_map[&name_key(&clip.shot_id)];
                let src_start = es.start + (c_start - es.at);
                let src_end = es.start + (c_end - es.at);
                edit_plates.insert(
                    shot.id.clone(),
                    EditPlateSpec {
                        shot_id: shot.id.clone(),
                        edit_source_id: es.id.clone(),
                        sha256: es.sha256.clone(),
                        source_start: src_start,
                        source_end: src_end,
                        timeline_at: c_start,
                    },
                );
            }
        }

        // Collect all boundary points for video and audio event sweeps.
        let mut video_bounds = BTreeSet::from([0u32, self.frames]);
        for c in &self.clips {
            video_bounds.insert(c.at);
            video_bounds.insert(c.end_at());
        }
        for es in &self.edit_sources {
            video_bounds.insert(es.at);
            video_bounds.insert(es.end_at());
        }
        let video_points: Vec<u32> = video_bounds.into_iter().collect();

        // Active unmuted `feed_to_model` audio track intervals (for double-audio suppression).
        let unmuted_fed_audio: Vec<(u32, u32)> = self
            .audio_tracks
            .iter()
            .filter(|a| a.feed_to_model && !a.muted)
            .map(|a| a.output_interval(self.fps, self.frames))
            .filter(|(s, e)| s < e)
            .collect();

        let mut audio_bounds: BTreeSet<u32> = video_points.iter().copied().collect();
        for &(s, e) in &unmuted_fed_audio {
            audio_bounds.insert(s);
            audio_bounds.insert(e);
        }
        let audio_points: Vec<u32> = audio_bounds.into_iter().collect();

        let find_clip = |track: VideoTrack, a: u32, b: u32| -> Option<&Clip> {
            self.clips
                .iter()
                .find(|c| c.track == track && c.at <= a && b <= c.end_at())
        };
        let find_edit_source = |a: u32, b: u32| -> Option<&EditSourceClip> {
            self.edit_sources
                .iter()
                .find(|es| es.at <= a && b <= es.end_at())
        };

        // 1. Video sweep (strict Z-order: V2 > V1 > EditSource) + coalescing.
        let mut video_pieces: Vec<VideoPiece> = Vec::new();
        let mut required_set: BTreeSet<String> = BTreeSet::new();

        for seg in video_points.windows(2) {
            let (a, b) = (seg[0], seg[1]);
            if a == b {
                continue;
            }
            let piece = if let Some(c2) = find_clip(VideoTrack::V2, a, b) {
                let shot = shot_map[&name_key(&c2.shot_id)];
                required_set.insert(shot.id.clone());
                VideoPiece {
                    source: VideoPieceSource::Shot { shot_id: shot.id.clone() },
                    at: a,
                    start: c2.start + (a - c2.at),
                    end: c2.start + (b - c2.at),
                }
            } else if let Some(c1) = find_clip(VideoTrack::V1, a, b) {
                let shot = shot_map[&name_key(&c1.shot_id)];
                required_set.insert(shot.id.clone());
                VideoPiece {
                    source: VideoPieceSource::Shot { shot_id: shot.id.clone() },
                    at: a,
                    start: c1.start + (a - c1.at),
                    end: c1.start + (b - c1.at),
                }
            } else if let Some(es) = find_edit_source(a, b) {
                VideoPiece {
                    source: VideoPieceSource::EditSource {
                        edit_source_id: es.id.clone(),
                    },
                    at: a,
                    start: es.start + (a - es.at),
                    end: es.start + (b - es.at),
                }
            } else if only.is_some() {
                continue;
            } else {
                return Err(MediaError::Config(format!(
                    "There's nothing on the timeline from {} s to {} s. Add a shot there, or close the gap.",
                    self.seconds(a),
                    self.seconds(b)
                )));
            };

            if let Some(last) = video_pieces.last_mut()
                && last.source == piece.source
                && last.end == piece.start
            {
                last.end = piece.end;
            } else {
                video_pieces.push(piece);
            }
        }

        if video_pieces.len() > MAX_ASSEMBLY_PIECES {
            return Err(MediaError::Config(format!(
                "Timeline requires {} video pieces, exceeding the {MAX_ASSEMBLY_PIECES}-piece FFmpeg decoder budget.",
                video_pieces.len()
            )));
        }

        // 2. Audio Bed Bus + V2 Mix Overlay Bus sweep with double-audio suppression.
        // Mirrors `prepare_shot_inputs` (auto-enabling `hear_source_audio = true` under an
        // overlapping `feed_to_model` audio track unless explicitly `Some(false)`) and MiniMax-H3's
        // wire defaults (`GenerateInput.generate_audio = true`, `EditInput.generate_audio = false`).
        let is_suppressed = |shot: &Shot, a: u32, b: u32| -> bool {
            shot.hear_source_audio != Some(false)
                && !shot
                    .generate_audio
                    .unwrap_or(!edit_plates.contains_key(&shot.id))
                && unmuted_fed_audio
                    .iter()
                    .any(|&(as_, ae)| as_ <= a && b <= ae)
        };

        let mut bed_audio: Vec<AudioPiece> = Vec::new();
        let mut v2_mix_audio: Vec<AudioPiece> = Vec::new();
        let mut any_v2_mix = false;

        for seg in audio_points.windows(2) {
            let (a, b) = (seg[0], seg[1]);
            if a == b {
                continue;
            }
            let len = b - a;
            let c1 = find_clip(VideoTrack::V1, a, b);
            let c2 = find_clip(VideoTrack::V2, a, b);
            let es = find_edit_source(a, b);

            // Base layer: EditSource (if retain_audio && not overridden by Edit shot's generate_audio) > V1 shot > Silence
            let base = if let Some(es) = es.filter(|e| e.retain_audio)
                && c1.is_none_or(|c| shot_map[&name_key(&c.shot_id)].generate_audio != Some(true))
            {
                AudioPiece {
                    source: AudioPieceSource::EditSource {
                        edit_source_id: es.id.clone(),
                    },
                    at: a,
                    start: es.start + (a - es.at),
                    end: es.start + (b - es.at),
                    gain_db: 0.0,
                    fade_in: false,
                    fade_out: false,
                }
            } else if let Some(c1) = c1
                && matches!(
                    c1.effective_audio_mode(),
                    ClipAudioMode::UseShot | ClipAudioMode::Replace | ClipAudioMode::Mix
                )
            {
                let shot = shot_map[&name_key(&c1.shot_id)];
                if is_suppressed(shot, a, b) {
                    AudioPiece {
                        source: AudioPieceSource::Silence,
                        at: a,
                        start: 0,
                        end: len,
                        gain_db: 0.0,
                        fade_in: false,
                        fade_out: false,
                    }
                } else {
                    required_set.insert(shot.id.clone());
                    AudioPiece {
                        source: AudioPieceSource::Shot { shot_id: shot.id.clone() },
                        at: a,
                        start: c1.start + (a - c1.at),
                        end: c1.start + (b - c1.at),
                        gain_db: c1.audio_gain_db.unwrap_or(0.0),
                        fade_in: false,
                        fade_out: false,
                    }
                }
            } else {
                AudioPiece {
                    source: AudioPieceSource::Silence,
                    at: a,
                    start: 0,
                    end: len,
                    gain_db: 0.0,
                    fade_in: false,
                    fade_out: false,
                }
            };

            let mut bed_piece = base;
            let mut overlay_piece = AudioPiece {
                source: AudioPieceSource::Silence,
                at: a,
                start: 0,
                end: len,
                gain_db: 0.0,
                fade_in: false,
                fade_out: false,
            };

            if let Some(c2) = c2 {
                let shot2 = shot_map[&name_key(&c2.shot_id)];
                match c2.effective_audio_mode() {
                    ClipAudioMode::Mute => {}
                    ClipAudioMode::Replace | ClipAudioMode::UseShot => {
                        if is_suppressed(shot2, a, b) {
                            bed_piece = AudioPiece {
                                source: AudioPieceSource::Silence,
                                at: a,
                                start: 0,
                                end: len,
                                gain_db: 0.0,
                                fade_in: false,
                                fade_out: false,
                            };
                        } else {
                            required_set.insert(shot2.id.clone());
                            bed_piece = AudioPiece {
                                source: AudioPieceSource::Shot { shot_id: shot2.id.clone() },
                                at: a,
                                start: c2.start + (a - c2.at),
                                end: c2.start + (b - c2.at),
                                gain_db: c2.audio_gain_db.unwrap_or(0.0),
                                fade_in: false,
                                fade_out: false,
                            };
                        }
                    }
                    ClipAudioMode::Mix => {
                        if !is_suppressed(shot2, a, b) {
                            required_set.insert(shot2.id.clone());
                            any_v2_mix = true;
                            overlay_piece = AudioPiece {
                                source: AudioPieceSource::Shot { shot_id: shot2.id.clone() },
                                at: a,
                                start: c2.start + (a - c2.at),
                                end: c2.start + (b - c2.at),
                                gain_db: c2.audio_gain_db.unwrap_or(0.0),
                                fade_in: false,
                                fade_out: false,
                            };
                        }
                    }
                }
            }

            push_coalesced_audio(&mut bed_audio, bed_piece);
            push_coalesced_audio(&mut v2_mix_audio, overlay_piece);
        }

        if !any_v2_mix {
            v2_mix_audio.clear();
        }
        mark_splice_ramps(&mut bed_audio);
        mark_splice_ramps(&mut v2_mix_audio);

        // 3. Unmuted AudioTrackClip lanes.
        let mut lanes_map: BTreeMap<u8, Vec<AudioLaneClip>> = BTreeMap::new();
        for clip in self.audio_tracks.iter().filter(|a| !a.muted) {
            lanes_map.entry(clip.lane).or_default().push(AudioLaneClip {
                audio_clip_id: clip.id.clone(),
                sha256: clip.sha256.clone(),
                at: clip.at,
                start_s: clip.start_s,
                end_s: clip.end_s,
                gain_db: clip.gain_db,
            });
        }
        let mut audio_lanes = Vec::with_capacity(lanes_map.len());
        for (lane, mut clips) in lanes_map {
            clips.sort_by_key(|c| c.at);
            audio_lanes.push(AudioLane { lane, clips });
        }

        // 4. Validate required shots have non-empty prompts & compute H3 frame plans.
        // Include any upstream shots needed to produce required shots.
        let mut all_needed = only.cloned().unwrap_or(required_set);
        let deps = self.dependency_edges();
        let mut changed = only.is_none();
        while changed {
            changed = false;
            for edge in &deps {
                if all_needed.contains(&edge.to_shot) && all_needed.insert(edge.from_shot.clone()) {
                    changed = true;
                }
            }
        }

        let mut shot_plans = BTreeMap::new();
        let required_shots: Vec<String> = all_needed.into_iter().collect();
        for shot_id in &required_shots {
            let shot = shot_map[&name_key(shot_id)];
            if shot.prompt.trim().is_empty() {
                return Err(MediaError::Config(format!(
                    "{} needs a prompt before rendering.",
                    shot.called()
                )));
            }
            if shot.frames > MAX_SHOT_FRAMES_H3 {
                return Err(MediaError::Config(format!(
                    "{} is {} s long. Beside other shots it can be 15 s at most: shorten it first.",
                    shot.called(),
                    self.seconds(shot.frames)
                )));
            }
            let is_edit = edit_plates.contains_key(&shot.id);
            let frame_plan = ShotFramePlan::for_shot(shot, goes, is_edit)?;
            shot_plans.insert(shot.id.clone(), frame_plan);
        }

        Ok(AssemblyPlan {
            fps: self.fps,
            frames: self.frames,
            edit_sources: self.edit_sources.clone(),
            edit_plates,
            video_pieces,
            bed_audio,
            v2_mix_audio,
            audio_lanes,
            required_shots,
            shot_plans,
        })
    }
}

fn push_coalesced_audio(bus: &mut Vec<AudioPiece>, piece: AudioPiece) {
    if let Some(last) = bus.last_mut()
        && last.source == piece.source
        && (last.gain_db - piece.gain_db).abs() <= 1e-9
    {
        match (&last.source, &piece.source) {
            (AudioPieceSource::Silence, AudioPieceSource::Silence) => {
                last.end += piece.len();
                return;
            }
            _ if last.end == piece.start => {
                last.end = piece.end;
                return;
            }
            _ => {}
        }
    }
    bus.push(piece);
}

/// Mark 3 ms micro-ramps ONLY across non-contiguous hard-cut splices (never inside coalesced
/// `EditSource` or continuous `V1` segments).
fn mark_splice_ramps(bus: &mut [AudioPiece]) {
    if bus.len() < 2 {
        return;
    }
    for i in 0..bus.len() - 1 {
        let left_sound = bus[i].source != AudioPieceSource::Silence;
        let right_sound = bus[i + 1].source != AudioPieceSource::Silence;
        if left_sound {
            bus[i].fade_out = true;
        }
        if right_sound {
            bus[i + 1].fade_in = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::H3_DEFAULT_GOES;

    #[test]
    fn numbers_a_model_cant_work_with_make_no_goes() {
        let goes = |least: u32, most: u32, carries: u32| {
            Goes::new(24, FrameGrid::new(17, 5, least, most), carries)
        };
        assert_eq!(goes(124, 362, 22), Some(H3_DEFAULT_GOES));
        assert_eq!(
            (
                goes(124, 362, 24),
                goes(209, 362, 22),
                goes(5, 22, 22),
                goes(5, 22, 5)
            ),
            (
                None,
                None,
                None,
                Some(Goes {
                    fps: 24,
                    grid: FrameGrid::new(17, 5, 5, 22),
                    carries: 5
                })
            )
        );
        assert_eq!(
            (
                Goes::new(0, H3_DEFAULT_GOES.grid, 22),
                Goes::new(24, FrameGrid::new(0, 5, 124, 362), 22)
            ),
            (None, None)
        );
        assert_eq!(
            (goes(124, u32::MAX, 22), goes(124, 362, u32::MAX)),
            (None, None)
        );
    }

    #[test]
    fn a_shot_is_cut_into_as_few_goes_as_fit_each_ending_where_the_model_can() {
        assert_eq!(H3_DEFAULT_GOES.ends(360, false), [360]);
        assert_eq!(
            H3_DEFAULT_GOES.ends(1440, false),
            [294, 583, 872, 1161, 1440]
        );
        for grid in [
            H3_DEFAULT_GOES,
            Goes {
                fps: 25,
                grid: FrameGrid::new(8, 1, 97, 257),
                carries: 25,
            },
        ] {
            for (frames, continues) in
                (1..4000).flat_map(|frames| [(frames, false), (frames, true)])
            {
                let ends = grid.ends(frames, continues);
                assert_eq!(ends.last(), Some(&frames));
                let first = if continues {
                    grid.most_added()
                } else {
                    grid.grid.max_frames
                };
                assert_eq!(
                    ends.len() as u32,
                    1 + frames.saturating_sub(first).div_ceil(grid.most_added())
                );
                let mut from = 0;
                for (n, &to) in ends.iter().enumerate() {
                    let carried = if continues || n > 0 { grid.carries } else { 0 };
                    let made = carried + to - from;
                    assert!(
                        to > from && made <= grid.grid.max_frames,
                        "{frames} {continues}: {ends:?}"
                    );
                    assert!(
                        n + 1 == ends.len() || made == grid.grid.align_clamped(made),
                        "{frames} {continues}: {ends:?}"
                    );
                    from = to;
                }
            }
        }
    }
}
