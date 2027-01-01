//! A run longer than its model makes in one go (`cl-1580`). Its goes are made one after another, each going on from the end of the
//! one before, and the run is in its machine's line again between two of them. The film so far is the run's video after each.
use super::{Run, VideoProgress, VideoSegmentProgress, VideoSegmentStatus};
use crate::{ids::RunId, interface::GoesOn, machine as v1};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::cmp::Ordering;

/// The output a finished go's film comes home as. It takes the place of the run's video once it's here, so what the run has is always here.
pub const FILM: &str = "segment_video";
/// The output each finished go's latents come home as, one an item: a later go goes on from them on any machine.
pub const LATENTS: &str = "segment_latents";
/// A run's revision of what a go made is `attempt * REVISIONS +` its machine's own, so a later go's is always newer.
pub const REVISIONS: u64 = 1 << 20;
/// The `Warning` of a run that ended before its last go, with the film so far as its result.
pub const SHORT: &str = "shot_short";
/// What divides a description into segments.
pub const DIVIDER: &str = "_/prompt-enhancer/divide";
/// Of a sound that a take has already, in a reference of the request that goes on from it: the second of the take at which it began.
pub const BEGAN: &str = "began_s";
/// What looks in the film so far for who comes back into the picture.
pub const FINDER: &str = "_/character/find_in_video";
/// What finds a whole frame that shows what a query says (`cr-580`).
pub const FRAME_FINDER: &str = "_/character/find_frame";
/// Its output: a picture of each of them.
pub const FOUND: &str = "pictures";
/// The `role` of a picture that is of the take itself: whoever it shows comes back.
const RETURNS: &str = "returns";
/// What a go calls the picture of the place.
const PLACE: &str = "setting";
/// Every go after the first is told that it's none of its own.
const GOES_ON: &str = "The same take goes on without a cut. ";

/// Deterministically derive a distinct per-segment seed for `go_idx` from `base_seed` (`cr-710`):
/// segment `0` keeps `base_seed` verbatim, while `go_idx > 0` mixes `(base_seed, go_idx)` via
/// SplitMix64 masked to JS/i64-safe 53-bit non-negative integers so segments 2..N never reuse
/// identical initial Gaussian noise tensors.
pub fn segment_seed(base_seed: u64, go_idx: usize) -> u64 {
    if go_idx == 0 {
        return base_seed;
    }
    let mut z = base_seed.wrapping_add((go_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) & ((1u64 << 53) - 1)
}

/// What holds in the whole shot, as Qwen4 wrote it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Same {
    pub look: String,
    pub people: Vec<String>,
    pub place: String,
    pub light: String,
    pub camera: String,
    pub sound: String,
    pub music: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Segment {
    pub happens: String,
    pub ends: String,
    /// Whom the picture shows at its last moment, by their names in `Same::people`, and whether it shows the place. None: nobody said.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub in_picture: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub place_in_picture: Option<bool>,
}

/// The description, divided over the goes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Divided {
    pub same: Same,
    pub segments: Vec<Segment>,
    /// What a person should know of these words.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// What a take made in several goes keeps of them, so that one can be made again from the end of the one before.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Shot {
    pub same: Same,
    pub segments: Vec<Part>,
    /// How many segments it was asked with.
    pub asked: usize,
}

impl Shot {
    /// As the `result` of the run that made it says it; None: it was made in one.
    pub fn of(result: &Value) -> Option<Self> {
        Self::deserialize(result.get("shot")?).ok()
    }

    /// Whether it ended before its last segment: what builds on a shot doesn't build on this one.
    pub fn short(&self) -> bool {
        self.segments.len() < self.asked
    }
}

/// A finished go, in frames of its take.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Part {
    pub start: u32,
    pub end: u32,
    /// What happens in it, and the moment it ends on.
    pub prompt: String,
    pub ends: String,
    /// Its words as its model got them.
    pub sent: String,
    /// The file it left to go on from (`LATENTS`), by its hash.
    pub latents: Option<String>,
    pub execution_ms: u64,
}

/// A file one of its goes left.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Left {
    pub digest: String,
    pub length: u64,
}

/// A finished go.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Made {
    /// The film so far, and how many frames it has.
    pub film: Left,
    pub frames: u32,
    /// Its end, to go on from. None: it left none, so the next goes on from the film.
    pub latents: Option<Left>,
    /// Its words as they were sent.
    pub prompt: String,
    /// Its machine's own answer, and its time running it.
    pub result: Value,
    pub execution_ms: u64,
    /// The attempt of its run it was made in.
    pub attempt: u32,
}

/// Somebody who comes back into the picture in a go, or the place. Its model has only the last second before it, and makes up anew who isn't
/// in that, so it's shown a still of them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Back {
    /// As `Same` has them.
    entry: String,
    /// What the go calls the still.
    key: String,
    place: bool,
    /// The frames of the film that showed them last.
    from: u32,
    until: u32,
    still: Option<Still>,
}

/// A picture `FINDER` found: item `index` of what its run `run` made.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Still {
    pub run: RunId,
    pub index: u32,
    pub file: Left,
    pub media_type: String,
}

impl Still {
    /// Those that `run`, one of `FINDER`, made, each with the number of whom it shows.
    pub fn of(run: &Run) -> Vec<(usize, Self)> {
        let shows = |index: u32| run.result.as_ref()?.get("of")?.get(index.checked_sub(1)? as usize)?.as_u64();
        run.output.iter().filter(|output| output.name == FOUND).filter_map(|output| {
            let file = Left { digest: output.sha256?.to_string(), length: output.length };
            Some((shows(output.index)? as usize, Self { run: run.id.clone(), index: output.index, file, media_type: output.media_type.clone() }))
        }).collect()
    }
}

/// What a run of several goes keeps beside its request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Goes {
    on: GoesOn,
    /// The field its words are in.
    field: Option<String>,
    /// The request as asked, the whole length in it, and its files.
    asked: Map<String, Value>,
    files: Vec<v1::InputFile>,
    /// The frame each go ends at.
    ends: Vec<u32>,
    /// The most seconds its length takes. A go of the most frames may last a little longer, and is asked for with this.
    takes: Option<f64>,
    /// Its description is still to be divided.
    pub divide: bool,
    /// None: each go gets the words as they are.
    divided: Option<Divided>,
    pub made: Vec<Made>,
    /// Who comes back in the go after this many, once they were looked for.
    #[serde(default)]
    back: Option<(usize, Vec<Back>)>,
    /// The attempt the go in hand is written for; 0: none yet.
    pub ready: u32,
}

impl Goes {
    /// The goes of a call with `payload`, whose words are in `field` and which reads `files`, one up to each of `ends`, each of at most
    /// `takes` seconds. `divide`: its description is divided over them, else each gets it whole.
    pub fn new(on: GoesOn, field: Option<String>, payload: &Map<String, Value>, files: &[v1::InputFile], ends: Vec<u32>, takes: Option<f64>, divide: bool) -> Self {
        let divide = divide && field.is_some();
        Self { on, field, asked: payload.clone(), files: files.to_vec(), ends, takes, divide, divided: None, made: vec![], back: None, ready: 0 }
    }

    /// The request as it was asked, its whole length in it.
    pub fn asked(&self) -> &Map<String, Value> {
        &self.asked
    }

    /// The request's own files.
    pub fn files(&self) -> &[v1::InputFile] {
        &self.files
    }

    /// How many goes it has.
    pub fn count(&self) -> usize {
        self.ends.len()
    }

    /// The frame each of them ends at.
    pub fn ends(&self) -> &[u32] {
        &self.ends
    }

    /// How far they are: those made are kept, and the next is being made.
    pub fn progress(&self) -> VideoProgress {
        let made = self.made.len();
        let segments = std::iter::once(0).chain(self.ends.iter().copied()).zip(&self.ends).enumerate().map(|(n, (from, to))| VideoSegmentProgress {
            from_frame: from.into(),
            to_frame: (*to).into(),
            status: match n.cmp(&made) {
                Ordering::Less => VideoSegmentStatus::Completed,
                Ordering::Equal => VideoSegmentStatus::InProgress,
                Ordering::Greater => VideoSegmentStatus::Pending,
            },
        });
        VideoProgress { fps: self.on.fps, resumed_at: 0, completed_frames: self.made.last().map_or(0, |made| made.frames.into()), segments: segments.collect() }
    }

    /// Whether all of them are made.
    pub fn whole(&self) -> bool {
        self.made.len() == self.ends.len()
    }

    /// Only what is here counts: the goes up to the film of attempt `film`, and those latents that `has` knows, by their go's number.
    pub fn keep(&mut self, film: u32, has: impl Fn(u32) -> bool) {
        self.made.retain(|made| made.attempt <= film);
        for (number, made) in (1..).zip(&mut self.made) {
            made.latents = made.latents.take().filter(|_| has(number));
        }
    }

    /// Whether its description is divided over them, now or already.
    pub fn divides(&self) -> bool {
        self.divide || self.divided.is_some()
    }

    /// Whether a run at its `attempt` waits for its next go to be written: its last is made, or this one is for an earlier attempt.
    pub fn waits(&self, attempt: u32) -> bool {
        self.ready != attempt || self.made.last().is_some_and(|made| made.attempt == attempt)
    }

    /// Whether `film` is what one of its goes made.
    pub fn has_made(&self, film: &str) -> bool {
        self.made.iter().any(|made| made.film.digest == film)
    }

    /// Whether another go follows the one in hand.
    pub fn goes_on(&self) -> bool {
        self.made.len() + 1 < self.ends.len()
    }

    /// "segment 2 of 5"
    pub fn said(&self) -> String {
        format!("segment {} of {}", self.made.len() + 1, self.ends.len())
    }

    fn seconds(&self, frames: u32) -> f64 {
        f64::from(frames) / f64::from(self.on.fps)
    }

    fn prompt(&self) -> &Value {
        self.field.as_ref().and_then(|field| self.asked.get(field)).unwrap_or(&Value::Null)
    }

    /// The words as asked.
    fn words(&self) -> &str {
        self.prompt().get("text").unwrap_or(self.prompt()).as_str().unwrap_or_default()
    }

    /// What `DIVIDER` is asked: the times the goes cover, and whom the model is shown in a picture.
    pub fn asks(&self) -> Map<String, Value> {
        let starts = std::iter::once(0).chain(self.ends.iter().copied());
        let tenths = |frames: u32| (self.seconds(frames) * 10.0).round() / 10.0;
        let segments: Vec<Value> = starts.zip(&self.ends).map(|(start, end)| json!({"start_s": tenths(start), "end_s": tenths(*end)})).collect();
        let shown = |reference: &&Value| reference.get("type").and_then(Value::as_str) != Some("audio");
        let pictures: Vec<&Value> = self.prompt().get("references").and_then(Value::as_array).into_iter().flatten()
            .filter(shown).filter_map(|reference| reference.get("key")).collect();
        Map::from_iter([("prompt".into(), json!(self.words())), ("segments".into(), json!(segments)), ("pictures".into(), json!(pictures))])
    }

    /// The description is `divided`, unless it isn't for all of the goes.
    pub fn divided(&mut self, divided: Divided) -> bool {
        let fits = divided.segments.len() == self.ends.len();
        if fits {
            (self.divide, self.divided) = (false, Some(divided));
        }
        fits
    }

    /// The frames that last showed something which isn't in the picture at the end of the film so far, and is at the end of the go in hand.
    /// `there`: whether the picture shows it as a segment ends. `named`: whether a segment's words name it. `begins`: the shot begins with it.
    fn away(&self, segments: &[Segment], there: impl Fn(&Segment) -> Option<bool>, named: impl Fn(&Segment) -> bool, begins: bool) -> Option<(u32, u32)> {
        let now = self.made.len();
        let after = |at: usize| segments.get(at).and_then(&there) == Some(true);
        // Only named, they may be spoken of as away.
        if there(segments.get(now.checked_sub(1)?)?) != Some(false) || !after(now) { return None }
        let before = |at: usize| at.checked_sub(1).map_or(begins, after);
        // Who came and went within a segment is in one of those that name them.
        let (first, last) = match (0..now).rev().find(|at| after(*at) || before(*at)) {
            Some(last) => (if before(last) { last.saturating_sub(1) } else { last }, last),
            None => ((0..now).find(|at| named(&segments[*at]))?, (0..now).rfind(|at| named(&segments[*at]))?),
        };
        Some((first.checked_sub(1).map_or(0, |before| self.made[before].frames), self.made[last].frames))
    }

    /// Who comes back into the picture in the go in hand. Nobody of whom the request has a picture.
    fn comes_back(&self) -> Vec<Back> {
        let Some(divided) = &self.divided else { return vec![] };
        let (same, segments) = (&divided.same, &divided.segments);
        let asked: Vec<&str> = self.prompt().get("references").and_then(Value::as_array).into_iter().flatten()
            .filter_map(|reference| reference.get("key")?.as_str()).collect();
        let shown: Vec<String> = asked.iter().map(|key| format!("<{key}>")).collect();
        // A model may take "Old_Woman" and "old woman" for one name.
        let plain = |key: &str| words(key).join(" ");
        let mut keys: Vec<String> = asked.into_iter().map(plain).collect();
        let shown = |text: &str| shown.iter().any(|label| text.starts_with(label.as_str()));
        let mut back = vec![];
        for entry in same.people.iter().filter(|entry| !shown(entry)) {
            let name = apart(entry).0;
            let there = |segment: &Segment| Some(segment.in_picture.as_ref()?.iter().any(|other| is(apart(other).0, name)));
            let named = |segment: &Segment| names(&segment.happens, name) || names(&segment.ends, name);
            let Some((from, until)) = self.away(segments, there, named, segments.first().is_some_and(named)) else { continue };
            let word = match name.strip_prefix('<').and_then(|name| name.strip_suffix('>')) {
                Some(label) => label.to_owned(),
                None => telling(name).join(" "),
            };
            let mut numbered = (1..).map(|n| if n == 1 { word.clone() } else { format!("{word} {n}") });
            let key = numbered.find(|key| key != PLACE && !keys.contains(&plain(key))).unwrap_or_default();
            keys.push(plain(&key));
            back.push(Back { entry: entry.clone(), key, place: false, from, until, still: None });
        }
        let place = same.place.trim();
        if place.is_empty() || shown(place) || keys.iter().any(|key| key == PLACE) || segments.get(self.made.len()).is_none_or(|this| this.place_in_picture != Some(true)) {
            return back;
        }
        // Whoever comes back is shown with the place they were in.
        let with_them = back.iter().map(|one| one.from).min().zip(back.iter().map(|one| one.until).max());
        if let Some((from, until)) = with_them.or_else(|| self.away(segments, |segment| segment.place_in_picture, |_| false, true)) {
            back.push(Back { entry: place.into(), key: PLACE.into(), place: true, from, until, still: None });
        }
        back
    }

    /// What `FINDER` is asked before the go in hand: the film so far, and whom to look for in which of its seconds. None: nobody comes back,
    /// or they were looked for already.
    pub fn looks_for(&mut self) -> Option<Map<String, Value>> {
        let (now, film) = (self.made.len(), json!(self.made.last()?.film.digest));
        if self.back.as_ref().is_some_and(|(go, _)| *go == now) { return None }
        let back = self.comes_back();
        let look: Vec<Value> = back.iter()
            .map(|one| json!({"looks": one.entry, "place": one.place, "from_s": self.seconds(one.from), "until_s": self.seconds(one.until)})).collect();
        self.back = Some((now, back));
        (!look.is_empty()).then(|| Map::from_iter([("video".into(), film), ("look_for".into(), json!(look))]))
    }

    /// "the pianist and the cat": who comes back in the go in hand and has no still.
    pub fn looked_for(&self) -> String {
        let missing = || self.back.iter().flat_map(|(_, back)| back).filter(|one| one.still.is_none());
        let names: Vec<&str> = missing().filter(|one| !one.place).map(|one| apart(&one.entry).0).collect();
        match names.split_last() {
            None => missing().map(|_| "the place").collect(),
            Some((last, [])) => (*last).into(),
            Some((last, others)) => format!("{} and {last}", others.join(", ")),
        }
    }

    /// `stills` are what was found, each with its number in `looks_for`. Who has none isn't shown, nor the place without anybody who comes
    /// back to it.
    pub fn found(&mut self, stills: Vec<(usize, Still)>) {
        let Some((_, back)) = &mut self.back else { return };
        for (at, still) in stills {
            if let Some(one) = back.get_mut(at) { one.still = Some(still) }
        }
        if back.iter().any(|one| !one.place) && back.iter().all(|one| one.place || one.still.is_none()) {
            back.iter_mut().for_each(|one| one.still = None);
        }
    }

    /// Whoever comes back in the go in hand is looked for again: the stills aren't here any more.
    pub fn look_again(&mut self) {
        self.back = None;
    }

    /// What the go in hand is shown of the film.
    fn shown(&self) -> impl Iterator<Item = (&Back, &Still)> {
        self.back.iter().filter(|(go, _)| *go == self.made.len()).flat_map(|(_, back)| back).filter_map(|one| Some((one, one.still.as_ref()?)))
    }

    /// The stills that the go in hand is shown.
    pub fn stills(&self) -> Vec<Still> {
        self.shown().map(|(_, still)| still.clone()).collect()
    }

    /// `prompt.references[2].file` as what's before its number, its number, and what's after it; None: it's of no reference.
    fn reference<'a>(&self, field: &'a str) -> Option<(&'a str, usize, &'a str)> {
        let list = field.strip_prefix(self.field.as_deref()?)?.strip_prefix(".references")?.strip_prefix(['.', '['])?;
        let digits = list.len() - list.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        let before = field.len() - list.len();
        Some((&field[..before], list[..digits].parse().ok()?, &list[digits..]))
    }

    /// Whether the go in hand, told `words`, is shown `reference`: one it names, or that no go
    /// names, every audio reference, and any `"video"` reference supplying shot audio.
    fn shows(&self, reference: &Value, words: &str, has_explicit_audio: bool) -> bool {
        let (Some(divided), Some(key)) = (&self.divided, reference.get("key").and_then(Value::as_str)) else { return true };
        let same = &divided.same;
        let mut told = same.people.iter().chain([&same.look, &same.place, &same.light, &same.camera]).chain(divided.segments.iter().flat_map(|segment| [&segment.happens, &segment.ends]));
        let anywhere = told.any(|text| speaks_of(&[text.as_str()], key));
        let keeps_audio = reference.get("type").and_then(Value::as_str) == Some("audio")
            || video_supplies_audio(&self.asked, has_explicit_audio, reference);
        keeps_audio || !anywhere || speaks_of(&[words], key)
    }

    /// `who` of `Same::people` with the name of the still that shows them: "the pianist, <pianist>: a tall woman".
    fn pointed(&self, who: &str) -> String {
        let (name, still) = (apart(who).0, self.shown().find(|(one, _)| !one.place && one.entry == who));
        match still.filter(|_| !name.starts_with('<')) {
            Some((one, _)) => who.replacen(name, &format!("{name}, <{}>", one.key), 1),
            None => who.to_owned(),
        }
    }

    /// The words of the go in hand: what's the same in the whole shot, how the one before ended, and what happens in this one. Whoever
    /// isn't in it isn't described, or its model shows them all the same; whoever is only still there from the one before, it shows twice.
    fn told(&self) -> Option<String> {
        let divided = self.divided.as_ref()?;
        let (same, segment) = (&divided.same, divided.segments.get(self.made.len())?);
        let before = self.made.len().checked_sub(1).and_then(|last| divided.segments.get(last));
        let told = [segment.happens.as_str(), segment.ends.as_str()];
        // The first is whom it's about, also where a segment only says "she".
        let still = |who: &String| self.shown().any(|(one, _)| one.entry == *who);
        let people: Vec<&String> = same.people.iter().enumerate().filter(|(n, who)| *n == 0 || speaks_of(&told, who) || still(who)).map(|(_, who)| who).collect();
        let of = |name: &str| match name {
            "on" => before.map_or(String::new(), |before| format!("{GOES_ON}{}", sentence(&before.ends))),
            "look" => sentence(&same.look),
            "people" => people.iter().map(|who| sentence(&self.pointed(who))).collect(),
            "place" if self.shown().any(|(one, _)| one.place) => format!("{}The place is <{PLACE}>. ", sentence(&same.place)),
            "place" => sentence(&same.place),
            "light" => sentence(&same.light),
            "camera" => sentence(&same.camera),
            "sound" => sentence(&same.sound),
            "music" => sentence(&same.music),
            "happens" => sentence(&segment.happens),
            "ends" => sentence(&segment.ends),
            _ => String::new(),
        };
        Some(filled(&self.on.words, of))
    }

    /// The go in hand as it's sent, and the files it reads. `latents`: its machine can have what the last go left.
    pub fn go(&self, latents: bool) -> (Map<String, Value>, Vec<v1::InputFile>, String) {
        let (mut payload, last) = (self.asked.clone(), self.made.last());
        let go_idx = self.made.len();
        if go_idx > 0
            && let Some(base_seed) = payload.get("seed").and_then(Value::as_u64)
        {
            payload.insert("seed".into(), json!(segment_seed(base_seed, go_idx)));
        }
        let end = self.ends[go_idx.min(self.ends.len() - 1)];
        let frames = match last {
            None => end,
            // What it adds is whole steps of the model's.
            Some(made) => end.saturating_sub(made.frames).max(1).div_ceil(self.on.every) * self.on.every,
        };
        payload.insert(self.on.length.clone(), json!(self.takes.map_or(self.seconds(frames), |most| self.seconds(frames).min(most))));
        let words = self.told().unwrap_or_else(|| self.words().to_owned());
        // A picture of somebody who isn't in this go would bring them into it.
        let (mut shown, mut stills) = (vec![], vec![]);
        if self.shown().next().is_some() && let Some(prompt) = self.field.as_ref().and_then(|field| payload.get_mut(field)) {
            if !prompt.is_object() { *prompt = json!({}) }
            if prompt.get("references").is_none_or(Value::is_null) { prompt["references"] = json!([]) }
        }
        match self.field.as_ref().and_then(|field| payload.get_mut(field)) {
            Some(Value::Object(prompt)) => {
                prompt.insert("text".into(), json!(words));
                if let Some(Value::Array(references)) = prompt.get_mut("references") {
                    let has_explicit_audio = references.iter().any(is_soundtrack_audio);
                    // A sound of the shot's is the whole film's: it goes on where the last go left it.
                    let is_heard: Vec<bool> = references
                        .iter()
                        .map(|reference| last.is_some() && heard_in(&self.asked, references, reference))
                        .collect();
                    for (sound, mark) in references.iter_mut().zip(is_heard) {
                        if mark
                            && let Some(obj) = sound.as_object_mut()
                        {
                            obj.entry(BEGAN).or_insert(json!(0.0));
                        }
                    }
                    shown = references
                        .iter()
                        .map(|reference| self.shows(reference, &words, has_explicit_audio))
                        .collect();
                    let mut shown = shown.iter();
                    references.retain(|_| shown.next() == Some(&true));
                    for (one, still) in self.shown() {
                        stills.push(v1::InputFile {
                            field: format!("{}.references[{}].file", self.field.as_deref().unwrap_or_default(), references.len()), digest: still.file.digest.clone(),
                            length: still.file.length, media_type: still.media_type.clone(), order: references.len() as u32,
                        });
                        references.push(json!({
                            "key": one.key, "type": "image", "asset_type": if one.place { "background" } else { "character" }, "role": RETURNS,
                            "description": if one.place { one.entry.as_str() } else { apart(&one.entry).1 }, "file": still.file.digest,
                        }));
                    }
                }
            }
            Some(prompt) => *prompt = json!(words),
            None => {}
        }
        // A picture the shot opens on is the first go's, one it ends on the last's.
        if last.is_some() {
            payload.remove("first_frame");
        }
        if self.goes_on() {
            payload.remove("last_frame");
        }
        let of = |file: &v1::InputFile| {
            if !payload.contains_key(file.field.split(['.', '[']).next().unwrap_or_default()) { return None }
            let Some((list, at, rest)) = self.reference(&file.field) else { return Some(file.clone()) };
            let place = shown.iter().take(at).filter(|shown| **shown).count();
            (shown.get(at) != Some(&false)).then(|| v1::InputFile { field: format!("{list}{place}{rest}"), ..file.clone() })
        };
        let mut files: Vec<v1::InputFile> = self.files.iter().filter_map(of).chain(stills).collect();
        if let Some(made) = last {
            let at = |role: &str, file: &Left, media_type: &str| v1::InputFile {
                field: format!("{}.take.{role}", self.on.pickup), digest: file.digest.clone(), length: file.length, media_type: media_type.into(), order: 0,
            };
            files.push(at("file", &made.film, "video/mp4"));
            let latents = made.latents.as_ref().filter(|_| latents);
            files.extend(latents.map(|latents| at("latents", latents, "application/x-safetensors")));
            payload.insert(self.on.pickup.clone(), json!({
                "take": {"type": "video", "file": made.film.digest, "latents": latents.map(|latents| &latents.digest), "own": true},
                "out_frame": made.frames,
            }));
        }
        (payload, files, words)
    }

    /// The go in hand is made, in `attempt`, as its machine's `outcome` says: the film so far, and what it left to go on from. None: it
    /// has no film.
    pub fn done(&mut self, outcome: &v1::Outcome, attempt: u32) -> Option<()> {
        let of = |name: &str| outcome.outputs.iter().find(|output| output.output == name && output.index == 0)
            .map(|output| Left { digest: output.digest.clone(), length: output.length });
        let result: Value = outcome.result.as_ref().and_then(|result| serde_json::from_str(result.get()).ok()).unwrap_or_default();
        let film = of("video")?;
        let frames = result.pointer("/video/num_frames").and_then(Value::as_u64).and_then(|frames| u32::try_from(frames).ok())?;
        let prompt = self.go(true).2;
        self.made.push(Made { film, frames, latents: of("latents"), prompt, result, execution_ms: outcome.execution_ms, attempt });
        Some(())
    }

    /// How many attempts the go in hand has had by the run's `attempt`.
    pub fn tries(&self, attempt: u32) -> u32 {
        attempt.max(1) - self.made.last().map_or(0, |made| made.attempt)
    }

    /// `outcome` of a go as the run's own: its film comes home as `FILM`, and what it left to go on from is kept beside it (`LATENTS`).
    /// Called once the go is `done`.
    pub fn revised(&self, outcome: &mut v1::Outcome) {
        let Some(made) = self.made.last() else { return };
        let (number, left) = (self.made.len(), &made.latents);
        let ends = self.whole();
        let mut kept = vec![];
        for output in &mut outcome.outputs {
            (output.rev, output.appended_from) = (u64::from(made.attempt) * REVISIONS + output.rev, None);
            if output.output == "video" && output.index == 0 {
                output.output = FILM.into();
            }
            if output.output == "latents" && left.as_ref().is_some_and(|left| left.digest == output.digest) {
                kept.push(v1::Product { output: LATENTS.into(), index: number as u32, ..output.clone() });
            }
        }
        outcome.outputs.retain(|output| ends || output.output != "latents");
        outcome.outputs.extend(kept);
        outcome.result = self.result().and_then(|result| v1::Json::parse(&result.to_string()).ok());
    }

    /// The run's result: its last go's, with every join, and each segment with its words.
    pub fn result(&self) -> Option<Value> {
        let mut result = self.made.last()?.result.clone();
        let fields = result.as_object_mut()?;
        let joins: Vec<u32> = self.made.iter().rev().skip(1).rev().map(|made| made.frames).collect();
        fields.insert("seams".into(), json!(joins));
        fields.insert("shot".into(), json!(self.shot()));
        Some(result)
    }

    /// The finished goes.
    fn shot(&self) -> Shot {
        let mut start = 0;
        let segments = self.made.iter().enumerate().map(|(at, made)| {
            let segment = self.divided.as_ref().and_then(|divided| divided.segments.get(at)).cloned().unwrap_or_default();
            let begins = std::mem::replace(&mut start, made.frames);
            Part {
                start: begins, end: made.frames, prompt: segment.happens, ends: segment.ends, sent: made.prompt.clone(),
                latents: made.latents.as_ref().map(|latents| latents.digest.clone()), execution_ms: made.execution_ms,
            }
        });
        Shot { asked: self.ends.len(), segments: segments.collect(), same: self.divided.as_ref().map(|divided| divided.same.clone()).unwrap_or_default() }
    }

    /// What's said of a run that ends before its last go.
    pub fn short(&self) -> String {
        let made = self.made.last().map_or(0, |made| made.frames);
        let whole = self.ends.last().copied().unwrap_or_default();
        format!("This is {:.0} s of the {:.0} s asked for ({} of {} segments).", self.seconds(made), self.seconds(whole), self.made.len(), self.ends.len())
    }
}

fn has_voice_owner(reference: &Value) -> bool {
    reference
        .get("voice_owner")
        .and_then(Value::as_str)
        .is_some_and(|owner| !owner.trim().is_empty())
}

fn is_soundtrack_audio(reference: &Value) -> bool {
    reference.get("type").and_then(Value::as_str) == Some("audio") && !has_voice_owner(reference)
}

fn allow_any_audio(payload: &Map<String, Value>) -> bool {
    let is_edit = payload.get("plate").is_some_and(|v| !v.is_null());
    let hear_source = payload
        .get("hear_source_audio")
        .and_then(Value::as_bool)
        .unwrap_or(is_edit);
    let generate_audio = payload
        .get("generate_audio")
        .and_then(Value::as_bool)
        .unwrap_or(!is_edit);
    hear_source || generate_audio
}

fn video_supplies_audio(
    payload: &Map<String, Value>,
    has_explicit_audio: bool,
    reference: &Value,
) -> bool {
    if !allow_any_audio(payload) || reference.get("type").and_then(Value::as_str) != Some("video") {
        return false;
    }
    if reference.get("use_audio").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    let hear_source = payload.get("hear_source_audio").and_then(Value::as_bool) == Some(true);
    hear_source && !has_explicit_audio
}

/// Whether `reference` is heard as the shot's soundtrack in `payload` (given all prompt
/// `references`). Aligns with MiniMax-H3's 4-quadrant audio contract:
/// - Muted requests (`!allow_any_audio(payload)`, e.g. Q3 `hear_source_audio=false && generate_audio=false`) hear nothing.
/// - `"audio"` references are heard unless they only lend a character voice (`voice_owner`).
/// - `"video"` references ignore `voice_owner` and are heard when `use_audio == true` or
///   `hear_source_audio == true` with no explicit soundtrack `"audio"` reference.
pub fn heard_in(payload: &Map<String, Value>, references: &[Value], reference: &Value) -> bool {
    if !allow_any_audio(payload) {
        return false;
    }
    match reference.get("type").and_then(Value::as_str) {
        Some("audio") => !has_voice_owner(reference),
        Some("video") => {
            let has_explicit_audio = references.iter().any(is_soundtrack_audio);
            video_supplies_audio(payload, has_explicit_audio, reference)
        }
        _ => false,
    }
}

/// The name and the looks in an entry of `Same::people`: "the baker: a stout man …", "<Amy>".
fn apart(entry: &str) -> (&str, &str) {
    const SIGNS: [char; 6] = [':', '(', ',', ';', '—', '–'];
    let (name, looks) = entry.split_at(entry.find(SIGNS).unwrap_or(entry.len()));
    (name.trim(), looks.trim_start_matches(SIGNS).trim())
}

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(str::to_lowercase).collect()
}

/// The words of `text` that tell something.
fn telling(text: &str) -> Vec<String> {
    const ARTICLES: [&str; 26] = [
        "the", "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "einem", "einen", "une", "les", "los", "las", "una", "uno", "unos", "unas", "gli", "uma",
        "het", "een", "and", "und",
    ];
    words(text).into_iter().filter(|word| word.len() > 2 && !ARTICLES.contains(&word.as_str())).collect()
}

/// Whether `text` has all of `name`: "the old woman" isn't every woman.
fn names(text: &str, name: &str) -> bool {
    let (name, said) = (telling(name), telling(text));
    let whole = !name.is_empty() && said.windows(name.len()).any(|part| part.iter().zip(&name).all(|(word, own)| word.starts_with(own)));
    whole || !name.is_empty() && name.iter().all(|word| !word.is_ascii() && text.to_lowercase().contains(word.as_str()))
}

/// Whether `other` is what somebody called `name` is called: "the woman" may be the old one.
fn is(other: &str, name: &str) -> bool {
    let (other, name) = (telling(other), telling(name));
    let within = |few: &[String], many: &[String]| !few.is_empty() && few.iter().all(|word| many.contains(word));
    within(&other, &name) || within(&name, &other)
}

/// Whether `texts` name the one that `entry` of `Same::people` describes. A word too many is better than somebody who changes their looks.
fn speaks_of(texts: &[&str], entry: &str) -> bool {
    let telling = telling(apart(entry).0);
    // As the word begins ("the watchmaker's"); within one where words aren't written apart.
    let has = |text: &str| telling.iter().any(|word| words(text).iter().any(|other| other.starts_with(word)) || !word.is_ascii() && text.contains(word.as_str()));
    telling.is_empty() || texts.iter().any(|text| has(&text.to_lowercase()))
}

/// `text` as a sentence with a space after it; nothing of nothing.
fn sentence(text: &str) -> String {
    let text = text.trim();
    let stop = if text.ends_with(['.', '!', '?', '"', '”', '…', '。']) { "" } else { "." };
    if text.is_empty() { String::new() } else { format!("{text}{stop} ") }
}

/// `template` with each `{name}` as `of` says it. A line whose names all come to nothing has "N/A" in their place.
fn filled(template: &str, of: impl Fn(&str) -> String) -> String {
    filled_lines(template, of).map(|(line, said)| if said { line } else { format!("{line} N/A") }).collect::<Vec<_>>().join("\n")
}

/// Each line of `template` with each `{name}` as `of` says it, and whether any of them says something.
pub(crate) fn filled_lines(template: &str, of: impl Fn(&str) -> String) -> impl Iterator<Item = (String, bool)> {
    template.lines().map(move |line| {
        let (mut out, mut rest, mut said) = (String::new(), line, false);
        while let Some((before, after)) = rest.split_once('{') {
            let Some((name, after)) = after.split_once('}') else { break };
            let value = of(name);
            said |= !value.is_empty();
            out.push_str(before);
            out.push_str(&value);
            rest = after;
        }
        out.push_str(rest);
        (out.trim_end().to_owned(), said)
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn segment_seed_keeps_base_on_go_0_and_is_distinct_deterministic_and_js_safe() {
        for base in [0u64, 7, 42, (1u64 << 53) - 1] {
            assert_eq!(segment_seed(base, 0), base);
            let mut seen = BTreeSet::new();
            for go_idx in 0..16 {
                let s = segment_seed(base, go_idx);
                assert_eq!(s, segment_seed(base, go_idx), "must be deterministic");
                if go_idx > 0 {
                    assert!(s < (1u64 << 53), "derived seed {s} must stay in 53-bit JS/i64 range");
                }
                assert!(
                    seen.insert(s),
                    "duplicate derived seed {s} for base={base} at go_idx={go_idx}"
                );
            }
        }
    }
}
