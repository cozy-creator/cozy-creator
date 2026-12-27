//! `_/prompt-enhancer/divide`: one shot's description, divided into the segments a video model makes one after another
//! (`cl-1580`). The caller counts the segments out by what its model makes in one go. Qwen-4 is asked twice: first for everything that
//! happens in the shot, and then, once each thing has its time (`laid`), for each segment's words. Asked for both at once, it gives what
//! rests as much time as what moves.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen::prelude::*;

/// What the language model is told, for the course of the shot and for each segment's words.
const COURSE: &str = include_str!("course.md");
const GUIDE: &str = include_str!("divide.md");

/// What the language model is asked for as `place`. By this name it leaves out what the shot only reaches later.
const PLACE: &str = "place_where_it_begins";
/// And as `camera`: what doesn't change. What the camera does is asked for each segment (`MOVES`), or it would follow somebody who has come
/// to rest, and the video model would have them get up again.
const CAMERA: &str = "camera_position";
const MOVES: &str = "camera_moves";

/// Longest text of one field, so that a reply ends.
const MOST: u32 = 1200;

/// What holds in all segments.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, WireSchema)]
pub struct Same {
    pub look: String,
    /// One entry for each person or animal; of one shown in a picture only the name.
    pub people: Vec<String>,
    pub place: String,
    pub light: String,
    pub camera: String,
    pub sound: String,
    /// Empty: no music.
    pub music: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, WireSchema)]
pub struct Segment {
    pub happens: String,
    /// The moment it ends on, where the next one begins.
    pub ends: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, WireSchema)]
pub struct Divided {
    pub same: Same,
    pub segments: Vec<Segment>,
    /// What the person should know of these words, in sentences.
    pub warnings: Vec<String>,
}

/// What the language model writes of it.
#[derive(Deserialize)]
struct Reply {
    same: Same,
    segments: Vec<Segment>,
}

/// One thing that happens in the shot, as the language model sets it out.
#[derive(Clone, Debug, Default, Deserialize)]
struct Thing {
    what: String,
    /// Somebody or something goes from one place to another. Everything else is done on the spot.
    goes_somewhere: bool,
    /// How long it takes in life.
    seconds: f64,
    /// The description says that it goes on for long.
    lasts: bool,
    /// The second of the shot the description has it at; negative: it names none.
    at_s: f64,
}

/// The course of a shot: what holds in all of it, as the language model wrote it, and what happens.
#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct Course {
    same: Value,
    course: Vec<Thing>,
}

/// What's done on the spot takes its time in life, stretched as the shot is, but no less and no more than this, unless the description says
/// that it lasts.
const SPOT: (f64, f64) = (2.0, 5.0);

/// From when to when each of `things` goes in a shot whose segments end at `ends`. What's done on the spot is short, and what goes somewhere or
/// lasts shares the time that's left. What begins within a second of a segment's edge begins there, and nothing short goes over one.
fn laid(things: &[Thing], ends: &[f64]) -> Vec<(f64, f64)> {
    let Some((&whole, edges)) = ends.split_last() else { return vec![] };
    let long = |thing: &Thing| thing.goes_somewhere || thing.lasts;
    let mut at = vec![0.0; things.len() + 1];
    // Between two things whose second the description names, each stretch is laid out by itself.
    let mut from = 0;
    while from < things.len() {
        let named = |n: &usize| things[*n].at_s > at[from] && things[*n].at_s < whole;
        let to = (from + 1..things.len()).find(named).unwrap_or(things.len());
        let end = if to < things.len() { things[to].at_s } else { whole };
        let (part, room) = (&things[from..to], end - at[from]);
        let life = |thing: &Thing| thing.seconds.max(1.0);
        let stretch = room / part.iter().map(life).sum::<f64>();
        let spot = |thing: &Thing| (life(thing) * stretch).clamp(SPOT.0, SPOT.1);
        let spots: f64 = part.iter().filter(|thing| !long(thing)).map(spot).sum();
        let (going, longs) = part.iter().filter(|thing| long(thing)).fold((0.0, 0.0), |(sum, count), thing| (sum + life(thing), count + 1.0));
        // With nothing that could take the rest, or too little left for it, each gets its share.
        let shared = longs > 0.0 && room - spots >= SPOT.0 * longs;
        for (n, thing) in part.iter().enumerate() {
            let took = match (shared, long(thing)) {
                (true, true) => life(thing) * (room - spots) / going,
                (true, false) => spot(thing),
                (false, _) => life(thing) * stretch,
            };
            at[from + n + 1] = at[from + n] + took;
        }
        at[to] = end;
        from = to;
    }
    for n in 1..things.len() {
        if let Some(edge) = edges.iter().find(|edge| (**edge - at[n]).abs() < 1.0) {
            at[n] = *edge;
        }
    }
    for n in 0..things.len() {
        let Some(edge) = edges.iter().find(|edge| at[n] < **edge && **edge < at[n + 1]) else { continue };
        if long(&things[n]) || at[n + 1] - at[n] > 2.0 * SPOT.1 { continue }
        let after = at[n + 1] - edge > edge - at[n];
        if after && n > 0 { at[n] = *edge } else if n + 1 < things.len() { at[n + 1] = *edge }
    }
    at.iter().copied().zip(at.iter().copied().skip(1)).map(|(from, to)| (from, to.max(from))).collect()
}

/// What can be wrong with an answer that has the right form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Wrong {
    /// These are missing, each as the language model was given it.
    Names(Vec<String>),
    LineLost,
    LineMore,
}

impl Wrong {
    /// For the language model, when it's asked again.
    fn told(&self) -> String {
        match self {
            Self::Names(names) => format!("this was missing: {}", names.join(", ")),
            Self::LineLost => "something the description has in quotation marks was missing, changed or there twice".into(),
            Self::LineMore => "there were words in quotation marks that the description doesn't have".into(),
        }
    }

    /// For the person, if it stays.
    pub(crate) fn said(&self) -> String {
        let what = match self {
            Self::Names(_) => "a name you wrote in angle brackets is missing",
            Self::LineLost => "something you wrote in quotation marks is missing, changed or there twice",
            Self::LineMore => "there are words in quotation marks that you didn't write",
        };
        format!("In the description as it's divided, {what}.")
    }
}

fn text(least: u32) -> Value {
    json!({"type": "string", "minLength": least, "maxLength": MOST})
}

fn record(fields: &[(&str, Value)]) -> Value {
    let names: Vec<_> = fields.iter().map(|(name, _)| *name).collect();
    let fields: Map<_, _> = fields.iter().map(|(name, field)| ((*name).to_owned(), field.clone())).collect();
    json!({"type": "object", "required": names, "additionalProperties": false, "properties": fields})
}

/// Where each of `segments` begins and ends, in seconds of the shot.
fn times(segments: &[Value]) -> Vec<(f64, f64)> {
    let second = |segment: &Value, name: &str| segment.get(name).and_then(Value::as_f64).unwrap_or_default();
    segments.iter().map(|segment| (second(segment, "start_s"), second(segment, "end_s"))).collect()
}

/// The first request: everything that happens in the shot, and what holds in all of it. How long the shot is isn't said: told of a minute, the
/// language model makes things up to fill it.
pub(crate) fn course_asked(prompt: &str, segments: &[Value], pictures: &[String]) -> Map<String, Value> {
    let number = |least: i32| json!({"type": "number", "minimum": least, "maximum": 3600});
    let schema = record(&[
        ("course", json!({
            "type": "array", "minItems": 1, "maxItems": 40_usize.max(4 * segments.len()),
            "items": record(&[("what", text(1)), ("goes_somewhere", json!({"type": "boolean"})), ("seconds", number(1)), ("lasts", json!({"type": "boolean"})), ("at_s", number(-1))]),
        })),
        ("same", record(&[
            ("look", text(1)),
            ("people", json!({"type": "array", "maxItems": 12, "items": text(1)})),
            (PLACE, text(1)), ("light", text(1)), (CAMERA, text(1)), ("sound", text(1)), ("music", text(0)),
        ])),
    ]);
    said(COURSE.to_owned(), prompt, pictures, &[], schema, 3072 + 64 * segments.len())
}

/// The first reply.
pub(crate) fn course(raw: &str) -> std::result::Result<Course, String> {
    let text = api::think::strip_think_blocks(raw);
    serde_json::from_str(api::param_inference::strip_markdown_fence(&text)).map_err(|_| "the language model's reply isn't the form it was asked for".to_owned())
}

/// The second request: each segment's words, from what lies in it. `wrong`: what was wrong with its last answer.
pub(crate) fn asked(prompt: &str, segments: &[Value], pictures: &[String], course: &Course, wrong: &[Wrong]) -> Map<String, Value> {
    let count = segments.len();
    let schema = record(&[("segments", json!({
        "type": "array", "minItems": count, "maxItems": count,
        // `in_view` is only for the language model itself: the next segment's words are made with it.
        "items": record(&[("happens", text(1)), (MOVES, text(1)), ("in_view", text(1)), ("ends", text(1))]),
    }))]);
    let times = times(segments);
    let laid = laid(&course.course, &times.iter().map(|(_, end)| *end).collect::<Vec<_>>());
    let within = |(from, to): &(f64, f64), (start, end): &(f64, f64)| to.min(*end) - from.max(*start);
    // One that's over at once is told where most of it lies.
    let most = |at: &(f64, f64)| (0..count).rev().max_by(|a, b| within(at, &times[*a]).total_cmp(&within(at, &times[*b])));
    // Left to the language model, the camera stays behind while whom the shot is about goes away, and the time they have shows an empty street.
    let people: Vec<&str> = course.same.get("people").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect();
    let speaks_of = |what: &str, who: &str| api::calcifer::goes::speaks_of(&[what], who);
    let about = |what: &str| people.first().is_none_or(|who| speaks_of(what, who)) || !people.iter().any(|who| speaks_of(what, who));
    let told: Vec<_> = times.iter().enumerate().map(|(n, (start, end))| {
        let things: Vec<_> = course.course.iter().zip(&laid).filter(|(_, at)| within(at, &times[n]) > 0.5 || most(at) == Some(n))
            .map(|(thing, (from, to))| json!({
                "what": thing.what, "seconds": (to.min(*end) - from.max(*start)).round().max(1.0), "goes_on": *from < start - 0.5, "will_go_on": *to > end + 0.5,
                "camera_goes_along": thing.goes_somewhere && about(&thing.what),
            })).collect();
        json!({"lasts_s": (end - start).round(), "things": things})
    }).collect();
    let system = match wrong {
        [] => GUIDE.to_owned(),
        wrong => format!("{GUIDE}\nYou were asked this before, and in your answer {}. Avoid that.", wrong.iter().map(Wrong::told).collect::<Vec<_>>().join(", and ")),
    };
    said(system, prompt, pictures, &[("same", course.same.clone()), ("segments", json!(told))], schema, 1024 + 768 * count)
}

/// A request to the language model under `system`, of `prompt` and what's `beside` it.
fn said(system: String, prompt: &str, pictures: &[String], beside: &[(&str, Value)], schema: Value, max_tokens: usize) -> Map<String, Value> {
    // Without the brackets, which the language model tends to drop: `named` puts them back.
    let names = names_of(prompt, pictures);
    let description = names.iter().fold(prompt.trim().to_owned(), |text, name| text.replace(&format!("<{name}>"), name));
    let mut said = Map::from_iter([("description".into(), json!(description)), ("names".into(), json!(names)), ("never_describe".into(), json!(pictures))]);
    said.extend(beside.iter().map(|(name, value)| ((*name).to_owned(), value.clone())));
    let mut payload = Map::new();
    payload.insert("system".into(), system.into());
    payload.insert("prompt".into(), Value::Object(said).to_string().into());
    payload.insert("schema".into(), schema);
    payload.insert("thinking".into(), false.into());
    payload.insert("max_tokens".into(), json!(max_tokens));
    payload.insert("temperature".into(), json!(0.35));
    payload.insert("top_p".into(), json!(0.9));
    payload.insert("top_k".into(), json!(40));
    // No penalty for words it has written already: names and descriptions are to be the same everywhere.
    api::builtins::plain_sampling("qwen4/ask", &mut payload);
    payload
}

/// The second reply with what the first one says of the whole shot, and what's wrong with them.
pub(crate) fn answered(raw: &str, course: &Course, prompt: &str, count: usize, pictures: &[String]) -> std::result::Result<(Divided, Vec<Wrong>), String> {
    let text = api::think::strip_think_blocks(raw);
    let mut said: Value = serde_json::from_str(api::param_inference::strip_markdown_fence(&text)).unwrap_or_default();
    if let Some(said) = said.as_object_mut() {
        said.insert("same".into(), course.same.clone());
    }
    if let Some(same) = said.get_mut("same").and_then(Value::as_object_mut) {
        for (asked, field) in [(PLACE, "place"), (CAMERA, "camera")] {
            same.remove(asked).and_then(|text| same.insert(field.into(), text));
        }
    }
    for segment in said.get_mut("segments").and_then(Value::as_array_mut).into_iter().flatten().filter_map(Value::as_object_mut) {
        if let (Some(Value::String(moves)), Some(Value::String(happens))) = (segment.remove(MOVES), segment.get_mut("happens")) {
            let said = happens.trim_end();
            // A tag may stand behind the sentence's end.
            let mut last = said;
            while let Some((before, _)) = last.strip_suffix('>').and_then(|last| last.rsplit_once('<')) {
                last = before.trim_end();
            }
            let stop = if last.is_empty() || last.ends_with(['.', '!', '?', '"', '”', '…', '。']) { "" } else { "." };
            *happens = format!("{said}{stop} {}", moves.trim());
        }
    }
    let Reply { same, segments } = serde_json::from_value(said).map_err(|_| "the language model's reply isn't the form it was asked for".to_owned())?;
    let mut divided = Divided { same, segments, warnings: vec![] };
    if divided.segments.len() != count {
        return Err(format!("the language model wrote {} segments, not {count}", divided.segments.len()));
    }
    let names = names_of(prompt, pictures);
    let same = &mut divided.same;
    for text in same.people.iter_mut()
        .chain([&mut same.look, &mut same.place, &mut same.light, &mut same.camera, &mut same.sound, &mut same.music])
        .chain(divided.segments.iter_mut().flat_map(|segment| [&mut segment.happens, &mut segment.ends]))
    {
        *text = named(text, &names);
    }
    let said = words(prompt);
    for name in names.iter().filter(|name| pictures.contains(name)) {
        let label = format!("<{name}>");
        // A place in a picture is only named, too.
        if let Some(rest) = same.place.strip_prefix(&label).and_then(described) {
            same.place = shown(&label, rest, &said);
        }
        let mut there = same.place.contains(&label);
        for entry in &mut same.people {
            if let Some(rest) = entry.strip_prefix(&label).and_then(described) {
                *entry = shown(&label, rest, &said);
                there = true;
            }
        }
        // Every segment is told of whom its model has a picture.
        if !there && prompt.contains(&label) {
            same.people.insert(0, label);
        }
    }
    // Somebody no segment has isn't in the shot.
    let told: Vec<&str> = divided.segments.iter().flat_map(|segment| [segment.happens.as_str(), segment.ends.as_str()]).collect();
    let there = |who: &String| who.starts_with('<') || api::calcifer::goes::speaks_of(&told, who);
    if same.people.iter().any(there) {
        same.people.retain(there);
    }
    let mut wrong = vec![];
    let all = || same.people.iter().chain([&same.look, &same.place, &same.light, &same.camera, &same.sound, &same.music])
        .chain(divided.segments.iter().flat_map(|segment| [&segment.happens, &segment.ends]));
    let lost = labels(prompt).filter(|label| !all().any(|text| text.contains(label)));
    let mut lost: Vec<String> = lost.map(|label| if label.contains(':') { label } else { &label[1..label.len() - 1] }.to_owned()).collect();
    lost.dedup();
    if !lost.is_empty() {
        wrong.push(Wrong::Names(lost));
    }
    let lines = |text: &str| quoted(text).into_iter().map(|at| words(&text[at])).filter(|line| !line.is_empty()).collect::<Vec<_>>();
    let (asked, heard) = (lines(prompt), divided.segments.iter().flat_map(|segment| lines(&segment.happens)).collect::<Vec<_>>());
    // What can be read, on a sign or a boat, may be in the place as well.
    let read: Vec<_> = [&same.look, &same.place, &same.camera, &same.sound, &same.music].into_iter().chain(&same.people).flat_map(|text| lines(text)).collect();
    let within = |line: &[String], whole: &[String]| whole.windows(line.len()).any(|part| part == line);
    let count = |line: &Vec<String>, of: &[Vec<String>]| match of.iter().filter(|other| *other == line).count() {
        0 => of.iter().filter(|other| within(line, other)).count(),
        same => same,
    };
    if asked.iter().any(|line| count(line, &heard) != count(line, &asked) && (count(line, &heard) > 0 || count(line, &read) == 0)) {
        wrong.push(Wrong::LineLost);
    }
    if heard.iter().any(|line| !asked.iter().any(|asked| within(line, asked) || within(asked, line))) {
        wrong.push(Wrong::LineMore);
    }
    Ok((divided, wrong))
}

/// Each `<…>` of `prompt`, with its brackets.
fn labels(prompt: &str) -> impl Iterator<Item = &str> {
    prompt.match_indices('<').filter_map(|(at, _)| {
        let label = &prompt[at..=at + prompt[at..].find('>')?];
        (label.len() > 2 && !label[1..].contains(['<', '\n'])).then_some(label)
    })
}

/// The names in angle brackets in `prompt`, and `pictures`, the longest first. A model's own tag (`<Edit:Video1>`) is none.
fn names_of(prompt: &str, pictures: &[String]) -> Vec<String> {
    let named = labels(prompt).map(|label| label[1..label.len() - 1].to_owned()).filter(|name| !name.contains(':'));
    let mut names: Vec<String> = named.chain(pictures.iter().filter(|name| !name.is_empty()).cloned()).collect();
    names.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    names.dedup();
    names
}

fn of_a_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Chinese, Japanese and Thai write words without a space between them.
fn unspaced(c: char) -> bool {
    matches!(c, '\u{0e00}'..='\u{0e7f}' | '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}')
}

/// Whether `c` beside a name makes it another word.
fn joins(c: char) -> bool {
    of_a_word(c) && !unspaced(c)
}

/// `text` with each whole one of `names`, the longest first, in angle brackets. What somebody says stays as it is.
fn named(text: &str, names: &[String]) -> String {
    let said = quoted(text);
    let mut out = String::with_capacity(text.len() + 8);
    let mut at = 0;
    // "Amy-Lou" is somebody else, too.
    let goes_on = |rest: &str| rest.starts_with(joins) || rest.strip_prefix('-').is_some_and(|rest| rest.starts_with(joins));
    while let Some(c) = text[at..].chars().next() {
        let rest = &text[at..];
        let begins = !text[..at].ends_with(joins) && !said.iter().any(|line| line.contains(&at));
        let label = labels(rest).next().filter(|label| rest.starts_with(label));
        let name = names.iter().filter(|_| begins).find(|name| rest.strip_prefix(name.as_str()).is_some_and(|rest| !goes_on(rest)));
        at += match (label, name) {
            (Some(label), _) => {
                out.push_str(label);
                label.len()
            }
            (_, Some(name)) => {
                out.extend(["<", name, ">"]);
                name.len()
            }
            _ => {
                out.push(c);
                c.len_utf8()
            }
        };
    }
    out
}

/// What an entry of `people` says of its name, `rest` being what follows that; None: it's about somebody else ("Amy's dog").
fn described(rest: &str) -> Option<&str> {
    const SIGNS: [char; 12] = [':', '-', '–', '—', ',', ';', '(', '.', '：', '，', '、', '（'];
    let said = rest.trim_start();
    (said.is_empty() || said.starts_with(SIGNS)).then(|| said.trim_start_matches(|c| SIGNS.contains(&c) || c == ' '))
}

/// The entry for somebody shown in a picture: `label`, and of their looks only what the person wrote themselves, whose words are `said`. The
/// language model tends to make up the rest, which works against the picture.
fn shown(label: &str, rest: &str, said: &[String]) -> String {
    const LITTLE: [&str; 14] = ["with", "from", "over", "under", "into", "and", "the", "her", "his", "ein", "eine", "einer", "einem", "einen"];
    let theirs = |part: &&str| {
        let all: Vec<String> = words(part).into_iter().filter(|word| !LITTLE.contains(&word.as_str())).collect();
        let long: Vec<_> = all.iter().filter(|word| word.chars().count() > 3).collect();
        let telling = if long.is_empty() { all.iter().collect() } else { long };
        !telling.is_empty() && telling.iter().filter(|word| said.contains(word)).count() * 2 >= telling.len()
    };
    let kept: Vec<&str> = rest.split([',', ';', '(', ')', '.', '，', '、', '；', '（', '）', '。']).map(str::trim).filter(theirs).collect();
    if kept.is_empty() { label.to_owned() } else { format!("{label}: {}", kept.join(", ")) }
}

/// Where in `text` something stands in quotation marks, of whichever language, without the marks. An apostrophe is none.
fn quoted(text: &str) -> Vec<std::ops::Range<usize>> {
    const MARKS: [(char, &str); 9] = [
        ('"', "\""), ('“', "”"), ('„', "“”"), ('«', "»"), ('»', "«"), ('「', "」"), ('\'', "'"), ('‘', "’"), ('‚', "‘’"),
    ];
    let (mut found, mut from) = (vec![], 0);
    while let Some((at, open, close)) = text[from..].char_indices().find_map(|(at, c)| MARKS.iter().find(|(open, _)| *open == c).map(|(_, close)| (from + at, c, *close))) {
        let start = at + open.len_utf8();
        let single = matches!(open, '\'' | '‘' | '‚');
        let in_a_word = |c: Option<char>| single && c.is_some_and(char::is_alphanumeric);
        let end = text[start..].char_indices().map(|(at, c)| (start + at, c))
            .find(|(at, c)| close.contains(*c) && !in_a_word(text[at + c.len_utf8()..].chars().next()))
            .filter(|_| !in_a_word(text[..at].chars().next_back()));
        from = match end {
            Some((end, mark)) => {
                found.push(start..end);
                end + mark.len_utf8()
            }
            None => start,
        };
    }
    found
}

/// The words of `text`, without capitals, marks and apostrophes; where words aren't written apart, its characters.
fn words(text: &str) -> Vec<String> {
    let (mut words, mut word) = (vec![], String::new());
    for c in text.chars().chain([' ']) {
        match c {
            c if joins(c) => word.extend(c.to_lowercase()),
            '\'' | '’' => {}
            c => {
                words.extend(Some(std::mem::take(&mut word)).filter(|word| !word.is_empty()));
                words.extend(unspaced(c).then(|| c.to_string()));
            }
        }
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(happens: &[&str]) -> String {
        let segments: Vec<_> = happens.iter().map(|happens| json!({"happens": happens, MOVES: "It rests on Amy.", "in_view": "Amy, in the middle", "ends": "Amy bows."})).collect();
        json!({"segments": segments}).to_string()
    }

    fn of(people: &[&str]) -> Course {
        let same = json!({"look": "anime", "people": people, PLACE: "a stage in the snow", "light": "a spotlight", CAMERA: "beside Amy", "sound": "rain", "music": ""});
        Course { same, course: vec![] }
    }

    fn wrong(prompt: &str, happens: &[&str]) -> Vec<Wrong> {
        answered(&reply(happens), &of(&[]), prompt, happens.len(), &[]).unwrap().1
    }

    #[test]
    fn a_spoken_line_is_there_once_and_as_it_was_written() {
        let prompt = "She says \"Look!\", then: „Nein.“ He answers 'I can't, Amy's gone.'";
        let all = ["She says \"Look!\" and \"Nein\".", "He sighs: \"I can't, Amy's gone.\""];
        assert_eq!(wrong(prompt, &all), vec![]);
        // A field is called `look`, and "no" is in "snow" and in what isn't spoken.
        assert_eq!(wrong(prompt, &["She points. \"Nein\"", all[1]]), [Wrong::LineLost]);
        assert_eq!(wrong("\"No.\"", &["There is no wind in the snow."]), [Wrong::LineLost]);
        assert_eq!(wrong(prompt, &[all[0], "He sighs."]), [Wrong::LineLost]);
        assert_eq!(wrong(prompt, &[all[0], all[1], all[1]]), [Wrong::LineLost]);
        assert_eq!(wrong("\"No.\" he says. \"No.\"", &["\"No.\"", "\"No!\""]), vec![]);
        assert_eq!(wrong(prompt, &[all[0], all[1], "\"And now?\""]), [Wrong::LineMore]);
        assert_eq!(wrong("the dogs' bowl, 5'10\" tall", &["Amy's dog eats."]), vec![]);
        assert!(answered(&reply(&["a", "b"]), &of(&[]), "", 3, &[]).unwrap_err().contains("not 3"));
        assert!(answered("Sure! Here it is", &of(&[]), "", 2, &[]).is_err() && course("Sure! Here it is").is_err());
    }

    #[test]
    fn a_name_in_brackets_comes_back_in_brackets() {
        let prompt = "<Amy> drives <Red Car> past <Car> to the sound of <Edit:Audio1>.";
        let pictures = ["Car".to_owned(), "Red Car".to_owned()];
        let happens = ["Amy, in Red Car, sees Car. \"Amy, come home\"", "Amyl and Amy's Cars. <Edit:Audio1>"];
        let (divided, wrong) = answered(&reply(&happens), &of(&["Amy: a woman"]), prompt, 2, &pictures).unwrap();
        assert_eq!(divided.segments[0].happens, "<Amy>, in <Red Car>, sees <Car>. \"Amy, come home\" It rests on <Amy>.");
        assert_eq!(divided.segments[1].happens, "Amyl and <Amy>'s Cars. <Edit:Audio1> It rests on <Amy>.");
        assert_eq!((divided.same.camera.as_str(), divided.segments[0].ends.as_str()), ("beside <Amy>", "<Amy> bows."));
        assert_eq!(divided.same.place, "a stage in the snow");
        // Not shown in a picture: her voice, say. What Qwen4 writes about her stays.
        assert_eq!(divided.same.people, ["<Car>", "<Red Car>", "<Amy>: a woman"]);
        assert_eq!(wrong, [Wrong::LineMore]);
        let lost = |happens: &str| answered(&reply(&[happens]), &of(&[]), prompt, 1, &[]).unwrap().1;
        assert_eq!(lost("The woman, Red Car, Car, <Edit:Audio1>"), vec![], "her name is in `ends`");
        assert_eq!(lost("Amy, Red Car, <Edit:Audio1>"), [Wrong::Names(vec!["Car".into()])]);
        assert_eq!(lost("Amy, Red Car, Car"), [Wrong::Names(vec!["<Edit:Audio1>".into()])]);
        assert_eq!(named("Amyが歩く。<Red Car>", &["Red Car".into(), "Amy".into(), "Car".into()]), "<Amy>が歩く。<Red Car>");
    }

    #[test]
    fn of_somebody_in_a_picture_only_the_persons_own_words_stay() {
        let pictures = ["Amy".to_owned()];
        let people = |prompt: &str, people: &[&str]| answered(&reply(&["Amy waves."]), &of(people), prompt, 1, &pictures).unwrap().0.same.people;
        let prompt = "<Amy> with wet hair, now in a red evening dress, and her dog.";
        for (said, stays) in [
            ("Amy — a slender woman in her late twenties, wearing a navy coat", "<Amy>"),
            ("Amy: a woman of thirty, wet hair, now wearing a red evening dress", "<Amy>: wet hair, now wearing a red evening dress"),
            ("<Amy>", "<Amy>"),
        ] {
            assert_eq!(people(prompt, &[said]), [stays]);
        }
        let others = ["Amy's dog: a small brown terrier", "Amy-Lou: a girl of six", "Amyl: a man of fifty", "Amy"];
        assert_eq!(people(prompt, &others), ["<Amy>'s dog: a small brown terrier", "Amy-Lou: a girl of six", "<Amy>"]);
        // No segment has a dog.
        assert_eq!(people(prompt, &["a dog: brown"]), ["<Amy>"]);
        assert_eq!(people(prompt, &["Amy: a woman with a long dark coat"]), ["<Amy>"]);
        assert_eq!(people("<Amy>は赤いドレスを着ている。", &["Amy：赤いドレス、茶色の長い髪"]), ["<Amy>: 赤いドレス"]);
        // A place in a picture, and a name painted on a boat.
        let mut course = of(&["Tom: a man of sixty"]);
        course.same[PLACE] = "Harbour, a stone quay with a boat called \"Marie\"".into();
        let (divided, wrong) = answered(&reply(&["Tom waves."]), &course, "Tom in <Harbour>, by the boat \"Marie\".", 1, &["Harbour".to_owned()]).unwrap();
        assert_eq!((divided.same.people.len(), divided.same.place.as_str()), (1, "<Harbour>"));
        assert_eq!(wrong, [Wrong::LineLost]);
        course.same[PLACE] = "A quay with a boat called \"Marie\", Harbour".into();
        assert_eq!(answered(&reply(&["Tom waves."]), &course, "Tom in <Harbour>, by the boat \"Marie\".", 1, &["Harbour".to_owned()]).unwrap().1, vec![]);
    }

    /// Ten things a person would write in one short sentence: what's done on the spot is over in a few seconds, and the walk gets the minute.
    #[test]
    fn what_goes_somewhere_gets_the_time_that_is_left() {
        let spot = |seconds: f64| Thing { seconds, at_s: -1.0, ..Default::default() };
        let goes = |seconds: f64| Thing { goes_somewhere: true, ..spot(seconds) };
        let ends = [12.3, 24.3, 36.3, 48.4, 60.4];
        let round = |things: &[Thing]| laid(things, &ends).iter().map(|(from, to)| ((from * 10.0).round() / 10.0, (to * 10.0).round() / 10.0)).collect::<Vec<_>>();
        // Skates, stops, looks up, skates back.
        assert_eq!(round(&[goes(10.0), spot(2.0), spot(40.0), goes(10.0)]), [(0.0, 26.7), (26.7, 28.7), (28.7, 33.7), (33.7, 60.4)]);
        // It would stop over an edge, so it stops before or after it; what begins just before an edge begins there.
        assert_eq!(round(&[goes(8.0), spot(4.0), goes(12.0)]), [(0.0, 24.3), (24.3, 27.2), (27.2, 60.4)]);
        assert_eq!(round(&[goes(2.0), spot(2.0), goes(8.0)]), [(0.0, 12.3), (12.3, 16.1), (16.1, 60.4)]);
        // Rolls along, finds a flower, picks it up: with a minute for it, neither is over in a wink.
        assert_eq!(round(&[goes(5.0), spot(2.0), spot(2.0)]), [(0.0, 50.4), (50.4, 55.4), (55.4, 60.4)]);
        // It sleeps as long as the description says.
        assert_eq!(round(&[Thing { lasts: true, ..spot(30.0) }, spot(3.0)]), [(0.0, 55.4), (55.4, 60.4)]);
        // Nothing moves at all: everything takes its share.
        assert_eq!(round(&[spot(4.0), spot(4.0)]).last(), Some(&(30.2, 60.4)));
        // At a second the description names.
        assert_eq!(round(&[goes(5.0), Thing { at_s: 40.0, ..spot(3.0) }, goes(5.0)]), [(0.0, 40.0), (40.0, 45.0), (45.0, 60.4)]);
        // All of it is there, in its order, whatever the language model says of it.
        for things in [vec![spot(900.0); 40], vec![goes(1.0); 40], vec![Thing { at_s: 60.0, ..goes(900.0) }, Thing { at_s: 3.0, ..spot(1.0) }], vec![Thing { at_s: 0.0, ..spot(1.0) }; 3]] {
            let laid = laid(&things, &ends);
            assert_eq!((laid.len(), laid[0].0, laid.last().unwrap().1), (things.len(), 0.0, 60.4));
            assert!(laid.windows(2).all(|two| two[0].1 <= two[1].0 + 1e-9) && laid.iter().all(|(from, to)| from <= to), "{laid:?}");
        }
        assert!(laid(&[], &ends).is_empty() && laid(&[spot(1.0)], &[]).is_empty());
    }

    #[test]
    fn the_forms_ask_for_the_course_and_then_for_exactly_the_segments_and_no_brackets() {
        let segments = [json!({"start_s": 0.0, "end_s": 12.3}), json!({"start_s": 12.3, "end_s": 24.0})];
        let (prompt, pictures) = ("<Amy> waves at <Tom> and <Edit:Video1>", ["Amy".to_owned()]);
        let said = |payload: &Map<String, Value>| serde_json::from_str::<Value>(payload["prompt"].as_str().unwrap()).unwrap();
        let first = course_asked(prompt, &segments, &pictures);
        assert!(!first["prompt"].as_str().unwrap().contains("24"), "it isn't told how long the shot is");
        let course = course(&json!({"same": of(&["Amy"]).same, "course": [
            {"what": "Amy walks", "goes_somewhere": true, "seconds": 9, "lasts": false, "at_s": -1}, {"what": "Amy waves", "goes_somewhere": false, "seconds": 3, "lasts": false, "at_s": -1},
        ]}).to_string()).unwrap();
        let asked = |wrong: &[Wrong]| asked(prompt, &segments, &pictures, &course, wrong);
        let second = asked(&[]);
        assert_eq!(second["schema"]["properties"]["segments"]["minItems"], 2);
        assert_eq!(second["schema"]["properties"]["segments"]["maxItems"], 2);
        assert_eq!(said(&second)["segments"], json!([
            {"lasts_s": 12.0, "things": [{"what": "Amy walks", "seconds": 12.0, "goes_on": false, "will_go_on": true, "camera_goes_along": true}]},
            {"lasts_s": 12.0, "things": [
                {"what": "Amy walks", "seconds": 7.0, "goes_on": true, "will_go_on": false, "camera_goes_along": true},
                {"what": "Amy waves", "seconds": 5.0, "goes_on": false, "will_go_on": false, "camera_goes_along": false},
            ]},
        ]));
        assert_eq!(said(&second)["same"]["look"], "anime");
        // However many things there are, each is told, and in one segment at least.
        let many = Course { course: (0..90).map(|n| Thing { what: format!("thing {n}."), seconds: 3.0, at_s: -1.0, ..Default::default() }).collect(), ..of(&[]) };
        let told = said(&super::asked(prompt, &segments, &pictures, &many, &[]))["segments"].to_string();
        assert!((0..90).all(|n| told.contains(&format!("thing {n}."))), "{told}");
        fn names(schema: &Value) -> Vec<String> {
            let within = |schema: &Value| schema["properties"].as_object().into_iter().flatten().flat_map(|(name, schema)| [vec![name.clone()], names(schema)].concat()).collect::<Vec<_>>();
            [within(schema), within(&schema["items"])].concat()
        }
        for (payload, guide, beside) in [(&first, COURSE, vec![]), (&second, GUIDE, vec!["same", "things", "goes_on", "will_go_on", "camera_goes_along"])] {
            assert_eq!(said(payload)["description"], "Amy waves at Tom and <Edit:Video1>");
            assert_eq!((&said(payload)["names"], &said(payload)["never_describe"]), (&json!(["Amy", "Tom"]), &json!(["Amy"])));
            assert_eq!((&payload["presence_penalty"], &payload["temperature"], &payload["system"]), (&json!(0.0), &json!(0.35), &json!(guide)));
            for key in names(&payload["schema"]).iter().map(String::as_str).chain(["description", "names", "never_describe"]).chain(beside) {
                assert!(guide.contains(&format!("`{key}`")), "the guide says nothing of `{key}`");
            }
        }
        let again = asked(&[Wrong::Names(vec!["Tom".into()]), Wrong::LineLost]);
        assert!(again["system"].as_str().unwrap().ends_with("this was missing: Tom, and something the description has in quotation marks was missing, changed or there twice. Avoid that."));
    }
}
