//! `_/prompt-enhancer/divide`: one shot's description, divided into the segments a video model makes one after another
//! (`cl-1580`). The caller counts the segments out by what its model makes in one go; Qwen-4 only writes the words.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen::prelude::*;

/// What the language model is told.
const GUIDE: &str = include_str!("divide.md");

/// What the language model is asked for as `place`. By this name it leaves out what the shot only reaches later.
const PLACE: &str = "place_where_it_begins";
/// And as `camera`: what doesn't change. What the camera does is asked for each segment (`MOVES`), or it would follow somebody who has come
/// to rest, and the video model would have them get up again.
const CAMERA: &str = "camera_position";
const MOVES: &str = "camera_moves";
/// As `in_picture` and `place_in_picture`.
const SEEN: (&str, &str) = ("in_the_picture", "place_in_the_picture");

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
    /// Whom the picture shows at that moment, by their names in `people`, and whether it shows the place. Who isn't in it and comes back
    /// later has to be shown to the video model.
    pub in_picture: Vec<String>,
    pub place_in_picture: bool,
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

/// The request to the language model. `wrong`: what was wrong with its last answer.
pub(crate) fn asked(prompt: &str, segments: &[Value], pictures: &[String], wrong: &[Wrong]) -> Map<String, Value> {
    let text = |least: u32| json!({"type": "string", "minLength": least, "maxLength": MOST});
    let record = |fields: &[(&str, Value)]| {
        let names: Vec<_> = fields.iter().map(|(name, _)| *name).collect();
        let fields: Map<_, _> = fields.iter().map(|(name, field)| ((*name).to_owned(), field.clone())).collect();
        json!({"type": "object", "required": names, "additionalProperties": false, "properties": fields})
    };
    let count = segments.len();
    let schema = record(&[
        ("same", record(&[
            ("look", text(1)),
            ("people", json!({"type": "array", "maxItems": 12, "items": text(1)})),
            (PLACE, text(1)), ("light", text(1)), (CAMERA, text(1)), ("sound", text(1)), ("music", text(0)),
        ])),
        ("segments", json!({
            "type": "array", "minItems": count, "maxItems": count, "items": record(&[
                ("happens", text(1)), (MOVES, text(1)), ("ends", text(1)),
                (SEEN.0, json!({"type": "array", "maxItems": 12, "items": {"type": "string", "minLength": 1, "maxLength": 80}})), (SEEN.1, json!({"type": "boolean"})),
            ]),
        })),
    ]);
    // Without the brackets, which the language model tends to drop: `named` puts them back.
    let names = names_of(prompt, pictures);
    let description = names.iter().fold(prompt.trim().to_owned(), |text, name| text.replace(&format!("<{name}>"), name));
    let said = json!({"description": description, "names": names, "never_describe": pictures, "segments": segments});
    let system = match wrong {
        [] => GUIDE.to_owned(),
        wrong => format!("{GUIDE}\nYou were asked this before, and in your answer {}. Avoid that.", wrong.iter().map(Wrong::told).collect::<Vec<_>>().join(", and ")),
    };
    let mut payload = Map::new();
    payload.insert("system".into(), system.into());
    payload.insert("prompt".into(), said.to_string().into());
    payload.insert("schema".into(), schema);
    payload.insert("thinking".into(), false.into());
    payload.insert("max_tokens".into(), json!(1024 + 512 * count));
    payload.insert("temperature".into(), json!(0.35));
    payload.insert("top_p".into(), json!(0.9));
    payload.insert("top_k".into(), json!(40));
    // No penalty for words it has written already: names and descriptions are to be the same everywhere.
    api::builtins::plain_sampling("qwen4/ask", &mut payload);
    payload
}

/// The reply, and what's wrong with it.
pub(crate) fn answered(raw: &str, prompt: &str, count: usize, pictures: &[String]) -> std::result::Result<(Divided, Vec<Wrong>), String> {
    let text = api::think::strip_think_blocks(raw);
    let mut said: Value = serde_json::from_str(api::param_inference::strip_markdown_fence(&text)).unwrap_or_default();
    if let Some(same) = said.get_mut("same").and_then(Value::as_object_mut) {
        for (asked, field) in [(PLACE, "place"), (CAMERA, "camera")] {
            same.remove(asked).and_then(|text| same.insert(field.into(), text));
        }
    }
    for segment in said.get_mut("segments").and_then(Value::as_array_mut).into_iter().flatten().filter_map(Value::as_object_mut) {
        for (asked, field) in [(SEEN.0, "in_picture"), (SEEN.1, "place_in_picture")] {
            segment.remove(asked).and_then(|seen| segment.insert(field.into(), seen));
        }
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

    fn reply(people: &[&str], happens: &[&str]) -> String {
        let segments: Vec<_> = happens.iter().map(|happens| json!({"happens": happens, MOVES: "It rests on Amy.", "ends": "Amy bows.", SEEN.0: ["Amy"], SEEN.1: false})).collect();
        json!({
            "same": {"look": "anime", "people": people, PLACE: "a stage in the snow", "light": "a spotlight", CAMERA: "beside Amy", "sound": "rain", "music": ""},
            "segments": segments,
        }).to_string()
    }

    fn wrong(prompt: &str, happens: &[&str]) -> Vec<Wrong> {
        answered(&reply(&[], happens), prompt, happens.len(), &[]).unwrap().1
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
        assert!(answered(&reply(&[], &["a", "b"]), "", 3, &[]).unwrap_err().contains("not 3"));
        assert!(answered("Sure! Here it is", "", 2, &[]).is_err());
    }

    #[test]
    fn a_name_in_brackets_comes_back_in_brackets() {
        let prompt = "<Amy> drives <Red Car> past <Car> to the sound of <Edit:Audio1>.";
        let pictures = ["Car".to_owned(), "Red Car".to_owned()];
        let happens = ["Amy, in Red Car, sees Car. \"Amy, come home\"", "Amyl and Amy's Cars. <Edit:Audio1>"];
        let (divided, wrong) = answered(&reply(&["Amy: a woman"], &happens), prompt, 2, &pictures).unwrap();
        assert_eq!(divided.segments[0].happens, "<Amy>, in <Red Car>, sees <Car>. \"Amy, come home\" It rests on <Amy>.");
        assert_eq!(divided.segments[1].happens, "Amyl and <Amy>'s Cars. <Edit:Audio1> It rests on <Amy>.");
        assert_eq!((divided.same.camera.as_str(), divided.segments[0].ends.as_str()), ("beside <Amy>", "<Amy> bows."));
        assert_eq!(divided.same.place, "a stage in the snow");
        assert_eq!((divided.segments[1].in_picture.as_slice(), divided.segments[1].place_in_picture), (&["Amy".to_owned()][..], false));
        // Not shown in a picture: her voice, say. What Qwen4 writes about her stays.
        assert_eq!(divided.same.people, ["<Car>", "<Red Car>", "<Amy>: a woman"]);
        assert_eq!(wrong, [Wrong::LineMore]);
        let lost = |happens: &str| answered(&reply(&[], &[happens]), prompt, 1, &[]).unwrap().1;
        assert_eq!(lost("The woman, Red Car, Car, <Edit:Audio1>"), vec![], "her name is in `ends`");
        assert_eq!(lost("Amy, Red Car, <Edit:Audio1>"), [Wrong::Names(vec!["Car".into()])]);
        assert_eq!(lost("Amy, Red Car, Car"), [Wrong::Names(vec!["<Edit:Audio1>".into()])]);
        assert_eq!(named("Amyが歩く。<Red Car>", &["Red Car".into(), "Amy".into(), "Car".into()]), "<Amy>が歩く。<Red Car>");
    }

    #[test]
    fn of_somebody_in_a_picture_only_the_persons_own_words_stay() {
        let pictures = ["Amy".to_owned()];
        let people = |prompt: &str, people: &[&str]| answered(&reply(people, &["Amy waves."]), prompt, 1, &pictures).unwrap().0.same.people;
        let prompt = "<Amy> with wet hair, now in a red evening dress, and her dog.";
        for (said, stays) in [
            ("Amy — a slender woman in her late twenties, wearing a navy coat", "<Amy>"),
            ("Amy: a woman of thirty, wet hair, now wearing a red evening dress", "<Amy>: wet hair, now wearing a red evening dress"),
            ("<Amy>", "<Amy>"),
        ] {
            assert_eq!(people(prompt, &[said]), [stays]);
        }
        let others = ["Amy's dog: a small brown terrier", "Amy-Lou: a girl of six", "Amyl: a man of fifty", "Amy"];
        assert_eq!(people(prompt, &others), ["<Amy>'s dog: a small brown terrier", "Amy-Lou: a girl of six", "Amyl: a man of fifty", "<Amy>"]);
        assert_eq!(people(prompt, &["a dog: brown"]), ["<Amy>", "a dog: brown"]);
        assert_eq!(people(prompt, &["Amy: a woman with a long dark coat"]), ["<Amy>"]);
        assert_eq!(people("<Amy>は赤いドレスを着ている。", &["Amy：赤いドレス、茶色の長い髪"]), ["<Amy>: 赤いドレス"]);
        // A place in a picture, and a name painted on a boat.
        let mut said: Value = serde_json::from_str(&reply(&["Tom: a man of sixty"], &["Tom waves."])).unwrap();
        said["same"][PLACE] = "Harbour, a stone quay with a boat called \"Marie\"".into();
        let (divided, wrong) = answered(&said.to_string(), "Tom in <Harbour>, by the boat \"Marie\".", 1, &["Harbour".to_owned()]).unwrap();
        assert_eq!((divided.same.people.len(), divided.same.place.as_str()), (1, "<Harbour>"));
        assert_eq!(wrong, [Wrong::LineLost]);
        said["same"][PLACE] = "A quay with a boat called \"Marie\", Harbour".into();
        assert_eq!(answered(&said.to_string(), "Tom in <Harbour>, by the boat \"Marie\".", 1, &["Harbour".to_owned()]).unwrap().1, vec![]);
    }

    #[test]
    fn the_form_asks_for_exactly_the_segments_and_no_brackets() {
        let segments = [json!({"start_s": 0.0, "end_s": 12.3}), json!({"start_s": 12.3, "end_s": 24.0})];
        let asked = |wrong: &[Wrong]| asked("<Amy> waves at <Tom> and <Edit:Video1>", &segments, &["Amy".to_owned()], wrong);
        let payload = asked(&[]);
        assert_eq!(payload["schema"]["properties"]["segments"]["minItems"], 2);
        assert_eq!(payload["schema"]["properties"]["segments"]["maxItems"], 2);
        assert_eq!((&payload["presence_penalty"], &payload["temperature"]), (&json!(0.0), &json!(0.35)));
        let said: Value = serde_json::from_str(payload["prompt"].as_str().unwrap()).unwrap();
        assert_eq!(said["description"], "Amy waves at Tom and <Edit:Video1>");
        assert_eq!((&said["names"], &said["never_describe"]), (&json!(["Amy", "Tom"]), &json!(["Amy"])));
        let fields = payload["schema"]["properties"]["same"]["properties"].as_object().unwrap();
        for key in fields.keys().map(String::as_str).chain(["description", "names", "never_describe", "start_s", "happens", MOVES, "ends", SEEN.0, SEEN.1]) {
            assert!(GUIDE.contains(&format!("`{key}`")), "the guide says nothing of `{key}`");
        }
        assert_eq!(payload["system"], GUIDE);
        let again = asked(&[Wrong::Names(vec!["Tom".into()]), Wrong::LineLost]);
        assert!(again["system"].as_str().unwrap().ends_with("this was missing: Tom, and something the description has in quotation marks was missing, changed or there twice. Avoid that."));
    }
}
