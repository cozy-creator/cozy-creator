//! Which runs are made in several goes (`api::calcifer::goes`, `cl-1580`).
use api::{calcifer::goes::{BEGAN, Goes, heard_in}, interface::{Callable, GoesOn}, machine as v1};
use serde_json::{Map, Value};
use strassen_media::{FrameGrid, timeline::Goes as Grid};

/// How a function that says `on` makes a longer one; None: its numbers don't work.
pub(crate) fn grid(on: &GoesOn) -> Option<Grid> {
    Grid::new(on.fps, FrameGrid::new(on.every, on.offset, on.least, on.most), on.carries)
}

/// The most seconds the length of one go of `callable` takes, by its own field.
fn takes(callable: &Callable, length: &str) -> Option<f64> {
    callable.request.fields.iter().find(|field| field.name == length)?.constraints.le
}

/// `seconds` of a call of `callable` as one go takes them. A go of the most frames may last a little longer than its field says.
pub(crate) fn within(callable: &Callable, seconds: f64) -> f64 {
    let Some((on, most)) = callable.goes_on.as_ref().and_then(|on| Some((on, takes(callable, &on.length)?))) else { return seconds };
    if (seconds * f64::from(on.fps)).round() as u32 <= on.most { seconds.min(most) } else { seconds }
}

/// The field of a call of `callable` with `payload` that is the length of what's made in several goes, and the most seconds it takes.
pub(crate) fn longest<'a>(callable: &'a Callable, payload: &Map<String, Value>) -> Option<(&'a str, f64)> {
    let on = callable.goes_on.as_ref()?;
    // One that goes on from a take of its own already says how its first go begins, and is one go.
    // So is one with a field that means a go's own time.
    let filled = |field: &String| payload.get(field).is_some_and(|value| !value.is_null() && value.as_array().is_none_or(|items| !items.is_empty()));
    if picks_up(callable, payload) || on.alone.iter().any(filled) {
        return None;
    }
    grid(on)?;
    Some((&on.length, on.longest()?))
}

/// The frame each go of a call of `callable` with `payload` ends at; None if one is enough, or it makes only one.
fn ends(callable: &Callable, payload: &Map<String, Value>) -> Option<Vec<u32>> {
    let (on, (length, most)) = (callable.goes_on.as_ref()?, longest(callable, payload)?);
    let frames = (payload.get(length)?.as_f64()?.min(most) * f64::from(on.fps)).round() as u32;
    grid(on).filter(|_| frames > on.most).map(|grid| grid.ends(frames, false))
}

/// How many goes a call of `callable` with `payload` has.
pub(crate) fn count(callable: &Callable, payload: &Map<String, Value>) -> u32 {
    ends(callable, payload).map_or(1, |ends| ends.len() as u32)
}

/// The goes of a call of `callable` with `payload`, which reads `files`; None if one is enough. `divide`: its description is divided over
/// them, else each gets it whole.
pub(crate) fn of(callable: &Callable, payload: &Map<String, Value>, files: &[v1::InputFile], divide: bool) -> Option<Goes> {
    let field = crate::project::binder::primary_prompt_field(callable).map(str::to_owned);
    let on = callable.goes_on.clone()?;
    let takes = takes(callable, &on.length);
    Some(Goes::new(on, field, payload, files, ends(callable, payload)?, takes, divide))
}

/// Whether a call of `callable` with `payload` goes on from a film.
pub(crate) fn picks_up(callable: &Callable, payload: &Map<String, Value>) -> bool {
    callable.goes_on.as_ref().is_some_and(|on| payload.get(&on.pickup).is_some_and(|pickup| !pickup.is_null()))
}

/// Says in `payload`, a call of `callable` that picks up a film, of each sound the film was made with where in it that began: it's heard on
/// from there. Any other begins with the new part. `made`: what the run that made a file was asked, and its result.
pub(crate) fn heard_on(callable: &Callable, payload: &mut Map<String, Value>, made: impl FnOnce(&str) -> Option<(Map<String, Value>, Value)>) {
    let (Some(on), Some(field)) = (&callable.goes_on, crate::project::binder::primary_prompt_field(callable)) else { return };
    let film = payload.get(&on.pickup).and_then(|pickup| pickup.get("take")).and_then(|take| take.get("file").unwrap_or(take).as_str());
    let Some((asked, result)) = film.and_then(made) else { return };
    let sounds = |payload: &Map<String, Value>| payload.get(field).and_then(|prompt| prompt.get("references")?.as_array().cloned()).unwrap_or_default();
    // Picked up itself, its new sounds began with its last part.
    let part = picks_up(callable, &asked);
    let join = result.get("seams").and_then(|seams| seams.as_array()?.last()?.as_f64());
    let fps = result.get("fps").and_then(Value::as_f64).unwrap_or(f64::from(on.fps));
    let asked_refs = sounds(&asked);
    let had: Vec<(Value, f64)> = asked_refs
        .iter()
        .filter(|sound| heard_in(&asked, &asked_refs, *sound))
        .filter_map(|sound| {
            let began = sound.get(BEGAN).and_then(Value::as_f64).or(if part { join.map(|frame| frame / fps) } else { Some(0.0) })?;
            Some((sound.get("file")?.clone(), began))
        })
        .collect();
    let payload_refs = sounds(payload);
    let target_heard: Vec<bool> = payload_refs
        .iter()
        .map(|reference| heard_in(payload, &payload_refs, reference))
        .collect();
    let references = payload.get_mut(field).and_then(|prompt| prompt.get_mut("references")?.as_array_mut());
    for (reference, is_heard) in references.into_iter().flatten().zip(target_heard) {
        if !is_heard {
            continue;
        }
        let Some(sound) = reference.as_object_mut() else { continue };
        let Some((_, began)) = had.iter().find(|(file, _)| sound.get("file") == Some(file)) else { continue };
        sound.entry(BEGAN).or_insert(began.to_owned().into());
    }
}

/// `heard_on` for a run of `project` that is about to be sent with `payload`.
pub(crate) fn heard_on_in(calcifer: &crate::Calcifer, project: Option<&str>, callable: &Callable, payload: &mut Map<String, Value>) {
    use crate::store::RunJournal as _;
    heard_on(callable, payload, |film| {
        let found = match project {
            Some(project) => calcifer.project_store(project).ok()?.find_output_by_digest(film),
            None => calcifer.maintenance_store().find_output_by_digest(film),
        };
        let (run, _) = found.ok()??;
        let asked = serde_json::from_str(run.spec.payload.as_ref()?.get()).ok()?;
        let result = run.outcome.as_ref()?.result.as_ref().and_then(|result| serde_json::from_str(result.get()).ok()).unwrap_or_default();
        Some((asked, result))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::calcifer::{VideoSegmentStatus, goes::{Divided, FILM, LATENTS, REVISIONS, Same, Segment, Still}};
    use serde_json::json;

    fn asked(payload: Value, divide: bool) -> Option<Goes> {
        let interface = api::builtins::find("minimax-h3").unwrap().interface();
        let generate = interface.callables.iter().find(|callable| callable.name == "generate").unwrap();
        let file = |field: &str| v1::InputFile { field: field.into(), digest: "sha256:aa".into(), ..Default::default() };
        of(generate, payload.as_object().unwrap(), &[file("first_frame"), file("last_frame"), file("prompt.references[0].file")], divide)
    }

    fn outcome(film: &str, frames: u32) -> v1::Outcome {
        let output = |name: &str, digest: String| v1::Product { output: name.into(), digest, rev: 1, length: 9, ..Default::default() };
        v1::Outcome {
            status: "succeeded".into(),
            result: v1::Json::parse(&json!({"video": {"num_frames": frames}, "seams": [1]}).to_string()).ok(),
            outputs: vec![output("video", film.into()), output("latents", format!("{film}-end"))],
            ..Default::default()
        }
    }

    #[test]
    fn every_function_that_goes_on_says_numbers_that_work() {
        let interfaces = api::builtins::all().iter().map(|builtin| (builtin.package, builtin.interface()));
        let said: Vec<_> = interfaces.flat_map(|(package, interface)| interface.callables.into_iter().filter_map(move |callable| Some((package, callable.goes_on?)))).collect();
        assert!(said.iter().any(|(package, _)| package.contains("minimax-h3")));
        for (package, on) in said {
            assert!(grid(&on).is_some(), "{package}: {on:?}");
        }
    }

    #[test]
    fn a_minute_is_made_in_five_goes_each_from_the_end_of_the_last() {
        assert!(asked(json!({"duration_s": 15.0, "prompt": "a fox"}), true).is_none());
        assert!(asked(json!({"duration_s": 60.0, "prompt": "a fox", "pickup": {"take": "x", "out_frame": 24}}), true).is_none());
        let generate = api::builtins::find("minimax-h3").unwrap().interface().callables.into_iter().find(|callable| callable.name == "generate").unwrap();
        let most = |payload: Value| longest(&generate, payload.as_object().unwrap()).map(|(field, most)| (field.to_owned(), most));
        assert_eq!((most(json!({})), most(json!({"pickup": {"out_frame": 24}}))), (Some(("duration_s".to_owned(), 907.0)), None));
        // Pictures at times of their own are one shot's.
        assert_eq!((most(json!({"keyframes": []})).is_some(), most(json!({"keyframes": [{"image": "sha256:aa", "at_s": 4.0}]}))), (true, None));
        let prompt = json!({"text": "<Amy> walks.", "references": [{"key": "Amy", "type": "image", "file": "sha256:aa"}]});
        let mut goes = asked(json!({"duration_s": 60.0, "prompt": prompt, "first_frame": "sha256:aa", "last_frame": "sha256:aa", "seed": 7}), true).unwrap();
        assert_eq!((goes.count(), goes.said().as_str(), goes.divide), (5, "segment 1 of 5", true));
        let asks = goes.asks();
        assert_eq!((&asks["pictures"], asks["segments"].as_array().unwrap().len()), (&json!(["Amy"]), 5));
        assert_eq!(asks["segments"][1], json!({"start_s": 12.3, "end_s": 24.3}));

        let segment = |n: u32| Segment { happens: format!("Step {n}"), ends: format!("She stands at {n}"), ..Default::default() };
        let same = Same { look: "Anime".into(), people: vec!["<Amy>".into(), "a dog: white, brown ears".into()], sound: "Rain".into(), ..Default::default() };
        assert!(!goes.divided(Divided { same: same.clone(), segments: vec![segment(1)], ..Default::default() }));
        assert!(goes.divided(Divided { same, segments: (1..=5).map(segment).collect(), ..Default::default() }));

        let status = |goes: &Goes| -> String { goes.progress().segments.iter().map(|part| match part.status { VideoSegmentStatus::Completed => 'x', VideoSegmentStatus::InProgress => '>', _ => '.' }).collect() };
        let mut start = 0;
        let mut seen_seeds = std::collections::BTreeSet::new();
        for (n, end) in [294, 583, 872, 1161, 1450].into_iter().enumerate() {
            let (payload, files, words) = goes.go(true);
            let expected_seed = api::calcifer::goes::segment_seed(7, n);
            assert_eq!(payload["seed"], expected_seed);
            if n == 0 {
                assert_eq!(expected_seed, 7);
            }
            assert!(seen_seeds.insert(expected_seed), "go {n} reused seed {expected_seed}");
            let frames = (payload["duration_s"].as_f64().unwrap() * 24.0).round() as u32;
            assert_eq!(frames, end - start, "go {n}");
            assert_eq!((payload.contains_key("first_frame"), payload.contains_key("last_frame")), (n == 0, n == 4));
            assert!(words.contains(&format!("Step {}.", n + 1)) && words.contains("<Amy>.") && !words.contains("a dog") && words.contains("non_diegetic_music: N/A"), "{words}");
            assert_eq!(payload["prompt"]["text"], words);
            assert_eq!(words.contains(&format!("without a cut. She stands at {n}.")), n > 0, "{words}");
            let fields: Vec<&str> = files.iter().map(|file| file.field.as_str()).collect();
            match n {
                0 => assert_eq!(fields, ["first_frame", "prompt.references[0].file"]),
                _ => {
                    assert_eq!(payload["pickup"]["out_frame"], start);
                    assert_eq!(payload["pickup"]["take"]["latents"], json!(format!("film-{start}-end")));
                    assert!(fields.contains(&"pickup.take.file") && fields.contains(&"pickup.take.latents"), "{fields:?}");
                    assert_eq!(goes.go(false).0["pickup"]["take"]["latents"], Value::Null);
                }
            }
            assert_eq!((status(&goes), goes.progress().completed_frames), (format!("{}>{}", "x".repeat(n), ".".repeat(4 - n)), u64::from(start)));
            let more = goes.goes_on();
            let mut done = outcome(&format!("film-{end}"), end);
            goes.done(&done, n as u32 + 1).unwrap();
            goes.revised(&mut done);
            let kept: Vec<_> = done.outputs.iter().map(|output| (output.output.as_str(), output.index, output.rev)).collect();
            let (rev, index) = ((n as u64 + 1) * REVISIONS + 1, n as u32 + 1);
            assert_eq!(kept, if more { vec![(FILM, 0, rev), (LATENTS, index, rev)] } else { vec![(FILM, 0, rev), ("latents", 0, rev), (LATENTS, 5, rev)] });
            start = end;
        }
        let result = goes.result().unwrap();
        assert_eq!(result["seams"], json!([294, 583, 872, 1161]));
        assert_eq!((&result["shot"]["segments"][4]["start"], &result["shot"]["segments"][4]["prompt"]), (&json!(1161), &json!("Step 5")));
        assert_eq!(result["shot"]["same"]["look"], "Anime");
        // What isn't here doesn't count.
        goes.keep(2, |number| number == 1);
        assert_eq!((goes.made.len(), goes.made[0].latents.is_some(), goes.made[1].latents.is_some()), (2, true, false));
        assert!(!goes.whole() && api::calcifer::goes::Shot::of(&goes.result().unwrap()).unwrap().short());
    }

    /// Whatever length is asked, each go of it is a call its function takes.
    #[test]
    fn every_go_of_any_length_is_within_its_functions_own_limits() {
        let interfaces = api::builtins::all().iter().map(|builtin| (builtin.package, builtin.interface()));
        for (package, callable) in interfaces.flat_map(|(package, interface)| interface.callables.into_iter().map(move |callable| (package, callable))) {
            let Some(on) = &callable.goes_on else { continue };
            let bounds = &callable.request.fields.iter().find(|field| field.name == on.length).unwrap().constraints;
            let (least, most) = (bounds.ge.unwrap(), bounds.le.unwrap());
            let takes = |seconds: f64| (least..=most).contains(&seconds);
            for hundredths in (least * 100.0) as u32..=10_000 {
                let seconds = f64::from(hundredths) / 100.0;
                let payload = Map::from_iter([(on.length.clone(), json!(seconds))]);
                let Some(mut goes) = of(&callable, &payload, &[], false) else {
                    assert!(takes(within(&callable, seconds)), "{package}: {seconds} s in one go is {}", within(&callable, seconds));
                    continue;
                };
                for (n, end) in goes.ends().to_vec().into_iter().enumerate() {
                    let sent = goes.go(true).0[&on.length].as_f64().unwrap();
                    assert!(takes(sent), "{package}: go {n} of {seconds} s is {sent}");
                    goes.done(&outcome("film", end), n as u32 + 1).unwrap();
                }
            }
        }
    }

    #[test]
    fn a_go_is_told_only_of_those_who_are_in_it() {
        let segment = |happens: &str, ends: &str| Segment { happens: happens.into(), ends: ends.into(), ..Default::default() };
        let people = ["the young woman: red hair", "the baker: a stout man", "the small white dog: brown ears", "<Tom>", "der Uhrmacher: siebzig", "パン屋: 太った男"];
        let shown = |key: &str, kind: &str| json!({"key": key, "type": kind, "file": key});
        let prompt = json!({"text": "a walk", "references": [shown("Tom", "image"), shown("Harbour", "image"), shown("Sea", "audio"), shown("Hat", "image")]});
        let same = Same { people: people.map(str::to_owned).into(), ..Default::default() };
        let segments = vec![
            segment("The young woman walks past the harbour.", "The woman stands at the stall."),
            segment("The baker hands her a loaf.", "The baker waves to <Tom>."),
            segment("She strokes a dog.", "She smiles at the Uhrmachers Frau and at パン屋の娘."),
        ];
        let interface = api::builtins::find("minimax-h3").unwrap().interface();
        let generate = interface.callables.iter().find(|callable| callable.name == "generate").unwrap();
        let files: Vec<_> = ["Tom", "Harbour", "Sea", "Hat"].iter().enumerate().map(|(n, key)| v1::InputFile { field: format!("prompt.references[{n}].file"), digest: (*key).into(), ..Default::default() }).collect();
        let mut goes = of(generate, json!({"duration_s": 40.0, "prompt": prompt}).as_object().unwrap(), &files, true).unwrap();
        assert!(goes.divided(Divided { same, segments, ..Default::default() }));
        // Tom is named as the second ends, so the third begins with that. A hat nobody speaks of is shown throughout, as is what is heard.
        for (n, there, pictures) in [(0, vec![0], ["Harbour", "Sea", "Hat"]), (1, vec![0, 1, 3], ["Tom", "Sea", "Hat"]), (2, vec![0, 2, 3, 4, 5], ["Tom", "Sea", "Hat"])] {
            let (payload, files, words) = goes.go(true);
            let sent: Vec<&str> = payload["prompt"]["references"].as_array().unwrap().iter().map(|reference| reference["key"].as_str().unwrap()).collect();
            assert_eq!(sent, pictures, "go {n}: {words}");
            let files: Vec<_> = files.iter().filter(|file| file.field.starts_with("prompt.")).map(|file| (file.field.clone(), file.digest.as_str())).collect();
            assert_eq!(files, sent.iter().enumerate().map(|(at, key)| (format!("prompt.references[{at}].file"), *key)).collect::<Vec<_>>());
            let told: Vec<usize> = (0..people.len()).filter(|who| words.contains(people[*who])).collect();
            assert_eq!(told, there, "go {n}: {words}");
            goes.done(&outcome("film", 300 * (n + 1)), n + 1).unwrap();
        }
    }

    /// A song under a shot of a minute goes on from go to go. Of a person's own pickup, a sound that the film was made with goes on from where
    /// it began in it, be that its start or an earlier part; a new one says nothing, so it begins with the part.
    #[test]
    fn a_sound_the_film_has_already_says_where_it_began() {
        let interface = api::builtins::find("minimax-h3").unwrap().interface();
        let generate = interface.callables.iter().find(|callable| callable.name == "generate").unwrap();
        let sound = |file: &str| json!({"key": file, "type": "audio", "file": file});
        let asked = |seconds: f64, sounds: &[&str], film: Option<&str>| {
            let references: Vec<_> = sounds.iter().map(|file| sound(file)).chain([json!({"key": "Amy", "type": "image", "file": "amy"})]).collect();
            let mut payload = json!({"duration_s": seconds, "prompt": {"text": "<Amy> sings.", "references": references}});
            if let Some(film) = film { payload["pickup"] = json!({"take": {"type": "video", "file": film}, "out_frame": 120}); }
            payload.as_object().unwrap().clone()
        };
        let began = |payload: &Map<String, Value>| payload["prompt"]["references"].as_array().unwrap().iter().map(|reference| reference.get(BEGAN).cloned()).collect::<Vec<_>>();

        let mut goes = of(generate, &asked(28.0, &["song"], None), &[], false).unwrap();
        assert_eq!(began(&goes.go(true).0), [None, None]);
        goes.done(&outcome("film", 328), 1).unwrap();
        assert_eq!(began(&goes.go(true).0), [Some(json!(0.0)), None]);

        let mut first = asked(5.0, &["song", "line"], Some("take"));
        heard_on(generate, &mut first, |film| {
            assert_eq!(film, "take");
            Some((asked(5.0, &["song"], None), json!({"fps": 24})))
        });
        assert_eq!(began(&first), [Some(json!(0.0)), None, None]);
        // The line came in with the part that began at 5 s of that film.
        let mut second = asked(5.0, &["song", "line", "other"], Some("film"));
        heard_on(generate, &mut second, |_| Some((first.clone(), json!({"seams": [120], "fps": 24}))));
        assert_eq!(began(&second), [Some(json!(0.0)), Some(json!(5.0)), None, None]);
        // A film nobody here made, and a call that picks up nothing.
        let mut unknown = asked(5.0, &["song"], Some("film"));
        heard_on(generate, &mut unknown, |_| None);
        let mut fresh = asked(5.0, &["song"], None);
        heard_on(generate, &mut fresh, |_| panic!("nothing is picked up"));
        assert_eq!((began(&unknown), began(&fresh)), (vec![None, None], vec![None, None]));
    }

    /// A shot whose segments end with these in the picture, of `people` in a yard; `*` is the yard.
    fn leaving(people: &[&str], ends: &[&[&str]]) -> Goes {
        leaving_beside("Tom", people, ends)
    }

    /// The request has a picture named `key`.
    fn leaving_beside(key: &str, people: &[&str], ends: &[&[&str]]) -> Goes {
        let prompt = json!({"text": "a yard", "references": [{"key": key, "type": "image", "file": "sha256:aa"}]});
        let mut goes = asked(json!({"duration_s": 60.0, "prompt": prompt}), true).unwrap();
        let segment = |(n, there): (usize, &&[&str])| Segment {
            happens: format!("Step {n}"), ends: "All rest".into(),
            in_picture: Some(there.iter().filter(|name| **name != "*").map(|name| (*name).to_owned()).collect()), place_in_picture: Some(there.contains(&"*")),
        };
        let same = Same { people: people.iter().map(|who| (*who).to_owned()).collect(), place: "A yard with a well".into(), ..Default::default() };
        assert!(goes.divided(Divided { same, segments: ends.iter().enumerate().map(segment).collect(), ..Default::default() }));
        goes
    }

    /// Whom each go but the first is asked to be looked for, by the frames they were last seen in.
    fn looked_for(goes: &mut Goes) -> Vec<Vec<(String, u32, u32)>> {
        let mut asked = vec![];
        for (n, end) in [294, 583, 872, 1161, 1450].into_iter().enumerate() {
            let asks = goes.looks_for().map(|asks| asks["look_for"].as_array().unwrap().iter().map(|one| {
                let frame = |at: &str| (one[at].as_f64().unwrap() * 24.0).round() as u32;
                (one["looks"].as_str().unwrap().to_owned(), frame("from_s"), frame("until_s"))
            }).collect::<Vec<_>>());
            assert!(goes.looks_for().is_none(), "asked twice");
            if n > 0 { asked.push(asks.unwrap_or_default()) } else { assert_eq!(asks, None) }
            goes.done(&outcome("film", end), n as u32 + 1).unwrap();
        }
        asked
    }

    #[test]
    fn only_who_was_away_and_comes_back_is_looked_for() {
        let (old, young) = ("the old woman: a grey shawl", "the young woman: red hair");
        let yard = |from, until| ("A yard with a well".to_owned(), from, until);
        let of = |who: &str, from, until| (who.to_owned(), from, until);
        let none = Vec::<(String, u32, u32)>::new;
        // Nobody leaves; somebody comes late; somebody leaves for good; or nobody says who's there.
        for ends in [[&["the old woman", "*"][..]; 5], [&["*"], &["*"], &["the old woman", "*"], &["the old woman", "*"], &["the old woman"]], [&["the old woman", "*"], &["*"], &["*"], &["*"], &["*"]]] {
            assert!(looked_for(&mut leaving(&[old], &ends)).concat().is_empty(), "{ends:?}");
        }
        // Both leave, one after the other, and come back; the young one is no picture of the old one.
        let both: [&[&str]; 5] = [&["the old woman", "the young woman", "*"], &["the young woman", "*"], &["the old woman", "*"], &["*"], &["the old woman", "The young woman", "*"]];
        let asked = looked_for(&mut leaving(&[old, young, "<Tom>"], &both));
        assert_eq!(asked, [none(), vec![of(old, 0, 583), yard(0, 583)], none(), vec![of(old, 583, 1161), of(young, 294, 872), yard(294, 1161)]]);
        // The camera walks off with her, and the yard comes back by itself. Tom has a picture of his own.
        let walk: [&[&str]; 5] = [&["the old woman", "<Tom>", "*"], &["the old woman"], &[], &["<Tom>", "the old woman"], &["*"]];
        assert_eq!(looked_for(&mut leaving(&[old, "<Tom>"], &walk)), [none(), none(), vec![of(old, 294, 872)], vec![yard(0, 583)]]);
    }

    /// H3 takes "Old_Woman" and "old woman" for one name, and the last picture of it.
    #[test]
    fn a_still_has_a_name_of_its_own() {
        let ends: [&[&str]; 5] = [&["the old woman", "*"], &["*"], &["the old woman", "*"], &[], &[]];
        let mut goes = leaving_beside("Old_Woman", &["the old woman: a grey shawl"], &ends);
        for (n, end) in [(1, 294), (2, 583)] {
            goes.done(&outcome("film", end), n).unwrap();
        }
        assert!(goes.looks_for().is_some());
        let still = Still { run: api::ids::RunId::mint([1; 12]), index: 1, file: api::calcifer::goes::Left { digest: "her".into(), length: 5 }, media_type: "image/webp".into() };
        goes.found(vec![(0, still)]);
        let (payload, _, words) = goes.go(true);
        let shown: Vec<_> = payload["prompt"]["references"].as_array().unwrap().iter().filter(|one| one["role"] == "returns").map(|one| one["key"].as_str().unwrap()).collect();
        assert_eq!((shown, words.contains("<old woman 2>")), (vec!["old woman 2"], true), "{words}");
    }

    #[test]
    fn who_comes_back_is_shown_in_a_picture_and_told_of_by_its_name() {
        let still = |run: &str, index: u32| Still {
            run: api::ids::RunId::mint([index as u8; 12]), index, file: api::calcifer::goes::Left { digest: run.into(), length: 5 }, media_type: "image/webp".into(),
        };
        let people = ["the old woman: a grey shawl.", "the young woman: red hair", "<Tom>"];
        let ends: [&[&str]; 5] = [&["the old woman", "*"], &["the young woman"], &["the old woman", "the young woman", "*"], &[], &[]];
        let mut goes = leaving(&people, &ends);
        for (n, end) in [(1, 294), (2, 583)] {
            assert!(goes.looks_for().is_none(), "{n}");
            goes.done(&outcome("film", end), n).unwrap();
        }
        let plain = goes.go(true);
        assert!(goes.looks_for().is_some());
        assert_eq!(goes.looked_for(), "the old woman");
        // The place alone, without her: nothing is shown.
        goes.found(vec![(1, still("place", 1))]);
        assert_eq!((goes.looked_for().as_str(), goes.stills().len(), &goes.go(true)), ("the old woman", 0, &plain));
        goes.found(vec![(0, still("her", 1)), (1, still("place", 2))]);
        assert_eq!(goes.looked_for(), "");
        let (payload, files, words) = goes.go(true);
        assert!(words.contains("the old woman, <old woman>: a grey shawl. ") && words.contains("A yard with a well. The place is <setting>. "), "{words}");
        let shown = &payload["prompt"]["references"];
        assert_eq!(shown[0], json!({"key": "old woman", "type": "image", "asset_type": "character", "role": "returns", "description": "a grey shawl.", "file": "her"}));
        assert_eq!((&shown[1]["key"], &shown[1]["asset_type"], &shown[2]), (&json!("setting"), &json!("background"), &Value::Null));
        let sent: Vec<_> = files.iter().filter(|file| file.field.starts_with("prompt.")).map(|file| (file.field.as_str(), file.digest.as_str(), file.length)).collect();
        assert_eq!(sent, [("prompt.references[0].file", "her", 5), ("prompt.references[1].file", "place", 5)]);
        // Kept with the run, and the next go is shown nothing of it.
        let mut goes: Goes = serde_json::from_value(json!(goes)).unwrap();
        assert_eq!(goes.stills().len(), 2);
        goes.done(&outcome("film", 872), 3).unwrap();
        assert!(goes.stills().is_empty() && !goes.go(true).2.contains("<old woman>"));
    }

    #[test]
    fn undivided_every_go_has_the_words_as_they_are() {
        let mut goes = asked(json!({"duration_s": 28.0, "prompt": "a fox runs"}), false).unwrap();
        assert_eq!((goes.count(), goes.divide), (2, false));
        assert_eq!(goes.go(true).0["prompt"], "a fox runs");
        goes.done(&outcome("film", 328), 1).unwrap();
        assert_eq!((goes.go(true).0["prompt"].clone(), goes.short()), (json!("a fox runs"), "This is 14 s of the 28 s asked for (1 of 2 segments).".to_owned()));
    }

    #[test]
    fn goes_shows_keeps_audio_bearing_video_refs_and_heard_on_filters_voice_and_silent_refs() {
        let interface = api::builtins::find("minimax-h3").unwrap().interface();
        let generate = interface.callables.iter().find(|callable| callable.name == "generate").unwrap();
        let segment = |happens: &str, ends: &str| Segment { happens: happens.into(), ends: ends.into(), ..Default::default() };
        let divided = Divided {
            same: Same { people: vec!["<Amy>".into()], ..Default::default() },
            segments: vec![
                segment("<Clip> plays while <Amy> dances.", "<Amy> smiles."),
                segment("<Amy> walks across the stage.", "<Amy> bows."),
            ],
            ..Default::default()
        };
        let files = vec![
            v1::InputFile { field: "prompt.references[0].file".into(), digest: "amy".into(), ..Default::default() },
            v1::InputFile { field: "prompt.references[1].file".into(), digest: "clip".into(), ..Default::default() },
        ];

        // 1. `<Clip>` with `hear_source_audio: true` (no explicit audio ref) stays across segment 2
        //    even when the divider omits `<Clip>`, and receives `began_s = 0.0`.
        let p_hear = json!({
            "duration_s": 28.0,
            "hear_source_audio": true,
            "generate_audio": false,
            "prompt": {
                "text": "<Amy> dances to <Clip>.",
                "references": [
                    {"key": "Amy", "type": "image", "file": "amy"},
                    {"key": "Clip", "type": "video", "file": "clip"}
                ]
            }
        });
        let mut g_hear = of(generate, p_hear.as_object().unwrap(), &files, true).unwrap();
        assert!(g_hear.divided(divided.clone()));
        g_hear.done(&outcome("film-1", 294), 1).unwrap();
        let (seg2, seg2_files, _) = g_hear.go(true);
        let seg2_refs = seg2["prompt"]["references"].as_array().unwrap();
        let seg2_keys: Vec<&str> = seg2_refs.iter().map(|r| r["key"].as_str().unwrap()).collect();
        assert_eq!(seg2_keys, ["Amy", "Clip"]);
        assert_eq!(seg2_refs[1].get(BEGAN), Some(&json!(0.0)));
        assert!(seg2_files.iter().any(|f| f.field == "prompt.references[1].file" && f.digest == "clip"));

        // 2. `<Clip>` with explicit `use_audio: true` stays across segment 2 too.
        let p_use = json!({
            "duration_s": 28.0,
            "prompt": {
                "text": "<Amy> dances to <Clip>.",
                "references": [
                    {"key": "Amy", "type": "image", "file": "amy"},
                    {"key": "Clip", "type": "video", "file": "clip", "use_audio": true}
                ]
            }
        });
        let mut g_use = of(generate, p_use.as_object().unwrap(), &files, true).unwrap();
        assert!(g_use.divided(divided.clone()));
        g_use.done(&outcome("film-1", 294), 1).unwrap();
        let (seg2_use, _, _) = g_use.go(true);
        let use_keys: Vec<&str> = seg2_use["prompt"]["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["key"].as_str().unwrap())
            .collect();
        assert_eq!(use_keys, ["Amy", "Clip"]);

        // 3. Visual-only `<Clip>` (neither `use_audio: true` nor `hear_source_audio: true`) is
        //    still dropped on segment 2 when omitted by the divider.
        let p_visual = json!({
            "duration_s": 28.0,
            "prompt": {
                "text": "<Amy> dances to <Clip>.",
                "references": [
                    {"key": "Amy", "type": "image", "file": "amy"},
                    {"key": "Clip", "type": "video", "file": "clip"}
                ]
            }
        });
        let mut g_vis = of(generate, p_visual.as_object().unwrap(), &files, true).unwrap();
        assert!(g_vis.divided(divided.clone()));
        g_vis.done(&outcome("film-1", 294), 1).unwrap();
        let (seg2_vis, _, _) = g_vis.go(true);
        let vis_keys: Vec<&str> = seg2_vis["prompt"]["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["key"].as_str().unwrap())
            .collect();
        assert_eq!(vis_keys, ["Amy"]);

        let began_of = |payload: &Map<String, Value>| -> Vec<Option<Value>> {
            payload["prompt"]["references"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r.get(BEGAN).cloned())
                .collect()
        };

        // 4. Q4 explicit wire default (`hear_source_audio: false, generate_audio: true`):
        //    both `<Audio 1>` and `<Video 1 use_audio: true>` are heard and stamped `began_s = 0.0`.
        let files_3 = vec![
            v1::InputFile { field: "prompt.references[0].file".into(), digest: "amy".into(), ..Default::default() },
            v1::InputFile { field: "prompt.references[1].file".into(), digest: "song".into(), ..Default::default() },
            v1::InputFile { field: "prompt.references[2].file".into(), digest: "clip".into(), ..Default::default() },
        ];
        let p_q4 = json!({
            "duration_s": 28.0,
            "hear_source_audio": false,
            "generate_audio": true,
            "prompt": {
                "text": "<Amy> dances to <Clip>.",
                "references": [
                    {"key": "Amy", "type": "image", "file": "amy"},
                    {"key": "Song", "type": "audio", "file": "song"},
                    {"key": "Clip", "type": "video", "file": "clip", "use_audio": true}
                ]
            }
        });
        let mut g_q4 = of(generate, p_q4.as_object().unwrap(), &files_3, true).unwrap();
        assert!(g_q4.divided(divided.clone()));
        g_q4.done(&outcome("film-1", 294), 1).unwrap();
        let (seg2_q4, _, _) = g_q4.go(true);
        let q4_keys: Vec<&str> = seg2_q4["prompt"]["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["key"].as_str().unwrap())
            .collect();
        assert_eq!(q4_keys, ["Amy", "Song", "Clip"]);
        assert_eq!(began_of(&seg2_q4), [None, Some(json!(0.0)), Some(json!(0.0))]);

        let mut pickup_q4 = json!({
            "duration_s": 5.0,
            "hear_source_audio": false,
            "generate_audio": true,
            "pickup": {"take": {"type": "video", "file": "film-prev"}, "out_frame": 120},
            "prompt": {
                "text": "<Amy> sings.",
                "references": [
                    {"key": "Song", "type": "audio", "file": "song"},
                    {"key": "Clip", "type": "video", "file": "clip", "use_audio": true}
                ]
            }
        })
        .as_object()
        .unwrap()
        .clone();
        heard_on(generate, &mut pickup_q4, |_| Some((p_q4.as_object().unwrap().clone(), json!({"fps": 24}))));
        assert_eq!(began_of(&pickup_q4), [Some(json!(0.0)), Some(json!(0.0))]);

        // 5. Q3 mute (`hear_source_audio: false, generate_audio: false`) with `<Video 1 use_audio: true>`:
        //    dropped by `shows` when omitted by divider and NOT stamped by `heard_in`.
        let p_q3 = json!({
            "duration_s": 28.0,
            "hear_source_audio": false,
            "generate_audio": false,
            "prompt": {
                "text": "<Amy> dances to <Clip>.",
                "references": [
                    {"key": "Amy", "type": "image", "file": "amy"},
                    {"key": "Clip", "type": "video", "file": "clip", "use_audio": true}
                ]
            }
        });
        let mut g_q3 = of(generate, p_q3.as_object().unwrap(), &files, true).unwrap();
        assert!(g_q3.divided(divided.clone()));
        g_q3.done(&outcome("film-1", 294), 1).unwrap();
        let (seg2_q3, _, _) = g_q3.go(true);
        let q3_keys: Vec<&str> = seg2_q3["prompt"]["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["key"].as_str().unwrap())
            .collect();
        assert_eq!(q3_keys, ["Amy"]);
        assert_eq!(began_of(&seg2_q3), [None]);

        // 6. `<Video 1>` (`hear_source_audio: true`) + `<Audio 1 voice_owner: "Amy">`:
        //    `<Video 1>` kept & stamped `began_s = 0.0`; `<Audio 1>` kept WITHOUT `began_s`.
        let p_voice_and_vid = json!({
            "duration_s": 28.0,
            "hear_source_audio": true,
            "prompt": {
                "text": "<Amy> dances to <Clip>.",
                "references": [
                    {"key": "Amy", "type": "image", "file": "amy"},
                    {"key": "Voice", "type": "audio", "file": "voice", "voice_owner": "Amy"},
                    {"key": "Clip", "type": "video", "file": "clip"}
                ]
            }
        });
        let mut g_vv = of(generate, p_voice_and_vid.as_object().unwrap(), &files_3, true).unwrap();
        assert!(g_vv.divided(divided.clone()));
        g_vv.done(&outcome("film-1", 294), 1).unwrap();
        let (seg2_vv, _, _) = g_vv.go(true);
        let vv_keys: Vec<&str> = seg2_vv["prompt"]["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["key"].as_str().unwrap())
            .collect();
        assert_eq!(vv_keys, ["Amy", "Voice", "Clip"]);
        assert_eq!(began_of(&seg2_vv), [None, None, Some(json!(0.0))]);

        // 7. `<Video 1>` (no `use_audio`, `hear_source_audio: true`) + explicit soundtrack `<Audio 1>`:
        //    `<Video 1>` dropped when omitted by divider and NOT stamped; `<Audio 1>` stamped `began_s = 0.0`.
        let p_song_overrides_vid = json!({
            "duration_s": 28.0,
            "hear_source_audio": true,
            "prompt": {
                "text": "<Amy> dances to <Clip>.",
                "references": [
                    {"key": "Amy", "type": "image", "file": "amy"},
                    {"key": "Song", "type": "audio", "file": "song"},
                    {"key": "Clip", "type": "video", "file": "clip"}
                ]
            }
        });
        let mut g_sov = of(generate, p_song_overrides_vid.as_object().unwrap(), &files_3, true).unwrap();
        assert!(g_sov.divided(divided));
        g_sov.done(&outcome("film-1", 294), 1).unwrap();
        let (seg2_sov, _, _) = g_sov.go(true);
        let sov_keys: Vec<&str> = seg2_sov["prompt"]["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["key"].as_str().unwrap())
            .collect();
        assert_eq!(sov_keys, ["Amy", "Song"]);
        assert_eq!(began_of(&seg2_sov), [None, Some(json!(0.0))]);

        // 8. `heard_on` ignores Q3-muted (`hear_source_audio: false, generate_audio: false`),
        //    visual-only video, and `voice_owner` refs in `asked`, and never stamps `began_s` onto
        //    `voice_owner` refs.
        let mut pickup = json!({
            "duration_s": 5.0,
            "hear_source_audio": true,
            "pickup": {"take": {"type": "video", "file": "film-prev"}, "out_frame": 120},
            "prompt": {
                "text": "<Amy> speaks.",
                "references": [
                    {"key": "Voice", "type": "audio", "file": "voice_f", "voice_owner": "Amy"},
                    {"key": "MutedSong", "type": "audio", "file": "muted_f"},
                    {"key": "SilentClip", "type": "video", "file": "silent_v"},
                    {"key": "HeardClip", "type": "video", "file": "heard_v", "use_audio": true}
                ]
            }
        })
        .as_object()
        .unwrap()
        .clone();
        // True Q3 mute (`hear_source_audio: false, generate_audio: false`): none of these were heard.
        let asked_muted = json!({
            "duration_s": 5.0,
            "hear_source_audio": false,
            "generate_audio": false,
            "prompt": {
                "text": "<Amy> stands.",
                "references": [
                    {"key": "Voice", "type": "audio", "file": "voice_f", "voice_owner": "Amy"},
                    {"key": "MutedSong", "type": "audio", "file": "muted_f"},
                    {"key": "SilentClip", "type": "video", "file": "silent_v"},
                    {"key": "HeardClip", "type": "video", "file": "heard_v", "use_audio": true}
                ]
            }
        })
        .as_object()
        .unwrap()
        .clone();
        heard_on(generate, &mut pickup, |_| Some((asked_muted, json!({"fps": 24}))));
        assert_eq!(began_of(&pickup), [None, None, None, None]);

        // Now `asked` actually heard `heard_v` (`use_audio: true`) and had a `voice_owner` ref
        // plus a visual-only video ref (`silent_v` without `use_audio`, overridden by `song_f` or
        // `hear_source_audio` absent): only `heard_v` carries `began_s = 0.0`, NEVER `voice_f` or `silent_v`.
        let asked_mixed = json!({
            "duration_s": 5.0,
            "prompt": {
                "text": "<Amy> speaks.",
                "references": [
                    {"key": "Voice", "type": "audio", "file": "voice_f", "voice_owner": "Amy"},
                    {"key": "SilentClip", "type": "video", "file": "silent_v"},
                    {"key": "HeardClip", "type": "video", "file": "heard_v", "use_audio": true}
                ]
            }
        })
        .as_object()
        .unwrap()
        .clone();
        heard_on(generate, &mut pickup, |_| Some((asked_mixed, json!({"fps": 24}))));
        assert_eq!(began_of(&pickup), [None, None, None, Some(json!(0.0))]);

        // Even if `asked` had `voice_f` WITHOUT `voice_owner`, stamping onto a pickup ref WITH
        // `voice_owner` must stay `None`.
        let mut pickup_voice = json!({
            "duration_s": 5.0,
            "pickup": {"take": {"type": "video", "file": "film-prev"}, "out_frame": 120},
            "prompt": {
                "text": "<Amy> speaks.",
                "references": [
                    {"key": "Voice", "type": "audio", "file": "voice_f", "voice_owner": "Amy"}
                ]
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let asked_plain_audio = json!({
            "duration_s": 5.0,
            "prompt": {
                "text": "music",
                "references": [{"key": "Track", "type": "audio", "file": "voice_f"}]
            }
        })
        .as_object()
        .unwrap()
        .clone();
        heard_on(generate, &mut pickup_voice, |_| Some((asked_plain_audio, json!({"fps": 24}))));
        assert_eq!(began_of(&pickup_voice), [None]);
    }
}
