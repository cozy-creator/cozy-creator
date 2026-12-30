//! The functions the project's assistant calls (cl-1928). Each does one thing, and does what's most likely meant where it could refuse: a rule that a
//! function keeps needs no words, and a refusal costs a small model more than it helps. They're worked out here into the calls of the others.
use super::*;
use super::super::{chat, timeline_plan as film};
use api::calcifer::tool::FieldRole;

/// What can make something, by its id. The same in every project, as what a model is offered stands before the conversation and is read anew if it
/// changes.
const TOOLS: [&str; 11] = [
    "flux.3-klein", "qwen-image-2", "ideogram-4-6", "p-h3-image", "minimax-h3-image", "minimax-h3", "ltx-2.5", "orbit/orbit", "birefnet/remove_background", "seedvr2/upscale_image", "seedvr2/upscale",
];
/// What makes a box if nobody says.
const AUTO: &str = "cozy/auto";
/// How long a new shot is if nobody says.
const SHOT_S: f64 = 5.0;

fn function(name: &'static str, description: &'static str, parameters: Value, does: &'static str, run: Run) -> Function {
    Function { name, description, parameters, asks: name == "render", does, tells: None, run }
}

pub(super) static SIMPLE: LazyLock<Vec<Function>> = LazyLock::new(|| {
    let text = |said: &str| json!({"type": "string", "description": said});
    let name = json!({"type": "string"});
    let number = |said: &str| json!({"type": "number", "description": said});
    let list = |items: Value, said: &str| json!({"type": "array", "items": items, "description": said});
    let takes = |properties: Value, required: &[&str]| json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false});
    let tool = json!({"type": "string", "enum": TOOLS, "description": "Only if the person names one"});
    let prompt = "What's seen and heard, in one to four plain sentences that stand on their own. <Ines> is what the box Ines shows, <Ines.2> her take 2. Never describe who has a box";
    let shot = takes(json!({"name": text("A new name, or a clip or picture there is"), "prompt": text("As in make_box. None for one there is"), "seconds": {"type": "number"}}), &["name"]);
    vec![
        function("make_box", "Makes a new picture, clip, sound or text. A film is make_film.", takes(json!({
            "name": text("A short new name, such as Old_pier"),
            "kind": {"type": "string", "enum": ["image", "video", "audio", "text"]},
            "prompt": text(prompt),
            "from": list(name.clone(), "The boxes whose person, animal, thing or place is seen in it"),
            "tool": tool,
            "aspect_ratio": text("Such as 16:9, only if they want a shape"),
            "seconds": number("Only if they say how long"),
        }), &["name", "kind", "prompt"]), "make a box", |at, args| Box::pin(make_box(at, args))),
        function("change_words", "Changes words of a box or a shot. All else in them stays.", takes(json!({
            "name": name,
            "changes": list(takes(json!({"old": text("Words as they stand there now. Empty: `new` is added at the end"), "new": {"type": "string"}}), &["old", "new"]), "Each piece by itself"),
        }), &["name", "changes"]), "change the words of {}", |at, args| Box::pin(change_words(at, args))),
        function("change_settings", "Changes how a box is made, not what it shows.", takes(json!({
            "name": name,
            "tool": tool,
            "aspect_ratio": {"type": "string"},
            "seconds": {"type": "number"},
            "approved_take": {"type": "integer", "minimum": 1},
            "other": {"type": "object", "description": "Other settings, as about_tools names them"},
        }), &["name"]), "change {}", |at, args| Box::pin(change_settings(at, args))),
        function("make_film", "Makes a film of shots, each one camera without a cut.", takes(json!({
            "name": text("A new name"),
            "seconds": number("The whole film, if they say how long"),
            "aspect_ratio": text("Only if they want a shape"),
            "shots": list(shot.clone(), "In their order"),
        }), &["name", "shots"]), "make a film", |at, args| Box::pin(make_film(at, args))),
        function("change_film", "Changes which shots a film has, their order and lengths. What a shot shows is change_words.", takes(json!({
            "name": name,
            "order": list(name.clone(), "All shots it has from now on, in their order. One left out is out of the film"),
            "lengths": list(takes(json!({"shot": name, "seconds": {"type": "number"}}), &["shot", "seconds"]), "Only those that change"),
            "add": list(shot, "New ones, at the end unless `order` has them"),
        }), &["name"]), "change {}", |at, args| Box::pin(change_film(at, args))),
        function("delete_boxes", "Puts a box in the bin.", takes(json!({
            "which": text("The person's own word or two for it, such as key"),
            "all": {"type": "boolean", "description": "They want every box gone that this fits"},
        }), &["which"]), "delete a box", |at, args| Box::pin(delete_boxes(at, args))),
        function("undo", "Takes back what you did for their last message, and called again for the one before.", takes(json!({}), &[]), "undo the last change", |at, _| Box::pin(async move { undo(at) })),
        function("render", "Makes new takes of boxes or shots.", takes(json!({
            "names": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "takes": {"type": "integer", "minimum": 1, "maximum": TAKES, "description": "Of each. Left out: 1"},
        }), &["names"]), "render", |at, args| Box::pin(render(at, args))),
        function("look_at", "Shows you what a box made. A prompt says only what was asked for.", takes(json!({"name": name, "take": {"type": "integer", "minimum": 1}}), &["name"]), "look at {}", |at, args| Box::pin(async move { look_at(at, args) })),
        function("read_boxes", "Finds boxes that aren't in the list, or shows all settings and takes of one.", takes(json!({"find": text("A word in it"), "name": name}), &[]), "read boxes", |at, args| Box::pin(read_boxes(at, args))),
        function("about_tools", "Lists what can make things, or the settings of one.", takes(json!({"tool": {"type": "string"}}), &[]), "read about a tool", |at, args| Box::pin(about_tools(at, args))),
    ]
});

/// A call of function `name` of the others with `given`. What there is now is what's changed: nothing has to be read first, as only what's given
/// changes and Undo brings it back.
async fn call(at: &At<'_>, name: &str, given: Value) -> Result<Doing, Error> {
    let function = super::function(name)?;
    let args = Args::of(function, &given)?;
    (function.run)(&At { api: at.api, project: at.project, by: By::Client(None) }, &args).await
}

fn given<'v>(args: &'v Args<'_>, key: &str) -> impl Iterator<Item = &'v Value> {
    args.given.get(key).and_then(Value::as_array).into_iter().flatten()
}

/// `wanted` as a name that nothing has yet.
fn free(read: &NodeSnapshot, wanted: &str, but: &[String]) -> String {
    let name = film::as_name(wanted);
    format::free_of(|name| read.written.get(name).is_some() || but.iter().any(|held| name_key(held) == name_key(name)), &read.lock, if name.is_empty() { "Box" } else { &name })
}

/// `prompt` with who is `from` a box mentioned, and each character of the project whose bare name it says.
fn mentioning(read: &NodeSnapshot, prompt: &str, from: &[&str], but: &str) -> String {
    let mut said = prompt.trim().to_owned();
    let has = |said: &str, name: &str| graph::bracketed(said).into_iter().filter_map(graph::mention).any(|read| name_key(read.name) == name_key(name));
    let named = from.iter().filter_map(|name| read.written.get(plainly(name).split('.').next()?)).map(|held| held.name.clone()).collect::<Vec<_>>();
    let characters = read.written.boxes.iter().filter(|held| meant::is_character(held)).map(|held| held.name.clone());
    for (name, must) in named.iter().cloned().map(|name| (name, true)).chain(characters.map(|name| (name, false))) {
        if name_key(&name) == name_key(but) || has(&said, &name) {
            continue;
        }
        match meant::first_said(&said, &name) {
            Some(at) => said.replace_range(at..at + name.len(), &format!("<{name}>")),
            None if must => said = format!("<{name}>. {said}"),
            None => {}
        }
    }
    said
}

/// The settings a call gives, by the names that `tool` has for them.
fn settings(tool: Option<&Tool>, args: &Args<'_>) -> Map<String, Value> {
    let mut fields = args.given.get("other").and_then(Value::as_object).cloned().unwrap_or_default();
    let called = |role: FieldRole, else_: &str| tool.and_then(|tool| film::field_of(tool, role)).map_or(else_.to_owned(), |field| field.field.clone());
    if let Some(shape) = args.words("aspect_ratio").filter(|shape| !shape.trim().is_empty()) {
        fields.insert(called(FieldRole::Shape, "aspect_ratio"), shape.trim().into());
    }
    if let Some(seconds) = args.given.get("seconds") {
        fields.insert(called(FieldRole::Duration, "duration_s"), seconds.clone());
    }
    fields
}

async fn make_box(at: &At<'_>, args: &Args<'_>) -> Result<Doing, Error> {
    let read = at.project.folder.node_snapshot()?;
    let (name, kind, prompt) = (free(&read, args.name("name")?, &[]), args.name("kind")?, args.words("prompt").unwrap_or_default());
    if prompt.trim().is_empty() {
        return Err(wrong("make_box: say `prompt`."));
    }
    let from: Vec<&str> = given(args, "from").filter_map(Value::as_str).collect();
    let words = mentioning(&read, prompt, &from, &name);
    let made = match kind {
        TEXT => json!({"name": name, "kind": kind, "text": words}),
        _ => {
            let id = args.named("tool").unwrap_or(AUTO);
            let tool = toolbox::installed_tool_for_kind(at.api, id, Some(kind));
            let mut fields = settings(tool.as_ref(), args);
            fields.insert(tool.as_ref().and_then(|tool| film::field_of(tool, FieldRole::Prompt)).map_or("prompt".into(), |field| field.field.clone()), words.clone().into());
            json!({"name": name, "kind": kind, "tool": id, "fields": fields})
        }
    };
    let mut doing = call(at, "write_box", made).await?;
    doing.did.said = format!("Made {name}");
    doing.did.output = format!("Made {name}: {words}{}", if kind == TEXT { "" } else { "\nIt isn't rendered yet." });
    Ok(doing)
}

/// `words` with `old`, as it stands there or nearly, changed to `new`. None: it doesn't stand there.
fn replaced(words: &str, old: &str, new: &str) -> Option<String> {
    let (old, new) = (old.trim(), new.trim());
    let tidy = |words: String| words.split(' ').filter(|word| !word.is_empty()).collect::<Vec<_>>().join(" ").replace(" .", ".").replace(" ,", ",");
    if old.is_empty() {
        let words = words.trim_end();
        return Some(format!("{words}{} {new}", if words.ends_with(char::is_alphanumeric) { "." } else { "" }).trim().to_owned());
    }
    let find = |old: &str| {
        let low = |text: &str| text.chars().map(|c| if c.is_whitespace() { ' ' } else { c.to_ascii_lowercase() }).collect::<String>();
        words.find(old).or_else(|| low(words).find(&low(old))).map(|at| at..at + old.len())
    };
    let ends = |c: char| ".!?,".contains(c);
    let (at, new) = find(old).map(|at| (at, new)).or_else(|| Some((find(old.trim_end_matches(ends)).filter(|at| !at.is_empty())?, new.trim_end_matches(ends))))?;
    Some(tidy(format!("{}{new}{}", words.get(..at.start)?, words.get(at.end..)?)))
}

async fn change_words(at: &At<'_>, args: &Args<'_>) -> Result<Doing, Error> {
    let read = at.project.folder.node_snapshot()?;
    let (name, _) = nodes::named(&read.written, args.name("name")?)?;
    not_own(at, &name, "change")?;
    let held = read.written.get(&name).expect("a box just named");
    let field = if held.get(TEXT).and_then(Value::as_str).is_some() { Some(TEXT.to_owned()) } else { film::prompt_of(at.api, held).or_else(|| held.get("prompt").map(|_| "prompt".to_owned())) };
    let Some(field) = field else {
        return Err(wrong(format!("{name} was brought in, so nothing made it from words. For another version of it, make a new box from it.")));
    };
    let was = held.get(&field).and_then(Value::as_str).unwrap_or_default();
    let mut words = was.to_owned();
    for change in given(args, "changes") {
        let piece = |key: &str| change.get(key).and_then(Value::as_str).unwrap_or_default();
        words = replaced(&words, piece("old"), piece("new")).ok_or_else(|| wrong(format!("Nothing changed: \"{}\" doesn't stand in {name}. It says: {was}", piece("old"))))?;
    }
    let words = mentioning(&read, &words, &[], &name);
    if words == was {
        return Ok(Doing::read(format!("Nothing changed: {name} says that already: {was}"), format!("Left {name} as it was")));
    }
    let made = if field == TEXT { json!({"name": name, "text": words}) } else { json!({"name": name, "fields": {(field): words}}) };
    let mut doing = call(at, "write_box", made).await?;
    let takes = read.lock.asset(&name).is_some_and(|held| held.latest_succeeded().is_some());
    doing.did.said = format!("Changed {name}");
    doing.did.output = format!("Changed {name}. It says now: {words}{}", if takes { "\nIts takes show the older words until it's rendered again." } else { "" });
    Ok(doing)
}

async fn change_settings(at: &At<'_>, args: &Args<'_>) -> Result<Doing, Error> {
    let read = at.project.folder.node_snapshot()?;
    let (name, _) = nodes::named(&read.written, args.name("name")?)?;
    not_own(at, &name, "change")?;
    let held = read.written.get(&name).expect("a box just named");
    let id = args.named("tool").or_else(|| held.get("tool")?.as_str());
    let fields = settings(id.and_then(|id| toolbox::installed_tool(at.api, id)).as_ref(), args);
    let mut made = Map::from_iter([("name".to_owned(), json!(name))]);
    if let Some(tool) = args.named("tool") {
        made.insert("tool".into(), tool.into());
    }
    if !fields.is_empty() {
        made.insert("fields".into(), fields.into());
    }
    if let Some(take) = args.count("approved_take") {
        made.insert("approved".into(), take.into());
    }
    call(at, "write_box", Value::Object(made)).await
}

/// The shots a call gives, worked out: those to make, as `plan_timeline` takes them, and every one by its name, with its length if it says one.
struct Shots {
    make: Vec<Value>,
    each: Vec<(String, Option<f64>)>,
    notes: Vec<String>,
}

fn shots(read: &NodeSnapshot, args: &Args<'_>, key: &str, name: &str) -> Result<Shots, Error> {
    let mut found = Shots { make: vec![], each: vec![], notes: vec![] };
    let mut taken = vec![name.to_owned()];
    for shot in given(args, key) {
        let wanted = plainly(shot.get("name").and_then(Value::as_str).unwrap_or_default());
        let prompt = shot.get("prompt").and_then(Value::as_str).map(str::trim).filter(|prompt| !prompt.is_empty());
        let seconds = shot.get("seconds").and_then(Value::as_f64).filter(|seconds| *seconds > 0.0);
        let there = read.written.get(wanted.split('.').next().unwrap_or(wanted));
        match (there, prompt) {
            // What a person brought in is shown as it is.
            (Some(held), prompt) if prompt.is_none() || held.get("tool").and_then(Value::as_str).is_none_or(|tool| tool.trim().is_empty()) => {
                if prompt.is_some() {
                    found.notes.push(format!("{} is shown as it is, as it was brought in.", held.name));
                }
                found.each.push((wanted.to_owned(), seconds));
            }
            (_, Some(prompt)) => {
                let name = free(read, wanted, &taken);
                taken.push(name.clone());
                found.make.push(json!({"shot": name, "prompt": mentioning(read, prompt, &[], &name), "seconds": seconds.unwrap_or(SHOT_S)}));
                found.each.push((name, Some(seconds.unwrap_or(SHOT_S))));
            }
            (_, None) => return Err(wrong(format!("Nothing was made: there's no box {wanted}, so it's a new shot and needs a `prompt`."))),
        }
    }
    Ok(found)
}

/// `did`, a plan's, in this table's words.
fn told(mut doing: Doing, made: bool, notes: &[String]) -> Doing {
    let plan: Value = serde_json::from_str(doing.did.output.lines().next().unwrap_or_default()).unwrap_or_default();
    let (name, length) = (plan["timeline"].as_str().unwrap_or_default(), plan["length_s"].as_f64());
    let mut said = format!("{} {name}{}.", if made { "Made the film" } else { "Changed the film" }, length.map_or_else(String::new, |length| format!(", which lasts {length} seconds now")));
    let new: Vec<&str> = plan["made"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    if !new.is_empty() {
        said += &format!(" New and not rendered yet: {}.", new.join(", "));
    }
    notes.iter().for_each(|note| said += &format!(" {note}"));
    doing.did.said = format!("{} {name}", if made { "Made" } else { "Changed" });
    doing.did.output = said;
    doing
}

async fn make_film(at: &At<'_>, args: &Args<'_>) -> Result<Doing, Error> {
    let read = at.project.folder.node_snapshot()?;
    let name = free(&read, args.name("name")?, &[]);
    let mut found = shots(&read, args, "shots", &name)?;
    if found.each.is_empty() {
        return Err(wrong("make_film: say its `shots`."));
    }
    // It's as long as they want it: what can be of any length shares what's left beside the clips there are.
    if let Some(all) = args.given.get("seconds").and_then(Value::as_f64) {
        let own = |name: &str, seconds: Option<f64>| if found.make.iter().any(|shot| shot["shot"] == name) { None } else { seconds.or_else(|| film::lasts(at.api, &read, name)) };
        let fixed: f64 = found.each.iter().filter_map(|(name, seconds)| own(name, *seconds)).sum();
        let open: Vec<usize> = (0..found.each.len()).filter(|at| own(&found.each[*at].0, found.each[*at].1).is_none()).collect();
        let wanted: f64 = open.iter().map(|at| found.each[*at].1.unwrap_or(SHOT_S)).sum();
        if all - fixed > open.len() as f64 {
            let mut left = all - fixed;
            for (n, i) in open.iter().enumerate() {
                let seconds = if n + 1 == open.len() { left } else { (found.each[*i].1.unwrap_or(SHOT_S) * (all - fixed) / wanted * 2.0).round() / 2.0 };
                let seconds = (seconds * 100.0).round() / 100.0;
                left -= seconds;
                found.each[*i].1 = Some(seconds);
            }
        }
    }
    let clips: Vec<Value> = found.each.iter().map(|(name, seconds)| clip(name, *seconds)).collect();
    let mut plan = Map::from_iter([("name".to_owned(), json!(name)), ("shots".to_owned(), found.make.into()), ("film".to_owned(), clips.into())]);
    if let Some(shape) = args.words("aspect_ratio") {
        plan.insert("aspect_ratio".into(), shape.into());
    }
    Ok(told(call(at, "plan_timeline", Value::Object(plan)).await?, true, &found.notes))
}

fn clip(name: &str, seconds: Option<f64>) -> Value {
    let mut clip = Map::from_iter([("clip".to_owned(), json!(name))]);
    if let Some(seconds) = seconds {
        clip.insert("seconds".into(), json!(seconds));
    }
    Value::Object(clip)
}

async fn change_film(at: &At<'_>, args: &Args<'_>) -> Result<Doing, Error> {
    let read = at.project.folder.node_snapshot()?;
    let (name, _) = nodes::named(&read.written, args.name("name")?)?;
    let held = read.written.get(&name).expect("a box just named");
    if !film::is_timeline(held) {
        let films = film::films_of(&read.written, &name).into_iter().map(|(film, _)| film).collect::<Vec<_>>();
        return Err(wrong(if films.is_empty() { format!("{name} is no film.") } else { format!("{name} is a shot. Its film is {}.", films.join(" and ")) }));
    }
    let found = shots(&read, args, "add", &name)?;
    let mut has: Vec<(String, Option<f64>)> = film::clips(held).into_iter().map(|clip| (clip, None)).collect();
    has.extend(found.each);
    let same = |a: &str, b: &str| name_key(a) == name_key(b) || name_key(a.split('.').next().unwrap_or(a)) == name_key(b);
    let listed = has.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join(", ");
    let find = |has: &[(String, Option<f64>)], wanted: &str| has.iter().position(|(name, _)| same(name, wanted)).ok_or_else(|| wrong(format!("Nothing changed: {wanted} isn't in {name}, which has {listed}.")));
    for change in given(args, "lengths") {
        let at = find(&has, plainly(change["shot"].as_str().unwrap_or_default()))?;
        has[at].1 = change["seconds"].as_f64().filter(|seconds| *seconds > 0.0);
    }
    if args.given.contains_key("order") {
        let order = given(args, "order").filter_map(Value::as_str).map(|wanted| find(&has, plainly(wanted)).map(|at| has[at].clone())).collect::<Result<Vec<_>, _>>()?;
        // A new one that the order forgets stands at the end.
        let new: Vec<_> = has.iter().filter(|(name, _)| found.make.iter().any(|shot| shot["shot"] == **name) && !order.iter().any(|(held, _)| held == name)).cloned().collect();
        has = order.into_iter().chain(new).collect();
    }
    if has.is_empty() {
        return Err(wrong(format!("Nothing changed: {name} would have no shot left. To delete the film, call delete_boxes.")));
    }
    let clips: Vec<Value> = has.iter().map(|(name, seconds)| clip(name, *seconds)).collect();
    Ok(told(call(at, "plan_timeline", json!({"name": name, "shots": found.make, "film": clips})).await?, false, &found.notes))
}

/// The boxes that `which`, a person's words for one, fits: the one of that name, else those that have the most telling of its words, by how few boxes
/// have each. `own`: whether they wrote or look at the one of that name, so that another whose name has the same words isn't meant too.
fn fitting<'r>(read: &'r NodeSnapshot, which: &str, but: Option<&str>, own: impl Fn(&Boxed) -> bool) -> Vec<&'r Boxed> {
    let words = |text: &str| text.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(str::to_lowercase).collect::<BTreeSet<_>>();
    let boxes: Vec<&Boxed> = read.written.boxes.iter().filter(|held| but.is_none_or(|but| name_key(but) != name_key(&held.name))).collect();
    let asked = words(which);
    if let Some(one) = boxes.iter().find(|held| name_key(&held.name) == name_key(&film::as_name(plainly(which)))) {
        let too = boxes.iter().filter(|held| held.id != one.id && words(&held.name).is_superset(&words(&one.name)));
        return if own(one) { vec![*one] } else { std::iter::once(one).chain(too).copied().collect() };
    }
    let holds = |held: &Boxed| {
        let said = held.fields.iter().filter(|(field, _)| ["prompt", "description", TEXT].contains(&field.as_str())).filter_map(|(_, value)| value.as_str());
        said.fold(words(&held.name), |mut all, text| { all.extend(words(text)); all })
    };
    let held: Vec<BTreeSet<String>> = boxes.iter().map(|held| holds(held)).collect();
    let score = |has: &BTreeSet<String>| asked.iter().filter(|word| has.contains(*word)).map(|word| 1.0 / held.iter().filter(|other| other.contains(word)).count() as f64).sum::<f64>();
    let scores: Vec<f64> = held.iter().map(score).collect();
    let most = scores.iter().copied().fold(0.0, f64::max);
    boxes.into_iter().zip(scores).filter(|(_, score)| most > 0.0 && most - score < 1e-9).map(|(held, _)| held).collect()
}

/// The boxes a call of `delete_boxes` would delete, and whether it's only one of them that's meant.
pub(super) fn meant_by(at_chat: Option<&str>, read: &NodeSnapshot, question: Option<&str>, args: &Args<'_>) -> Vec<Boxed> {
    let version = at_chat.zip(question).and_then(|(chat, question)| read.lock.asset(chat)?.by_id(question));
    let own = version.and_then(chat::own_words).unwrap_or_default();
    let looks = version.and_then(|version| version.turn.as_ref()?.at.clone());
    let asked = at_chat.zip(question).map(|(chat, question)| meant::just_asked(read, chat, question)).unwrap_or_default();
    let said = |held: &Boxed| asked.iter().any(|name| name_key(name) == name_key(&held.name)) || meant::first_said(&own, &held.name).is_some() || looks.as_ref().is_some_and(|at| at.box_id.as_ref() == Some(&held.id) || at.selected.contains(&held.id));
    let but = read.written.boxes.iter().find(|held| held.id == super::super::assistant::ID).map(|held| held.name.clone());
    fitting(read, args.words("which").unwrap_or_default(), but.as_deref().or(at_chat), said).into_iter().cloned().collect()
}

async fn delete_boxes(at: &At<'_>, args: &Args<'_>) -> Result<Doing, Error> {
    let which = args.name("which")?;
    let read = at.project.folder.node_snapshot()?;
    let question = at.chat().and_then(|chat| super::super::assistant::question(&read.lock, chat));
    let found = meant_by(at.chat(), &read, question.as_deref(), args);
    let all = args.given.get("all").and_then(Value::as_bool).unwrap_or_default();
    match found.len() {
        0 => return Err(wrong(format!("Nothing was deleted: no box fits \"{which}\"."))),
        1 => {}
        _ if all => {}
        _ => {
            let each: Vec<String> = found.iter().map(|held| format!("{} ({})", held.name, begins(words_of(&nodes::view(held, &read.lock, &at.project.folder))))).collect();
            let names: Vec<String> = found.iter().map(|held| held.name.clone()).collect();
            let did = Did { asks: names.clone(), ..Did::failed(format!("Nothing was deleted: \"{which}\" fits {}: {}. Ask which one they mean.", found.len(), each.join("; ")), format!("It could be {}", names.join(" or "))) };
            return Ok(Doing { did, asks: None, then: Then::Read });
        }
    }
    let mut uses = vec![];
    for held in &found {
        not_a_chat(at, Some(held), "delete").await?;
        uses.extend(film::uses(&read.written, &held.name));
    }
    let names = history::listing(&found.iter().map(|held| held.name.as_str()).collect::<Vec<_>>());
    let output = format!("Deleted {names}. Undo brings {} back.{}{}", if found.len() == 1 { "it" } else { "them" }, if uses.is_empty() { "" } else { " Tell them: " }, uses.join(" "));
    let gone = found.into_iter().map(|held| { let etag = held.etag(); (held.name, held.id, etag) }).collect();
    Ok(Doing { did: Did { output, said: format!("Deleted {names}"), ..Did::default() }, asks: None, then: Then::Delete(gone) })
}

async fn read_boxes(at: &At<'_>, args: &Args<'_>) -> Result<Doing, Error> {
    match (args.named("name"), args.words("find")) {
        (Some(name), _) => call(at, "read_box", json!({"name": name})).await,
        (None, Some(find)) => call(at, "list_boxes", json!({"find": find})).await,
        (None, None) => call(at, "list_boxes", json!({})).await,
    }
}

async fn about_tools(at: &At<'_>, args: &Args<'_>) -> Result<Doing, Error> {
    match args.named("tool") {
        Some(tool) => call(at, "explain_tool", json!({"tool": tool})).await,
        None => call(at, "list_tools", json!({})).await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_is_changed_and_the_rest_stays() {
        let words = "A rusty key in the grass. An ant crawls over it.";
        assert_eq!(replaced(words, "", "Rain falls.").unwrap(), "A rusty key in the grass. An ant crawls over it. Rain falls.");
        assert_eq!(replaced("A key", "", "Rain falls.").unwrap(), "A key. Rain falls.");
        assert_eq!(replaced(words, "in the grass.", "in the wet grass.").unwrap(), "A rusty key in the wet grass. An ant crawls over it.");
        assert_eq!(replaced(words, "a rusty KEY", "A bent key").unwrap(), "A bent key in the grass. An ant crawls over it.");
        assert_eq!(replaced(words, "An ant crawls over it.", "").unwrap().trim(), "A rusty key in the grass.");
        assert_eq!(replaced(words, "in the grass", "in the snow").unwrap(), "A rusty key in the snow. An ant crawls over it.");
        assert_eq!(replaced(words, "crawls over it!", "sleeps on it!").unwrap(), "A rusty key in the grass. An ant sleeps on it.");
        assert!(replaced(words, "a golden key", "x").is_none());
    }

    #[test]
    fn what_it_reads_of_them_is_short() {
        let said: usize = SIMPLE.iter().map(|function| json!({"name": function.name, "description": function.description, "parameters": function.parameters}).to_string().len()).sum();
        let others: usize = FUNCTIONS.iter().map(|function| json!({"name": function.name, "description": function.description, "parameters": function.parameters}).to_string().len()).sum();
        assert!(said * 10 < others * 7, "{said} against {others}");
    }
}
