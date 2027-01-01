//! What a project keeps of a Scene, and how each of the assistant's functions changes it. Nothing here is a number of a drawing: the film is told
//! from it, each time anew (`tell`). Places, people, things and shots are maps by name, so changes to different ones merge.
use std::collections::BTreeMap;

use scene::{Checked, Pose, RgbImage, Scene};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::camera;
use crate::film::{Cast, pick};
use crate::kinds;
use crate::solve::Told;
use crate::tell::{self, Call, Teller, View as Shown, Where};

/// Seconds: the shortest and the longest shot, and the longest film.
const SHOT_S: (u32, u32) = (1, 15);
const FILM_S: u32 = 600;
/// What Qwen4 calls where everybody is before the first shot.
const BEGINNING: &str = "the beginning";

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Plan {
    /// How long the film is to be, as it was asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<u32>,
    pub places: BTreeMap<String, Place>,
    pub people: BTreeMap<String, Person>,
    pub things: BTreeMap<String, Thing>,
    pub shots: BTreeMap<String, Shot>,
    /// Who and what is put elsewhere for the shot that comes next.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub next: BTreeMap<String, Spot>,
    /// What's told anew just now.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub open: Option<Open>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Open {
    Beginning,
    /// With what was done in it until something else is told.
    Shot(String),
    Told(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Place {
    pub nth: f64,
    pub kind: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub light: String,
}

/// Where somebody or something is, by what it stands to.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Spot {
    /// They're put in this order: whoever comes later stands where there's room.
    pub nth: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub place: Option<String>,
    #[serde(rename = "where", skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub of: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pose: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub facing: Option<String>,
}

/// Somebody, and where they are before the first shot. Without a `start` they come in later.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Person {
    /// The main colour of their own clothes, `#rrggbb`: their figure is drawn in it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub colour: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start: Option<Spot>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thing {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<Spot>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shot {
    /// Shots follow each other by this, and by their names where it's the same: a map has no order of its own.
    pub nth: f64,
    pub place: String,
    pub seconds: u32,
    /// The camera runs on from the shot before.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub goes_on: bool,
    pub view: View,
    /// Who and what is elsewhere as it begins than the shot before left them.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub begins: BTreeMap<String, Spot>,
    /// What happens, one after the other.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub does: Vec<Does>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct View {
    /// The most important first.
    pub shows: Vec<String>,
    pub size: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub over: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "do", rename_all = "snake_case", deny_unknown_fields)]
pub enum Does {
    Go { who: String, to: Spot, #[serde(default, skip_serializing_if = "Option::is_none")] from: Option<String>, story: String },
    Change { who: String, to: Spot, story: String },
    Take { who: String, thing: String, story: String },
    Lay { who: String, thing: String, to: Spot, story: String },
    Leave { who: String, #[serde(default, skip_serializing_if = "Option::is_none")] by: Option<String>, story: String },
    Camera { view: View },
}

/// Where in the plan a call stands.
#[derive(Clone, Debug, PartialEq)]
enum At {
    /// Of the plan itself, a place, or who stands where at the beginning.
    Start(String),
    Begins(String, String),
    Shot(String),
    Does(String, usize),
    Next(String),
}

fn pose(pose: Option<&String>) -> Option<Pose> {
    Some(match pose?.as_str() {
        "sits" => Pose::Sits,
        "lies" => Pose::Lies,
        _ => Pose::Stands,
    })
}

impl Spot {
    fn to(&self) -> Where {
        Where { at: self.at.clone().unwrap_or_else(|| "in the middle".into()), of: self.of.clone() }
    }
}

impl View {
    fn shown(&self) -> Shown {
        Shown { shows: self.shows.clone(), size: self.size.clone(), from: self.from.clone(), over: self.over.clone() }
    }
}

impl Does {
    fn call(&self) -> Call {
        match self.clone() {
            Self::Go { who, to, from, story } => Call::Go { who, to: to.to(), from, pose: pose(to.pose.as_ref()), facing: to.facing, story },
            Self::Change { who, to, story } => Call::Change { who, pose: pose(to.pose.as_ref()), facing: to.facing, story },
            Self::Take { who, thing, story } => Call::Take { who, thing, story },
            Self::Lay { who, thing, to, story } => Call::Lay { who, thing, to: to.to(), story },
            Self::Leave { who, by, story } => Call::Leave { who, by, story },
            Self::Camera { view } => Call::Camera { view: view.shown() },
        }
    }

    fn said(&self) -> String {
        let spot = |to: &Spot| [("where", &to.at), ("of", &to.of), ("facing", &to.facing), ("pose", &to.pose)].into_iter().filter_map(|(key, value)| Some(format!(", {key}: {}", value.as_ref()?))).collect::<String>();
        let with = |key: &str, value: &Option<String>| value.as_ref().map_or_else(String::new, |value| format!(", {key}: {value}"));
        match self {
            Self::Go { who, to, from, story } => format!("go who: {who}{}{} ({story})", spot(to), with("from", from)),
            Self::Change { who, to, story } => format!("change who: {who}{} ({story})", spot(to)),
            Self::Take { who, thing, story } => format!("take who: {who}, thing: {thing} ({story})"),
            Self::Lay { who, thing, to, story } => format!("lay who: {who}, thing: {thing}{} ({story})", spot(to)),
            Self::Leave { who, by, story } => format!("leave who: {who}{} ({story})", with("by", by)),
            Self::Camera { view } => format!("camera shows: {}, size: {}{}", view.shows.join(", "), view.size, with("view", &view.from)),
        }
    }

    /// Who or what it's about, to name it by.
    fn of(&self) -> String {
        match self {
            Self::Go { who, .. } => format!("go {who}"),
            Self::Change { who, .. } => format!("change {who}"),
            Self::Take { who, thing, .. } => format!("take {who} {thing}"),
            Self::Lay { who, thing, .. } => format!("lay {who} {thing}"),
            Self::Leave { who, .. } => format!("leave {who}"),
            Self::Camera { .. } => "camera".into(),
        }
    }
}

/// A film told from a plan: what each call in it answered.
pub struct Film {
    told: Vec<(At, Told<String>)>,
    teller: Teller,
}

impl Film {
    /// Its shots, with where everybody is in them.
    pub fn shots(self) -> Vec<tell::Shot> {
        self.teller.ended()
    }

    fn of(&self, at: &At) -> Option<&Told<String>> {
        self.told.iter().rev().find(|(held, _)| held == at).map(|(_, said)| said)
    }
}

impl Plan {
    /// It in words: who and what there is, and a line for each shot with what happens in it.
    pub fn words(&self) -> String {
        let names = |what: &str, names: Vec<String>| if names.is_empty() { String::new() } else { format!("{what}: {}\n", names.join(", ")) };
        let long: u32 = self.shots.values().map(|shot| shot.seconds).sum();
        let mut words = format!("{long} of {} seconds\n", self.seconds.unwrap_or(long));
        words += &names("Places", self.places.iter().map(|(name, place)| format!("{name} ({})", place.light)).collect());
        words += &names("People", self.people.keys().cloned().collect());
        words += &names("Things", self.things.keys().cloned().collect());
        for (i, (name, shot)) in self.in_order().into_iter().enumerate() {
            let does: Vec<&str> = shot.does.iter().filter_map(|does| match does {
                Does::Go { story, .. } | Does::Change { story, .. } | Does::Take { story, .. } | Does::Lay { story, .. } | Does::Leave { story, .. } => Some(story.as_str()),
                Does::Camera { .. } => None,
            }).collect();
            words += &format!("{}. {name}, in {}, {} s: {}\n", i + 1, shot.place, shot.seconds, if does.is_empty() { "nothing is done".to_owned() } else { does.join("; ") });
        }
        words
    }

    /// Which shot is called `name`, counted from 1.
    pub fn number_of(&self, name: &str) -> Option<usize> {
        self.in_order().iter().position(|(shot, _)| shot.eq_ignore_ascii_case(name)).map(|i| i + 1)
    }

    /// Its shots in the order they follow each other.
    pub fn in_order(&self) -> Vec<(&String, &Shot)> {
        let mut shots: Vec<_> = self.shots.iter().collect();
        shots.sort_by(|a, b| a.1.nth.total_cmp(&b.1.nth));
        shots
    }

    fn put(&self, name: &str, spot: &Spot) -> Call {
        let (name, place, to) = (name.to_owned(), spot.place.clone().unwrap_or_default(), spot.to());
        match self.things.get(&name) {
            Some(thing) => Call::PutThing { name, kind: thing.kind.clone(), place, to },
            None => Call::PutPerson { name, place, to, pose: pose(spot.pose.as_ref()), facing: spot.facing.clone() },
        }
    }

    fn calls(&self) -> Vec<(At, Call)> {
        let mut calls = vec![];
        if let Some(seconds) = self.seconds {
            calls.push((At::Start(String::new()), Call::Begin { seconds }));
        }
        let mut places: Vec<_> = self.places.iter().collect();
        places.sort_by(|a, b| a.1.nth.total_cmp(&b.1.nth));
        calls.extend(places.into_iter().map(|(name, place)| (At::Start(name.clone()), Call::NewPlace { name: name.clone(), kind: place.kind.clone(), light: place.light.clone() })));
        let put = |spots: Vec<(&String, &Spot)>, at: &dyn Fn(&str) -> At| {
            let mut spots = spots;
            spots.sort_by(|a, b| a.1.nth.total_cmp(&b.1.nth));
            spots.into_iter().map(|(name, spot)| (at(name), self.put(name, spot))).collect::<Vec<_>>()
        };
        let people = self.people.iter().filter_map(|(name, person)| Some((name, person.start.as_ref()?)));
        let things = self.things.iter().filter_map(|(name, thing)| Some((name, thing.start.as_ref()?)));
        calls.extend(put(people.chain(things).collect(), &|name| At::Start(name.into())));
        for (name, shot) in self.in_order() {
            calls.extend(put(shot.begins.iter().collect(), &|held| At::Begins(name.clone(), held.into())));
            calls.push((At::Shot(name.clone()), Call::Shot { name: name.clone(), place: shot.place.clone(), seconds: shot.seconds, goes_on: shot.goes_on, view: shot.view.shown() }));
            calls.extend(shot.does.iter().enumerate().map(|(nth, does)| (At::Does(name.clone(), nth), does.call())));
        }
        calls.extend(put(self.next.iter().collect(), &|name| At::Next(name.into())));
        calls
    }

    /// The film as the plan has it. What doesn't fit is left out, and said.
    pub fn film(&self) -> Film {
        self.film_to(None)
    }

    /// Everybody and everything of it in numbers, each figure in that person's own colour.
    pub fn cast(&self) -> Cast {
        self.cast_of(&self.film().shots())
    }

    /// The film in numbers, its shots with their cameras one after the other, and what each shot is. A shot whose camera finds nobody has none.
    pub fn scene(&self) -> Told<(Checked, Vec<tell::Shot>)> {
        let shots = self.film().shots();
        let cast = self.cast_of(&shots);
        let mut from = 0.;
        let filmed = shots.iter().zip(camera::cameras(&shots)).filter_map(|(shot, filmed)| {
            let (begins, room) = (from, cast.places.iter().position(|place| *place == shot.place)?);
            from += f64::from(shot.seconds);
            let filmed = filmed?;
            Some(scene::Shot { name: shot.name.clone(), room, from: begins, to: from, camera: filmed.camera, even: filmed.even })
        }).collect();
        Ok((Scene { rooms: cast.rooms, people: cast.people, things: cast.things, shots: filmed }.checked()?, shots))
    }

    /// Shot `number`, or the last one, in one picture of twice `width` and `height`: through its camera as it begins, in its middle and as it ends, and
    /// from above as it ends. With its number, name and place.
    pub fn picture(&self, number: Option<usize>, width: usize, height: usize) -> Told<(usize, String, String, RgbImage)> {
        let (scene, shots) = self.scene()?;
        if shots.is_empty() {
            return Err("It has no shot yet.".into());
        }
        let number = number.unwrap_or(shots.len());
        let shot = number.checked_sub(1).and_then(|i| shots.get(i)).ok_or_else(|| format!("It has no shot {number}, only {}.", shots.len()))?;
        let filmed = scene.shots.iter().find(|filmed| filmed.name == shot.name).ok_or_else(|| format!("Nobody and nothing that shot {} is to show is there.", shot.name))?;
        // Just before the next one puts everybody where it begins.
        let (begins, ends) = (filmed.from + 0.05, filmed.to - 0.05);
        let seen = |t: f64| scene.draw(filmed.room, t, &filmed.camera(t), width, height);
        let four = [seen(begins), seen((begins + ends) / 2.), seen(ends), scene.plan(filmed.room, ends, width, height)];
        let row = |pair: &[RgbImage]| (0..height).flat_map(|y| pair.iter().flat_map(move |picture| picture.data[y * width * 3..(y + 1) * width * 3].iter().copied())).collect::<Vec<u8>>();
        let data = [row(&four[..2]), row(&four[2..])].concat();
        Ok((number, shot.name.clone(), shot.place.clone(), RgbImage { width: width * 2, height: height * 2, data }))
    }

    /// What shot `name`'s picture shows at second `t` of it, below 0 from its end. None: nobody and nothing that it's to show is there.
    fn sight(shots: &[tell::Shot], name: &str, t: f64) -> Option<String> {
        let at = shots.iter().position(|shot| shot.name == name)?;
        // A camera goes by the one before it in the same place, and by none further back.
        let first = (1..=at).rev().find(|i| shots[*i].place != shots[i - 1].place).unwrap_or(0);
        let filmed = camera::cameras(&shots[first..=at]).pop()??;
        let t = if t < 0. { f64::from(shots[at].seconds) + t } else { t };
        camera::sight(&shots[at], &filmed, t).filter(|_| !filmed.lost)
    }

    fn cast_of(&self, shots: &[tell::Shot]) -> Cast {
        Cast::of(shots).dressed(|name| crate::colour(self.people.get(name)?.colour.as_ref()?))
    }

    /// The film until `last` is done, that included.
    fn film_to(&self, last: Option<&At>) -> Film {
        let mut film = Film { told: vec![], teller: Teller::default() };
        for (at, call) in self.calls() {
            // What's put for a shot isn't there in the one before.
            if matches!(at, At::Begins(..) | At::Next(_)) {
                film.teller.close();
            }
            let said = film.teller.call(&call);
            let is_last = last == Some(&at);
            film.told.push((at, said));
            if is_last {
                break;
            }
        }
        film
    }

    /// The shot that what people do goes into: the one that's open, else the last, unless something was put elsewhere after it.
    fn running(&self) -> Told<String> {
        match &self.open {
            Some(Open::Shot(name) | Open::Told(name)) => return Ok(name.clone()),
            Some(Open::Beginning) => return Err("Only the beginning is open: put_person, put_thing, remove. Then call close_shot.".into()),
            None => {}
        }
        let last = self.in_order().last().map(|held| held.0.clone());
        match last {
            Some(name) if self.next.is_empty() => Ok(name),
            Some(name) => Err(format!("Shot {name} ended when you put something elsewhere. Begin the next one with shot, then go on.")),
            None => Err("No shot has begun yet. Call shot first.".into()),
        }
    }

    fn shot_named(&self, name: &str) -> Told<String> {
        let shots: Vec<(String, ())> = self.in_order().into_iter().map(|(name, _)| (name.clone(), ())).collect();
        let nth = || name.trim().trim_start_matches(|c: char| !c.is_ascii_digit()).parse::<usize>().ok().and_then(|nth| shots.get(nth.checked_sub(1)?)).map(|held| held.0.as_str());
        pick(&shots, name).or_else(nth).map(str::to_owned).ok_or_else(|| format!("There's no shot called {name}. There are: {}.", shots.iter().map(|held| held.0.as_str()).collect::<Vec<_>>().join(", ")))
    }

    fn known(&self, name: &str) -> String {
        let all: Vec<(String, ())> = self.people.keys().chain(self.things.keys()).map(|name| (name.clone(), ())).collect();
        pick(&all, name).unwrap_or(name).to_owned()
    }

    /// The next number in the order in which people and things are put.
    fn next_nth(&self) -> f64 {
        let starts = self.people.values().filter_map(|person| person.start.as_ref()).chain(self.things.values().filter_map(|thing| thing.start.as_ref()));
        let spots = starts.chain(self.shots.values().flat_map(|shot| shot.begins.values())).chain(self.next.values());
        spots.map(|spot| spot.nth).fold(0., f64::max).floor() + 1.
    }

    /// Function `name` called with `args`: the plan as it is then, and what's answered. An error changes nothing.
    pub fn call(&self, name: &str, args: &Map<String, Value>) -> Told<(Self, String)> {
        // One computer opened a shot and another took it out: nothing is open then.
        if matches!(&self.open, Some(Open::Shot(shot) | Open::Told(shot)) if !self.shots.contains_key(shot)) {
            return Self { open: None, ..self.clone() }.call(name, args);
        }
        let text = |key: &str| args.get(key).and_then(Value::as_str).map(str::to_owned);
        let named = |key: &str| text(key).ok_or_else(|| format!("{name} needs {key}."));
        let seconds = || args.get("seconds").and_then(Value::as_f64).map(|seconds| seconds.round().max(0.) as u32);
        let list = |key: &str| args.get(key).map(|list| list.as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect::<Vec<_>>());
        let spot = || Spot { nth: 0., place: text("place"), at: text("where"), of: text("of"), pose: text("pose"), facing: text("facing") };
        let from = |view: Option<String>| view.filter(|view| view != "any");
        let mut plan = self.clone();
        let at = match name {
            "begin" => {
                plan.seconds = seconds();
                At::Start(String::new())
            }
            "new_place" => {
                let name = named("name")?;
                let places: Vec<(String, ())> = self.places.keys().map(|name| (name.clone(), ())).collect();
                if pick(&places, &name).is_some() {
                    return Err(format!("{name} is there already."));
                }
                let nth = self.places.values().map(|place| place.nth).fold(0., f64::max).floor() + 1.;
                plan.places.insert(name.clone(), Place { nth, kind: named("kind")?, light: text("light").unwrap_or_default() });
                At::Start(name)
            }
            "put_thing" | "put_person" => return plan.puts(name == "put_thing", &named("name")?, text("kind"), text("colour"), spot()),
            "shot" => {
                if let Some(Open::Shot(open) | Open::Told(open)) = &self.open {
                    return Err(format!("Shot {open} is open. Call close_shot first."));
                }
                if self.open.is_some() {
                    return Err(format!("Shot {BEGINNING} is open. Call close_shot first."));
                }
                let mut shot = named("name")?;
                // Two of one name would be one.
                let given = shot.clone();
                let mut more = 2;
                while plan.shot_named(&shot).is_ok_and(|held| held.eq_ignore_ascii_case(&shot)) {
                    shot = format!("{given} {more}");
                    more += 1;
                }
                let nth = self.shots.values().map(|shot| shot.nth).fold(0., f64::max).floor() + 1.;
                let view = View { shows: list("shows").unwrap_or_default(), size: text("size").unwrap_or_else(|| "wide".into()), from: from(text("view")), over: text("over") };
                let begins = std::mem::take(&mut plan.next);
                plan.shots.insert(shot.clone(), Shot { nth, place: named("place")?, seconds: seconds().unwrap_or(10), goes_on: text("begins").as_deref() == Some("goes on"), view, begins, does: vec![] });
                At::Shot(shot)
            }
            "go" | "change" | "take" | "lay" | "leave" | "camera" => {
                let shot = self.running()?;
                let (who, story) = (text("who").unwrap_or_default(), text("story").unwrap_or_default());
                let does = match name {
                    "go" => Does::Go { who, to: spot(), from: text("from"), story },
                    "change" => Does::Change { who, to: spot(), story },
                    "take" => Does::Take { who, thing: named("thing")?, story },
                    "lay" => Does::Lay { who, thing: named("thing")?, to: spot(), story },
                    "leave" => Does::Leave { who, by: text("by"), story },
                    _ => Does::Camera { view: View { shows: list("shows").unwrap_or_default(), size: text("size").unwrap_or_else(|| "wide".into()), from: from(text("view")), over: None } },
                };
                // Whoever comes in for the first time is somebody of the film from then on.
                if let Does::Go { who, .. } = &does {
                    let known = self.known(who);
                    if !self.things.contains_key(&known) {
                        plan.people.entry(known).or_default().colour = self.people.get(who).and_then(|person| person.colour.clone()).or_else(|| text("colour"));
                    }
                }
                let held = plan.shots.get_mut(&shot).expect("it runs");
                if plan.open == Some(Open::Shot(shot.clone())) {
                    held.does.clear();
                    plan.open = Some(Open::Told(shot.clone()));
                }
                held.does.push(does);
                At::Does(shot.clone(), held.does.len() - 1)
            }
            "open_shot" => return plan.opens(&named("shot")?, seconds(), text("begins"), list("shows"), text("size"), text("view")),
            "close_shot" => {
                let said = match plan.open.take() {
                    None => "Nothing is open: a shot ends by itself as the next one begins.".to_owned(),
                    Some(Open::Beginning) => "The beginning is closed.".to_owned(),
                    Some(Open::Shot(name)) => format!("Shot {name} is closed, and what's done in it stays as it was."),
                    Some(Open::Told(name)) => format!("Shot {name} is closed."),
                };
                let said = format!("{said} {}", plan.sums_up());
                return Ok((plan, said));
            }
            "remove" => return plan.removes(&named("name")?),
            "take_back" => {
                let shot = self.running()?;
                let held = plan.shots.get_mut(&shot).expect("it runs");
                let said = match held.does.pop() {
                    Some(does) => format!("Taken back: {}.", does.of()),
                    None if plan.open.is_some() => return Err(format!("Nothing is done in shot {shot} now. To take out the shot itself, call close_shot and then remove.")),
                    None => {
                        plan.takes_out(&shot);
                        format!("Taken back: shot {shot}.")
                    }
                };
                let now = plan.film().teller.call(&Call::WhoIsWhere)?;
                return Ok((plan, format!("{said} {now}")));
            }
            "what_shows" => {
                let shot = self.shot_named(&named("shot")?)?;
                let shots = self.film().shots();
                let sight = |t: f64| Self::sight(&shots, &shot, t).unwrap_or_else(|| "Nobody and nothing that it's to show is there.".to_owned());
                return Ok((self.clone(), format!("As it begins: {} As it ends: {}", sight(0.05), sight(-0.05))));
            }
            "tell_shot" => return Ok((self.clone(), self.tells(&self.shot_named(&named("shot")?)?))),
            "who_is_where" | "finish" => {
                let call = if name == "finish" { Call::Finish } else { Call::WhoIsWhere };
                let said = self.now().teller.call(&call)?;
                return Ok((self.clone(), said));
            }
            other => return Err(format!("There's no function called {other}.")),
        };
        let film = plan.film_to(Some(&at));
        let mut said = film.of(&at).expect("it's in the plan").clone()?;
        // What the camera makes of it is read from the picture.
        let (shot, t) = match (&at, name) {
            (At::Shot(shot), _) => (shot, 0.05),
            (At::Does(shot, _), "camera") => (shot, -0.05),
            _ => return Ok((plan, said)),
        };
        match Self::sight(&film.shots(), shot, t) {
            Some(sight) => said = format!("{said} {sight}"),
            None if name == "camera" => return Err(format!("Nobody and nothing of {} is here in this shot.", list("shows").unwrap_or_default().join(", "))),
            None => {}
        }
        Ok((plan, said))
    }

    /// The film as it stands where the telling is: at the end of the open shot, else at the end.
    fn now(&self) -> Film {
        let last = match &self.open {
            Some(Open::Shot(name)) => Some(At::Shot(name.clone())),
            Some(Open::Told(name)) => self.shots.get(name).map(|shot| shot.does.len().checked_sub(1).map_or_else(|| At::Shot(name.clone()), |nth| At::Does(name.clone(), nth))),
            _ => None,
        };
        self.film_to(last.as_ref())
    }

    fn puts(mut self, is_thing: bool, name: &str, kind: Option<String>, colour: Option<String>, spot: Spot) -> Told<(Self, String)> {
        let known = self.known(name);
        if is_thing && self.people.contains_key(&known) {
            return Err(format!("{name} is a person: use put_person."));
        }
        if !is_thing && self.things.contains_key(&known) {
            return Err(format!("{name} is a thing: use put_thing."));
        }
        let mut spot = Spot { nth: self.next_nth(), ..spot };
        // Named as the place, a thing means the place it's in, and that it's there.
        let places: Vec<(String, ())> = self.places.keys().map(|name| (name.clone(), ())).collect();
        if let Some(thing) = spot.place.as_deref().filter(|place| pick(&places, place).is_none()).map(|place| self.known(place))
            && let Some(there) = self.now().teller.place_of(&thing)
        {
            spot.place = Some(there);
            spot.of.get_or_insert(thing);
        }
        let is_new = !self.things.contains_key(&known) && !self.people.contains_key(&known);
        let was_somewhere = |plan: &Self| {
            let film = plan.now();
            film.teller.is_somewhere(&known)
        };
        // Where in the film: at the beginning, as the running shot begins, or for the shot that comes next.
        let running = self.running().ok();
        let place = spot.place.as_deref().unwrap_or_default();
        // What's put in a place that was seen already stood there from the beginning, if it's nothing that somebody carries.
        let stood = is_thing && is_new && self.open.is_none() && kind.as_deref().is_some_and(|kind| !kinds::carried(kind)) && !["held by", "in"].contains(&spot.at.as_deref().unwrap_or_default())
            && self.shots.values().any(|shot| pick(&[(shot.place.clone(), ())], place).is_some());
        if stood && let Ok(done) = self.clone().stood(&known, kind.clone(), &spot) {
            return Ok(done);
        }
        let goes_on = match &running {
            // Nothing is done in it yet, so it's how it begins.
            Some(shot) if self.open.is_none() && self.shots[shot].does.is_empty() && pick(&[(self.shots[shot].place.clone(), ())], place).is_some() => Some(shot.clone()),
            Some(shot) if is_thing => is_new.then(|| shot.clone()),
            Some(shot) => (self.shots[shot].does.is_empty() || matches!(self.open, Some(Open::Shot(_)))).then(|| shot.clone()).filter(|_| is_new || !was_somewhere(&self)),
            None => None,
        };
        if matches!(self.open, Some(Open::Shot(_) | Open::Told(_))) && goes_on.is_none() {
            return Err(format!("{name} is there already. To have it elsewhere from the start, close this shot and open the beginning; to move it here, use go, take or lay."));
        }
        if let (Some(shot), Some(kind), true, true) = (&running, &kind, is_new, is_thing)
            && kinds::carried(kind) && !["held by", "in"].contains(&spot.at.as_deref().unwrap_or_default())
        {
            let place = spot.place.clone().unwrap_or_default();
            let before = self.in_order().into_iter().take_while(|(name, _)| *name != shot).any(|(_, shot)| pick(&[(shot.place.clone(), ())], &place).is_some());
            if before {
                return Err(format!("{name} wasn't in {place} in the shots before, so it can't just be there now. Whoever brings it has it in their hand: put_thing with where: held by. Then they come with go and put it down with lay."));
            }
        }
        if is_thing {
            let kind = kind.ok_or("put_thing needs kind.")?;
            self.things.entry(known.clone()).or_insert(Thing { kind, start: None });
            // Whoever holds it is somebody of the film, though they come in later.
            if spot.at.as_deref() == Some("held by") && let Some(who) = &spot.of {
                let who = self.known(who);
                self.people.entry(who).or_default();
            }
        } else {
            let person = self.people.entry(known.clone()).or_default();
            person.colour = colour.or(person.colour.take());
        }
        let at = match &goes_on {
            Some(shot) => {
                self.shots.get_mut(shot).expect("it runs").begins.insert(known.clone(), spot);
                At::Begins(shot.clone(), known.clone())
            }
            None if self.shots.is_empty() || self.open == Some(Open::Beginning) => {
                match self.things.get_mut(&known) {
                    Some(thing) => thing.start = Some(spot),
                    None => self.people.entry(known.clone()).or_default().start = Some(spot),
                }
                At::Start(known.clone())
            }
            None => {
                self.next.insert(known.clone(), spot);
                At::Next(known.clone())
            }
        };
        let said = self.film_to(Some(&at)).of(&at).expect("it's in the plan").clone()?;
        let said = goes_on.map_or(said.clone(), |shot| format!("{said} It's so from the beginning of shot {shot}, which goes on."));
        Ok((self, said))
    }

    /// Thing `name` put at `spot` from the beginning. An error if anything of the film can't be done with it there.
    fn stood(mut self, name: &str, kind: Option<String>, spot: &Spot) -> Told<(Self, String)> {
        let fails = |plan: &Self| plan.film().told.iter().filter(|held| held.1.is_err()).count();
        let before = fails(&self);
        self.things.insert(name.to_owned(), Thing { kind: kind.unwrap_or_default(), start: Some(spot.clone()) });
        let film = self.film();
        let said = film.of(&At::Start(name.to_owned())).expect("it was just put").clone()?;
        if fails(&self) > before {
            return Err(format!("{name} stands in somebody's way."));
        }
        Ok((self, format!("{}, from the first picture on.", said.trim_end_matches('.'))))
    }

    fn opens(mut self, name: &str, seconds: Option<u32>, begins: Option<String>, shows: Option<Vec<String>>, size: Option<String>, view: Option<String>) -> Told<(Self, String)> {
        match &self.open {
            Some(Open::Shot(open) | Open::Told(open)) => return Err(format!("Shot {open} is still open. Call close_shot first.")),
            Some(Open::Beginning) => return Err(format!("Shot {BEGINNING} is still open. Call close_shot first.")),
            None => {}
        }
        let low = name.to_lowercase();
        if !self.shots.contains_key(name) && (low.contains("beginning") || low.contains("start")) {
            self.open = Some(Open::Beginning);
            let mut bare = self.clone();
            bare.shots.clear();
            bare.next.clear();
            let now = bare.film().teller.call(&Call::WhoIsWhere)?;
            return Ok((self, format!("The beginning is open. {now} Change it with put_person, put_thing and remove, then call close_shot.")));
        }
        let name = self.shot_named(name)?;
        let shot = self.shots.get_mut(&name).expect("it was just found");
        shot.seconds = seconds.unwrap_or(shot.seconds);
        shot.goes_on = begins.map_or(shot.goes_on, |begins| begins == "goes on");
        shot.view.shows = shows.unwrap_or_else(|| shot.view.shows.clone());
        shot.view.size = size.unwrap_or_else(|| shot.view.size.clone());
        shot.view.from = view.map_or(shot.view.from.clone(), |view| Some(view).filter(|view| view != "any"));
        let done = shot.does.iter().map(Does::said).collect::<Vec<_>>().join("; ");
        self.open = Some(Open::Shot(name.clone()));
        let at = At::Shot(name.clone());
        let mut film = self.film_to(Some(&at));
        film.of(&at).expect("it's in the plan").clone()?;
        let now = film.teller.call(&Call::WhoIsWhere)?;
        let done = if done.is_empty() { "nothing".to_owned() } else { done };
        Ok((self, format!("Shot {name} is open, with nothing done in it yet. {now} If you tell nothing, it stays as it was. This is done in it: {done}. Tell it anew, then call close_shot.")))
    }

    /// Takes shot `name` out. Who was put for it is there for the one that follows.
    fn takes_out(&mut self, name: &str) {
        let Some(Shot { nth, begins, .. }) = self.shots.remove(name) else { return };
        let after = self.in_order().into_iter().find(|(_, held)| held.nth > nth).map(|held| held.0.clone());
        let next = after.and_then(|name| self.shots.get_mut(&name)).map_or(&mut self.next, |held| &mut held.begins);
        for (name, spot) in begins {
            next.entry(name).or_insert(spot);
        }
    }

    fn removes(mut self, name: &str) -> Told<(Self, String)> {
        match &self.open {
            Some(Open::Beginning) => {
                let known = self.known(name);
                let there = self.people.get_mut(&known).and_then(|person| person.start.take()).or_else(|| self.things.get_mut(&known).and_then(|thing| thing.start.take()));
                if there.is_none() {
                    return Err(format!("{name} isn't put at the beginning."));
                }
                Ok((self, format!("{known} isn't there at the beginning any more.")))
            }
            Some(Open::Shot(_) | Open::Told(_)) => Err("Call close_shot first.".into()),
            None => {
                let shot = self.shot_named(name)?;
                self.takes_out(&shot);
                let said = format!("Shot {shot} is out. {}", self.sums_up());
                Ok((self, said))
            }
        }
    }

    fn tells(&self, name: &str) -> String {
        let shot = &self.shots[name];
        let view = shot.view.from.as_deref().unwrap_or("any");
        let head = format!("shot name: {name}, place: {}, seconds: {}, begins: {}, shows: {}, size: {}, view: {view}", shot.place, shot.seconds, if shot.goes_on { "goes on" } else { "cut" }, shot.view.shows.join(","), shot.view.size);
        [head].into_iter().chain(shot.does.iter().map(Does::said)).collect::<Vec<_>>().join("\n")
    }

    /// How long the film is, and what no longer fits in it.
    fn sums_up(&self) -> String {
        let mut film = self.film();
        let long = film.teller.call(&Call::Finish).unwrap_or_default();
        let bad = self.misfits(&film);
        if bad.is_empty() { format!("{long} All other shots go on as before.") } else { format!("{long} {}", bad.join(" ")) }
    }

    /// What in the plan can't be done as it stands, a sentence each.
    fn misfits(&self, film: &Film) -> Vec<String> {
        film.told.iter().filter_map(|(at, said)| {
            let why = said.as_ref().err()?;
            Some(match at {
                At::Start(name) | At::Next(name) => format!("In {BEGINNING}: {name} doesn't go now: {why}"),
                At::Begins(shot, name) => format!("In {shot}: put {name} doesn't go now: {why}"),
                At::Shot(shot) => format!("In {shot}: it can't be filmed now: {why}"),
                At::Does(shot, nth) => format!("In {shot}: {} doesn't go now: {why}", self.shots[shot].does[*nth].of()),
            })
        }).collect()
    }

    /// What's wrong with it in itself, each with where: lengths, two with one name, and names that aren't there.
    pub fn wrong(&self) -> Vec<(String, String)> {
        let mut said = vec![];
        let key = |name: &str| name.to_lowercase();
        let places: Vec<(String, ())> = self.places.keys().map(|name| (name.clone(), ())).collect();
        let mut names: BTreeMap<String, &str> = BTreeMap::new();
        for (name, what) in self.people.keys().map(|name| (name, "person")).chain(self.things.keys().map(|name| (name, "thing"))) {
            if name.trim().is_empty() {
                said.push((String::new(), format!("A {what} has no name.")));
            } else if let Some(other) = names.insert(key(name), what) {
                said.push((format!("{}.{name}", if what == "person" { "people" } else { "things" }), format!("There's a {other} called {name} already. Each needs a name of its own.")));
            }
        }
        if let Some(seconds) = self.seconds.filter(|seconds| !(1..=FILM_S).contains(seconds)) {
            said.push(("seconds".into(), format!("A film lasts 1 to {FILM_S} seconds, not {seconds}.")));
        }
        for (name, place) in self.places.iter().filter(|(_, place)| !kinds::PLACES.iter().any(|held| held.0 == place.kind)) {
            said.push((format!("places.{name}.kind"), format!("There's no kind of place called {}. There are: {}.", place.kind, kinds::PLACES.map(|held| held.0).join(", "))));
        }
        for (name, thing) in self.things.iter().filter(|(_, thing)| kinds::size(&thing.kind).is_none()) {
            said.push((format!("things.{name}.kind"), format!("There's no kind of thing called {}.", thing.kind)));
        }
        for (name, colour) in self.people.iter().filter_map(|(name, person)| Some((name, person.colour.as_ref()?))).filter(|(_, colour)| crate::colour(colour).is_none()) {
            said.push((format!("people.{name}.colour"), format!("A colour is written as #rrggbb, not {colour}.")));
        }
        let starts = self.people.iter().filter_map(|(name, person)| Some((format!("people.{name}.start"), person.start.as_ref()?))).chain(self.things.iter().filter_map(|(name, thing)| Some((format!("things.{name}.start"), thing.start.as_ref()?))));
        let begins = self.shots.iter().flat_map(|(shot, held)| held.begins.iter().map(move |(name, spot)| (format!("shots.{shot}.begins.{name}"), spot)));
        for (at, spot) in starts.chain(begins).chain(self.next.iter().map(|(name, spot)| (format!("next.{name}"), spot))) {
            if let Some(name) = spot.place.as_ref().filter(|name| pick(&places, name).is_none()) {
                said.push((format!("{at}.place"), format!("There's no place called {name}.")));
            }
            if let Some(name) = spot.at.as_ref().filter(|at| !kinds::WHERE.contains(&at.as_str())) {
                said.push((format!("{at}.where"), format!("{name} says nowhere. It's one of: {}.", kinds::WHERE.join(", "))));
            }
        }
        for (name, shot) in &self.shots {
            if pick(&places, &shot.place).is_none() {
                said.push((format!("shots.{name}.place"), format!("There's no place called {}.", shot.place)));
            }
            if !(SHOT_S.0..=SHOT_S.1).contains(&shot.seconds) {
                said.push((format!("shots.{name}.seconds"), format!("A shot lasts {} to {} seconds, not {}.", SHOT_S.0, SHOT_S.1, shot.seconds)));
            }
            if shot.view.shows.is_empty() {
                said.push((format!("shots.{name}.view.shows"), "Say whom or what the picture shows.".into()));
            }
        }
        said
    }
}

/// The plan in `value`, or all that's wrong with it, each with where in it.
pub fn read(value: &Value) -> Result<Plan, Vec<(String, String)>> {
    let plan = Plan::deserialize(value).map_err(|why| vec![(String::new(), format!("This is no Scene: {why}."))])?;
    let wrong = plan.wrong();
    if wrong.is_empty() { Ok(plan) } else { Err(wrong) }
}
