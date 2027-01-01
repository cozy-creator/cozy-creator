//! A film told call by call, as the assistant tells it: each call answers in a line with what's true then, or what's wrong.
use scene::{Pose, Side};

use crate::film::{Kept, Person, Start, State, Worked, distance, pick};
use crate::kinds;
use crate::solve::{Act, Body, Dir, Gaze, Go, Put, Spot, Step, Thing, To, Told, WIDE, found, is_seat, near};

#[derive(Clone, Debug, PartialEq)]
pub struct View {
    /// The most important first.
    pub shows: Vec<String>,
    pub size: String,
    /// How we see the first of them. None: from where all can be seen.
    pub from: Option<String>,
    pub over: Option<String>,
}

/// How somebody or something stands to `of`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Where {
    pub at: String,
    pub of: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Call {
    Begin { seconds: u32 },
    NewPlace { name: String, kind: String, light: String },
    PutThing { name: String, kind: String, place: String, to: Where },
    PutPerson { name: String, place: String, to: Where, pose: Option<Pose>, facing: Option<String> },
    Shot { name: String, place: String, seconds: u32, goes_on: bool, view: View },
    Go { who: String, to: Where, from: Option<String>, pose: Option<Pose>, facing: Option<String>, story: String },
    Change { who: String, pose: Option<Pose>, facing: Option<String>, story: String },
    Take { who: String, thing: String, story: String },
    Lay { who: String, thing: String, to: Where, story: String },
    Leave { who: String, by: Option<String>, story: String },
    Camera { view: View },
    WhoIsWhere,
    Finish,
}

/// Something done in a shot.
#[derive(Clone, Debug, PartialEq)]
enum Deed {
    Done { acts: Vec<Act>, story: String, lasts: f64 },
    Camera(View),
}

impl Deed {
    fn lasts(&self) -> f64 {
        match self {
            Self::Done { lasts, .. } => lasts.max(0.3),
            Self::Camera(_) => 2.,
        }
    }
}

/// A shot, told or being told.
#[derive(Clone, Debug, PartialEq)]
pub struct Shot {
    pub name: String,
    pub place: String,
    /// None: outdoors.
    pub room: Option<[f64; 3]>,
    pub seconds: u32,
    pub goes_on: bool,
    /// What the picture is to show, and from which second on: the first from 0.
    pub views: Vec<(f64, View)>,
    deeds: Vec<Deed>,
    steps: Vec<Step>,
    /// What's done and when, for the line under the picture.
    pub stories: Vec<(f64, String)>,
    pub worked: Worked,
}

#[derive(Clone, Debug, PartialEq)]
struct Place {
    room: Option<[f64; 3]>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Teller {
    asked: Option<u32>,
    places: Vec<(String, Place)>,
    state: State,
    kinds: Vec<(String, String)>,
    pub shots: Vec<Shot>,
    current: Option<Shot>,
    /// Who is to look at somebody as soon as they're there.
    waits: Vec<(String, String)>,
}

/// Names as they're listed.
fn listed<'a>(names: impl Iterator<Item = &'a str>, none: &str) -> String {
    let names: Vec<&str> = names.collect();
    if names.is_empty() { none.to_owned() } else { names.join(", ") }
}

fn and(names: &[&str]) -> String {
    names.join(" and ")
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase().split(|letter: char| !letter.is_alphanumeric()).filter(|word| !word.is_empty()).map(str::to_owned).collect()
}

/// `name` without the article that a model puts before it.
fn bare(name: &str) -> &str {
    name.get(..4).filter(|start| start.eq_ignore_ascii_case("the ")).map_or(name, |_| &name[4..])
}

/// The names nearest to one that isn't there: those with a word in common, then those that differ by a few letters.
fn like<'a>(name: &str, all: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let long = |text: &str| words(text).into_iter().filter(|word| word.chars().count() > 2).collect::<Vec<_>>();
    let mine = long(name);
    let edits = |other: &str| {
        let (a, b): (Vec<char>, Vec<char>) = (name.to_lowercase().chars().collect(), other.to_lowercase().chars().collect());
        let mut row: Vec<usize> = (0..=b.len()).collect();
        for (i, x) in a.iter().enumerate() {
            let mut before = row[0];
            row[0] = i + 1;
            for (j, y) in b.iter().enumerate() {
                let next = (row[j + 1] + 1).min(row[j] + 1).min(before + usize::from(x != y));
                before = row[j + 1];
                row[j + 1] = next;
            }
        }
        row[b.len()]
    };
    let mut found: Vec<(usize, &str)> = all.filter(|other| !is_seat(other)).map(|other| (if long(other).iter().any(|word| mine.contains(word)) { 0 } else { edits(other) }, other)).collect();
    found.sort_by_key(|held| held.0);
    let most = (name.chars().count() as f64 / 3.).max(2.);
    found.into_iter().filter(|held| held.0 as f64 <= most).take(3).map(|held| held.1).collect()
}

fn nearest<'a>(name: &str, all: impl Iterator<Item = &'a str>) -> String {
    let like = like(name, all);
    if like.is_empty() { String::new() } else { format!(" Nearest: {}.", like.join(", ")) }
}

/// Whether `name` means those who watch.
fn is_us(name: &str) -> bool {
    let name = name.trim().to_lowercase();
    ["front", "camera", "audience", "viewer", "us"].contains(&name.as_str()) || ["us", "the ", "at ", "to "].iter().any(|start| name.strip_prefix(start).is_some_and(|rest| !rest.is_empty() && is_us(rest)))
}

fn round2(v: f64) -> f64 {
    (v * 100.).round() / 100.
}

/// Where somebody or something is to be, out of `Where`.
enum Meant {
    HeldBy(String),
    On(String),
    In(String),
    Wall(Side),
    At(Spot),
    Beside { of: String, side: Option<Dir> },
}

impl Teller {
    fn names(&self) -> impl Iterator<Item = &str> {
        self.state.people.iter().map(|held| held.0.as_str())
    }

    fn things(&self) -> impl Iterator<Item = &str> {
        self.state.things.iter().map(|held| held.0.as_str()).filter(|name| !is_seat(name))
    }

    fn place(&self, name: &str) -> Told<String> {
        let all = || self.places.iter().map(|held| held.0.as_str());
        pick(&self.places, name).map(str::to_owned).ok_or_else(|| format!("There's no place called {name}.{} There are: {}.", nearest(name, all()), listed(all(), "none yet")))
    }

    fn room(&self, place: &str) -> Option<[f64; 3]> {
        found(&self.places, place).and_then(|held| held.room)
    }

    fn thing(&self, name: &str) -> Told<String> {
        pick(&self.state.things, name).map(str::to_owned).ok_or_else(|| {
            format!("There's no thing called {name}.{} Or call put_thing for it first, such as held by somebody. There are: {}.", nearest(name, self.things()), listed(self.things(), "none"))
        })
    }

    /// Where somebody or something is now.
    pub(crate) fn place_of(&self, name: &str) -> Option<String> {
        self.now().place_of(name).map(str::to_owned)
    }

    /// Whether `name`, a person, is in any place now.
    pub(crate) fn is_somewhere(&self, name: &str) -> bool {
        found(&self.now().people, name).is_some_and(|person| person.place.is_some())
    }

    fn is_there(&self, name: &str) -> bool {
        pick(&self.state.people, name).is_some() || pick(&self.state.things, name).is_some()
    }

    /// Somebody, or a thing that's in `place`.
    fn is_near(&self, name: &str, place: &str) -> bool {
        pick(&self.state.people, name).is_some() || pick(&self.state.things, name).is_some_and(|thing| self.state.place_of(thing) == Some(place))
    }

    /// "In front of" without whom or what means whom they face.
    fn by_whom(&self, to: &Where, facing: Option<&String>) -> Where {
        let of = facing.filter(|facing| to.of.is_none() && self.is_there(facing) && ["at", "in front of", "behind", "left of", "right of"].contains(&to.at.as_str()));
        Where { at: to.at.clone(), of: to.of.clone().or_else(|| of.cloned()) }
    }

    /// Who is put behind a counter or a desk that stands at the wall gets a way there: it moves into the room with what's on it, and what stands free
    /// before it makes room, as long as nobody has seen the place.
    fn off_the_wall(&mut self, of: Option<&String>, place: &str) {
        let Some(name) = of.and_then(|of| pick(&self.state.things, of)).map(str::to_owned) else { return };
        let Some(Kept { place: Some(there), thing: board }) = found(&self.state.things, &name).cloned() else { return };
        let Some(wall) = board.wall.filter(|_| there == place && board.size[2] <= 1.25 && kinds::board(self.kind(&name))) else { return };
        if self.shots.iter().chain(&self.current).any(|shot| shot.place == place) {
            return;
        }
        let (i, way) = match wall {
            Side::Back => (1, -1.),
            Side::Front => (1, 1.),
            Side::Left => (0, 1.),
            Side::Right => (0, -1.),
        };
        let reach = board.size[0].max(board.size[1]) / 2.;
        let on = |thing: &Thing| thing.held.is_none() && (thing.z - board.size[2]).abs() < 0.1 && (0..2).all(|i| (thing.at[i] - board.at[i]).abs() < reach);
        let here = |kept: &Kept| kept.place.as_deref() == Some(place) && kept.thing.held.is_none();
        let now = board.at[i] + way * 0.8;
        let least = |thing: &Thing| 0.6 - (way * (thing.at[i] - now) - thing.halves()[i] - board.halves()[i]);
        let free = |held: &str, kept: &Kept| held != name && here(kept) && kept.thing.wall.is_none() && !on(&kept.thing);
        let need = self.state.things.iter().filter(|(held, kept)| free(held, kept) && kept.thing.z < 0.1 && kept.thing.size[2] > 0.3).map(|(_, kept)| least(&kept.thing)).fold(0., f64::max).min(0.8);
        for (held, kept) in &mut self.state.things {
            if *held == name {
                (kept.thing.at[i], kept.thing.wall) = (now, None);
            } else if here(kept) && on(&kept.thing) {
                kept.thing.at[i] += way * 0.8;
            } else if free(held, kept) {
                kept.thing.at[i] += way * need;
            }
        }
        for (_, person) in self.state.people.iter_mut().filter(|(_, person)| person.place.as_deref() == Some(place)) {
            person.body.spot[i] += way * need;
        }
    }

    /// Somebody new is nowhere at first.
    fn person(&mut self, name: &str) -> String {
        if let Some(known) = pick(&self.state.people, name) {
            return known.to_owned();
        }
        let body = Body { spot: [0.; 2], z: 0., pose: Pose::Stands, turn: 0., look: None, front: None, gone: true, seat: false };
        self.state.people.push((name.to_owned(), Person { place: None, body }));
        name.to_owned()
    }

    fn kind(&self, thing: &str) -> &str {
        found(&self.kinds, thing).map_or("", String::as_str)
    }

    /// How everything is now: as the running shot leaves it.
    fn now(&self) -> &State {
        self.current.as_ref().map_or(&self.state, |shot| &shot.worked.after)
    }

    fn said(&self, who: &str, facing: Option<&String>) -> String {
        let asked = facing.and_then(|name| pick(&self.state.people, name).or_else(|| pick(&self.state.things, name)));
        self.now().said(Some(who), asked)
    }

    fn long(&self) -> String {
        let seconds: u32 = self.shots.iter().chain(&self.current).map(|shot| shot.seconds).sum();
        format!("the film is {seconds}{} seconds long.", self.asked.map_or_else(String::new, |asked| format!(" of {asked}")))
    }

    /// What was told of a shot is settled as the next thing begins.
    pub(crate) fn close(&mut self) {
        if let Some(shot) = self.current.take() {
            self.state = shot.worked.after.clone();
            self.shots.push(shot);
        }
    }

    /// The film as it's told so far.
    pub fn ended(mut self) -> Vec<Shot> {
        self.close();
        self.shots
    }

    fn meant(&self, to: &Where, place: &str, thing: bool) -> Told<Meant> {
        let at = match (to.of.is_some(), to.at.as_str()) {
            (true, "on the left side") => "left of",
            (true, "on the right side") => "right of",
            (true, "at the front") => "in front of",
            (true, "in the middle" | "at the back wall" | "at the left wall" | "at the right wall") => "at",
            (_, at) => at,
        };
        let room = self.room(place);
        let [w, d, _] = room.unwrap_or([9., 7., 0.]);
        let wall = |side| match (thing, room) {
            (true, Some(_)) => Meant::Wall(side),
            (true, None) => Meant::At(match side {
                Side::Left => [-w / 2., 0.],
                Side::Right => [w / 2., 0.],
                _ => [0., d / 2.],
            }),
            (false, _) => Meant::At(match side {
                Side::Left => [-(w / 2. - 0.45), 0.],
                Side::Right => [w / 2. - 0.45, 0.],
                _ => [0., d / 2. - 0.45],
            }),
        };
        Ok(match at {
            "at the back wall" => wall(Side::Back),
            "at the left wall" => wall(Side::Left),
            "at the right wall" => wall(Side::Right),
            "in the middle" => Meant::At([0., 0.]),
            "on the left side" => Meant::At([-w / 4., 0.]),
            "on the right side" => Meant::At([w / 4., 0.]),
            "at the front" => Meant::At([0., -d / 3.2]),
            _ => {
                let of = to.of.clone().ok_or_else(|| format!("\"{at}\" needs a name in \"of\": {at} whom or what?"))?;
                let of = pick(&self.state.people, &of).or_else(|| pick(&self.state.things, &of)).map_or(of.clone(), str::to_owned);
                match at {
                    "held by" => Meant::HeldBy(of),
                    "on" => Meant::On(of),
                    "in" => Meant::In(of),
                    "in front of" => Meant::Beside { of, side: Some(Dir::Front) },
                    "behind" => Meant::Beside { of, side: Some(Dir::Behind) },
                    "left of" => Meant::Beside { of, side: Some(Dir::Left) },
                    "right of" => Meant::Beside { of, side: Some(Dir::Right) },
                    _ => Meant::Beside { of, side: None },
                }
            }
        })
    }

    fn to(&self, to: &Where, place: &str) -> Told<To> {
        Ok(match self.meant(to, place, false)? {
            Meant::On(of) => To::On { of, end: None },
            Meant::At(at) => To::At(at),
            Meant::Beside { of, side } => To::Beside { of, side },
            Meant::HeldBy(of) | Meant::In(of) => To::Beside { of, side: None },
            Meant::Wall(_) => unreachable!("only things stand at a wall"),
        })
    }

    fn put_of(&self, to: &Where, place: &str, thing: bool, near: Option<String>) -> Told<Put> {
        Ok(match self.meant(to, place, thing)? {
            Meant::HeldBy(who) => Put::HeldBy(who),
            Meant::On(of) => Put::On { of, near },
            Meant::In(of) => Put::In(of),
            Meant::Wall(side) => Put::Wall { side, along: 0. },
            Meant::At(at) => Put::At(at),
            Meant::Beside { of, side } => Put::Beside { of, side, gap: None },
        })
    }

    fn gaze(&self, name: &str) -> Gaze {
        match name {
            "us" => Gaze::Us,
            "left" => Gaze::Left,
            "right" => Gaze::Right,
            "away" => Gaze::Away,
            name => Gaze::At(vec![pick(&self.state.people, name).or_else(|| pick(&self.state.things, name)).unwrap_or(name).to_owned()]),
        }
    }

    /// As `start` has it, without anybody doing anything.
    fn still(&mut self, place: &str, start: Start) -> Told<()> {
        self.state = self.state.work(place, self.room(place), 1., &[start], &[])?.after;
        Ok(())
    }

    /// A new thing never stands in another one: it moves along until it's free.
    fn room_for(&self, name: &str, place: &str, start: impl Fn(Put) -> Start, to: Put) -> Put {
        let along: Vec<Put> = match &to {
            Put::On { .. } | Put::HeldBy(_) | Put::In(_) => return to,
            Put::Wall { side, .. } => [0., 1.5, -1.5, 2.6, -2.6, 3.6, -3.6].map(|along| Put::Wall { side: *side, along }).into(),
            Put::At(at) => [[0., 0.], [1.6, 0.], [-1.6, 0.], [0., 1.4], [0., -1.4], [1.6, 1.4], [-1.6, 1.4], [1.6, -1.4], [-1.6, -1.4], [3., 0.], [-3., 0.]].map(|off| Put::At([at[0] + off[0], at[1] + off[1]])).into(),
            Put::Beside { of, side, gap } => {
                let others = [Dir::Left, Dir::Right, Dir::Front, Dir::Behind].into_iter().filter(|other| Some(*other) != *side).map(|other| Put::Beside { of: of.clone(), side: Some(other), gap: *gap });
                [to.clone()].into_iter().chain(others).collect()
            }
        };
        let free = |to: &Put| {
            let Ok(worked) = self.state.work(place, self.room(place), 1., &[start(to.clone())], &[]) else { return false };
            let Some(Kept { thing, .. }) = found(&worked.after.things, name) else { return false };
            let half = thing.halves();
            let hit = self.state.things.iter().filter(|(held, kept)| held != name && kept.place.as_deref() == Some(place) && kept.thing.z < 1.).any(|(_, kept)| {
                let other = kept.thing.halves();
                (0..2).all(|i| (thing.at[i] - kept.thing.at[i]).abs() < half[i] + other[i] + 0.03)
            });
            !hit && self.room(place).is_none_or(|room| (0..2).all(|i| thing.at[i].abs() <= room[i] / 2.))
        };
        along.into_iter().find(free).unwrap_or(to)
    }

    /// The seat nearest to `at`, and how far it is.
    fn seat(&self, at: Spot, place: &str) -> Option<(String, f64)> {
        let seats = self.now().standing(place).filter(|(name, _)| kinds::seat(self.kind(name)));
        seats.map(|(name, thing)| (name.to_owned(), distance(at, thing))).reduce(|a, b| if b.1 < a.1 { b } else { a })
    }

    /// Where somebody sits who's told to, out of `to`, which `meant` says: on the seat that's named, on the one that the person who's named sits on, or on
    /// a free one that stands there.
    fn seated(&self, name: &str, pose: Option<Pose>, to: To, meant: &Where, place: &str, state: &State) -> Told<To> {
        if pose == Some(Pose::Lies) {
            // On the bed, sofa or bench that's named, or on the only bed there.
            let here = |bed: fn(&str) -> bool| state.standing(place).map(|held| held.0).filter(move |thing| bed(self.kind(thing))).collect::<Vec<_>>();
            let named = meant.of.as_deref().and_then(|of| pick(&state.things, of)).filter(|of| here(kinds::bed).contains(of));
            let only = match here(|kind| kind == "bed")[..] {
                [bed] if meant.at != "on" => Some(bed),
                _ => None,
            };
            return Ok(named.or(only).map_or(to, |bed| To::On { of: bed.to_owned(), end: None }));
        }
        if pose != Some(Pose::Sits) {
            return Ok(to);
        }
        let wide = |seat: &Thing| seat.size[0].max(seat.size[1]) >= WIDE;
        let taken = |seat: &Thing| {
            let half = seat.size[0].max(seat.size[1]) / 2. + 0.02;
            let on = |body: &Body| body.pose == Pose::Sits && body.z > 0.2 && (0..2).all(|i| (body.spot[i] - seat.at[i]).abs() < half);
            state.people.iter().find(|(other, person)| other != name && person.place.as_deref() == Some(place) && on(&person.body)).map(|held| held.0.as_str())
        };
        let seats: Vec<(&str, &Thing)> = state.standing(place).filter(|(seat, _)| kinds::seat(self.kind(seat))).collect();
        let free: Vec<(&str, &Thing)> = seats.iter().copied().filter(|(_, seat)| wide(seat) || taken(seat).is_none()).collect();
        let names = || free.iter().map(|held| held.0).collect::<Vec<_>>().join(", ");
        let end = if meant.at.contains("left") { Some(Dir::Left) } else if meant.at.contains("right") { Some(Dir::Right) } else { None };
        let on = |seat: &str| Ok(To::On { of: seat.to_owned(), end });

        let of = meant.of.as_deref();
        let thing = of.and_then(|of| pick(&state.things, of));
        if let Some((named, seat)) = seats.iter().find(|held| Some(held.0) == thing) {
            return match taken(seat).filter(|_| !wide(seat)) {
                Some(who) if free.is_empty() => Err(format!("{who} sits on {named} already. There's no other seat: put_thing one first.")),
                Some(who) => Err(format!("{who} sits on {named} already. Free: {}.", names())),
                None => on(named),
            };
        }
        let by = of.and_then(|of| pick(&state.people, of)).and_then(|of| found(&state.people, of)).filter(|by| by.body.pose == Pose::Sits);
        if let Some(by) = by {
            let under = |seat: &Thing| (0..2).all(|i| (by.body.spot[i] - seat.at[i]).abs() < seat.size[i] / 2. + 0.05);
            if let Some((seat, _)) = seats.iter().find(|(_, seat)| wide(seat) && taken(seat).is_some() && under(seat)) {
                return on(seat);
            }
        }
        if meant.at == "on" && thing.is_some() {
            return Ok(to);
        }
        let room = self.room(place);
        let table = thing.and_then(|thing| found(&state.things, thing)).is_some_and(|kept| kept.thing.size[2] > 0.55 && kept.thing.size[2] < 1.2 && kept.thing.size[0] >= 0.6);
        if room.is_none() && thing.is_some() && !table {
            return Ok(to);
        }
        let spot = match &to {
            To::At(spot) if meant.at.is_empty() => Some(*spot),
            _ => {
                let start = Start::Person(name.to_owned(), Go { to: Some(to.clone()), pose, ..Go::default() });
                self.state.work(place, room, 1., &[start], &[]).ok().and_then(|worked| Some(found(&worked.after.people, name)?.body.spot))
            }
        };
        let near = spot.and_then(|spot| free.iter().filter(|(seat, _)| !table || kinds::by_table(self.kind(seat))).map(|(seat, thing)| (*seat, distance(spot, thing))).reduce(|a, b| if b.1 < a.1 { b } else { a }));
        if let Some((seat, _)) = near.filter(|held| held.1 < if table { 1. } else { 1.3 }) {
            return on(seat);
        }
        match room {
            // At a table or a desk they get a seat of their own.
            Some(_) if !table => Err(if seats.is_empty() {
                format!("There's nothing to sit on in {place}. Put a chair, a bench or a bed there with put_thing first.")
            } else if free.is_empty() {
                "There's no free seat there. Put a chair with put_thing first.".to_owned()
            } else {
                format!("There's no free seat there. Free: {}: where: on.", names())
            }),
            _ => Ok(to),
        }
    }

    fn door(&self, place: &str) -> Option<String> {
        self.now().standing(place).map(|(name, _)| name).find(|name| kinds::door(self.kind(name))).map(str::to_owned)
    }

    /// What's done in the running shot, with one more: spread over its seconds, in its order.
    fn act(&mut self, deed: Deed) -> Told<()> {
        let mut shot = self.current.clone().expect("a shot runs");
        shot.deeds.push(deed);
        let all: f64 = shot.deeds.iter().map(Deed::lasts).sum();
        let k = (f64::from(shot.seconds) - 1.) / all;
        let mut t = 0.5;
        (shot.steps, shot.stories) = (vec![], vec![]);
        shot.views.truncate(1);
        for deed in &shot.deeds {
            let long = deed.lasts();
            match deed {
                Deed::Camera(view) => shot.views.push((round2(t + (long * k * 0.5).min(1.)), view.clone())),
                Deed::Done { acts, story, .. } => {
                    shot.steps.push(Step { t: round2(t), lasts: round2((long * k * 0.85).min(long * 1.2)), acts: acts.clone() });
                    if !story.is_empty() {
                        shot.stories.push((round2(t), story.clone()));
                    }
                }
            }
            t += long * k;
        }
        shot.worked = self.state.work(&shot.place, self.room(&shot.place), f64::from(shot.seconds), &[], &shot.steps)?;
        self.current = Some(shot);
        Ok(())
    }

    /// One call, answered. One that can't be done changes nothing.
    pub fn call(&mut self, call: &Call) -> Told<String> {
        let was = self.clone();
        self.does(call).inspect_err(|_| *self = was)
    }

    fn does(&mut self, call: &Call) -> Told<String> {
        match call {
            Call::Begin { seconds } => {
                self.asked = Some(*seconds);
                Ok(format!("The film is to be {seconds} seconds long."))
            }
            Call::Finish => {
                let long = self.long();
                Ok(format!("T{}", &long[1..]))
            }
            Call::NewPlace { name, kind, .. } => {
                if pick(&self.places, name).is_some() {
                    return Err(format!("{name} is there already."));
                }
                let room = kinds::PLACES.iter().find(|held| held.0 == kind).and_then(|held| held.1);
                self.places.push((name.clone(), Place { room }));
                Ok(format!("{name} is there, empty."))
            }
            Call::PutThing { .. } | Call::PutPerson { .. } => self.put(call),
            Call::Shot { name, place, seconds, goes_on, view } => self.shot(name, place, *seconds, *goes_on, view),
            Call::WhoIsWhere => {
                let said = self.now().said(None, None);
                Ok(if said.is_empty() { "Nobody is anywhere yet.".into() } else { said })
            }
            _ => self.done(call),
        }
    }

    /// `facing` as it's meant, and what's said of one that isn't there. None: nobody knows.
    fn facing(&self, facing: Option<&String>) -> (Option<String>, String) {
        let Some(name) = facing else { return (None, String::new()) };
        if is_us(name) {
            return (Some("us".into()), String::new());
        }
        if self.is_there(name) {
            return (Some(name.clone()), String::new());
        }
        let wall = words(name).into_iter().find(|word| ["left", "right", "back", "away", "front"].contains(&word.as_str()));
        if let Some(wall) = wall {
            return (Some(match wall.as_str() { "back" => "away".into(), "front" => "us".into(), _ => wall }), String::new());
        }
        if like(name, self.names().chain(self.things())).is_empty() {
            return (None, format!(" There's no {} here to look at.", bare(name)));
        }
        (Some(name.clone()), String::new())
    }

    fn put(&mut self, call: &Call) -> Told<String> {
        let (name, place, to) = match call {
            Call::PutThing { name, place, to, .. } | Call::PutPerson { name, place, to, .. } => (name, place, to),
            _ => unreachable!("only what's put"),
        };
        let is_thing = matches!(call, Call::PutThing { .. });
        if is_thing && pick(&self.state.people, name).is_some() {
            return Err(format!("{name} is a person: use put_person."));
        }
        if !is_thing && pick(&self.state.things, name).is_some() {
            return Err(format!("{name} is a thing: use put_thing."));
        }
        self.close();
        self.put_now(call, &place, &to)
    }

    fn put_now(&mut self, call: &Call, place: &str, to: &Where) -> Told<String> {
        let place = self.place(place)?;
        if let Call::PutThing { name, kind, .. } = call {
            let name = pick(&self.state.things, name).unwrap_or(name).to_owned();
            let size = found(&self.state.things, &name).map(|kept| kept.thing.size).or_else(|| kinds::size(kind)).ok_or_else(|| format!("There's no kind of thing called {kind}."))?;
            if to.at == "held by" {
                self.person(to.of.as_deref().unwrap_or_default());
            }
            let wall = Where { at: "at the back wall".into(), of: to.of.clone() };
            let hangs = ["door", "window", "lift"].contains(&kind.as_str()) && !to.at.contains("wall");
            let put = self.put_of(if hangs { &wall } else { to }, &place, true, None)?;
            let (round, up) = (kinds::round(kind), if kind == "window" { 0.9 } else { 0. });
            let start = |to: Put| Start::Thing { name: name.clone(), size, round, up, to };
            let put = self.room_for(&name, &place, start, put);
            self.still(&place, start(put))?;
            if found(&self.kinds, &name).is_none() {
                self.kinds.push((name.clone(), kind.clone()));
            }
            let of = to.of.as_ref().map_or_else(String::new, |of| format!(" {of}"));
            // Furniture is where it was put. What's small may have come to lie on something, or beside it.
            return Ok(if kinds::carried(kind) { self.state.where_is(&name) } else { format!("{name} is {}{of} in {place}.", to.at) });
        }
        let Call::PutPerson { name, pose, facing: asked, .. } = call else { unreachable!("only what's put") };
        let (mut facing, aside) = self.facing(asked.as_ref());
        let is_new = pick(&self.state.people, name).is_none();
        let alike: Vec<String> = if is_new { like(name, self.names()).into_iter().map(str::to_owned).collect() } else { vec![] };
        let name = self.person(name);
        let mut later = String::new();
        self.waits.retain(|held| held.0 != name);
        if let Some(to) = facing.clone() {
            let here = ["us", "away", "left", "right"].contains(&to.as_str())
                || pick(&self.state.people, &to).and_then(|to| found(&self.state.people, to)).is_some_and(|person| person.place.as_ref() == Some(&place))
                || pick(&self.state.things, &to).and_then(|to| found(&self.state.things, to)).is_some_and(|kept| kept.place.as_ref() == Some(&place));
            if !here {
                later = format!(" {name} will face {to} once they're in {place}.");
                self.waits.push((name.clone(), to));
                facing = None;
            }
        }
        let to = &self.by_whom(to, asked.as_ref());
        if to.at == "behind" {
            self.off_the_wall(to.of.as_ref(), &place);
        }
        let to = self.seated(&name, *pose, self.to(to, &place)?, to, &place, &self.state)?;
        let go = Go { to: Some(to), pose: *pose, faces: facing.map(|to| self.gaze(&to)), from: None };
        self.still(&place, Start::Person(name.clone(), go))?;
        for (who, to) in self.waits.clone() {
            let there = found(&self.state.people, &who).is_some_and(|person| person.place.as_ref() == Some(&place));
            if there && pick(&[(name.clone(), ())], &to).is_some() {
                self.still(&place, Start::Person(who.clone(), Go { faces: Some(Gaze::At(vec![name.clone()])), ..Go::default() }))?;
                self.waits.retain(|held| held.0 != who);
            }
        }
        let first = if is_new && self.shots.is_empty() && self.current.is_none() { format!(" {name} is there from the first picture on.") } else { String::new() };
        let new = if alike.is_empty() { String::new() } else { format!(" {name} is somebody new, beside {}.", alike.join(" and ")) };
        Ok(format!("{}{later}{first}{new}{aside}", self.said(&name, asked.as_ref())))
    }

    fn shot(&mut self, name: &str, place: &str, seconds: u32, goes_on: bool, view: &View) -> Told<String> {
        self.close();
        let place = self.place(place)?;
        if view.shows.is_empty() {
            return Err("Say in shows whom or what the picture is to show.".into());
        }
        let worked = self.state.work(&place, self.room(&place), f64::from(seconds), &[], &[])?;
        let is_here = |name: &str| self.state.place_of(name) == Some(place.as_str());
        let people: Vec<&str> = view.shows.iter().filter_map(|name| pick(&self.state.people, name)).collect();
        let things: Vec<&str> = view.shows.iter().filter(|name| pick(&self.state.people, name).is_none()).filter_map(|name| pick(&self.state.things, name)).collect();
        let shows: Vec<&str> = view.shows.iter().map(String::as_str).collect();
        let begins = format!("Shot {name} begins, {}", self.long_with(seconds));
        let said = if !people.iter().chain(&things).any(|name| is_here(name)) {
            format!("{begins} {} {} in {place} yet: let them come in with go.", and(&shows), if shows.len() > 1 { "aren't" } else { "isn't" })
        } else {
            let unknown: Vec<&str> = shows.iter().copied().filter(|name| !self.is_there(name) && pick(&self.places, name).is_none()).collect();
            let unknown = if unknown.is_empty() { String::new() } else { format!(" There's no {} yet: somebody new comes in with go, a thing somebody brings is put into their hand with put_thing.", unknown.join(" and no ")) };
            let elsewhere: String = things.iter().filter_map(|name| self.state.place_of(name).filter(|there| *there != place).map(|there| format!(" {name} is in {there}, not here."))).collect();
            let off: Vec<&str> = people.iter().copied().filter(|name| !is_here(name)).collect();
            let off = if off.is_empty() { String::new() } else { format!(" {} {} in {place} now.", and(&off), if off.len() > 1 { "aren't" } else { "isn't" }) };
            format!("{begins}{unknown}{elsewhere}{off}")
        };
        let room = self.room(&place);
        self.current = Some(Shot { name: name.to_owned(), place, room, seconds, goes_on, views: vec![(0., view.clone())], deeds: vec![], steps: vec![], stories: vec![], worked });
        Ok(said)
    }

    fn long_with(&self, seconds: u32) -> String {
        let seconds = seconds + self.shots.iter().map(|shot| shot.seconds).sum::<u32>();
        format!("the film is {seconds}{} seconds long.", self.asked.map_or_else(String::new, |asked| format!(" of {asked}")))
    }

    /// What somebody does in the running shot.
    fn done(&mut self, call: &Call) -> Told<String> {
        let Some(shot) = &self.current else {
            return Err("No shot has begun yet. Call shot first.".into());
        };
        let here = shot.place.clone();
        if let Call::Camera { view } = call {
            self.act(Deed::Camera(view.clone()))?;
            return Ok("The camera moves on.".into());
        }
        let who = match call {
            Call::Go { who, .. } | Call::Change { who, .. } | Call::Take { who, .. } | Call::Lay { who, .. } | Call::Leave { who, .. } => who,
            _ => unreachable!("only what somebody does"),
        };
        let name = match call {
            Call::Go { .. } => self.person(who),
            _ => pick(&self.state.people, who).map(str::to_owned).ok_or_else(|| format!("There's nobody called {who}.{} There are: {}.", nearest(who, self.names()), listed(self.names(), "")))?,
        };
        let now = found(&self.now().people, &name).cloned().unwrap_or_else(|| found(&self.state.people, &name).expect("just made").clone());
        let is_in = now.place.as_deref() == Some(here.as_str());
        if !is_in && !matches!(call, Call::Go { .. }) {
            return Err(format!("{name} isn't in {here}. Let them come in first, with go."));
        }
        self.has_room(call)?;
        let mut aside = String::new();
        let acts = match call {
            Call::Go { to, from, pose, facing, .. } => vec![self.goes(&name, is_in, &here, to, from.as_deref(), *pose, facing.as_ref(), &mut aside)?],
            Call::Change { pose, facing, .. } => vec![self.changes(&name, &now, &here, *pose, facing.as_ref(), &mut aside)?],
            Call::Take { thing, .. } => vec![self.takes(&name, &now, &here, thing)?],
            Call::Lay { thing, to, .. } => vec![self.lays(&name, &now, &here, thing, to)?],
            Call::Leave { by, .. } => {
                let door = by.clone().filter(|by| self.is_near(by, &here)).or_else(|| self.door(&here));
                let out = match &door {
                    Some(door) => Go { to: Some(To::Beside { of: self.called(door), side: None }), faces: Some(self.gaze(door)), ..Go::default() },
                    None => {
                        let side = if now.body.spot[0] < 0. { -1. } else { 1. };
                        let far = self.room(&here).map_or_else(|| now.body.spot[0].abs() + 6., |room| room[0] / 2. - 0.4);
                        Go { to: Some(To::At([side * far, now.body.spot[1]])), ..Go::default() }
                    }
                };
                vec![Act::Person(name.clone(), out)]
            }
            _ => unreachable!("only what somebody does"),
        };
        let (story, lasts) = match call {
            Call::Go { story, .. } | Call::Leave { story, .. } => (story, 4.),
            Call::Change { story, .. } | Call::Take { story, .. } | Call::Lay { story, .. } => (story, 1.),
            _ => unreachable!("only what somebody does"),
        };
        self.act(Deed::Done { acts, story: story.clone(), lasts })?;
        if matches!(call, Call::Leave { .. }) {
            self.act(Deed::Done { acts: vec![Act::Person(name.clone(), Go { to: Some(To::Outside), ..Go::default() })], story: String::new(), lasts: 0.3 })?;
            return Ok(format!("{name} has gone out of {here}, and is in no place until go brings them in again."));
        }
        let facing = match call {
            Call::Go { facing, .. } | Call::Change { facing, .. } => facing.as_ref(),
            _ => None,
        };
        let thing = match call {
            Call::Take { thing, .. } | Call::Lay { thing, .. } => pick(&self.now().things, thing),
            _ => None,
        };
        let lies = thing.map_or_else(String::new, |thing| format!("{} ", self.now().where_is(thing)));
        Ok(format!("{lies}{}{aside}", self.said(&name, facing)))
    }

    fn called(&self, name: &str) -> String {
        pick(&self.state.people, name).or_else(|| pick(&self.state.things, name)).unwrap_or(name).to_owned()
    }

    /// A shot has room for one thing done every two seconds and a half, for a walk in four.
    fn has_room(&self, call: &Call) -> Told<()> {
        let shot = self.current.as_ref().expect("a shot runs");
        let done: Vec<f64> = shot.deeds.iter().filter_map(|deed| match deed {
            Deed::Done { story, lasts, .. } if !story.is_empty() => Some(if *lasts >= 4. { 4. } else { 2.5 }),
            _ => None,
        }).collect();
        let more = if matches!(call, Call::Go { .. } | Call::Leave { .. }) { 4. } else { 2.5 };
        if done.is_empty() || done.iter().sum::<f64>() + more <= f64::from(shot.seconds) + 1. {
            return Ok(());
        }
        let things = if done.len() == 1 { "one thing happens".to_owned() } else { format!("{} things happen", done.len()) };
        Err(format!("Shot {} has {} seconds, and {things} in it already. Begin the next shot, and do this there.", shot.name, shot.seconds))
    }

    #[expect(clippy::too_many_arguments, reason = "what one call says")]
    fn goes(&mut self, name: &str, is_in: bool, here: &str, to: &Where, from: Option<&str>, pose: Option<Pose>, facing: Option<&String>, aside: &mut String) -> Told<Act> {
        let mut from = from.filter(|_| !is_in).map(str::to_owned);
        if let Some(by) = from.take_if(|by| !self.is_near(by, here)) {
            *aside += &format!(" There's no {} here, so {name} comes in from the side.", bare(&by));
        }
        let (facing, said) = self.facing(facing);
        *aside += &said;
        if !is_in && from.is_none() && aside.is_empty() {
            from = self.door(here);
        }
        let to = &self.by_whom(to, facing.as_ref());
        let to = self.seated(name, pose, self.to(to, here)?, to, here, self.now())?;
        let go = Go { to: Some(to), pose, faces: facing.map(|to| self.gaze(&to)), from: from.map(|by| self.called(&by)) };
        Ok(Act::Person(name.to_owned(), go))
    }

    fn changes(&mut self, name: &str, now: &Person, here: &str, pose: Option<Pose>, facing: Option<&String>, aside: &mut String) -> Told<Act> {
        let (facing, said) = self.facing(facing);
        if pose.is_none() && facing.is_none() {
            return Err(match said.is_empty() {
                true => "Say pose or facing.".into(),
                false => format!("{} Name somebody or something that's here, or us, left, right or away.", said.trim()),
            });
        }
        *aside += &said;
        let body = &now.body;
        // Whom they looked at, they go on looking at.
        let keeps = || match body.look.as_ref().filter(|look| found(&self.now().people, look).is_some()) {
            Some(look) => Gaze::At(vec![look.clone()]),
            None => Gaze::Us,
        };
        let faces = facing.map(|to| self.gaze(&to));
        let mut go = Go { to: None, pose, faces, from: None };
        if pose == Some(Pose::Sits) && body.pose != Pose::Sits {
            match self.seated(name, pose, To::At(body.spot), &Where::default(), here, self.now())? {
                on @ To::On { .. } => (go.to, go.faces) = (Some(on), go.faces.or_else(|| Some(keeps()))),
                _ => if let Some((seat, far)) = self.seat(body.spot, here) {
                    return Err(format!("{name} is {far:.0} metres from {seat}. To sit on it: go, with where: on, of: {seat}, pose: sits. To sit anywhere else: go, with where: at, and pose: sits."));
                },
            }
        }
        if pose == Some(Pose::Stands) && body.pose == Pose::Sits && body.z > 0.2 {
            let free = |at: &Spot| {
                !self.now().things.iter().any(|(_, kept)| kept.place.as_deref() == Some(here) && kept.thing.z < 1. && kept.thing.size[2] > 0.25 && distance(*at, &kept.thing) < 0.12)
                    && !self.now().people.iter().any(|(other, person)| other != name && person.place.as_deref() == Some(here) && near(person.body.spot, *at) < 0.4)
            };
            let around = [0.5, 0.65, 0.8].into_iter().flat_map(|far| [0., 90., -90., 180.].map(|turn| {
                let (s, c) = (body.turn + turn).to_radians().sin_cos();
                [body.spot[0] + s * far, body.spot[1] - c * far]
            }));
            if let Some(at) = around.into_iter().find(free) {
                (go.to, go.faces) = (Some(To::At(at)), go.faces.or_else(|| Some(keeps())));
            }
        }
        Ok(Act::Person(name.to_owned(), go))
    }

    fn reach(name: &str, far: f64, what: &str) -> Told<()> {
        if far > 1.7 { Err(format!("{name} is {far:.0} metres from {what}. Let them go there first, with go.")) } else { Ok(()) }
    }

    fn takes(&self, name: &str, now: &Person, here: &str, thing: &str) -> Told<Act> {
        let thing = self.thing(thing)?;
        let state = self.now();
        let kept = found(&state.things, &thing).or_else(|| found(&self.state.things, &thing)).expect("it was just found");
        if !kinds::carried(self.kind(&thing)) && kept.thing.size.iter().any(|long| *long > 1.05) {
            let inside: Vec<&str> = state.held_by(&thing).collect();
            let inside = if inside.is_empty() { String::new() } else { format!(" In it there's {}: take that.", and(&inside)) };
            return Err(format!("{thing} is too large to be carried.{inside}"));
        }
        if kept.thing.held.as_deref() == Some(name) {
            return Err(format!("{name} holds {thing} already."));
        }
        // What's in a bag is where the bag is.
        let mut outer = kept;
        for _ in 0..4 {
            match outer.thing.held.as_deref().and_then(|held| found(&state.things, held)) {
                Some(around) => outer = around,
                None => break,
            }
        }
        match outer.thing.held.as_deref().and_then(|who| Some((who, found(&state.people, who)?))) {
            Some((who, _)) if who == name => {}
            Some((who, person)) => {
                if person.place.as_deref() != Some(here) {
                    return Err(format!("{who} has {thing}, and isn't in {here}."));
                }
                Self::reach(name, near(now.body.spot, person.body.spot) - 0.3, &format!("{who}, who has {thing}"))?;
            }
            None => match outer.place.as_deref() {
                Some(there) if there != here => return Err(format!("{thing} is in {there}, not here.")),
                Some(_) => Self::reach(name, distance(now.body.spot, &outer.thing), &thing)?,
                None => {}
            },
        }
        Ok(Act::Thing(thing, Put::HeldBy(name.to_owned())))
    }

    fn lays(&self, name: &str, now: &Person, here: &str, thing: &str, to: &Where) -> Told<Act> {
        let thing = self.thing(thing)?;
        if found(&self.now().things, &thing).and_then(|kept| kept.thing.held.as_deref()) != Some(name) {
            return Err(format!("{name} doesn't hold {thing}."));
        }
        let of = to.of.as_deref().unwrap_or_default();
        if let Some(on) = pick(&self.now().things, of) && let Some(kept) = found(&self.now().things, on).filter(|kept| kept.place.as_deref() == Some(here)) {
            Self::reach(name, distance(now.body.spot, &kept.thing), on)?;
        }
        // At somebody who sits by a table, it's laid on that.
        let sits = |who: &str| found(&self.now().people, who).map(|person| &person.body).filter(|body| body.pose == Pose::Sits).map(|body| body.spot);
        let other = pick(&self.now().people, of).filter(|other| *other != name && ["at", "in front of"].contains(&to.at.as_str()));
        if let Some((other, spot)) = other.and_then(|other| Some((other, sits(other)?))) {
            let boards = self.now().things.iter().filter(|(_, kept)| kept.place.as_deref() == Some(here) && kept.thing.size[2] > 0.55 && kept.thing.size[2] < 0.95);
            let near = boards.map(|(board, kept)| (board, distance(spot, &kept.thing))).filter(|held| held.1 < 0.8).reduce(|a, b| if b.1 < a.1 { b } else { a });
            if let Some((board, _)) = near {
                return Ok(Act::Thing(thing, Put::On { of: board.clone(), near: Some(other.to_owned()) }));
            }
        }
        let low = of.to_lowercase();
        let put = match to.at == "at" && !low.contains("tree") && !low.contains("wall") {
            true => Put::Beside { of: name.to_owned(), side: Some(Dir::Front), gap: Some(0.12) },
            false => self.put_of(to, here, false, Some(name.to_owned()))?,
        };
        Ok(Act::Thing(thing, put))
    }
}
