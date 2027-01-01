//! What carries over from shot to shot: whoever and whatever is somewhere stays there until a shot says otherwise.
use scene::{Look, Pose, Rests, Rgb, Room, Side, Scene, Shape, Stance};

use crate::tell::Shot;
use crate::solve::{Act, Body, Done, Go, PersonIn, Put, Solved, Source, Spot, Step, Thing, ThingIn, Told, found, is_seat, near, seat_of, set, solve};

#[derive(Clone, Debug, PartialEq)]
pub struct Person {
    /// None: nowhere yet, or gone.
    pub place: Option<String>,
    pub body: Body,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Kept {
    /// None: somebody has it, or it's in something.
    pub place: Option<String>,
    pub thing: Thing,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    pub people: Vec<(String, Person)>,
    pub things: Vec<(String, Kept)>,
}

/// Put where it is without anybody doing it, as a shot begins.
#[derive(Clone, Debug, PartialEq)]
pub enum Start {
    Person(String, Go),
    Thing { name: String, size: [f64; 3], round: bool, up: f64, to: Put },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Worked {
    pub solved: Solved,
    pub after: State,
}

/// `name` as one of `all` is called, whatever its letters' case and signs.
pub(crate) fn pick<'a, T>(all: &'a [(String, T)], name: &str) -> Option<&'a str> {
    let key = |name: &str| {
        let mut key = String::new();
        for letter in name.chars().flat_map(char::to_lowercase) {
            match letter.is_alphanumeric() {
                true => key.push(letter),
                false if !key.ends_with('_') => key.push('_'),
                false => {}
            }
        }
        key
    };
    let same = |held: &&(String, T)| key(&held.0) == key(name);
    all.iter().find(|held| held.0 == name).or_else(|| all.iter().find(same)).map(|held| held.0.as_str())
}

impl State {
    /// Where somebody or something is, by whoever holds it too.
    pub(crate) fn place_of(&self, name: &str) -> Option<&str> {
        let mut name = name;
        for _ in 0..4 {
            if let Some(person) = found(&self.people, name) {
                return person.place.as_deref();
            }
            let kept = found(&self.things, name)?;
            match &kept.place {
                Some(place) => return Some(place),
                None => name = kept.thing.held.as_deref()?,
            }
        }
        None
    }

    /// A shot of `seconds` in `place`, worked out from what's true before it.
    pub(crate) fn work(&self, place: &str, room: Option<[f64; 3]>, seconds: f64, start: &[Start], steps: &[Step]) -> Told<Worked> {
        let named = |name: &str| {
            start.iter().any(|one| match one {
                Start::Person(held, _) => held == name,
                Start::Thing { name: held, to, .. } => held == name || matches!(to, Put::In(of) if of == name),
            }) || steps.iter().flat_map(|step| &step.acts).any(|act| matches!(act, Act::Person(held, _) | Act::Thing(held, _) if held == name))
        };
        // What somebody has, and what's in it, comes along with whoever is here or comes in.
        let along = |name: &str| {
            let mut name = name;
            for _ in 0..5 {
                let Some(kept) = found(&self.things, name) else { return false };
                if kept.place.as_deref() == Some(place) {
                    return true;
                }
                let Some(held) = kept.thing.held.as_deref() else { return false };
                if let Some(person) = found(&self.people, held) {
                    return person.place.as_deref() == Some(place) || named(held);
                }
                name = held;
            }
            false
        };
        let mut source = Source { room, ..Source::default() };
        for (name, kept) in self.things.iter().filter(|(name, _)| along(name) || named(name)) {
            let is = match &kept.thing.held {
                Some(held) if found(&self.people, held).is_some() => ThingIn::Put { size: kept.thing.size, round: kept.thing.round, up: 0., to: Put::HeldBy(held.clone()) },
                Some(held) if along(held) => ThingIn::Put { size: kept.thing.size, round: kept.thing.round, up: 0., to: Put::In(held.clone()) },
                _ => ThingIn::Is(Thing { held: None, ..kept.thing.clone() }),
            };
            source.things.push((name.clone(), is));
        }
        for (name, person) in &self.people {
            let here = person.place.as_deref() == Some(place);
            source.people.push((name.clone(), PersonIn::Is(Body { gone: !here, seat: false, ..person.body.clone() }, Go::default())));
        }
        for one in start {
            match one {
                Start::Person(name, go) => {
                    let is = match found(&self.people, name) {
                        _ if go.to.is_some() => PersonIn::Put(go.clone()),
                        Some(person) if person.place.as_deref() == Some(place) => PersonIn::Is(Body { seat: false, ..person.body.clone() }, go.clone()),
                        _ => return Err(format!("{name} isn't in {place} yet, so say where: at or on something.")),
                    };
                    set(&mut source.people, name, is);
                }
                Start::Thing { name, size, round, up, to } => set(&mut source.things, name, ThingIn::Put { size: *size, round: *round, up: *up, to: to.clone() }),
            }
        }
        source.steps = steps.iter().map(|step| {
            let t = step.t.min(seconds - 0.2);
            Step { t, lasts: step.lasts.min((seconds - t).max(0.5)), acts: step.acts.clone() }
        }).collect();
        let solved = solve(&source)?;
        let after = self.after(place, room, seconds, &solved)?;
        Ok(Worked { solved, after })
    }

    fn after(&self, place: &str, room: Option<[f64; 3]>, seconds: f64, solved: &Solved) -> Told<State> {
        let mut cast = Cast::default();
        cast.shot(0, 0., solved);
        let scene = Scene { rooms: vec![room_of(room)], people: cast.people, things: cast.things, shots: vec![] }.checked()?;
        let ends = scene.places(0, seconds);
        let mut after = self.clone();
        for (i, name) in cast.names.iter().enumerate() {
            let Some(held) = after.people.iter_mut().find(|(held, _)| held == name) else { continue };
            match ends.people[i] {
                Some(Stance { at, z, turn, pose, look, front, .. }) => {
                    let look = look.map(|look| match look {
                        Look::Person(who) => cast.names[who].clone(),
                        Look::Thing(what) => cast.kinds[what].clone(),
                    });
                    held.1 = Person { place: Some(place.to_owned()), body: Body { spot: at, z, pose, turn, look, front, gone: false, seat: false } };
                }
                None if held.1.place.as_deref() == Some(place) => held.1.place = None,
                None => {}
            }
        }
        for (name, was) in solved.all_things() {
            let last = solved.steps.iter().flat_map(|step| &step.2).filter_map(|done| match done {
                Done::Thing(held, thing) if *held == name => Some(thing.clone()),
                _ => None,
            }).last();
            let thing = last.unwrap_or(was);
            set(&mut after.things, &name, Kept { place: thing.held.is_none().then(|| place.to_owned()), thing });
        }
        Ok(after)
    }

    /// Who is where, as somebody would say it: a sentence for each, or for `only` one. `asked`: whom or what they were just told to look at, which is
    /// named then, and not who else stands that way.
    pub(crate) fn said(&self, only: Option<&str>, asked: Option<&str>) -> String {
        let people = self.people.iter().filter(|(name, _)| only.is_none_or(|only| name.starts_with(&format!("{only} ")) || name == only));
        people.map(|(name, person)| {
            let Some(place) = &person.place else { return format!("{name} isn't in any place yet or any more.") };
            let holds: Vec<String> = self.held_by(name).map(|held| {
                let inside: Vec<&str> = self.held_by(held).collect();
                if inside.is_empty() { held.to_owned() } else { format!("{held} with {} in it", inside.join(" and ")) }
            }).collect();
            let pose = match person.body.pose {
                Pose::Stands => "stands",
                Pose::Sits => "sits",
                Pose::Lies => "lies",
            };
            let holds = if holds.is_empty() { String::new() } else { format!(", holds {}", holds.join(" and ")) };
            format!("{name} {pose} {} in {place}, faces {}{holds}.", self.by_what(&person.body, place), asked.filter(|asked| person.body.pose != Pose::Lies && person.body.look.as_deref() == Some(*asked)).map_or_else(|| self.toward(name, person, place), str::to_owned))
        }).collect::<Vec<_>>().join(" ")
    }

    pub(crate) fn held_by(&self, who: &str) -> impl Iterator<Item = &str> {
        self.things.iter().filter(move |(_, kept)| kept.thing.held.as_deref() == Some(who)).map(|(name, _)| name.as_str())
    }

    /// The things that stand in `place`, those nobody names left out.
    pub(crate) fn standing(&self, place: &str) -> impl Iterator<Item = (&str, &Thing)> {
        self.things.iter().filter(move |(name, kept)| kept.place.as_deref() == Some(place) && kept.thing.held.is_none() && !is_seat(name)).map(|(name, kept)| (name.as_str(), &kept.thing))
    }

    /// Where a thing is now, by what's true and not by what was asked for: who has it, what it's in or on, or on the floor beside what.
    pub(crate) fn where_is(&self, name: &str) -> String {
        let Some(Kept { place, thing }) = found(&self.things, name) else { return format!("There's no {name}.") };
        if let Some(held) = &thing.held {
            if found(&self.people, held).is_some() {
                return format!("{held} holds {name}.");
            }
            let has = found(&self.things, held).and_then(|kept| kept.thing.held.as_deref()).filter(|who| found(&self.people, who).is_some());
            return format!("{name} is in {held}{}.", has.map_or_else(String::new, |who| format!(", which {who} holds")));
        }
        let place = place.as_deref().unwrap_or_default();
        let under = self.standing(place).filter(|(held, other)| *held != name && (thing.z - other.z - other.size[2]).abs() < 0.05 && distance(thing.at, other) < 0.02).map(|held| held.0).last();
        match (under, thing.wall) {
            (Some(under), _) => format!("{name} is on {under} in {place}."),
            (None, Some(wall)) => format!("{name} is at the {} wall in {place}.", match wall {
                Side::Back => "back",
                Side::Front => "front",
                Side::Left => "left",
                Side::Right => "right",
            }),
            (None, None) => format!("{name} is on the floor{} in {place}.", self.beside(thing.at, place, Some(name))),
        }
    }

    /// Whom or what a spot on the floor is beside: the nearest, within a metre.
    fn beside(&self, at: Spot, place: &str, but: Option<&str>) -> String {
        let people = self.people.iter().filter(|(_, person)| person.place.as_deref() == Some(place)).map(|(name, person)| (name.as_str(), near(at, person.body.spot) - 0.2));
        let things = self.standing(place).filter(|(_, thing)| thing.z < 0.6 && thing.size[2] > 0.25).map(|(name, thing)| (name, distance(at, thing)));
        let nearest = things.chain(people).filter(|(name, far)| Some(*name) != but && *far < 1.).reduce(|a, b| if b.1 < a.1 - 0.02 { b } else { a });
        nearest.map_or_else(String::new, |(name, _)| format!(" beside {name}"))
    }

    fn by_what(&self, body: &Body, place: &str) -> String {
        let mut best: Option<(&str, f64, &Thing)> = None;
        for (name, thing) in self.standing(place) {
            let far = distance(body.spot, thing);
            if far < 1. && thing.z < 0.6 && best.is_none_or(|(_, least, _)| far < least - 0.02) {
                best = Some((name, far, thing));
            }
        }
        match best {
            Some((name, far, thing)) if far < 0.02 && body.z >= thing.size[2] * 0.4 => format!("on {name}"),
            // Who is told to lie on the bed and lies beside it, is to be seen in the answer.
            _ if body.pose != Pose::Stands && body.z < 0.1 => format!("on the floor{}", best.map_or_else(String::new, |(name, ..)| format!(" beside {name}"))),
            None => "in the open".to_owned(),
            Some((name, ..)) => format!("at {name}"),
        }
    }

    fn toward(&self, name: &str, person: &Person, place: &str) -> String {
        let body = &person.body;
        let (s, c) = body.turn.to_radians().sin_cos();
        let people = self.people.iter().filter(|(held, other)| held != name && other.place.as_deref() == Some(place)).map(|(held, other)| (held.as_str(), other.body.spot, 0.03));
        let things = self.standing(place).map(|(held, thing)| (held, thing.at, if thing.size[0] < 0.6 { 0.001 } else { 0. }));
        // Turned as far as a bench allows, they mean who's further on that side.
        let side = |turn: f64| (turn + 180.).rem_euclid(360.) - 180.;
        let bent = body.front.filter(|_| body.pose == Pose::Sits).map(|front| (front, side(body.turn - front))).filter(|(_, by)| by.abs() > 34.);
        let mut best: Option<(&str, f64)> = None;
        for (held, at, more) in people.chain(things) {
            let (d, far) = ([at[0] - body.spot[0], at[1] - body.spot[1]], near(at, body.spot));
            if far < 0.1 {
                continue;
            }
            if bent.is_some_and(|(front, by)| !(34. ..=115.).contains(&(side(d[0].atan2(-d[1]).to_degrees() - front) * by.signum()))) {
                continue;
            }
            let straight = (d[0] * s - d[1] * c) / far;
            let worth = straight - far * 0.004 + more;
            if straight > if bent.is_some() { 0.15 } else { 0.9 } && best.is_none_or(|(_, most)| worth > most) {
                best = Some((held, worth));
            }
        }
        best.map_or_else(|| ["us", "the right", "the back", "the left"][(body.turn.rem_euclid(360.) / 90.).round() as usize % 4].to_owned(), |(held, _)| held.to_owned())
    }
}

/// From somebody's spot to the edge of a thing.
pub(crate) fn distance(at: Spot, thing: &Thing) -> f64 {
    let half = thing.halves();
    let beyond = |i: usize| ((at[i] - thing.at[i]).abs() - half[i]).max(0.);
    beyond(0).hypot(beyond(1))
}

pub(crate) fn room_of(room: Option<[f64; 3]>) -> Room {
    let [width, depth, height] = room.unwrap_or([30., 30., 0.]);
    Room { width, depth, height }
}

impl Solved {
    /// Its things and the seats it gave.
    fn all_things(&self) -> Vec<(String, Thing)> {
        let seats = self.seats.iter().map(|(who, at, high)| (seat_of(who), Thing { size: [0.42, 0.42, *high], round: false, at: *at, z: 0., turn: 0., wall: None, held: None }));
        let mut all = self.things.clone();
        seats.for_each(|(name, seat)| set(&mut all, &name, seat));
        all
    }
}

/// Everybody and everything of a film as the drawing takes them, shot after shot on one clock.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cast {
    /// The people's names and the things', in the order of their numbers.
    pub names: Vec<String>,
    pub people: Vec<scene::Person>,
    pub kinds: Vec<String>,
    pub things: Vec<scene::Thing>,
    /// The places' names, and their rooms.
    pub places: Vec<String>,
    pub rooms: Vec<Room>,
}

impl Cast {
    /// Each figure in the main colour of that person's own clothes, the head a shade lighter: a video model takes the figure's colour for the clothes'.
    /// Who has none gets one that's unlike the others'.
    pub fn dressed(mut self, own: impl Fn(&str) -> Option<Rgb>) -> Self {
        const OTHERS: [Rgb; 6] = [[201, 112, 74], [74, 124, 158], [108, 138, 76], [146, 104, 160], [196, 160, 62], [90, 90, 96]];
        let apart = |a: Rgb, b: Rgb| (0..3).map(|i| f64::from(a[i].abs_diff(b[i])).powi(2)).sum::<f64>();
        let mut worn: Vec<Rgb> = self.names.iter().filter_map(|name| own(name)).collect();
        for (name, person) in self.names.iter().zip(&mut self.people) {
            person.colour = own(name).unwrap_or_else(|| {
                let far = |colour: &Rgb| worn.iter().map(|held| apart(*colour, *held)).fold(f64::MAX, f64::min);
                let free = OTHERS.into_iter().reduce(|a, b| if far(&b) > far(&a) { b } else { a }).expect("six of them");
                worn.push(free);
                free
            });
            person.head = person.colour.map(|v| v + (255 - v) / 3);
        }
        self
    }

    /// The shots of a film one after the other.
    pub fn of(shots: &[Shot]) -> Self {
        let (mut cast, mut from) = (Self::default(), 0.);
        for shot in shots {
            let room = cast.places.iter().position(|held| *held == shot.place).unwrap_or_else(|| {
                cast.places.push(shot.place.clone());
                cast.rooms.push(room_of(shot.room));
                cast.places.len() - 1
            });
            cast.shot(room, from, &shot.worked.solved);
            from += f64::from(shot.seconds);
        }
        cast
    }

    fn person(&mut self, name: &str) -> usize {
        self.names.iter().position(|held| held == name).unwrap_or_else(|| {
            self.names.push(name.to_owned());
            self.people.push(scene::Person { name: name.to_owned(), height: 1.72, colour: [0; 3], head: [0; 3], steps: vec![] });
            self.names.len() - 1
        })
    }

    fn thing(&mut self, name: &str, thing: &Thing) -> usize {
        self.kinds.iter().position(|held| held == name).unwrap_or_else(|| {
            self.kinds.push(name.to_owned());
            let shape = if thing.round { Shape::Round } else { Shape::Box };
            let name = if is_seat(name) { String::new() } else { name.to_owned() };
            self.things.push(scene::Thing { name, shape, size: thing.size, colour: [176, 171, 162], wall: thing.wall, steps: vec![] });
            self.kinds.len() - 1
        })
    }

    /// What happens in a shot in `room` that begins at second `from`.
    pub(crate) fn shot(&mut self, room: usize, from: f64, solved: &Solved) {
        let all = solved.all_things();
        for (name, _) in &solved.people {
            self.person(name);
        }
        for (name, thing) in &all {
            self.thing(name, thing);
        }
        for (name, body) in solved.people.iter().filter(|(_, body)| !body.gone) {
            let to = Some(self.stance(room, body));
            let who = self.person(name);
            self.people[who].steps.push(scene::Step { t: from, takes: 0., by: vec![], to });
        }
        for (name, thing) in &all {
            let rests = self.rests(room, thing);
            let what = self.thing(name, thing);
            self.things[what].steps.push((from, rests));
        }
        for (t, lasts, done) in &solved.steps {
            for one in done {
                match one {
                    Done::Gone(name) => {
                        let who = self.person(name);
                        self.people[who].steps.push(scene::Step { t: from + t, takes: 0., by: vec![], to: None });
                    }
                    Done::Thing(name, thing) => {
                        let rests = self.rests(room, thing);
                        let what = self.thing(name, thing);
                        self.things[what].steps.push((from + t + lasts / 2., rests));
                    }
                    Done::Person { name, from: start, via, body, .. } => {
                        let to = Some(self.stance(room, body));
                        let who = self.person(name);
                        let by = start.iter().chain(via).copied().collect();
                        self.people[who].steps.push(scene::Step { t: from + t, takes: *lasts, by, to });
                    }
                }
            }
        }
    }

    fn stance(&self, room: usize, body: &Body) -> Stance {
        let look = body.look.as_ref().and_then(|look| {
            let person = self.names.iter().position(|held| held == look).map(Look::Person);
            person.or_else(|| self.kinds.iter().position(|held| held == look).map(Look::Thing))
        });
        Stance { room, at: body.spot, z: body.z, turn: body.turn, pose: body.pose, look, front: body.front }
    }

    fn rests(&self, room: usize, thing: &Thing) -> Rests {
        match &thing.held {
            None => Rests::At { room, at: thing.at, z: thing.z, turn: thing.turn },
            // In a bag it's out of sight.
            Some(held) => self.names.iter().position(|name| name == held).map_or(Rests::Gone, Rests::HeldBy),
        }
    }
}

