//! One place for the length of one shot: where everybody and everything stands as it begins, and where each step takes them.
use scene::{Pose, Side};

pub type Spot = [f64; 2];
/// What keeps a sentence of its own for whoever told it.
pub type Told<T> = Result<T, String>;

/// How near somebody stands to what they stand at, and how wide they are.
const BODY: f64 = 0.22;
/// A seat this long is for two.
pub(crate) const WIDE: f64 = 1.2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    Front,
    Behind,
    Left,
    Right,
}

impl Dir {
    const ALL: [Self; 4] = [Self::Front, Self::Behind, Self::Left, Self::Right];

    fn way(self) -> Spot {
        match self {
            Self::Front => [0., -1.],
            Self::Behind => [0., 1.],
            Self::Left => [-1., 0.],
            Self::Right => [1., 0.],
        }
    }

    /// The side of a thing at this wall that's towards the room.
    fn of_wall(wall: Side) -> Self {
        match wall {
            Side::Back => Self::Front,
            Side::Front => Self::Behind,
            Side::Left => Self::Right,
            Side::Right => Self::Left,
        }
    }
}

/// Where somebody looks.
#[derive(Clone, Debug, PartialEq)]
pub enum Gaze {
    Us,
    Left,
    Right,
    Away,
    /// At these, or between them.
    At(Vec<String>),
}

impl Gaze {
    fn turn(&self) -> Option<f64> {
        match self {
            Self::Us => Some(0.),
            Self::Right => Some(90.),
            Self::Away => Some(180.),
            Self::Left => Some(270.),
            Self::At(_) => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Thing {
    pub size: [f64; 3],
    pub round: bool,
    pub at: Spot,
    pub z: f64,
    pub turn: f64,
    pub wall: Option<Side>,
    /// By a person, or in a thing.
    pub held: Option<String>,
}

impl Thing {
    /// Half its width or depth, by the way it's turned.
    pub(crate) fn half(&self, across: bool) -> f64 {
        let sideways = self.turn.to_radians().sin().abs() > 0.7;
        self.size[usize::from(across == sideways)] / 2.
    }

    pub(crate) fn halves(&self) -> Spot {
        [self.half(true), self.half(false)]
    }

    fn half_to(&self, way: Spot) -> f64 {
        self.half(way[0].abs() > 0.5)
    }

    fn top(&self) -> f64 {
        self.z + self.size[2]
    }

    fn covers(&self, at: Spot, more: f64) -> bool {
        let half = self.halves();
        (0..2).all(|i| (at[i] - self.at[i]).abs() < half[i] + more)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    pub spot: Spot,
    pub z: f64,
    pub pose: Pose,
    pub turn: f64,
    /// Whom or what their eyes follow.
    pub look: Option<String>,
    /// On a wide seat: where its front is, in degrees. They turn only so far from it.
    pub front: Option<f64>,
    pub gone: bool,
    /// They need a seat where none stands.
    pub seat: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Put {
    Wall { side: Side, along: f64 },
    In(String),
    HeldBy(String),
    /// On something, at the free place nearest to `near`.
    On { of: String, near: Option<String> },
    Beside { of: String, side: Option<Dir>, gap: Option<f64> },
    At(Spot),
}

#[derive(Clone, Debug, PartialEq)]
pub enum To {
    /// `end`: of a wide seat, the left or the right one.
    On { of: String, end: Option<Dir> },
    Beside { of: String, side: Option<Dir> },
    At(Spot),
    Outside,
}

/// What a step does with somebody. What it doesn't say stays.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Go {
    pub to: Option<To>,
    pub pose: Option<Pose>,
    pub faces: Option<Gaze>,
    /// What they come in by.
    pub from: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ThingIn {
    Is(Thing),
    Put { size: [f64; 3], round: bool, up: f64, to: Put },
}

#[derive(Clone, Debug, PartialEq)]
pub enum PersonIn {
    /// As the shot before left them, but for what `Go` says.
    Is(Body, Go),
    Put(Go),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Act {
    Person(String, Go),
    Thing(String, Put),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub t: f64,
    pub lasts: f64,
    pub acts: Vec<Act>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Source {
    /// None: outdoors.
    pub room: Option<[f64; 3]>,
    pub things: Vec<(String, ThingIn)>,
    pub people: Vec<(String, PersonIn)>,
    pub steps: Vec<Step>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Done {
    /// `from`: they come in there. `via`: points their way goes round things by.
    Person { name: String, from: Option<Spot>, via: Vec<Spot>, walks: bool, body: Body },
    Gone(String),
    Thing(String, Thing),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Solved {
    pub things: Vec<(String, Thing)>,
    pub people: Vec<(String, Body)>,
    /// A seat for whoever sits where none stands: whose, where, and how high.
    pub seats: Vec<(String, Spot, f64)>,
    pub steps: Vec<(f64, f64, Vec<Done>)>,
}

/// The seat that `name` got where none stood. It's no thing that anybody names.
pub(crate) fn seat_of(name: &str) -> String {
    format!("seat_of_{name}")
}

pub(crate) fn is_seat(thing: &str) -> bool {
    thing.starts_with("seat_of_")
}

pub(crate) fn near(a: Spot, b: Spot) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn angle(from: Spot, to: Spot) -> f64 {
    (to[0] - from[0]).atan2(from[1] - to[1]).to_degrees().rem_euclid(360.)
}

pub(crate) fn found<'a, T>(list: &'a [(String, T)], name: &str) -> Option<&'a T> {
    list.iter().find(|(held, _)| held == name).map(|(_, value)| value)
}

pub(crate) fn set<T>(list: &mut Vec<(String, T)>, name: &str, value: T) {
    match list.iter_mut().find(|(held, _)| held == name) {
        Some(held) => held.1 = value,
        None => list.push((name.to_owned(), value)),
    }
}

struct Solver<'a> {
    source: &'a Source,
    things: Vec<(String, Thing)>,
    people: Vec<(String, Body)>,
    /// What's being worked out: who stands by what stands by them goes round in a circle.
    busy: Vec<String>,
}

pub fn solve(source: &Source) -> Told<Solved> {
    let mut solver = Solver { source, things: vec![], people: vec![], busy: vec![] };
    for (name, _) in &source.things {
        solver.thing(name)?;
    }
    for (name, _) in &source.people {
        solver.person(name)?;
    }
    // Everybody has a place now, so that each looks where the others really are.
    for (name, person) in &source.people {
        let (pose, go) = match person {
            PersonIn::Is(_, go) if go.faces.is_none() => continue,
            PersonIn::Is(body, go) => (body.pose, go),
            PersonIn::Put(go) => (found(&solver.people, name).expect("just put").pose, go),
        };
        let body = found(&solver.people, name).expect("just put").clone();
        let turn = solver.turn_of(name, go, &Body { pose, ..body.clone() })?;
        set(&mut solver.people, name, Body { turn, ..body });
    }
    let mut out = Solved { things: solver.things.clone(), people: solver.people.clone(), ..Solved::default() };
    for (name, body) in solver.people.iter().filter(|(_, body)| body.seat) {
        out.seats.push((name.clone(), body.spot, body.z));
    }
    for step in &source.steps {
        let mut done = vec![];
        for act in &step.acts {
            if let Act::Thing(name, put) = act {
                done.push(Done::Thing(name.clone(), solver.moved(name, put)?));
            }
        }
        for act in &step.acts {
            if let Act::Person(name, go) = act {
                done.push(solver.stepped(name, go, &mut out.seats)?);
            }
        }
        out.steps.push((step.t, step.lasts, done));
    }
    Ok(out)
}

impl Solver<'_> {
    fn is_person(&self, name: &str) -> bool {
        self.source.people.iter().any(|(held, _)| held == name)
    }

    fn known(&self, name: &str, who: &str) -> Told<()> {
        if self.is_person(name) || self.source.things.iter().any(|(held, _)| held == name) {
            return Ok(());
        }
        Err(format!("{who} names {name}, but there's no thing and nobody of that name."))
    }

    fn thing(&mut self, name: &str) -> Told<Thing> {
        if let Some(thing) = found(&self.things, name) {
            return Ok(thing.clone());
        }
        let thing = match found(&self.source.things, name).ok_or_else(|| format!("There's no thing called {name}."))? {
            ThingIn::Is(thing) => thing.clone(),
            ThingIn::Put { size, round, up, to } => {
                if self.busy.iter().any(|held| held == name) {
                    return Err(format!("{name} depends on itself."));
                }
                self.busy.push(name.to_owned());
                let thing = self.put(name, *size, *round, *up, to);
                self.busy.retain(|held| held != name);
                thing?
            }
        };
        self.things.push((name.to_owned(), thing.clone()));
        Ok(thing)
    }

    fn put(&mut self, name: &str, size: [f64; 3], round: bool, up: f64, to: &Put) -> Told<Thing> {
        let mut thing = Thing { size, round, at: [0.; 2], z: up, turn: 0., wall: None, held: None };
        match to {
            Put::Wall { side, along } => {
                let room = self.source.room.unwrap_or([9., 7., 0.]);
                let out = |long: f64| long / 2. - size[1] / 2.;
                thing.wall = Some(*side);
                thing.at = match side {
                    Side::Left => [-out(room[0]), *along],
                    Side::Right => [out(room[0]), *along],
                    Side::Back => [*along, out(room[1])],
                    Side::Front => [*along, -out(room[1])],
                };
                if matches!(side, Side::Left | Side::Right) {
                    thing.turn = 90.;
                }
            }
            Put::In(of) => {
                self.known(of, name)?;
                thing.held = Some(of.clone());
            }
            Put::HeldBy(who) => {
                if !self.is_person(who) {
                    return Err(format!("{name} is held by {who}, but nobody of that name is here."));
                }
                thing.held = Some(who.clone());
            }
            Put::On { of, near } => {
                self.known(of, name)?;
                let under = self.thing(of)?;
                let off = self.free_on(name, &under, size, near.as_deref())?.unwrap_or([0.; 2]);
                thing.at = [under.at[0] + off[0], under.at[1] + off[1]];
                thing.z = under.top();
            }
            Put::Beside { of, side, gap } => {
                self.known(of, name)?;
                let wall = if self.is_person(of) { None } else { self.thing(of)?.wall };
                let side = match (wall, side) {
                    (Some(wall), None | Some(Dir::Front | Dir::Behind)) => Dir::of_wall(wall),
                    (_, side) => side.unwrap_or(Dir::Front),
                };
                let half = |way| thing.half_to(way);
                thing.at = self.beside(of, side, gap.unwrap_or(0.05), half)?;
            }
            Put::At(at) => thing.at = *at,
        }
        // On the floor beside somebody on a bench is before the bench, and not in it.
        if let Put::Beside { of, .. } = to && self.is_person(of) && size[0] < 0.8 && thing.z < 0.05 && let Some(front) = self.person(of)?.front {
            let (s, c) = front.to_radians().sin_cos();
            let (way, i) = ([s, -c], usize::from(s.abs() <= 0.5));
            let under = self.standing_by(name).into_iter().find(|there| {
                let half = there.halves();
                there.held.is_none() && there.z < 0.1 && there.size[2] > 0.3 && there.size[2] <= 0.55 && (0..2).all(|i| (thing.at[i] - there.at[i]).abs() < half[i] + size[i] / 2.)
            });
            if let Some(there) = under {
                thing.at[i] = there.at[i] + way[i].signum() * (there.halves()[i] + thing.halves()[i] + 0.05);
            }
        }
        // What's laid down by a table lies on it, not on the floor below its edge.
        let by_place = matches!(to, Put::Beside { .. } | Put::At(_));
        if by_place && size[2] < 0.6 && size[0] < 0.8 && thing.z < 0.05 {
            let table = |under: &Thing| under.held.is_none() && under.z < 0.1 && under.size[2] > 0.55 && under.size[2] < 1.25 && size[0] < under.size[0] && under.covers(thing.at, 0.12);
            if let Some(there) = self.standing_by(name).into_iter().find(table) {
                let half = there.halves();
                thing.z = there.size[2];
                thing.at = std::array::from_fn(|i| thing.at[i].min(there.at[i] + half[i] - 0.15).max(there.at[i] - half[i] + 0.15));
            }
        }
        Ok(thing)
    }

    /// The things but `name` whose place is known already.
    fn standing_by(&self, name: &str) -> Vec<Thing> {
        self.source.things.iter().filter(|(held, _)| held != name && !self.busy.contains(held)).filter_map(|(held, given)| match (found(&self.things, held), given) {
            (Some(there), _) | (None, ThingIn::Is(there)) => Some(there.clone()),
            _ => None,
        }).collect()
    }

    /// A free place on something, from its middle: not in what stands there already, nor in somebody's lap.
    fn free_on(&mut self, name: &str, under: &Thing, size: [f64; 3], near_to: Option<&str>) -> Told<Option<Spot>> {
        let half = under.halves();
        let (x, y) = ((half[0] - size[0] / 2. - 0.03).max(0.), (half[1] - size[1] / 2. - 0.03).max(0.));
        let to = match near_to.filter(|who| self.is_person(who)) {
            Some(who) => Some(self.person(who)?.spot),
            None => None,
        };
        let top = under.top();
        let others: Vec<Thing> = self.source.things.iter().filter(|(held, _)| held != name && !is_seat(held) && !self.busy.contains(held)).filter_map(|(held, given)| match (found(&self.things, held), given) {
            (Some(there), _) => Some(there.clone()),
            (None, ThingIn::Is(there)) => Some(there.clone()),
            _ => None,
        }).filter(|there| there.held.is_none() && (there.z - top).abs() < 0.1).collect();
        let mut best: Option<(f64, Spot)> = None;
        for i in [0., -0.5, 0.5, -1., 1.] {
            for j in [0., -0.5, 0.5, -1., 1.] {
                let at = [under.at[0] + i * x, under.at[1] + j * y];
                let hit = others.iter().any(|there| {
                    let half = there.halves();
                    (at[0] - there.at[0]).abs() < half[0] + size[0] / 2. + 0.02 && (at[1] - there.at[1]).abs() < half[1] + size[1] / 2. + 0.02
                });
                let lap = self.people.iter().any(|(_, body)| !body.gone && body.pose != Pose::Stands && (body.z - top).abs() < 0.2 && near(body.spot, at) < 0.3 + size[0] / 2.);
                let far = to.map_or(i.abs() + j.abs(), |to| near(at, to));
                if !hit && !lap && best.is_none_or(|(least, _)| far < least) {
                    best = Some((far, [i * x, j * y]));
                }
            }
        }
        Ok(best.map(|(_, off)| off))
    }

    /// The place next to something. In front of and behind a person goes by where they look, all else by how we see it.
    fn beside(&mut self, of: &str, side: Dir, gap: f64, half: impl Fn(Spot) -> f64) -> Told<Spot> {
        let mut way = side.way();
        let (middle, edge) = if self.is_person(of) {
            let body = self.person(of)?;
            if matches!(side, Dir::Front | Dir::Behind) {
                let (s, c) = body.turn.to_radians().sin_cos();
                let k = if side == Dir::Front { 1. } else { -1. };
                way = [s * k, -c * k];
            }
            (body.spot, 0.2)
        } else {
            let thing = self.thing(of)?;
            (thing.at, thing.half_to(way))
        };
        let far = edge + gap + half(way);
        Ok([middle[0] + way[0] * far, middle[1] + way[1] * far])
    }

    fn spot_of(&mut self, name: &str) -> Told<Spot> {
        if self.is_person(name) { Ok(self.person(name)?.spot) } else { Ok(self.thing(name)?.at) }
    }

    fn middle_of(&mut self, names: &[String]) -> Told<Option<Spot>> {
        let spots = names.iter().map(|name| self.spot_of(name)).collect::<Told<Vec<_>>>()?;
        let n = spots.len() as f64;
        Ok((!spots.is_empty()).then(|| [0, 1].map(|i| spots.iter().map(|spot| spot[i]).sum::<f64>() / n)))
    }

    /// On which side of a thing somebody is who doesn't say so: with it between them and whom they look at.
    fn side_of(&mut self, of: &str, side: Option<Dir>, faces: Option<&Gaze>) -> Told<Dir> {
        let thing = self.thing(of)?;
        if let Some(wall) = thing.wall.filter(|_| !matches!(side, Some(Dir::Left | Dir::Right))) {
            return Ok(Dir::of_wall(wall));
        }
        if let Some(side) = side {
            return Ok(side);
        }
        let to = match faces {
            Some(gaze) if gaze.turn().is_some() => {
                let (s, c) = gaze.turn().expect("just looked").to_radians().sin_cos();
                [-s, c]
            }
            Some(Gaze::At(names)) if names.first().is_some_and(|name| name != of) => {
                let to = self.middle_of(names)?.expect("one at least");
                [thing.at[0] - to[0], thing.at[1] - to[1]]
            }
            _ if near(thing.at, [0.; 2]) > 1. => thing.at.map(|v| -v),
            _ => [0., -1.],
        };
        let inside = |dir: &Dir| self.source.room.is_none_or(|room| {
            let (way, half) = (dir.way(), thing.half_to(dir.way()) + 0.4);
            (0..2).all(|i| (thing.at[i] + way[i] * half).abs() < room[i] / 2.)
        });
        let free: Vec<Dir> = Dir::ALL.into_iter().filter(inside).collect();
        let along = |dir: &Dir| dir.way()[0] * to[0] + dir.way()[1] * to[1];
        // Of equal ones the first stands.
        let best = |list: &[Dir]| list.iter().copied().reduce(|a, b| if along(&b) > along(&a) { b } else { a });
        Ok(best(&free).or_else(|| best(&Dir::ALL)).expect("four sides"))
    }

    fn taken(&self, at: Spot, who: &str) -> bool {
        self.people.iter().any(|(name, body)| name != who && !body.gone && near(body.spot, at) < 0.5)
            || self.things.iter().any(|(name, thing)| !is_seat(name) && thing.held.is_none() && thing.z < 1. && thing.size[2] > 0.25 && thing.covers(at, 0.08))
            || self.source.room.is_some_and(|room| (0..2).any(|i| at[i].abs() > room[i] / 2. - 0.2))
    }

    /// `at`, or the nearest place to it that's free.
    fn free(&self, at: Spot, who: &str, sides: Vec<Spot>) -> Spot {
        const ROUND: [Spot; 12] = [[0.65, 0.], [-0.65, 0.], [0., -0.65], [0., 0.65], [1.3, 0.], [-1.3, 0.], [0., -1.3], [0., 1.3], [0.65, -0.65], [-0.65, -0.65], [0.65, 0.65], [-0.65, 0.65]];
        let around = ROUND.map(|off| [at[0] + off[0], at[1] + off[1]]);
        [at].into_iter().chain(sides).chain(around).find(|at| !self.taken(*at, who)).unwrap_or(at)
    }
}

/// Where somebody is put, before it's known where they look.
struct Placed {
    spot: Spot,
    z: f64,
    pose: Pose,
    seat: bool,
    front: Option<f64>,
}

impl Solver<'_> {
    fn person(&mut self, name: &str) -> Told<Body> {
        if let Some(body) = found(&self.people, name) {
            return Ok(body.clone());
        }
        let rough = Body { spot: [0.; 2], z: 0., pose: Pose::Stands, turn: 0., look: None, front: None, gone: false, seat: false };
        if self.busy.iter().any(|held| held == name) {
            return Ok(rough);
        }
        let given = found(&self.source.people, name).ok_or_else(|| format!("There's nobody called {name}."))?.clone();
        self.busy.push(name.to_owned());
        let body = match given {
            PersonIn::Is(body, go) => {
                let pose = go.pose.unwrap_or(body.pose);
                let (z, front) = if go.pose == Some(Pose::Stands) { (0., None) } else { (body.z, body.front) };
                let look = if go.faces.is_some() { self.look_of(name, &go) } else { body.look.clone() };
                self.faced(name, &go, Body { pose, z, look, front, ..body }, go.faces.is_some())
            }
            PersonIn::Put(go) => {
                let gone = go.to == Some(To::Outside);
                let mates: Vec<String> = self.source.people.iter().map(|(held, _)| held.clone()).collect();
                let look = self.look_of(name, &go);
                self.placed(name, &go, &mates).and_then(|placed| {
                    let Placed { spot, z, pose, seat, front } = placed;
                    self.faced(name, &go, Body { spot, z, pose, turn: 0., look, front, gone, seat }, true)
                })
            }
        };
        self.busy.retain(|held| held != name);
        body
    }

    /// Kept before it's asked where they look, as that may be at somebody who stands by them.
    fn faced(&mut self, name: &str, go: &Go, body: Body, turns: bool) -> Told<Body> {
        set(&mut self.people, name, body.clone());
        let turn = if turns { self.turn_of(name, go, &body)? } else { body.turn };
        let body = Body { turn, ..body };
        set(&mut self.people, name, body.clone());
        Ok(body)
    }

    fn turn_of(&mut self, name: &str, go: &Go, body: &Body) -> Told<f64> {
        if body.gone {
            return Ok(body.turn);
        }
        if body.pose == Pose::Lies {
            return Ok(0.);
        }
        let names = match (&go.faces, &go.to) {
            (Some(Gaze::At(names)), _) => names.clone(),
            (Some(gaze), _) => return Ok(gaze.turn().expect("no names")),
            (None, Some(To::Beside { of, .. })) => vec![of.clone()],
            (None, _) => return Ok(0.),
        };
        names.iter().try_for_each(|held| self.known(held, name))?;
        let others: Vec<String> = names.into_iter().filter(|held| held != name).collect();
        let to = self.middle_of(&others)?.filter(|to| near(*to, body.spot) > 0.05);
        Ok(to.map_or(0., |to| angle(body.spot, to)))
    }

    /// The one their eyes go on following.
    fn look_of(&self, name: &str, go: &Go) -> Option<String> {
        let one = match (&go.faces, &go.to) {
            (Some(Gaze::At(names)), _) if names.len() == 1 => &names[0],
            (None, Some(To::Beside { of, .. })) => of,
            _ => return None,
        };
        (one != name && self.known(one, name).is_ok()).then(|| one.clone())
    }

    /// Who sits by something or in a room gets a seat, outdoors it's the ground.
    fn low(&self, pose: Pose, by: Option<&Thing>) -> (f64, bool) {
        let high = by.map(|by| by.size[2]);
        if pose != Pose::Sits || !(high.is_some_and(|high| high > 0.4) || self.source.room.is_some()) {
            return (0., false);
        }
        (if high.is_some_and(|high| high > 0.95) { 0.7 } else { 0.45 }, true)
    }

    /// Where the front of a wide seat is for who sits down on it at `at`: away from its wall, as somebody there sits already, or towards whom they face
    /// or a table.
    fn front_of(&mut self, name: &str, under: &Thing, go: &Go, at: Spot) -> Told<f64> {
        let sideways = under.turn.to_radians().sin().abs() > 0.7;
        let (i, two) = if sideways { (0, [90., 270.]) } else { (1, [0., 180.]) };
        if let Some(wall) = under.wall {
            return Ok(match wall {
                Side::Back => 0.,
                Side::Front => 180.,
                Side::Left => 90.,
                Side::Right => 270.,
            });
        }
        if let Some(turn) = go.faces.as_ref().and_then(Gaze::turn).filter(|turn| two.contains(turn)) {
            return Ok(turn);
        }
        let half = under.halves();
        let on = |body: &Body| !body.gone && body.pose == Pose::Sits && (0..2).all(|i| (body.spot[i] - under.at[i]).abs() <= half[i]);
        if let Some(front) = self.people.iter().filter(|(held, body)| held != name && on(body)).find_map(|(_, body)| body.front) {
            return Ok(front);
        }
        let to = match &go.faces {
            Some(Gaze::At(names)) if names.first().is_some_and(|held| self.known(held, name).is_ok()) => self.middle_of(&names[..1])?,
            _ => None,
        };
        let table = |thing: &Thing| thing.held.is_none() && thing.z < 0.1 && thing.size[2] > 0.55 && thing.size[2] < 1.2 && near(thing.at, under.at) < 1.6;
        let to = to.filter(|to| (to[i] - at[i]).abs() > 0.35).or_else(|| self.things.iter().map(|held| &held.1).find(|thing| table(thing)).map(|thing| thing.at));
        let Some(to) = to else { return Ok(two[0]) };
        // Up the plan is away: 180.
        Ok(match (sideways, to[i] > at[i]) {
            (true, true) => 90.,
            (true, false) => 270.,
            (false, true) => 180.,
            (false, false) => 0.,
        })
    }

    fn placed(&mut self, name: &str, go: &Go, mates: &[String]) -> Told<Placed> {
        let mut to = go.to.clone().unwrap_or(To::At([0.; 2]));
        let mut pose = go.pose.unwrap_or(Pose::Stands);
        if let To::On { of, end } = &to {
            self.known(of, name)?;
            if self.is_person(of) {
                return Err(format!("{name} is on {of}, but that's a person."));
            }
            let under = self.thing(of)?;
            let high = under.size[2];
            if go.pose.is_none() && high < 1.1 && high > 0.3 {
                pose = Pose::Sits;
            }
            if pose == Pose::Sits && high > 1.1 {
                to = To::Beside { of: of.clone(), side: None };
            } else {
                // On a wide seat they sit at an end, so that there's room for another; else in its middle, or beside who's there already.
                let sits = pose == Pose::Sits;
                let side = (under.size[0] / 2. - if sits { 0.17 } else { 0.25 } - 0.05).max(0.);
                let sideways = under.turn.to_radians().sin().abs() > 0.7;
                let there = |x: f64| if sideways { [under.at[0], under.at[1] + x] } else { [under.at[0] + x, under.at[1]] };
                let places = match end {
                    _ if !sits || under.size[0].max(under.size[1]) < WIDE => [0., -side, side],
                    Some(Dir::Right) => [side, -side, 0.],
                    _ => [-side, side, 0.],
                };
                let empty = |x: &f64| !self.people.iter().any(|(held, body)| held != name && !body.gone && near(body.spot, there(*x)) < 0.5);
                let x = places.into_iter().find(empty).unwrap_or(0.);
                let stool = under.size[0] <= 0.55 && under.size[1] <= 0.55 && high <= 0.8;
                let z = if pose == Pose::Sits && high > 0.6 && !stool { under.z + 0.45 } else { under.top() };
                // A bed is as wide as it's long: it has no front.
                let [w, d, _] = under.size;
                let front = if sits && w.max(d) >= WIDE && !(w > WIDE && d > WIDE) { Some(self.front_of(name, &under, go, there(x))?) } else { None };
                return Ok(Placed { spot: there(x), z, pose, seat: false, front });
            }
        }
        if let To::At(at) = to {
            let names: Vec<String> = self.source.things.iter().map(|(held, _)| held.clone()).collect();
            let mut hit = None;
            for held in names {
                let thing = self.thing(&held)?;
                if thing.held.is_none() && thing.z < 1. && thing.size[2] > 0.25 && thing.covers(at, 0.1) {
                    hit = Some((held, thing));
                    break;
                }
            }
            match hit {
                None => {
                    let (z, seat) = self.low(pose, None);
                    return Ok(Placed { spot: self.free(at, name, vec![]), z, pose, seat, front: None });
                }
                Some((held, thing)) if pose == Pose::Sits && thing.size[2] <= 1.1 && thing.size[0] < 1. => {
                    return self.placed(name, &Go { to: Some(To::On { of: held, end: None }), ..go.clone() }, mates);
                }
                Some((held, _)) => to = To::Beside { of: held, side: None },
            }
        }
        let To::Beside { of, side } = to else {
            return Ok(Placed { spot: [0.; 2], z: 0., pose: Pose::Stands, seat: false, front: None });
        };
        self.known(&of, name)?;
        if self.is_person(&of) {
            let at = self.beside(&of, side.unwrap_or(Dir::Front), 0.5, |_| 0.2)?;
            let (z, seat) = self.low(pose, None);
            return Ok(Placed { spot: self.free(at, name, vec![]), z, pose, seat, front: None });
        }
        let thing = self.thing(&of)?;
        let on = self.side_of(&of, side, go.faces.as_ref())?;
        let gap = if pose == Pose::Sits { 0.1 } else { 0.12 };
        let at = self.beside(&of, on, gap, |_| BODY)?;
        // Those on one side of it share that side.
        let mut row = vec![];
        for mate in mates {
            let beside = match found(&self.source.people, mate) {
                _ if mate == name => true,
                Some(PersonIn::Put(Go { to: Some(To::Beside { of: theirs, side }), faces, .. })) if *theirs == of => {
                    let (side, faces) = (*side, faces.clone());
                    self.side_of(&of, side, faces.as_ref())? == on
                }
                _ => false,
            };
            if beside {
                row.push(mate);
            }
        }
        let across = if on.way()[1] != 0. { [1., 0.] } else { [0., 1.] };
        let long = (2. * thing.half_to(across)).max(row.len() as f64 * 0.65);
        let along = match row.iter().position(|mate| *mate == name) {
            Some(i) if row.len() > 1 => ((i as f64 + 0.5) / row.len() as f64 - 0.5) * long,
            _ => 0.,
        };
        let sides = match side {
            Some(_) => vec![],
            None => Dir::ALL.into_iter().map(|dir| self.beside(&of, dir, 0.12, |_| BODY)).collect::<Told<Vec<_>>>()?,
        };
        let (z, seat) = self.low(pose, Some(&thing));
        let at = [at[0] + across[0] * along, at[1] + across[1] * along];
        Ok(Placed { spot: self.free(at, name, sides), z, pose, seat, front: None })
    }

    fn moved(&mut self, name: &str, to: &Put) -> Told<Thing> {
        let was = found(&self.things, name).ok_or_else(|| format!("There's no thing called {name}."))?.clone();
        self.things.retain(|(held, _)| held != name);
        self.busy.push(name.to_owned());
        let thing = self.put(name, was.size, was.round, 0., to);
        self.busy.retain(|held| held != name);
        let thing = thing?;
        self.things.push((name.to_owned(), thing.clone()));
        Ok(thing)
    }

    fn stepped(&mut self, name: &str, go: &Go, seats: &mut Vec<(String, Spot, f64)>) -> Told<Done> {
        let was = found(&self.people, name).ok_or_else(|| format!("There's nobody called {name}."))?.clone();
        if go.to == Some(To::Outside) {
            set(&mut self.people, name, Body { gone: true, ..was });
            return Ok(Done::Gone(name.to_owned()));
        }
        let mut next = was.clone();
        next.gone = false;
        if go.to.is_some() {
            let Placed { spot, z, pose, seat, front } = self.placed(name, go, &[name.to_owned()])?;
            next = Body { spot, z, pose, seat, front, ..next };
        } else if let Some(pose) = go.pose {
            next.pose = if pose == Pose::Sits { Pose::Sits } else { Pose::Stands };
            if next.pose == Pose::Stands && was.pose == Pose::Sits {
                (next.z, next.front) = (0., None);
            }
            let by_table = |(_, thing): &(String, Thing)| thing.size[2] > 0.4 && thing.size[2] < 1.2 && near(thing.at, next.spot) < 1.4;
            if next.pose == Pose::Sits && was.pose != Pose::Sits && next.z < 0.1 && (self.source.room.is_some() || self.things.iter().any(by_table)) {
                (next.z, next.seat) = (0.45, true);
            }
        }
        set(&mut self.people, name, next.clone());
        next.turn = match (&go.faces, &go.to) {
            (Some(_), _) | (None, Some(To::Beside { .. })) => self.turn_of(name, go, &next)?,
            (None, Some(_)) if near(was.spot, next.spot) > 0.1 => angle(was.spot, next.spot),
            _ => was.turn,
        };
        next.look = self.look_of(name, go);
        set(&mut self.people, name, next.clone());

        let enters = go.to.is_some() && was.gone;
        let door = match &go.from {
            Some(from) => {
                self.known(from, name)?;
                let wall = if self.is_person(from) { None } else { self.thing(from)?.wall };
                Some(self.beside(from, wall.map_or(Dir::Front, Dir::of_wall), 0.1, |_| BODY)?)
            }
            None => None,
        };
        let has_one = seats.iter().any(|(held, ..)| held == name) || self.source.things.iter().any(|(held, _)| *held == seat_of(name));
        if next.seat && !has_one {
            seats.push((name.to_owned(), next.spot, next.z));
        }
        let edge = if next.spot[0] >= 0. { 1. } else { -1. };
        let start = match (enters, door, self.source.room) {
            (false, ..) => was.spot,
            (true, Some(door), _) => door,
            (true, None, Some(room)) => [edge * (room[0] / 2. - 0.25), next.spot[1]],
            (true, None, None) => [next.spot[0] + edge * 5., next.spot[1]],
        };
        let via = if go.to.is_some() && near(start, next.spot) > 0.6 { self.round(start, next.spot) } else { vec![] };
        Ok(Done::Person { name: name.to_owned(), from: enters.then_some(start), via, walks: go.to.is_some(), body: next })
    }

    /// The corners by which the shortest free way leads round what stands between, two at most.
    fn round(&self, a: Spot, b: Spot) -> Vec<Spot> {
        const AWAY: f64 = 0.24;
        /// Left, right, front and back edge.
        type Block = [f64; 4];
        let within = |p: Spot, q: &Block| p[0] > q[0] && p[0] < q[1] && p[1] > q[2] && p[1] < q[3];
        let blocks: Vec<Block> = (self.things.iter())
            .filter(|(_, thing)| thing.held.is_none() && thing.wall.is_none() && thing.z < 1. && thing.size[2] > 0.3)
            .map(|(_, thing)| {
                let [x, y] = thing.halves().map(|half| half + AWAY);
                [thing.at[0] - x, thing.at[0] + x, thing.at[1] - y, thing.at[1] + y]
            })
            .filter(|block| !within(a, block) && !within(b, block))
            .collect();
        let crosses = |p: Spot, r: Spot, q: &Block| {
            let (mut from, mut to) = (0_f64, 1_f64);
            for i in 0..2 {
                let (least, most, d) = (q[2 * i], q[2 * i + 1], r[i] - p[i]);
                if d.abs() < 1e-6 {
                    if p[i] <= least || p[i] >= most {
                        return false;
                    }
                    continue;
                }
                let (u, v) = ((least - p[i]) / d, (most - p[i]) / d);
                (from, to) = (from.max(u.min(v)), to.min(u.max(v)));
            }
            to - from > 0.02
        };
        let hit = |p: Spot, r: Spot| blocks.iter().any(|block| crosses(p, r, block));
        if !hit(a, b) {
            return vec![];
        }
        let in_room = |p: &Spot| self.source.room.is_none_or(|room| (0..2).all(|i| p[i].abs() <= room[i] / 2. - 0.2));
        let corners: Vec<Spot> = (blocks.iter())
            .flat_map(|q| [[q[0] - 0.06, q[2] - 0.06], [q[0] - 0.06, q[3] + 0.06], [q[1] + 0.06, q[2] - 0.06], [q[1] + 0.06, q[3] + 0.06]])
            .filter(|p| !blocks.iter().any(|block| within(*p, block)) && in_room(p))
            .collect();
        let mut best: (f64, Vec<Spot>) = (f64::MAX, vec![]);
        let mut way = |points: Vec<Spot>| {
            let whole: Vec<Spot> = [a].into_iter().chain(points.iter().copied()).chain([b]).collect();
            let long = whole.windows(2).map(|leg| near(leg[0], leg[1])).sum();
            if long < best.0 {
                best = (long, points);
            }
        };
        for &c in corners.iter().filter(|c| !hit(a, **c)) {
            if !hit(c, b) {
                way(vec![c]);
            }
            for &d in corners.iter().filter(|d| **d != c && !hit(c, **d) && !hit(**d, b)) {
                way(vec![c, d]);
            }
        }
        best.1
    }
}
