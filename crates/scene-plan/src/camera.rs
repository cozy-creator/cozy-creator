//! Where the camera of each shot stands. It's told whom and what the picture is to show, and how large. Views from all sides are fitted exactly around
//! them over the whole shot, rated by what can be counted, and the best are drawn small; the one whose pictures show most is taken.
use scene::{Camera, Checked, Glance, Pose, Rests, Scene, Side, What};

use crate::film::{Cast, room_of};
use crate::solve::{Done, is_seat};
use crate::tell::{Shot, View};

/// A small picture's points.
const SMALL: (usize, usize) = (96, 54);
/// What "The picture shows …" is read from.
const READ: (usize, usize) = (160, 90);
const LENS: f64 = 35.;
/// Half a picture's height a metre away.
const TALL: f64 = 10.125 / LENS;
/// How much of the picture what's shown may fill.
const FILLS: f64 = 0.88;
/// A take that goes on has its next view after this long.
const LEAD: f64 = 2.;

type V = [f64; 3];

/// A shot's camera at some seconds of it, in their order; it travels between them.
#[derive(Clone, Debug, PartialEq)]
pub struct Filmed {
    pub camera: Vec<(f64, Camera)>,
    pub even: bool,
    /// Whom and what the last view was to show isn't there, so there's no such view.
    pub lost: bool,
}

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn flat(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn far(camera: &Camera) -> f64 {
    (0..3).map(|i| (camera.pos[i] - camera.aim[i]).powi(2)).sum::<f64>().sqrt()
}

/// From which side a camera looks, in degrees.
fn side_of(camera: &Camera) -> f64 {
    (camera.pos[0] - camera.aim[0]).atan2(camera.aim[1] - camera.pos[1]).to_degrees().rem_euclid(360.)
}

fn between(from: f64, to: f64) -> f64 {
    (to - from + 540.).rem_euclid(360.) - 180.
}

fn apart(a: f64, b: f64) -> f64 {
    between(b, a).abs()
}

fn rounded(v: f64) -> i64 {
    (v + 0.5).floor() as i64
}

/// The camera's way from one view to the next: round what it looks at, not through it.
fn way(a: &Camera, b: &Camera, k: f64) -> Camera {
    let e = k * k * (3. - 2. * k);
    let mix = |x: f64, y: f64| x + (y - x) * e;
    let start = side_of(a);
    let turn = (start + between(start, side_of(b)) * e).to_radians();
    let out = |c: &Camera| flat([c.pos[0], c.pos[1]], [c.aim[0], c.aim[1]]);
    let (aim, out): (V, f64) = ([0, 1, 2].map(|i| mix(a.aim[i], b.aim[i])), mix(out(a), out(b)));
    Camera { pos: [aim[0] + turn.sin() * out, aim[1] - turn.cos() * out, mix(a.pos[2], b.pos[2])], aim, lens: LENS }
}

/// The nearest camera from this side that has all points in its picture.
fn fit(points: &[V], turn: f64, up: f64, least: f64) -> Camera {
    let ((s, c), (us, uc)) = (turn.to_radians().sin_cos(), up.to_radians().sin_cos());
    let back = [s * uc, -c * uc, us];
    let right = [c, s, 0.];
    let over = [-right[1] * back[2], right[0] * back[2], right[1] * back[0] - right[0] * back[1]];
    // How far away this direction needs the camera, and the middle of what's there.
    let span = |way: V, half: f64| {
        let (mut a, mut b) = (f64::MIN, f64::MIN);
        for p in points {
            let (x, z) = (dot(*p, way), dot(*p, back) * half);
            (a, b) = (a.max(x + z), b.max(z - x));
        }
        ((a + b) / 2. / half, (a - b) / 2.)
    };
    let (wide, across) = span(right, TALL * SMALL.0 as f64 / SMALL.1 as f64 * FILLS);
    let (high, along) = span(over, TALL * FILLS);
    let front = points.iter().map(|p| dot(*p, back)).fold(f64::MIN, f64::max);
    let at = |out: f64| [0, 1, 2].map(|i| right[i] * across + over[i] * along + back[i] * out);
    let mut pos = at(wide.max(high).max(front + least));
    pos[2] = pos[2].max(0.35);
    Camera { pos, aim: at(points.iter().map(|p| dot(*p, back)).sum::<f64>() / points.len() as f64), lens: LENS }
}

#[derive(Clone, Copy, PartialEq)]
enum Size {
    Close,
    Medium,
    Wide,
}

#[derive(Clone, Copy)]
struct Placed {
    at: V,
    size: V,
    wall: Option<Side>,
    held: Option<usize>,
    /// Half its width and depth, by the way it's turned.
    half: [f64; 2],
}

/// Everybody and everything at one second.
struct Moment {
    t: f64,
    people: Vec<Option<scene::Stance>>,
    things: Vec<Option<Placed>>,
}

/// Something done in the shot: who and what has to do with it.
struct Act {
    t: f64,
    takes: f64,
    people: Vec<usize>,
    things: Vec<usize>,
    /// Who has each of the things afterwards.
    holders: Vec<Option<usize>>,
    comes: Vec<usize>,
}

/// What a small picture shows, counted.
#[derive(Default)]
struct Look {
    heads: Vec<usize>,
    /// Somebody's there, and their head is outside.
    cut: Vec<usize>,
    /// Who fills more than a third of it.
    big: Vec<usize>,
    /// Each person's share of it, and how much of their body is seen below the head.
    share: Vec<f64>,
    body: Vec<f64>,
    things: Vec<usize>,
    /// Left out, with the wall that the camera stands behind.
    gone: Vec<usize>,
    /// How much of it shows nothing, in a room.
    empty: f64,
}

/// One shot by itself, its clock beginning at 0.
struct Stage {
    scene: Checked,
    names: Vec<String>,
    kinds: Vec<String>,
    room: Option<V>,
    acts: Vec<Act>,
    height: f64,
}

/// A way the camera may go: one place, or one every half second.
type Path = Vec<(f64, Camera)>;

struct Try {
    path: Path,
    /// The camera stays as the shot before left it.
    still: bool,
    worth: f64,
}

impl Stage {
    fn of(shot: &Shot) -> Option<Self> {
        let mut cast = Cast::default();
        cast.shot(0, 0., &shot.worked.solved);
        let who = |name: &String| cast.names.iter().position(|held| held == name);
        let what = |name: &String| cast.kinds.iter().position(|held| held == name);
        let acts = shot.worked.solved.steps.iter().map(|(t, takes, done)| {
            let mut act = Act { t: *t, takes: *takes, people: vec![], things: vec![], holders: vec![], comes: vec![] };
            for one in done {
                match one {
                    Done::Gone(name) => act.people.extend(who(name)),
                    Done::Person { name, from, .. } => {
                        act.people.extend(who(name));
                        act.comes.extend(from.and(who(name)));
                    }
                    Done::Thing(name, thing) => {
                        act.things.extend(what(name));
                        act.holders.push(thing.held.as_ref().and_then(who));
                    }
                }
            }
            act
        }).collect();
        let scene = Scene { rooms: vec![room_of(shot.room)], people: cast.people, things: cast.things, shots: vec![] }.checked().ok()?;
        Some(Self { height: scene.people.first().map_or(1.72, |person| person.height), scene, names: cast.names, kinds: cast.kinds, room: shot.room, acts })
    }

    fn at(&self, t: f64) -> Moment {
        let places = self.scene.places(0, t);
        let things = self.scene.things.iter().zip(places.things).map(|(thing, laid)| {
            let (at, turn) = laid?;
            let held = thing.steps.iter().rev().find(|(from, _)| *from <= t).and_then(|(_, rests)| match rests {
                Rests::HeldBy(who) => Some(*who),
                _ => None,
            });
            let sideways = turn.to_radians().sin().abs() > 0.7;
            let [w, d, _] = thing.size;
            Some(Placed { at, size: thing.size, wall: thing.wall, held, half: if sideways { [d / 2., w / 2.] } else { [w / 2., d / 2.] } })
        }).collect();
        Moment { t, people: places.people, things }
    }

    fn named(&self, name: &str) -> Option<What> {
        let same = |held: &String| held == name || held.eq_ignore_ascii_case(name);
        self.names.iter().position(same).map(What::Person).or_else(|| self.kinds.iter().position(same).map(What::Thing))
    }

    fn is_here(moment: &Moment, what: What) -> bool {
        match what {
            What::Person(i) => moment.people[i].is_some(),
            What::Thing(i) => moment.things[i].is_some(),
            What::Room => false,
        }
    }

    /// Somebody's eyes, or the middle of a thing.
    fn middle(&self, moment: &Moment, what: What) -> Option<V> {
        match what {
            What::Person(i) => {
                let p = moment.people[i]?;
                let (s, c) = p.turn.to_radians().sin_cos();
                let at = if p.pose == Pose::Lies { [p.at[0] - s * 0.72, p.at[1] + c * 0.72] } else { p.at };
                let eyes = match p.pose {
                    Pose::Sits => 0.8,
                    Pose::Lies => 0.18,
                    Pose::Stands => self.height * 0.93,
                };
                Some([at[0], at[1], p.z + eyes])
            }
            What::Thing(i) => moment.things[i].map(|o| [o.at[0], o.at[1], o.at[2] + o.size[2] / 2.]),
            What::Room => None,
        }
    }

    /// What has to be in the picture: of a person as much as `size` says, of a thing its corners, of a very large one its middle.
    fn points(&self, moment: &Moment, what: What, size: Size) -> Vec<V> {
        let corners = |[x, y]: [f64; 2], low: f64, high: f64, [w, d]: [f64; 2]| {
            [-1., 1.].into_iter().flat_map(move |i| [-1., 1.].into_iter().flat_map(move |j| [low, high].map(move |z| [x + i * w, y + j * d, z]))).collect::<Vec<V>>()
        };
        match what {
            What::Person(i) => {
                let (Some(p), Some([x, y, eyes])) = (moment.people[i], self.middle(moment, what)) else { return vec![] };
                if p.pose == Pose::Lies {
                    return corners(p.at, p.z, p.z + 0.35, [0.8; 2]);
                }
                let (low, wide) = match size {
                    Size::Close => (eyes - 0.28, 0.2),
                    Size::Medium => (eyes - 0.75, 0.3),
                    Size::Wide if p.pose == Pose::Sits => ((p.z - 0.45).max(0.), 0.3),
                    Size::Wide => (p.z, 0.3),
                };
                corners([x, y], low, eyes + 0.2, [wide; 2])
            }
            What::Thing(i) => {
                let Some(o) = moment.things[i] else { return vec![] };
                let [x, y, z] = o.at;
                if o.size.into_iter().fold(0., f64::max) > 2.2 { vec![[x, y, z + (o.size[2] / 2.).min(1.4)]] } else { corners([x, y], z, z + o.size[2], o.half) }
            }
            What::Room => vec![],
        }
    }

    /// What a thing or somebody at `at` stands or sits on.
    fn under(moment: &Moment, at: V, but: Option<usize>) -> Option<usize> {
        moment.things.iter().enumerate().filter_map(|(i, o)| Some((i, (*o)?))).filter(|(i, o)| {
            Some(*i) != but && o.held.is_none() && (at[0] - o.at[0]).abs() < o.half[0] + 0.03 && (at[1] - o.at[1]).abs() < o.half[1] + 0.03 && (at[2] - o.at[2] - o.size[2]).abs() < 0.12
        }).map(|(i, _)| i).last()
    }

    fn glance(&self, t: f64, camera: &Camera) -> Glance {
        self.scene.glance(0, t, camera, SMALL.0, SMALL.1)
    }

    fn look(&self, moment: &Moment, camera: &Camera) -> (Look, Glance) {
        let drawn = self.glance(moment.t, camera);
        let (w, h) = (SMALL.0 as i64, SMALL.1 as i64);
        let whole = (w * h) as f64;
        let (mut people, mut things, mut nothing) = (vec![0_u32; self.names.len()], vec![0_u32; self.kinds.len()], 0_u32);
        for what in drawn.all() {
            match what {
                Some(What::Person(i)) => people[i] += 1,
                Some(What::Thing(i)) => things[i] += 1,
                Some(What::Room) => {}
                None => nothing += 1,
            }
        }
        let mut look = Look { share: people.iter().map(|n| f64::from(*n) / whole).collect(), body: vec![0.; people.len()], ..Look::default() };
        for (i, p) in moment.people.iter().enumerate() {
            let (Some(p), Some(m)) = (p, self.middle(moment, What::Person(i))) else { continue };
            let point = |z: f64| camera.point([m[0], m[1], z], SMALL.0, SMALL.1);
            let (c, top) = (point(m[2]), point(m[2] + if p.pose == Pose::Lies { 0.05 } else { 0.17 }));
            let (x, y) = (rounded(c[0]), rounded(c[1]));
            let inside = c[2] > 0.1 && x >= 1 && x < w - 1 && top[1] >= 1. && y < h - 1;
            let own = Some(What::Person(i));
            look.body[i] = if p.pose == Pose::Lies { 1. } else {
                let seen = [0.45, 0.8].into_iter().filter(|down| {
                    let q = point(m[2] - down * if p.pose == Pose::Sits { 0.75 } else { 1. });
                    let (x, y) = (rounded(q[0]), rounded(q[1]));
                    y >= h || [-2, 0, 2].into_iter().any(|aside| match drawn.at(x + aside, y) {
                        Some(What::Thing(at)) => moment.things[at].is_some_and(|o| o.held == Some(i)),
                        at => at == own,
                    })
                });
                seen.count() as f64 / 2.
            };
            if inside && (-1..=1).any(|i| (-1..=1).any(|j| drawn.at(x + i, y + j) == own)) {
                look.heads.push(i);
            } else if look.share[i] > 0.015 && !inside {
                look.cut.push(i);
            }
            if look.share[i] > 0.33 {
                look.big.push(i);
            }
        }
        for (i, o) in moment.things.iter().enumerate() {
            let Some(o) = o else { continue };
            if o.wall.is_some_and(|wall| self.is_open(wall, camera)) {
                look.gone.push(i);
            }
            if !is_seat(&self.kinds[i]) && f64::from(things[i]) >= (whole * 0.0004).max(2.) {
                look.things.push(i);
            }
        }
        look.empty = if self.room.is_some() { f64::from(nothing) / whole } else { 0. };
        (look, drawn)
    }

    /// A wall that the camera stands behind isn't there.
    fn is_open(&self, wall: Side, camera: &Camera) -> bool {
        let Some([w, d, _]) = self.room else { return false };
        match wall {
            Side::Back => camera.pos[1] > d / 2.,
            Side::Front => camera.pos[1] < -d / 2.,
            Side::Left => camera.pos[0] < -w / 2.,
            Side::Right => camera.pos[0] > w / 2.,
        }
    }

    /// How much of a thing is seen, of what would be with nothing before it.
    fn part(&self, moment: &Moment, drawn: &Glance, camera: &Camera, i: usize) -> f64 {
        let Some(o) = moment.things[i] else { return 0. };
        let (mut low, mut high) = ([f64::MAX; 2], [f64::MIN; 2]);
        for (x, y, z) in [-1., 1.].into_iter().flat_map(|x| [-1., 1.].into_iter().flat_map(move |y| [0., 1.].map(move |z| (x, y, z)))) {
            let q = camera.point([o.at[0] + x * o.half[0], o.at[1] + y * o.half[1], o.at[2] + z * o.size[2]], SMALL.0, SMALL.1);
            if q[2] < 0.1 {
                return 0.;
            }
            low = [low[0].min(q[0]), low[1].min(q[1])];
            high = [high[0].max(q[0]), high[1].max(q[1])];
        }
        let full = ((high[0] - low[0]) * (high[1] - low[1]) * 0.6).max(1.);
        (drawn.all().filter(|what| *what == Some(What::Thing(i))).count() as f64 / full).min(1.)
    }

    /// The camera for one view from second `from` to `to` of the shot. None: nobody and nothing of it is there. `goes`: it goes on from `before`.
    fn choose(&self, shows: &[What], size: Size, view: Option<&str>, (from, to): (f64, f64), before: Option<&Camera>, goes: bool) -> Option<Path> {
        let acts: Vec<&Act> = self.acts.iter().filter(|act| act.t < to && act.t + act.takes > from).collect();
        let mut used: Vec<usize> = vec![];
        let first = self.at(from + 0.01);
        let mut named = shows.to_vec();
        for act in &acts {
            let had = act.things.iter().zip(&act.holders).flat_map(|(what, holder)| [*holder, first.things[*what].and_then(|o| o.held)]).flatten();
            for who in act.people.iter().copied().chain(had) {
                // Whoever acts belongs in it, but for a face by itself.
                if size != Size::Close && !named.contains(&What::Person(who)) {
                    named.push(What::Person(who));
                }
            }
            used.extend(act.things.iter().filter(|what| !is_seat(&self.kinds[**what])));
        }
        used.sort_unstable();
        used.dedup();

        let start = if goes { (from + LEAD).min((from + to) / 2.) } else { from + 0.05 };
        let moments: Vec<Moment> = [0., 0.25, 0.5, 0.75, 1.].into_iter().map(|k| self.at(start + (to - 0.05 - start) * k)).collect();
        let here = |moment: &Moment| named.iter().copied().filter(|what| Self::is_here(moment, *what)).collect::<Vec<_>>();
        let points = |moment: &Moment| {
            let here = here(moment);
            let people: Vec<[f64; 2]> = here.iter().filter_map(|what| match what {
                What::Person(i) => moment.people[*i].map(|p| p.at),
                _ => None,
            }).collect();
            let mut points: Vec<V> = here.iter().filter(|what| match what {
                // A large thing needn't be whole where people are to be seen nearer.
                What::Thing(i) => people.is_empty() || size == Size::Wide || moment.things[*i].is_some_and(|o| o.size.into_iter().fold(0., f64::max) <= 1.3),
                _ => true,
            }).flat_map(|what| self.points(moment, *what, size)).collect();
            for i in used.iter().copied().filter(|i| !named.contains(&What::Thing(*i))) {
                let near = moment.things[i].is_some_and(|o| match o.held {
                    Some(who) => here.contains(&What::Person(who)),
                    None => people.iter().any(|at| flat(*at, [o.at[0], o.at[1]]) < 2.),
                });
                points.extend(self.middle(moment, What::Thing(i)).filter(|_| near));
            }
            points
        };
        let some: Vec<(&Moment, Vec<V>)> = moments.iter().map(|moment| (moment, points(moment))).filter(|(moment, points)| !points.is_empty() && !here(moment).is_empty()).collect();
        let (begins, _) = some.first()?;

        let middles: Vec<[f64; 2]> = some.iter().map(|(_, points)| [0, 1].map(|i| points.iter().map(|p| p[i]).sum::<f64>() / points.len() as f64)).collect();
        let moves = middles.iter().flat_map(|a| middles.iter().map(move |b| flat(*a, *b))).fold(0., f64::max);
        let stays = moves < if size == Size::Wide { 4.5 } else { 0.9 };
        let all: Vec<V> = some.iter().flat_map(|(_, points)| points.iter().copied()).collect();
        let least = if size == Size::Close { 0.85 } else { 1.3 };
        // It goes along with them if they go far: every half second where they are then, as many as there have been.
        let mut track: Vec<(f64, Vec<V>)> = vec![];
        if !stays {
            let mut most = 0;
            for i in 0..=((to - from + 0.01) / 0.5) as u32 {
                let t = from + f64::from(i) * 0.5;
                let moment = self.at(t.min(to - 0.02));
                let count = here(&moment).len();
                most = most.max(count);
                track.push((t, if count > 0 && count >= most { points(&moment) } else { vec![] }));
            }
            let mut last = track.iter().map(|held| &held.1).find(|points| !points.is_empty()).unwrap_or(&all).clone();
            for (_, points) in &mut track {
                if points.is_empty() { points.clone_from(&last) } else { last.clone_from(points) }
            }
        }
        let path = |turn: f64, up: f64| -> Path {
            if stays {
                return vec![(from, fit(&all, turn, up, least))];
            }
            let raw: Vec<Camera> = track.iter().map(|(_, points)| fit(points, turn, up, least)).collect();
            track.iter().enumerate().map(|(i, (t, _))| {
                let near = &raw[i.saturating_sub(3)..(i + 4).min(raw.len())];
                let mean = |of: fn(&Camera) -> V| [0, 1, 2].map(|j| near.iter().map(|camera| of(camera)[j]).sum::<f64>() / near.len() as f64);
                (*t, Camera { pos: mean(|c| c.pos), aim: mean(|c| c.aim), lens: LENS })
            }).collect()
        };
        let when = |path: &Path, t: f64| path[(rounded((t - from) / 0.5).max(0) as usize).min(path.len() - 1)].1;

        let main = match named.first() {
            Some(What::Person(i)) => begins.people[*i],
            _ => None,
        };
        let base = main.zip(view).and_then(|(main, view)| Some(main.turn + match view {
            "face" => 0.,
            "back" => 180.,
            "looking left" => 90.,
            "looking right" => -90.,
            _ => return None,
        }));
        let judge = Judge { stage: self, here: &here, named: &named, main: main.is_some(), base, before, goes };
        let turns: Vec<f64> = match base {
            None => (0..24).map(|i| f64::from(i) * 15.).collect(),
            Some(base) => [0., 15., -15., 30., -30., 45., -45.].map(|aside| base + aside).to_vec(),
        };
        let mean = |path: &Path, turn: f64, up: f64| some.iter().map(|(moment, _)| judge.rough(&when(path, moment.t), moment, turn, up)).sum::<f64>() / some.len() as f64;
        let mut tries: Vec<Try> = turns.iter().flat_map(|turn| [2., 12., 25., 45.].map(|up| (*turn, up))).map(|(turn, up)| {
            let path = path(turn, up);
            Try { worth: mean(&path, turn, up), path, still: false }
        }).collect();
        if let Some(before) = before.filter(|_| goes && stays) {
            let path = vec![(from, *before)];
            tries.push(Try { worth: mean(&path, side_of(before), 12.) + 0.8, path, still: true });
        }
        tries.sort_by(|a, b| b.worth.total_cmp(&a.worth));
        // The best of every side, so that not all that's drawn is nearly the same.
        let (mut best, mut sides) = (Vec::<Try>::new(), [0; 9]);
        for one in tries {
            let side = &mut sides[(side_of(&one.path[0].1) / 45.) as usize];
            *side += 1;
            if one.still || (*side <= 3 && best.len() < 24) {
                best.push(one);
            }
        }

        let comers: Vec<(usize, &Act)> = (0..self.names.len()).filter(|who| self.at(from).people[*who].is_none()).filter_map(|who| Some((who, *acts.iter().find(|act| act.comes.contains(&who))?))).collect();
        for one in &mut best {
            let drawn = some.iter().map(|(moment, _)| judge.drawn(&when(&one.path, moment.t), moment, &used, size, one.still)).sum::<f64>() / some.len() as f64;
            let on_the_way = before.filter(|_| goes && !one.still).map_or(0., |before| [0.3, 0.5, 0.75].into_iter().map(|k| judge.passes(&way(before, &one.path[0].1, k), &self.at(from + k * LEAD))).sum());
            let coming: f64 = comers.iter().flat_map(|(who, act)| [0.1, 0.35].map(|k| {
                let t = (act.t.max(from) + 0.05 + k * act.takes).min(to - 0.05);
                let (look, _) = self.look(&self.at(t), &when(&one.path, t));
                if !look.cut.contains(who) { 0. } else if look.share[*who] > 0.04 { -2. } else { -0.7 }
            })).sum();
            one.worth += drawn + on_the_way + coming;
        }
        best.sort_by(|a, b| b.worth.total_cmp(&a.worth));
        best.into_iter().next().map(|one| one.path)
    }

    /// Over somebody's shoulder, the right or the left one: from where more of the others' heads are seen.
    fn over(&self, shows: &[What], over: usize, t: f64) -> Option<Camera> {
        let moment = self.at(t);
        let seen: Vec<V> = shows.iter().filter_map(|what| self.middle(&moment, *what)).collect();
        let eyes = self.middle(&moment, What::Person(over)).filter(|_| !seen.is_empty())?;
        let middle: V = [0, 1, 2].map(|i| seen.iter().map(|p| p[i]).fold(f64::MAX, f64::min) / 2. + seen.iter().map(|p| p[i]).fold(f64::MIN, f64::max) / 2.);
        let long = flat([middle[0], middle[1]], [eyes[0], eyes[1]]);
        let [x, y] = if long > 0. { [(middle[0] - eyes[0]) / long, (middle[1] - eyes[1]) / long] } else { [0.; 2] };
        let camera = |side: f64| Camera { pos: [eyes[0] - 0.75 * x + 0.38 * side * y, eyes[1] - 0.75 * y - 0.38 * side * x, eyes[2] + 0.1], aim: [middle[0], middle[1], middle[2] - 0.06], lens: LENS };
        let heads = |camera: &Camera| self.look(&moment, camera).0.heads.into_iter().filter(|who| shows.contains(&What::Person(*who))).count();
        let (right, left) = (camera(1.), camera(-1.));
        Some(if heads(&left) > heads(&right) { left } else { right })
    }
}

/// What a view is worth, by what can be counted.
struct Judge<'a> {
    stage: &'a Stage,
    here: &'a dyn Fn(&Moment) -> Vec<What>,
    named: &'a [What],
    /// The first to be shown is a person, and there.
    main: bool,
    /// From which side they asked to see them.
    base: Option<f64>,
    before: Option<&'a Camera>,
    goes: bool,
}

impl Judge<'_> {
    fn inside(camera: &Camera, moment: &Moment, aside: f64, over: f64) -> usize {
        moment.things.iter().flatten().filter(|o| {
            o.held.is_none() && (0..2).all(|i| (camera.pos[i] - o.at[i]).abs() < o.size[i] / 2. + aside) && camera.pos[2] < o.at[2] + o.size[2] + over
        }).count()
    }

    /// Before anything is drawn.
    fn rough(&self, camera: &Camera, moment: &Moment, turn: f64, up: f64) -> f64 {
        let stage = self.stage;
        let mut worth = -0.06 * far(camera);
        if let Some([w, d, _]) = stage.room {
            worth -= 0.12 * (camera.pos[0].abs() - w / 2.).max(camera.pos[1].abs() - d / 2.).max(0.);
        }
        let in_somebody = moment.people.iter().flatten().filter(|p| flat([camera.pos[0], camera.pos[1]], p.at) < 0.9 && camera.pos[2] < p.z + 2.).count();
        worth -= 4. * (in_somebody + Self::inside(camera, moment, 0.15, 0.1)) as f64;
        let people: Vec<usize> = (self.here)(moment).into_iter().filter_map(|what| if let What::Person(i) = what { Some(i) } else { None }).collect();
        if self.main && self.base.is_none() {
            // Faces rather than backs.
            let faces: Vec<f64> = people.iter().filter_map(|i| moment.people[*i]).map(|p| (p.turn - turn).to_radians().cos()).collect();
            worth += 0.7 * faces.iter().take(2).sum::<f64>();
            if faces.len() > 1 && faces.iter().all(|face| *face < -0.3) {
                worth -= 1.;
            }
        }
        worth -= match up {
            up if up > 40. => 1.,
            up if up > 20. => 0.35,
            up if up < 4. => 0.1,
            _ => 0.,
        };
        let prior = self.before.map(side_of);
        if let Some(prior) = prior.filter(|_| self.goes) {
            worth -= apart(turn, prior) / 90.;
        }
        if let Some(base) = self.base {
            worth -= apart(turn, base) / 60.;
        }
        let heads: Vec<V> = people.iter().take(4).filter_map(|i| stage.middle(moment, What::Person(*i))).map(|m| camera.point(m, SMALL.0, SMALL.1)).collect();
        for (i, a) in heads.iter().enumerate() {
            for b in &heads[i + 1..] {
                if flat([a[0], a[1]], [b[0], b[1]]) < 9. {
                    worth -= 1.5;
                } else if (a[0] - b[0]).abs() < 8. {
                    worth -= 1.1;
                }
            }
        }
        if !self.main {
            // Things are seen best from a little above.
            worth += if up == 25. { 0.8 } else if up == 12. { 0.3 } else { 0. };
        }
        if let (Some(before), Some(prior), false) = (self.before, prior, self.goes) {
            // A cut to nearly the same view looks like a fault.
            let nearer = far(camera) / far(before);
            if apart(turn, prior) < 28. && nearer > 0.7 && nearer < 1.4 && flat([camera.pos[0], camera.pos[1]], [before.pos[0], before.pos[1]]) < 1.2 {
                worth -= 2.;
            }
        }
        worth - 5. * self.flips(camera, moment)
    }

    /// Who was on the left is on the right after the cut, or who looked right looks left.
    fn flips(&self, camera: &Camera, moment: &Moment) -> f64 {
        let Some(before) = self.before.filter(|_| !self.goes) else { return 0. };
        let wide = SMALL.0 as f64;
        let people: Vec<(What, V, V)> = (0..moment.people.len()).map(What::Person).filter_map(|what| {
            let m = self.stage.middle(moment, what)?;
            Some((what, before.point(m, SMALL.0, SMALL.1), camera.point(m, SMALL.0, SMALL.1)))
        }).collect();
        let mut flips = 0.;
        for (i, (one, a, c)) in people.iter().enumerate() {
            for (other, b, d) in &people[i + 1..] {
                let (then, now) = (a[0] - b[0], c[0] - d[0]);
                if a[2] > 0.1 && b[2] > 0.1 && then.abs() > 3. && now.abs() > 3. && then * now < 0. {
                    if self.named.contains(one) && self.named.contains(other) {
                        flips += 1.;
                    } else if [a, b, c, d].iter().all(|q| q[0] > 2. && q[0] < wide - 2.) {
                        flips += 0.5;
                    }
                }
            }
        }
        let turned = |what: &What| {
            let What::Person(i) = what else { return false };
            let Some(p) = moment.people[*i] else { return false };
            let (s, c) = p.turn.to_radians().sin_cos();
            let across = |camera: &Camera| {
                let d = [camera.aim[0] - camera.pos[0], camera.aim[1] - camera.pos[1]];
                let long = d[0].hypot(d[1]);
                (s * d[1] + c * d[0]) / if long > 0. { long } else { 1. }
            };
            across(before).abs() > 0.35 && across(camera).abs() > 0.35 && across(before) * across(camera) < 0.
        };
        if flips == 0. && self.named.iter().any(turned) { 0.5 } else { flips }
    }

    /// By its small picture.
    fn drawn(&self, camera: &Camera, moment: &Moment, used: &[usize], size: Size, still: bool) -> f64 {
        let (look, drawn) = self.stage.look(moment, camera);
        let here = (self.here)(moment);
        let is_named = |who: &usize| here.contains(&What::Person(*who));
        let mut worth = 0.;
        for (i, what) in here.iter().enumerate() {
            let weighs = if i == 0 { 4. } else { 2.5 };
            worth += match what {
                What::Person(who) if look.heads.contains(who) => weighs * (0.4 + 0.6 * look.body[*who]),
                What::Thing(what) if look.things.contains(what) => weighs * 0.6,
                _ => 0.,
            };
        }
        // Nothing that matters is at a wall that's left out.
        let used: Vec<usize> = used.iter().copied().filter(|i| moment.things[*i].is_some()).collect();
        let seats = moment.people.iter().flatten().filter(|p| p.pose == Pose::Sits).filter_map(|p| Stage::under(moment, [p.at[0], p.at[1], p.z], None));
        let tables = used.iter().filter_map(|i| moment.things[*i].filter(|o| o.held.is_none()).and_then(|o| Stage::under(moment, o.at, Some(*i))));
        let mut needed: Vec<usize> = here.iter().filter_map(|what| if let What::Thing(i) = what { Some(*i) } else { None }).chain(used.iter().copied()).chain(seats).chain(tables).collect();
        needed.sort_unstable();
        needed.dedup();
        worth -= 4. * needed.iter().filter(|i| look.gone.contains(i)).count() as f64;
        if look.empty > 0.12 {
            worth -= 3. * (look.empty * 2.).min(1.);
        }
        for i in &used {
            let counts = moment.things[*i].is_some_and(|o| o.held.as_ref().is_none_or(is_named));
            if counts && look.things.contains(i) {
                worth += 0.6 + 2.4 * (self.stage.part(moment, &drawn, camera, *i) * 1.6).min(1.);
            }
        }
        worth -= look.cut.iter().map(|who| if is_named(who) { 3. } else { 1.5 }).sum::<f64>();
        worth -= 2. * look.big.iter().filter(|who| size != Size::Close || !is_named(who)).count() as f64;
        worth -= 1.5 * look.share.iter().enumerate().filter(|(who, share)| !is_named(who) && **share > 0.16).count() as f64;
        if still {
            let people: Vec<usize> = here.iter().filter_map(|what| if let What::Person(i) = what { Some(*i) } else { None }).collect();
            for (i, who) in people.iter().enumerate() {
                let across = self.stage.middle(moment, What::Person(*who)).map_or(0.5, |m| camera.point(m, SMALL.0, SMALL.1)[0] / SMALL.0 as f64);
                if !(0.14..=0.86).contains(&across) {
                    worth -= if i == 0 { 4. } else { 1.5 };
                }
            }
            if let Some(main) = people.first() {
                worth -= match size {
                    Size::Close => (0.14 - look.share[*main]).max(0.) * 25.,
                    Size::Medium if here.len() == 1 => (0.06 - look.share[*main]).max(0.) * 30.,
                    _ => 0.,
                };
            }
        }
        worth
    }

    /// A place on the way from the view before.
    fn passes(&self, camera: &Camera, moment: &Moment) -> f64 {
        let (look, _) = self.stage.look(moment, camera);
        let here = (self.here)(moment);
        let mut worth = -look.cut.iter().map(|who| if here.contains(&What::Person(*who)) { 1.2 } else { 0.6 }).sum::<f64>();
        worth -= 0.8 * look.big.len() as f64;
        worth -= 2. * Self::inside(camera, moment, 0.2, 0.15) as f64;
        if look.heads.is_empty() && here.iter().any(|what| matches!(what, What::Person(_))) {
            worth -= 1.;
        }
        worth
    }
}

fn size(view: &View) -> Size {
    match view.size.as_str() {
        "close" => Size::Close,
        "medium" => Size::Medium,
        _ => Size::Wide,
    }
}

/// The cameras of a film's shots. None: whom and what a shot is to show isn't there.
pub fn cameras(shots: &[Shot]) -> Vec<Option<Filmed>> {
    let mut last: Option<(&str, Camera)> = None;
    shots.iter().map(|shot| {
        let before = last.filter(|(place, _)| *place == shot.place).map(|held| held.1);
        let filmed = film(shot, before)?;
        last = Some((&shot.place, scene_shot(&filmed, f64::from(shot.seconds)).camera(f64::from(shot.seconds) - 0.01)));
        Some(filmed)
    }).collect()
}

fn scene_shot(filmed: &Filmed, seconds: f64) -> scene::Shot {
    scene::Shot { name: String::new(), room: 0, from: 0., to: seconds, camera: filmed.camera.clone(), even: filmed.even }
}

fn film(shot: &Shot, before: Option<Camera>) -> Option<Filmed> {
    let stage = Stage::of(shot)?;
    let seconds = f64::from(shot.seconds);
    let goes = before.filter(|_| shot.goes_on);
    let over = shot.views[0].1.over.as_deref().and_then(|name| stage.named(name));
    let (mut keys, mut last, mut lost): (Path, _, _) = (vec![], before, false);
    for (i, (from, view)) in shot.views.iter().enumerate() {
        let to = shot.views.get(i + 1).map_or(seconds, |next| next.0);
        let mut shows: Vec<What> = view.shows.iter().filter_map(|name| stage.named(name)).collect();
        if shows.is_empty() {
            // Nobody of that name: it shows whoever does something.
            let mut who: Vec<usize> = stage.acts.iter().flat_map(|act| act.people.iter().copied()).collect();
            who.dedup();
            shows = who.into_iter().map(What::Person).collect();
        }
        let shoulder = match over {
            Some(What::Person(who)) => stage.over(&shows, who, from + 0.05).map(|camera| vec![(*from, camera)]),
            _ => None,
        };
        let path = shoulder.or_else(|| stage.choose(&shows, size(view), view.from.as_deref(), (*from, to), last.as_ref(), i > 0 || goes.is_some()));
        lost = path.is_none();
        let Some(path) = path else { continue };
        last = path.last().map(|held| held.1);
        keys.retain(|key| key.0 < *from);
        keys.extend(path);
    }
    let mut even = keys.len() > 6;
    let first = keys.first()?.1;
    if let Some(before) = goes {
        let lead = LEAD.min(seconds / 3.);
        let late: Path = keys.iter().skip(1).filter(|key| key.0 > lead + 0.1).copied().collect();
        // Where it goes along with them, it joins them where they are by then.
        let to = if late.len() > 5 { keys.iter().filter(|key| key.0 <= lead).last().map_or(first, |key| key.1) } else { first };
        keys = (0..=8).map(|i| f64::from(i) / 8.).map(|k| (lead * k, way(&before, &to, k))).chain(late).collect();
        even = true;
    }
    Some(Filmed { camera: keys, even, lost })
}

/// What the picture shows at second `t` of a shot, in a sentence: whose head, which things, and who of those it's to show isn't seen.
pub(crate) fn sight(shot: &Shot, filmed: &Filmed, t: f64) -> Option<String> {
    let stage = Stage::of(shot)?;
    let (moment, camera) = (stage.at(t), scene_shot(filmed, f64::from(shot.seconds)).camera(t));
    let (w, h) = (READ.0 as i64, READ.1 as i64);
    let drawn = stage.scene.glance(0, t, &camera, READ.0, READ.1);
    // Err: what hides it, or nothing if it's outside.
    let seen = |what: What| -> Option<Result<(), Option<What>>> {
        let m = stage.middle(&moment, what)?;
        let upright = matches!(what, What::Person(i) if moment.people[i].is_some_and(|p| p.pose != Pose::Lies));
        let q = camera.point(m, READ.0, READ.1);
        let top = if upright { camera.point([m[0], m[1], m[2] + 0.17], READ.0, READ.1) } else { q };
        let (x, y) = (rounded(q[0]), rounded(q[1]));
        if !(q[2] > 0.05 && x >= 4 && x < w - 4 && top[1] >= 2. && y < h - 3) {
            return Some(Err(None));
        }
        let at = drawn.at(x, y);
        let in_part = || matches!(what, What::Thing(_)) && (drawn.all().any(|shown| shown == Some(what)) || drawn.far(x, y) > q[2] - 0.3);
        Some(if at == Some(what) || in_part() { Ok(()) } else { Err(at.or(Some(What::Room))) })
    };
    let name = |what: What| match what {
        What::Person(i) => stage.names[i].clone(),
        What::Thing(i) => stage.kinds[i].strip_prefix("seat_of_").map_or_else(|| stage.kinds[i].clone(), |who| format!("the seat of {who}")),
        What::Room => "a wall".to_owned(),
    };
    let people: Vec<(What, Result<(), Option<What>>)> = (0..stage.names.len()).map(What::Person).filter_map(|what| Some((what, seen(what)?))).collect();
    let heads = people.iter().filter(|held| held.1.is_ok()).map(|held| format!("{}'s head", name(held.0)));
    let things = (0..stage.kinds.len()).filter(|i| !is_seat(&stage.kinds[*i])).map(What::Thing).filter(|what| seen(*what) == Some(Ok(()))).map(name).take(6);
    let shown: Vec<String> = heads.chain(things).collect();
    let meant: Vec<What> = shot.views.iter().rev().find(|(from, _)| *from <= t).map_or(&shot.views[0].1, |held| &held.1).shows.iter().filter_map(|name| stage.named(name)).collect();
    let hidden = people.iter().filter(|held| meant.contains(&held.0)).filter_map(|(who, seen)| Some(match seen.as_ref().err()? {
        None => format!(" {} is outside the picture.", name(*who)),
        Some(by) => format!(" {}'s head is hidden by {}.", name(*who), name(*by)),
    }));
    Some(format!("The picture shows {}.{}", if shown.is_empty() { "nobody".to_owned() } else { shown.join(", ") }, hidden.collect::<String>()))
}
