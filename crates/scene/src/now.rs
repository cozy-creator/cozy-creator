//! Where everybody and everything is at one second.
use crate::vector::{V, add, ease, mix, mix3, ways};
use crate::{Camera, Person, Pose, Rests, Scene, Shot, Stance};

/// Who goes less far than this only turns or changes their pose.
const ON_THE_SPOT: f64 = 0.05;
/// A step this near to its end has ended, in seconds: one that begins there may do so a rounding earlier.
const ROUNDING: f64 = 0.001;
/// How fast the legs swing, in radians a second.
const STRIDE: f64 = 5.;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Body {
    pub(crate) stance: Stance,
    /// While they walk: how far the legs are in their swing.
    pub(crate) stride: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Laid {
    pub(crate) at: V,
    pub(crate) turn: f64,
}

/// What one room holds, by the numbers of the Scene's lists.
pub(crate) struct Now {
    pub(crate) people: Vec<Option<Body>>,
    pub(crate) things: Vec<Option<Laid>>,
    /// Where a person's hand holds something.
    pub(crate) grips: Vec<Option<V>>,
}

impl Scene {
    pub(crate) fn now(&self, room: usize, t: f64) -> Now {
        let people: Vec<_> = self.people.iter().map(|p| p.body(t).filter(|b| b.stance.room == room)).collect();
        let mut grips = vec![None; people.len()];
        let things = (self.things.iter())
            .map(|thing| match thing.steps.iter().take_while(|(from, _)| *from <= t).last()?.1 {
                Rests::At { room: there, at, z, turn } => (there == room).then_some(Laid { at: [at[0], at[1], z], turn }),
                Rests::HeldBy(who) => {
                    let (stance, k) = (people[who]?.stance, self.people[who].scale());
                    let (ahead, left) = ways(stance.turn);
                    let up = match stance.pose {
                        Pose::Stands => 1.02,
                        Pose::Sits => 0.42,
                        Pose::Lies => 0.3,
                    };
                    let hand = add(add([stance.at[0], stance.at[1], stance.z + up * k], ahead, 0.36 * k), left, -0.12 * k);
                    grips[who] = Some(hand);
                    Some(Laid { at: add(hand, [0., 0., 1.], -(thing.size[2] / 2.).min(0.3)), turn: stance.turn })
                }
                Rests::Gone => None,
            })
            .collect();
        Now { people, things, grips }
    }
}

impl Person {
    /// How large the figure is, beside the one of 1.72 m that all measures are for.
    pub(crate) fn scale(&self) -> f64 {
        self.height / 1.72
    }

    fn body(&self, t: f64) -> Option<Body> {
        let mut now: Option<Body> = None;
        for (i, step) in self.steps.iter().enumerate().take_while(|(_, step)| step.t <= t) {
            // The next step takes them from where they are when it begins.
            let t = self.steps.get(i + 1).map_or(t, |next| next.t.min(t));
            now = step.to.map(|to| {
                let was = now.map(|b| b.stance).filter(|was| was.room == to.room);
                let from = was.map(|was| was.at).or(step.by.first().copied()).unwrap_or(to.at);
                let was = was.unwrap_or(Stance { at: from, ..to });
                let done = t - step.t > step.takes - ROUNDING;
                let k = (t - step.t) / step.takes;
                let way: Vec<_> = [from].into_iter().chain(step.by.iter().copied()).chain([to.at]).collect();
                if done {
                    Body { stance: to, stride: None }
                } else if let Some((at, turn)) = along(&way, ease(k)) {
                    // A seat's height isn't the ground's.
                    let ground = [was, to].iter().filter(|s| s.pose == Pose::Stands).map(|s| s.z).reduce(f64::min).unwrap_or(0.);
                    let on_foot = Stance { at, turn, z: ground, pose: Pose::Stands, room: to.room };
                    Body { stance: on_foot, stride: Some((t - step.t) * STRIDE) }
                } else {
                    let nearest = (to.turn - was.turn + 180.).rem_euclid(360.) - 180.;
                    let half = if k < 0.5 { was } else { to };
                    Body { stance: Stance { at: was.at, turn: was.turn + nearest * ease(k), ..half }, stride: None }
                }
            });
        }
        now
    }
}

/// The point after this share of the way, and where one looks there. `None` if it's no way at all.
fn along(way: &[[f64; 2]], share: f64) -> Option<([f64; 2], f64)> {
    let legs: Vec<_> = way.windows(2).map(|p| (p[0], p[1], (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]))).filter(|leg| leg.2 > 0.).collect();
    let whole: f64 = legs.iter().map(|leg| leg.2).sum();
    if whole < ON_THE_SPOT {
        return None;
    }
    let mut left = whole * share;
    for (i, &(a, b, long)) in legs.iter().enumerate() {
        if left <= long || i + 1 == legs.len() {
            let k = (left / long).min(1.);
            return Some(([mix(a[0], b[0], k), mix(a[1], b[1], k)], (b[0] - a[0]).atan2(a[1] - b[1]).to_degrees()));
        }
        left -= long;
    }
    None
}

impl Camera {
    /// Half the picture's height, a metre away.
    pub(crate) fn half(&self) -> f64 {
        10.125 / self.lens
    }
}

impl Shot {
    /// The camera at the Scene's second `t`. Before the shot and after it, it stands still.
    pub fn camera(&self, t: f64) -> Camera {
        let t = t - self.from;
        let next = self.camera.iter().position(|(at, _)| *at > t);
        let (a, b) = match next {
            Some(0) => return self.camera[0].1,
            Some(i) => (&self.camera[i - 1], &self.camera[i]),
            None => return self.camera.last().expect("a shot has a camera").1,
        };
        let part = (t - a.0) / (b.0 - a.0);
        let k = if self.even { part } else { ease(part) };
        let half = mix(a.1.half(), b.1.half(), k);
        Camera { pos: mix3(a.1.pos, b.1.pos, k), aim: mix3(a.1.aim, b.1.aim, k), lens: 10.125 / half }
    }
}
