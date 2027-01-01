use crate::draw::{Drawing, View};
use crate::figures::{Mesh, Part};
use crate::vector::{V, dot, sub, ways};
use crate::{Camera, Checked, Pose};

/// Each thing and each head is looked at by itself, so closely that it fills this many points across and down: a ring counts as well as a door.
const POINTS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    /// Of what's seen, a person's head; of what hides it, any part of them.
    Person(usize),
    Thing(usize),
    /// The floor or a wall. It hides, and isn't looked at itself.
    Room,
}

/// A person's head or a thing in a picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    pub what: What,
    /// The middle of what the picture's frame takes in of it, across and down: `[0, 0]` is the top left corner, `[1, 1]` the bottom right one.
    pub at: [f64; 2],
    /// Its width and height, as shares of the picture's: more than 1 if it goes beyond.
    pub size: [f64; 2],
    /// How far a face is turned from us, up to 180: at 0 it looks into the camera, at 90 to the right of the picture, at -90 to the left. `None`
    /// for things and for who lies: their face looks up.
    pub turned: Option<f64>,
    /// How much is seen of what the frame takes in of it, from 0 to 1: the rest is hidden. What's outside the frame doesn't count, so a head cut
    /// in half by the edge can have 1.
    pub seen: f64,
    /// Who or what hides the most of it, but for a head's own body.
    pub hidden_by: Option<What>,
}

impl Checked {
    /// The heads and the things that are in the picture of a room, one of the Scene's, at second `t`, hidden ones too. What isn't named is outside of it.
    pub fn seen(&self, room: usize, t: f64, camera: &Camera, width: usize, height: usize) -> Vec<Seen> {
        let now = self.now(room, t);
        let mesh = Mesh::of(self, &now, room, camera.pos);
        let view = View::new(camera, width, height);
        let people = now.people.iter().enumerate().filter_map(|(i, body)| {
            let stance = (*body)?.stance;
            Some(Seen { turned: (stance.pose != Pose::Lies).then(|| turned(stance.at, stance.turn, camera.pos)), ..mesh.seen(Part::Head(i), &view)? })
        });
        people.chain((0..self.things.len()).filter_map(|i| mesh.seen(Part::Thing(i), &view))).collect()
    }
}

fn turned(at: [f64; 2], turn: f64, eye: V) -> f64 {
    let (ahead, to_us) = (ways(turn).0, sub(eye, [at[0], at[1], eye[2]]));
    (to_us[0] * ahead[1] - to_us[1] * ahead[0]).atan2(dot(ahead, to_us)).to_degrees()
}

impl Part {
    pub(crate) fn of(self) -> What {
        match self {
            Self::Body(i) | Self::Head(i) => What::Person(i),
            Self::Thing(i) => What::Thing(i),
            Self::Room => What::Room,
        }
    }
}

impl Mesh {
    fn seen(&self, own: Part, view: &View) -> Option<Seen> {
        let what = own.of();
        let parts = || self.triangles.iter().filter(|t| t.part == own).map(|t| t.corners);
        let (mut low, mut high) = ([f64::MAX; 2], [f64::MIN; 2]);
        for p in parts().flat_map(|corners| view.flat(corners)).flatten() {
            low = [low[0].min(p[0]), low[1].min(p[1])];
            high = [high[0].max(p[0]), high[1].max(p[1])];
        }
        let frame = [view.width as f64, view.height as f64];
        let (from, to) = (low.map(|v| v.max(0.)), [high[0].min(frame[0]), high[1].min(frame[1])]);
        if from[0] >= to[0] || from[1] >= to[1] {
            return None;
        }

        let close = view.closer(from, to, POINTS);
        let drawing = Drawing::of(self, close);
        // Each point of it is counted for its front and for its back, in both of these.
        let (mut inside, mut seen) = (0_u32, 0_u32);
        let mut hiders: Vec<(What, u32)> = Vec::new();
        for flat in parts().flat_map(|corners| drawing.view.flat(corners)) {
            View::rows(flat, POINTS, POINTS, |first, many, _, _| {
                for front in (first..first + many).filter_map(|point| drawing.shows(point, self)) {
                    inside += 1;
                    let hider = front.part.of();
                    if front.part == own {
                        seen += 1;
                    } else if hider != what {
                        match hiders.iter_mut().find(|h| h.0 == hider) {
                            Some(h) => h.1 += 1,
                            None => hiders.push((hider, 1)),
                        }
                    }
                }
            });
        }
        (inside > 0).then(|| Seen {
            what,
            at: [0, 1].map(|i| (from[i] + to[i]) / 2. / frame[i]),
            size: [0, 1].map(|i| (high[i] - low[i]) / frame[i]),
            turned: None,
            seen: f64::from(seen) / f64::from(inside),
            hidden_by: hiders.into_iter().max_by_key(|h| h.1).map(|h| h.0),
        })
    }
}
