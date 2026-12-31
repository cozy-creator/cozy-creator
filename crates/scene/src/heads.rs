use crate::draw::{Drawing, View};
use crate::figures::{Mesh, What};
use crate::vector::{V, dot, sub, ways};
use crate::{Camera, Scene};

/// A person's head in a picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Head {
    pub person: usize,
    /// The middle of it, across and down: `[0, 0]` is the picture's top left corner, `[1, 1]` its bottom right one.
    pub at: [f64; 2],
    /// Its height, as a share of the picture's.
    pub tall: f64,
    /// How far it's turned from us, up to 180: at 0 it looks into the camera, at 90 to the right of the picture, at -90 to the left. `None` for
    /// who lies: their face looks up.
    pub turned: Option<f64>,
    /// How much of it is seen, from 0 to 1: the rest is hidden, or outside the picture.
    pub seen: f64,
    /// Who or what hides the most of it, but for its own body.
    pub hidden_by: Option<Hider>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hider {
    Person(usize),
    Thing(usize),
    Wall,
}

impl Scene {
    /// The heads that are in a room's picture at second `t`, hidden ones too. Whoever isn't named has theirs outside of it.
    pub fn heads(&self, room: usize, t: f64, camera: &Camera, width: usize, height: usize) -> Vec<Head> {
        let mesh = Mesh::of(self, &self.now(room, t), room, camera.pos);
        let drawing = Drawing::of(&mesh, camera, width, height);
        mesh.heads.iter().filter_map(|&(person, middle, turn)| drawing.head(&mesh, person, middle, turn)).collect()
    }
}

impl Drawing {
    fn head(&self, mesh: &Mesh, person: usize, middle: V, turn: Option<f64>) -> Option<Head> {
        let own = What::Head(person);
        // Each point of a head is counted for its front and for its back, in all of these.
        let (mut whole, mut inside, mut seen) = (0., 0_u32, 0_u32);
        let mut hiders: Vec<(Hider, usize)> = Vec::new();
        let (mut top, mut bottom) = (f64::MAX, f64::MIN);
        for triangle in mesh.triangles.iter().filter(|t| t.what == own) {
            for flat @ [p, q, r] in self.view.flat(triangle.corners) {
                whole += ((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])).abs() / 2.;
                (top, bottom) = flat.iter().fold((top, bottom), |(top, bottom), p| (top.min(p[1]), bottom.max(p[1])));
                View::rows(flat, self.view.width, self.view.height, |first, many, _, _| {
                    for front in (first..first + many).filter_map(|point| self.shows(point, mesh)) {
                        inside += 1;
                        let hider = match front.what {
                            What::Head(i) | What::Body(i) if i == person => {
                                seen += u32::from(front.what == own);
                                continue;
                            }
                            What::Head(i) | What::Body(i) => Hider::Person(i),
                            What::Thing(i) => Hider::Thing(i),
                            What::Room => Hider::Wall,
                        };
                        match hiders.iter_mut().find(|h| h.0 == hider) {
                            Some(h) => h.1 += 1,
                            None => hiders.push((hider, 1)),
                        }
                    }
                });
            }
        }
        if inside == 0 {
            return None;
        }
        let (w, h) = (self.view.width as f64, self.view.height as f64);
        let at = self.view.point(self.view.seen(middle));
        let turned = turn.map(|turn| {
            let (ahead, to_us) = (ways(turn).0, sub(self.view.pos, middle));
            (to_us[0] * ahead[1] - to_us[1] * ahead[0]).atan2(dot(ahead, to_us)).to_degrees()
        });
        Some(Head {
            person,
            at: [at[0] / w, at[1] / h],
            tall: (bottom - top) / h,
            turned,
            seen: (f64::from(seen) / whole).min(1.),
            hidden_by: hiders.into_iter().max_by_key(|h| h.1).map(|h| h.0),
        })
    }
}
