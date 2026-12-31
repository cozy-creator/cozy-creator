use crate::draw::{Drawing, View};
use crate::figures::{Mesh, What};
use crate::vector::{add, dot, sub, ways};
use crate::{Camera, Scene};

/// A person's head in a picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Head {
    pub person: usize,
    /// The middle of it, across and down: `[0, 0]` is the picture's top left corner, `[1, 1]` its bottom right one.
    pub at: [f64; 2],
    /// Its height, as a share of the picture's.
    pub tall: f64,
    /// How far it's turned from us, up to 180: at 0 it looks into the camera, at 90 to the right of the picture, at -90 to the left.
    pub turned: f64,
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
        let now = self.now(room, t);
        let mesh = Mesh::of(self, &now, room, camera.pos);
        let drawing = Drawing::of(&mesh, camera, width, height);
        let present = now.people.iter().enumerate().filter_map(|(i, body)| Some((i, (*body)?)));
        present.filter_map(|(person, body)| drawing.head(&mesh, person, body.stance.turn)).collect()
    }
}

impl Drawing {
    fn head(&self, mesh: &Mesh, person: usize, turn: f64) -> Option<Head> {
        let own = What::Head(person);
        // Each point of a head is counted for its front and for its back, in all of these.
        let (mut whole, mut inside, mut seen) = (0., 0_u32, 0_u32);
        let mut hiders: Vec<(Hider, usize)> = Vec::new();
        let (mut low, mut high, mut middle) = ([f64::MAX; 2], [f64::MIN; 2], [0.; 3]);
        let triangles: Vec<_> = mesh.0.iter().filter(|t| t.what == own).collect();
        for triangle in &triangles {
            for p in triangle.corners {
                middle = add(middle, p, 1. / (3 * triangles.len()) as f64);
            }
            for flat @ [p, q, r] in self.view.flat(triangle.corners) {
                whole += ((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])).abs() / 2.;
                for (i, at) in flat.iter().flat_map(|p| [(0, p[0]), (1, p[1])]) {
                    (low[i], high[i]) = (low[i].min(at), high[i].max(at));
                }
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
        let (at, ahead) = (self.view.point(self.view.seen(middle)), ways(turn).0);
        let to_us = sub(self.view.pos, middle);
        let turned = (to_us[0] * ahead[1] - to_us[1] * ahead[0]).atan2(dot(ahead, to_us)).to_degrees();
        Some(Head {
            person,
            at: [at[0] / w, at[1] / h],
            tall: (high[1] - low[1]) / h,
            turned,
            seen: (f64::from(seen) / whole).min(1.),
            hidden_by: hiders.into_iter().max_by_key(|h| h.1).map(|h| h.0),
        })
    }
}
