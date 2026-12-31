//! What stands in a room, as triangles.
use std::f64::consts::TAU;

use crate::now::{Body, Now};
use crate::vector::{V, add, cross, length, mix3, sub, unit, ways};
use crate::{Pose, Rgb, Scene, Shape, Side, Stance};

const FLOOR: Rgb = [206, 202, 194];
const WALL: Rgb = [222, 218, 210];
const EYE: Rgb = [34, 32, 30];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum What {
    Room,
    Thing(usize),
    Body(usize),
    Head(usize),
}

pub(crate) struct Triangle {
    pub(crate) corners: [V; 3],
    pub(crate) what: What,
    pub(crate) colour: Rgb,
}

pub(crate) struct Mesh {
    pub(crate) triangles: Vec<Triangle>,
    /// Whose head has its middle where, and how the face is turned if it doesn't look up.
    pub(crate) heads: Vec<(usize, V, Option<f64>)>,
}

impl Mesh {
    /// As a camera at `eye` sees it: a wall it stands behind isn't there, as on a stage.
    pub(crate) fn of(scene: &Scene, now: &Now, room: usize, eye: V) -> Self {
        let mut mesh = Self { triangles: Vec::new(), heads: Vec::new() };
        let r = scene.rooms[room];
        let (x, y) = (r.width / 2., r.depth / 2.);
        let open = |side| match side {
            Side::Back => eye[1] > y,
            Side::Front => eye[1] < -y,
            Side::Left => eye[0] < -x,
            Side::Right => eye[0] > x,
        };
        let walls = r.height > 0.;
        mesh.quad([[-x, -y, 0.], [x, -y, 0.], [x, y, 0.], [-x, y, 0.]], What::Room, FLOOR);
        if walls {
            for (side, a, b) in [(Side::Back, [-x, y], [x, y]), (Side::Front, [-x, -y], [x, -y]), (Side::Left, [-x, -y], [-x, y]), (Side::Right, [x, -y], [x, y])] {
                if !open(side) {
                    mesh.quad([[a[0], a[1], 0.], [b[0], b[1], 0.], [b[0], b[1], r.height], [a[0], a[1], r.height]], What::Room, WALL);
                }
            }
        }
        for (i, (thing, laid)) in scene.things.iter().zip(&now.things).enumerate() {
            let Some(laid) = laid.filter(|_| !(walls && thing.wall.is_some_and(open))) else { continue };
            match thing.shape {
                Shape::Box => mesh.block(laid.at, thing.size, laid.turn, What::Thing(i), thing.colour),
                Shape::Round => mesh.drum(laid.at, thing.size, What::Thing(i), thing.colour),
            }
        }
        for (i, (person, body)) in scene.people.iter().zip(&now.people).enumerate() {
            if let Some(body) = body {
                mesh.person(i, body, person.scale(), now.grips[i], person.colour);
            }
        }
        mesh
    }

    fn quad(&mut self, [a, b, c, d]: [V; 4], what: What, colour: Rgb) {
        self.triangles.push(Triangle { corners: [a, b, c], what, colour });
        self.triangles.push(Triangle { corners: [a, c, d], what, colour });
    }

    fn block(&mut self, at: V, [w, d, h]: V, turn: f64, what: What, colour: Rgb) {
        let (ahead, left) = ways(turn);
        let corner = |i: f64, j: f64, z: f64| add(add(add(at, left, i * w / 2.), ahead, -j * d / 2.), [0., 0., 1.], z);
        let ring = |z| [corner(-1., -1., z), corner(1., -1., z), corner(1., 1., z), corner(-1., 1., z)];
        let (low, high) = (ring(0.), ring(h));
        for i in 0..4 {
            let j = (i + 1) % 4;
            self.quad([low[i], low[j], high[j], high[i]], what, colour);
        }
        self.quad(high, what, colour);
        self.quad([low[3], low[2], low[1], low[0]], what, colour);
    }

    fn drum(&mut self, at: V, [w, _, h]: V, what: What, colour: Rgb) {
        const SIDES: usize = 20;
        let point = |i: usize, z: f64| {
            let (s, c) = (i as f64 / SIDES as f64 * TAU).sin_cos();
            add(at, [c * w / 2., s * w / 2., z], 1.)
        };
        for i in 0..SIDES {
            self.quad([point(i, 0.), point(i + 1, 0.), point(i + 1, h), point(i, h)], what, colour);
            self.triangles.push(Triangle { corners: [add(at, [0., 0., h], 1.), point(i, h), point(i + 1, h)], what, colour });
        }
    }

    /// A tube between two points, with round ends.
    fn limb(&mut self, (a, ra): (V, f64), (b, rb): (V, f64), sides: usize, what: What, colour: Rgb) {
        /// How far beyond its end each ring of a cap lies, in radii.
        const CAP: [f64; 4] = [0., 0.35, 0.71, 0.94];
        let w = unit(sub(b, a));
        let u = unit(cross(w, if w[2].abs() > 0.9 { [1., 0., 0.] } else { [0., 0., 1.] }));
        let v = cross(w, u);
        let cap = |end: V, r: f64, out: f64| CAP.map(|o| (add(end, w, out * r * o), r * (1. - o * o).sqrt()));
        let (first, last) = (cap(a, ra, -1.), cap(b, rb, 1.));
        let rings: Vec<(V, f64)> = first.into_iter().rev().chain(last).collect();
        let point = |(c, r): (V, f64), i: usize| {
            let (s, co) = (i as f64 / sides as f64 * TAU).sin_cos();
            add(add(c, u, r * co), v, r * s)
        };
        for pair in rings.windows(2) {
            for i in 0..sides {
                self.quad([point(pair[0], i), point(pair[0], i + 1), point(pair[1], i + 1), point(pair[1], i)], what, colour);
            }
        }
        for end in [rings[0], rings[rings.len() - 1]] {
            for i in 0..sides {
                self.triangles.push(Triangle { corners: [end.0, point(end, i), point(end, i + 1)], what, colour });
            }
        }
    }

    /// `k`: how large the figure is, beside one of 1.72 m.
    fn person(&mut self, i: usize, body: &Body, k: f64, grip: Option<V>, colour: Rgb) {
        let Stance { at, z, turn, pose, .. } = body.stance;
        let (ahead, left) = ways(turn);
        let sits = pose == Pose::Sits;
        let ground = if sits { 0. } else { z };
        let p = |side: f64, fwd: f64, up: f64| add(add([at[0], at[1], ground + up], left, side * k), ahead, fwd * k);
        let (skin, head) = (What::Body(i), What::Head(i));
        let mut limb = |a: (V, f64), b: (V, f64)| self.limb(a, b, 12, skin, colour);

        if pose == Pose::Lies {
            let up = 0.14;
            limb((p(0., 0.05, up), 0.15), (p(0., -0.42, up), 0.17));
            for m in [-1., 1.] {
                limb((p(m * 0.1, 0.05, up), 0.085), (p(m * 0.11, 0.82, up - 0.05), 0.05));
                limb((p(m * 0.22, -0.4, up), 0.055), (p(m * 0.24, 0.12, up - 0.04), 0.04));
            }
            self.heads.push((i, p(0., -0.75, up + 0.02), None));
            self.limb((p(0., -0.72, up + 0.02), 0.1), (p(0., -0.78, up + 0.02), 0.105), 12, head, colour);
            self.limb((p(0., -0.75, up + 0.1), 0.03), (p(0., -0.75, up + 0.16), 0.024), 6, head, colour);
            for m in [-1., 1.] {
                self.limb((p(m * 0.042, -0.8, up + 0.112), 0.014), (p(m * 0.042, -0.805, up + 0.112), 0.014), 6, head, EYE);
            }
            return;
        }

        let on_ground = sits && z < 0.25;
        let hip = if sits { z + 0.09 } else { 0.9 * k };
        let neck = hip + 0.5 * k;
        let swing = body.stride.map_or(0., |stride| stride.sin() * 0.26);
        limb((p(0., 0., hip + 0.04), 0.15 * k), (p(0., 0., neck - 0.06), 0.17 * k));
        limb((p(-0.15, 0., neck - 0.03), 0.08 * k), (p(0.15, 0., neck - 0.03), 0.08 * k));
        limb((p(0., 0., neck), 0.05 * k), (p(0., 0.01, neck + 0.1), 0.05 * k));
        for m in [-1., 1.] {
            let (knee, foot) = if on_ground {
                (p(m * 0.16, 0.36, hip + 0.3), p(m * 0.14, 0.62, hip - 0.03))
            } else if sits {
                (p(m * 0.11, 0.42, hip + 0.02), p(m * 0.11, 0.36, (hip - 0.44).max(0.06)))
            } else {
                (p(m * 0.1, m * swing * 0.6, 0.47 * k), p(m * 0.1, m * swing, 0.07))
            };
            limb((p(m * 0.1, 0., hip), 0.085 * k), (knee, 0.062 * k));
            limb((knee, 0.06 * k), (foot, 0.045 * k));
            limb((foot, 0.045), (add(foot, ahead, 0.14), 0.04));
            let shoulder = p(m * 0.19, 0., neck - 0.03);
            let (elbow, hand) = if let Some(grip) = grip.filter(|_| m < 0.) {
                let to = sub(grip, shoulder);
                let hand = add(shoulder, unit(to), length(to).min(0.64 * k));
                (add(mix3(shoulder, hand, 0.5), [0., 0., -1.], 0.08 * k), hand)
            } else if sits {
                (p(m * 0.27, 0.1, neck - 0.25), p(m * 0.15, 0.34, neck - 0.29))
            } else {
                (p(m * 0.25, -m * swing * 0.4 - 0.02, neck - 0.28 * k), p(m * 0.24, -m * swing * 0.8 + 0.06, neck - 0.53 * k))
            };
            limb((shoulder, 0.055 * k), (elbow, 0.045 * k));
            limb((elbow, 0.043 * k), (hand, 0.04 * k));
        }
        self.heads.push((i, p(0., 0.02, neck + 0.235 * k), Some(turn)));
        self.limb((p(0., 0.02, neck + 0.2 * k), 0.1 * k), (p(0., 0.02, neck + 0.27 * k), 0.105 * k), 12, head, colour);
        self.limb((p(0., 0.1, neck + 0.23 * k), 0.03), (p(0., 0.17, neck + 0.2 * k), 0.024), 6, head, colour);
        for m in [-1., 1.] {
            let eye = |fwd| (p(m * 0.042, fwd, neck + 0.262 * k), 0.014 * k);
            self.limb(eye(0.112), eye(0.117), 6, head, EYE);
        }
    }

    /// On the plan: an arrow in front of somebody, which shows where they look.
    pub(crate) fn arrow(&mut self, person: usize, body: &Body, colour: Rgb) {
        let (at, (ahead, left)) = (body.stance.at, ways(body.stance.turn));
        let p = |side: f64, fwd: f64| add(add([at[0], at[1], 2.5], left, side), ahead, fwd);
        self.triangles.push(Triangle { corners: [p(-0.17, 0.42), p(0.17, 0.42), p(0., 0.72)], what: What::Body(person), colour });
    }
}
