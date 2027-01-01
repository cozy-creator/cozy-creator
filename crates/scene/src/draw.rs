use strassen_media::RgbImage;

use crate::figures::{Mesh, Triangle};
use crate::vector::{V, cross, dot, mix3, sub, unit};
use crate::{Camera, Checked, Rgb};

const BACKGROUND: Rgb = [236, 233, 226];
/// Nothing nearer than this is seen, in metres.
const NEAR: f64 = 0.08;

impl Checked {
    /// A room at second `t`, as the camera sees it. `room` is one of the Scene's, or this panics.
    pub fn draw(&self, room: usize, t: f64, camera: &Camera, width: usize, height: usize) -> RgbImage {
        let mesh = Mesh::of(self, &self.now(room, t), room, camera.pos);
        Drawing::of(&mesh, View::new(camera, width, height)).picture(&mesh)
    }
}

/// A camera and the picture it takes.
pub(crate) struct View {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pos: V,
    ahead: V,
    right: V,
    up: V,
    /// The point straight ahead.
    middle: [f64; 2],
    /// Points of the picture for a metre a metre away, across and down.
    scale: [f64; 2],
}

impl View {
    pub(crate) fn new(camera: &Camera, width: usize, height: usize) -> Self {
        let ahead = unit(sub(camera.aim, camera.pos));
        let side = cross(ahead, [0., 0., 1.]);
        // Straight down, the top of the picture is away.
        let right = if dot(side, side) < 1e-12 { [1., 0., 0.] } else { unit(side) };
        let middle = [width as f64 / 2., height as f64 / 2.];
        Self { width, height, pos: camera.pos, ahead, right, up: cross(right, ahead), middle, scale: [middle[1] / camera.half(); 2] }
    }

    /// The part of the picture between two of its points, drawn on that many points across and down.
    pub(crate) fn closer(&self, from: [f64; 2], to: [f64; 2], points: usize) -> Self {
        let k = [0, 1].map(|i| points as f64 / (to[i] - from[i]));
        Self { width: points, height: points, middle: [0, 1].map(|i| (self.middle[i] - from[i]) * k[i]), scale: [0, 1].map(|i| self.scale[i] * k[i]), ..*self }
    }

    /// Right, up and away, from the camera.
    pub(crate) fn seen(&self, p: V) -> V {
        let d = sub(p, self.pos);
        [dot(d, self.right), dot(d, self.up), dot(d, self.ahead)]
    }

    /// Across and down the picture, and the inverse of how far away.
    pub(crate) fn point(&self, [x, y, z]: V) -> V {
        [self.middle[0] + x / z * self.scale[0], self.middle[1] - y / z * self.scale[1], 1. / z]
    }

    /// The triangles on the picture that show this one: two, if it reaches behind the camera with one corner.
    pub(crate) fn flat(&self, corners: [V; 3]) -> impl Iterator<Item = [V; 3]> {
        let c = corners.map(|p| self.seen(p));
        let mut shape = [[0.; 3]; 4];
        let mut n = 0;
        for i in 0..3 {
            let (a, b) = (c[i], c[(i + 1) % 3]);
            if a[2] >= NEAR {
                shape[n] = self.point(a);
                n += 1;
            }
            if (a[2] >= NEAR) != (b[2] >= NEAR) {
                shape[n] = self.point(mix3(a, b, (NEAR - a[2]) / (b[2] - a[2])));
                n += 1;
            }
        }
        (2..n).map(move |i| [shape[0], shape[i - 1], shape[i]])
    }

    /// Each row of the picture that a flat triangle covers: its first point, how many, how near the first one is and how that grows.
    pub(crate) fn rows([p, q, r]: [V; 3], width: usize, height: usize, mut row: impl FnMut(usize, usize, f64, f64)) {
        let area = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
        if area.abs() < 1e-6 {
            return;
        }
        // The shares of q and of r in a point, each `a x + b y + c`.
        let q_share = [(r[1] - p[1]) / area, (p[0] - r[0]) / area];
        let r_share = [(p[1] - q[1]) / area, (q[0] - p[0]) / area];
        let least = |i: usize| p[i].min(q[i]).min(r[i]).floor().max(0.) as usize;
        let most = |i: usize, size: usize| p[i].max(q[i]).max(r[i]).ceil().clamp(0., size as f64) as usize;
        for y in least(1)..most(1, height) {
            let (dx, dy) = (0.5 - p[0], y as f64 + 0.5 - p[1]);
            let at = |share: [f64; 2]| share[0] * dx + share[1] * dy;
            let (qs, rs) = (at(q_share), at(r_share));
            let (mut from, mut to) = (least(0) as f64, most(0, width) as f64 - 1.);
            for (start, grows) in [(qs, q_share[0]), (rs, r_share[0]), (1. - qs - rs, -q_share[0] - r_share[0])] {
                if grows > 0. {
                    from = from.max((-start / grows).ceil());
                } else if grows < 0. {
                    to = to.min((-start / grows).floor());
                } else if start < 0. {
                    to = -1.;
                }
            }
            if from <= to {
                let grows = (q[2] - p[2]) * q_share[0] + (r[2] - p[2]) * r_share[0];
                let start = p[2] + (q[2] - p[2]) * qs + (r[2] - p[2]) * rs;
                row(y * width + from as usize, (to - from) as usize + 1, start + grows * from, grows);
            }
        }
    }
}

/// Which triangle each point of a picture shows.
pub(crate) struct Drawing {
    pub(crate) view: View,
    pub(crate) near: Vec<f32>,
    shows: Vec<u32>,
}

const NOTHING: u32 = u32::MAX;

impl Drawing {
    pub(crate) fn of(mesh: &Mesh, view: View) -> Self {
        let (width, height) = (view.width, view.height);
        let mut drawing = Self { view, near: vec![0.; width * height], shows: vec![NOTHING; width * height] };
        for (i, triangle) in mesh.triangles.iter().enumerate() {
            for flat in drawing.view.flat(triangle.corners) {
                View::rows(flat, width, height, |first, many, start, grows| {
                    let (start, grows) = (start as f32, grows as f32);
                    let points = drawing.near[first..first + many].iter_mut().zip(&mut drawing.shows[first..first + many]);
                    for (x, (near, shows)) in points.enumerate() {
                        let here = start + grows * x as f32;
                        if here > *near {
                            (*near, *shows) = (here, i as u32);
                        }
                    }
                });
            }
        }
        drawing
    }

    pub(crate) fn shows<'a>(&self, point: usize, mesh: &'a Mesh) -> Option<&'a Triangle> {
        mesh.triangles.get(self.shows[point] as usize)
    }

    pub(crate) fn picture(&self, mesh: &Mesh) -> RgbImage {
        let sun = unit([-0.45, -0.75, 1.1]);
        let lit: Vec<Rgb> = (mesh.triangles.iter())
            .map(|Triangle { corners: [a, b, c], colour, .. }| {
                let n = unit(cross(sub(*b, *a), sub(*c, *a)));
                let n = if dot(n, sub(self.view.pos, *a)) < 0. { n.map(|v| -v) } else { n };
                let light = 0.66 + 0.3 * dot(n, sun).max(0.) + 0.06 * n[2];
                colour.map(|v| (f64::from(v) * light).round() as u8)
            })
            .collect();
        let data = self.shows.iter().flat_map(|&i| lit.get(i as usize).copied().unwrap_or(BACKGROUND)).collect();
        RgbImage { width: self.view.width, height: self.view.height, data }
    }
}
