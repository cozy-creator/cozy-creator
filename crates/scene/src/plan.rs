use strassen_media::RgbImage;
use strassen_media::letters::glyph_5x7;

use crate::draw::{Drawing, View};
use crate::figures::Mesh;
use crate::vector::V;
use crate::{Camera, Checked, Rgb, Stance};

/// From so high up everything is seen straight from above.
const UP: f64 = 200.;
const INK: Rgb = [24, 24, 24];
const PAPER: Rgb = [250, 249, 246];

impl Checked {
    /// A room, one of the Scene's, at second `t` from above, the front below, with everybody's name and an arrow where they look, and the things' names.
    pub fn plan(&self, room: usize, t: f64, width: usize, height: usize) -> RgbImage {
        let now = self.now(room, t);
        let people = || self.people.iter().zip(&now.people).filter_map(|(p, body)| Some((p, (*body)?.stance)));
        let things = || self.things.iter().zip(&now.things).filter_map(|(thing, laid)| Some((thing, (*laid)?)));

        // A room is shown whole. Outdoors it's what stands there.
        let r = self.rooms[room];
        let (mut low, mut high) = ([-r.width / 2., -r.depth / 2.], [r.width / 2., r.depth / 2.]);
        if r.height <= 0. {
            let spots = people().map(|(_, s)| (s.at, 0.)).chain(things().map(|(thing, l)| ([l.at[0], l.at[1]], thing.size[0].max(thing.size[1]) / 2.)));
            let spots: Vec<_> = spots.collect();
            if !spots.is_empty() {
                low = [0, 1].map(|i| spots.iter().map(|(at, out)| at[i] - out - 1.).fold(f64::MAX, f64::min));
                high = [0, 1].map(|i| spots.iter().map(|(at, out)| at[i] + out + 1.).fold(f64::MIN, f64::max));
            }
        }
        let middle = [(low[0] + high[0]) / 2., (low[1] + high[1]) / 2., 0.];
        let tall = 1.12 * (high[1] - low[1]).max((high[0] - low[0]) * height as f64 / width as f64);
        let camera = Camera { pos: [middle[0], middle[1], UP], aim: middle, lens: 10.125 * UP / (tall / 2.) };

        let mut mesh = Mesh::of(self, &now, room, camera.pos);
        for (i, (person, body)) in self.people.iter().zip(&now.people).enumerate() {
            if let Some(body) = body {
                mesh.arrow(i, body, person.colour);
            }
        }
        let drawing = Drawing::of(&mesh, View::new(&camera, width, height));
        let mut labels = Labels { size: (height / 360).max(1), taken: Vec::new(), picture: drawing.picture(&mesh) };
        let point = |p: V| drawing.view.point(drawing.view.seen(p));
        for (person, stance) in people() {
            labels.write(&person.name, point([stance.at[0], stance.at[1] - 0.45, 0.]));
        }
        // A thing's name leaves the people free.
        let corner = |at: [f64; 2], out: f64| point([at[0] + out, at[1] - out, 0.]).map(|v| v.max(0.) as usize);
        for (_, Stance { at, .. }) in people() {
            let (from, to) = (corner(at, -0.3), corner(at, 0.3));
            labels.taken.push([from[0], from[1], to[0], to[1]]);
        }
        for (thing, laid) in things() {
            labels.write(&thing.name, point(laid.at));
        }
        labels.picture
    }
}

struct Labels {
    /// Points of the picture for one of a letter's.
    size: usize,
    taken: Vec<[usize; 4]>,
    picture: RgbImage,
}

impl Labels {
    /// Around `at`, or below what's written there already.
    fn write(&mut self, name: &str, at: V) {
        if name.is_empty() {
            return;
        }
        let (size, letters) = (self.size, name.chars().count());
        let (w, h) = ((letters * 6 + 3) * size, 11 * size);
        let within = |at: f64, long: usize, whole: usize| (at - long as f64 / 2.).round().clamp(0., whole.saturating_sub(long) as f64) as usize;
        let (x, mut y) = (within(at[0], w, self.picture.width), within(at[1], h, self.picture.height));
        while let Some(other) = self.taken.iter().find(|o| x < o[2] && o[0] < x + w && y < o[3] && o[1] < y + h) {
            y = other[3];
        }
        self.taken.push([x, y, x + w, y + h]);
        self.fill([x, y, x + w, y + h], PAPER);
        for (i, letter) in name.chars().enumerate() {
            for (row, bits) in glyph_5x7(letter).into_iter().enumerate() {
                for column in (0..5).filter(|column| bits & (16 >> column) != 0) {
                    let (x, y) = (x + (2 + i * 6 + column) * size, y + (2 + row) * size);
                    self.fill([x, y, x + size, y + size], INK);
                }
            }
        }
    }

    fn fill(&mut self, [left, top, right, bottom]: [usize; 4], colour: Rgb) {
        let RgbImage { width, height, data } = &mut self.picture;
        for y in top..bottom.min(*height) {
            for x in left..right.min(*width) {
                data[(y * *width + x) * 3..][..3].copy_from_slice(&colour);
            }
        }
    }
}
