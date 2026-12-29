//! Where a picture lies in another one: how far a model's result is shifted and scaled against the original it was made from.
//!
//! Edges are compared by their direction, light against dark or dark against light, so new light and most styles do no harm. The whole
//! picture at many scales gives the first guess. Then blocks look for their place, and one scale and shift per axis is taken that most of
//! them agree on. An edited part doesn't agree, and that's all it does.

use rayon::prelude::*;

/// Interleaved 8-bit pixels; of a fourth channel nothing is read.
#[derive(Debug, Clone, Copy)]
pub struct Pixels<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub channels: usize,
}

/// A point of the picture, in pixels from its upper left corner, lies at `scale * point + shift` in the other one. `[x, y]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place {
    pub scale: [f64; 2],
    pub shift: [f64; 2],
    /// How much of what has any structure lies there, 0 to 1.
    pub fits: f64,
    /// How far a block that lies there is off, the median, in pixels of the other picture. A photo turned into a painting has more.
    pub scatter: f64,
    /// How many of up to 192 blocks have anything to compare. A blank wall has none, a calm sea few: then [`Self::fits`] says little.
    pub blocks: usize,
}

/// Whether a picture lies in another one where it was expected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lies {
    /// It does.
    There,
    /// Too little has any structure to tell, on a blank wall or a calm sea. Nothing speaks against it either.
    PerhapsThere,
    /// It lies about there, but its parts scatter, as in a photo made into a painting: the place is a guess.
    AboutThere,
    /// It lies elsewhere, or isn't in the other picture at all.
    NotThere,
}

impl Place {
    /// Below it nothing of the picture is there. All pairs with the same framing have 0.39 and more. But so has a third of 72 with nothing in
    /// common, up to 0.66, and unrelated fences and walls up to 0.81: all of those lie far off, so this alone says nothing (cr-667).
    const FITS: f64 = 1.0 / 3.0;
    /// With fewer blocks to compare nothing can be said.
    const FEWEST: usize = 8;
    /// How far the parts may scatter around their common place, as a part of the longer side. In two photos made into paintings it was 0.21 and
    /// 0.33 %, in 150 others at most 0.13 % (cr-667).
    const SCATTER: f64 = 0.0017;

    /// Whether a picture of `size` lies where its upper left corner was `expected`. `within` is how far its farthest corner may be off, each
    /// direction as a part of its own side.
    pub fn lies(&self, size: [usize; 2], expected: [f64; 2], within: f64) -> Lies {
        let off = self.off(size, expected);
        if self.blocks < Self::FEWEST {
            Lies::PerhapsThere
        } else if self.fits < Self::FITS || (off[0] / size[0] as f64).hypot(off[1] / size[1] as f64) > within {
            Lies::NotThere
        } else if self.scatter > Self::SCATTER * size[0].max(size[1]) as f64 {
            Lies::AboutThere
        } else {
            Lies::There
        }
    }

    /// How far a corner of a picture of `size` lies at most from where it would be with no scale and the shift `expected`, to the side and up
    /// or down, in pixels.
    pub fn off(&self, size: [usize; 2], expected: [f64; 2]) -> [f64; 2] {
        [0, 1].map(|c| {
            let at = |end: f64| (self.scale[c] * end + self.shift[c] - end - expected[c]).abs();
            at(0.0).max(at(size[c] as f64))
        })
    }

    pub fn of(&self, point: [f64; 2]) -> [f64; 2] {
        [0, 1].map(|c| self.scale[c] * point[c] + self.shift[c])
    }
}

/// The longest side that is looked at. The shorter one then has to have at least `NARROWEST`.
const SIDE: usize = 1024;
const NARROWEST: f64 = 144.0;
const GRID: (usize, usize) = (16, 12);
/// Of a block's possible structure. A clear sky has less.
const STRUCTURE: f32 = 0.02;
/// So much alike where it's expected, a picture was found at the same place by looking everywhere, in 131 of 131 pairs. That takes twice as long (cr-667).
const MOST: f32 = 0.6;

/// Where `picture` lies in `other`. `expected` is where its upper left corner would be if nothing had moved.
///
/// It's found at scales from a half to twice, for each axis its own, and not if it's turned. Nothing is found in a picture that is less than
/// 144 pixels wide or high once the longest side of both is at most 1024: 128 by 128, or 4096 by 512.
pub fn place_of(picture: Pixels<'_>, other: Pixels<'_>, expected: [f64; 2]) -> Place {
    let nowhere = Place { scale: [1.0; 2], shift: expected, fits: 0.0, scatter: 0.0, blocks: 0 };
    let longest = picture.width.max(picture.height).max(other.width).max(other.height);
    let shrink = (longest as f64 / SIDE as f64).max(1.0);
    let unusable = |p: &Pixels<'_>| {
        (p.width.min(p.height) as f64) < NARROWEST * shrink || p.channels == 0 || p.data.len() < p.width * p.height * p.channels
    };
    if unusable(&picture) || unusable(&other) {
        return nowhere;
    }
    let ladder = |p: Pixels<'_>| {
        let full = Plane::gray(p, shrink);
        let half = full.halved();
        let quarter = half.halved();
        let small = quarter.halved();
        ([Field::of(&quarter), Field::of(&half), Field::of(&full)], small)
    };
    let ((a, small_a), (b, small_b)) = rayon::join(|| ladder(picture), || ladder(other));

    let expected = Fit { scale: [1.0; 2], shift: expected.map(|e| e / shrink / 4.0) };
    let tried = |guess: &Fit| {
        let seen = look(&a[0], &b[0], guess, 32, 12);
        agree(&seen, 1.5, &a[0]).map(|(fit, sure)| (sure / seen.len() as f32, fit))
    };
    // Where it's expected comes first: along straight lines alone other places are just as good. Nowhere else is looked at all if most of it is there.
    let mut first = tried(&expected);
    if first.is_none_or(|(sure, _)| sure < MOST) {
        for (s, x, y) in whole(&small_a, &small_b) {
            let one = tried(&Fit { scale: [s; 2], shift: [2.0 * x, 2.0 * y] });
            if one.is_some_and(|(sure, _)| first.is_none_or(|(best, _)| sure > best * 1.05)) {
                first = one;
            }
        }
    }
    // Where too little agrees, as along one straight horizon, it's looked whether the picture lies where it's expected.
    let mut fit = first.map_or(expected, |(_, fit)| fit);
    for (level, block, reach, tolerance) in [(1, 48, 6, 2.0), (2, 64, 6, 2.0), (2, 64, 4, 1.2)] {
        if reach == 6 {
            fit.shift = fit.shift.map(|t| t * 2.0);
        }
        if let Some((better, _)) = agree(&look(&a[level], &b[level], &fit, block, reach), tolerance, &a[level]) {
            fit = better;
        }
    }
    // Does it fit? A style moves edges a little, so this looks at half the size and takes what is near.
    let halved = Fit { scale: fit.scale, shift: fit.shift.map(|t| t / 2.0) };
    let seen = look(&a[1], &b[1], &halved, 32, 6);
    let mut near: Vec<f64> = seen.iter().filter(|m| m.lies(&halved)).map(|m| halved.off(m)).collect();
    near.sort_by(f64::total_cmp);
    Place {
        scale: fit.scale,
        shift: fit.shift.map(|t| t * shrink),
        fits: near.len() as f64 / seen.len().max(1) as f64,
        scatter: near.get(near.len() / 2).map_or(0.0, |off| off * 2.0 * shrink),
        blocks: seen.len(),
    }
}

struct Plane {
    w: usize,
    h: usize,
    v: Vec<f32>,
}

impl Plane {
    /// Brightness, each pixel the mean of the `shrink` by `shrink` it covers.
    fn gray(p: Pixels<'_>, shrink: f64) -> Self {
        let (w, h) = (((p.width as f64 / shrink) as usize).max(1), ((p.height as f64 / shrink) as usize).max(1));
        let spans = |n: usize, end: usize| -> Vec<Vec<(usize, f32)>> {
            (0..n)
                .map(|i| {
                    let (from, to) = (i as f64 * shrink, ((i + 1) as f64 * shrink).min(end as f64));
                    (from as usize..(to.ceil() as usize).min(end))
                        .map(|k| (k, (((k + 1) as f64).min(to) - (k as f64).max(from)) as f32 / (to - from) as f32))
                        .collect()
                })
                .collect()
        };
        let (cols, rows) = (spans(w, p.width), spans(h, p.height));
        let bright = |x: usize, y: usize| {
            let px = &p.data[(y * p.width + x) * p.channels..];
            if p.channels < 3 { f32::from(px[0]) } else { 0.299 * f32::from(px[0]) + 0.587 * f32::from(px[1]) + 0.114 * f32::from(px[2]) }
        };
        let mut v = vec![0.0; w * h];
        v.par_chunks_mut(w).zip(&rows).for_each(|(line, ys)| {
            for &(y, weight) in ys {
                for (out, xs) in line.iter_mut().zip(&cols) {
                    *out += weight * xs.iter().map(|&(x, share)| share * bright(x, y)).sum::<f32>();
                }
            }
        });
        Self { w, h, v }
    }

    fn halved(&self) -> Self {
        let (w, h) = ((self.w / 2).max(1), (self.h / 2).max(1));
        let at = |x: usize, y: usize| self.v[y.min(self.h - 1) * self.w + x.min(self.w - 1)];
        let v = (0..w * h).map(|i| { let (x, y) = (i % w * 2, i / w * 2); (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1)) / 4.0 }).collect();
        Self { w, h, v }
    }

    /// `size` of it, with each side `by` times as long.
    fn sized(&self, by: f64) -> Self {
        let (w, h) = (((self.w as f64 * by) as usize).max(1), ((self.h as f64 * by) as usize).max(1));
        let v = (0..w * h).map(|i| self.at((i % w) as f64 / by + 0.5 / by - 0.5, (i / w) as f64 / by + 0.5 / by - 0.5)).collect();
        Self { w, h, v }
    }

    fn at(&self, x: f64, y: f64) -> f32 {
        let (x, y) = (x.clamp(0.0, (self.w - 1) as f64), y.clamp(0.0, (self.h - 1) as f64));
        let (i, j, fx, fy) = (x as usize, y as usize, x.fract() as f32, y.fract() as f32);
        let v = |i: usize, j: usize| self.v[j.min(self.h - 1) * self.w + i.min(self.w - 1)];
        (v(i, j) * (1.0 - fx) + v(i + 1, j) * fx) * (1.0 - fy) + (v(i, j + 1) * (1.0 - fx) + v(i + 1, j + 1) * fx) * fy
    }

    /// 1 4 6 4 1 along both axes.
    fn softened(&self) -> Self {
        let pass = |v: &[f32], x: usize, y: usize, dx: usize, dy: usize| {
            let at = |k: isize| {
                let (x, y) = (x as isize + k * dx as isize, y as isize + k * dy as isize);
                v[y.clamp(0, self.h as isize - 1) as usize * self.w + x.clamp(0, self.w as isize - 1) as usize]
            };
            (at(-2) + at(2) + 4.0 * (at(-1) + at(1)) + 6.0 * at(0)) / 16.0
        };
        let run = |v: &[f32], dx, dy| (0..v.len()).into_par_iter().map(|i| pass(v, i % self.w, i / self.w, dx, dy)).collect::<Vec<_>>();
        Self { w: self.w, h: self.h, v: run(&run(&self.v, 1, 0), 0, 1) }
    }
}

/// For each pixel its edge's direction, doubled so that both ways along it are the same, as long as the edge stands out from those around it.
struct Field {
    w: usize,
    h: usize,
    v: Vec<[f32; 2]>,
}

impl Field {
    fn of(plane: &Plane) -> Self {
        /// Around a pixel, for how strong edges are there.
        const AROUND: usize = 20;
        let (w, h, soft) = (plane.w, plane.h, plane.softened());
        let slope: Vec<[f32; 2]> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let v = |x: usize, y: usize| soft.v[y * w + x];
                [(v((x + 1).min(w - 1), y) - v(x.saturating_sub(1), y)) / 2.0, (v(x, (y + 1).min(h - 1)) - v(x, y.saturating_sub(1))) / 2.0]
            })
            .collect();
        let strong: Vec<f32> = slope.iter().map(|[x, y]| x.hypot(*y)).collect();
        let sum = Sums::of(w, h, |i| f64::from(strong[i]));
        let v = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let (x0, y0, x1, y1) = (x.saturating_sub(AROUND), y.saturating_sub(AROUND), (x + AROUND + 1).min(w), (y + AROUND + 1).min(h));
                let around = sum.within(x0, y0, x1, y1) as f32 / ((x1 - x0) * (y1 - y0)) as f32;
                let ([gx, gy], m) = (slope[i], strong[i]);
                let weight = 1.0 / ((m + around + 0.6) * m.max(1e-6));
                [(gx * gx - gy * gy) * weight, 2.0 * gx * gy * weight]
            })
            .collect();
        Self { w, h, v }
    }

    /// This field on the grid of a picture that lies at `fit` in it.
    fn seen_from(&self, w: usize, h: usize, fit: &Fit) -> Self {
        let get = |i: isize, j: isize| if i >= 0 && j >= 0 && (i as usize) < self.w && (j as usize) < self.h { self.v[j as usize * self.w + i as usize] } else { [0.0; 2] };
        let v = (0..w * h)
            .into_par_iter()
            .map(|k| {
                let [x, y] = [(k % w) as f64, (k / w) as f64];
                let (x, y) = (fit.scale[0] * (x + 0.5) + fit.shift[0] - 0.5, fit.scale[1] * (y + 0.5) + fit.shift[1] - 0.5);
                let (i, j) = (x.floor(), y.floor());
                let (fx, fy, i, j) = ((x - i) as f32, (y - j) as f32, i as isize, j as isize);
                [0, 1].map(|c| (get(i, j)[c] * (1.0 - fx) + get(i + 1, j)[c] * fx) * (1.0 - fy) + (get(i, j + 1)[c] * (1.0 - fx) + get(i + 1, j + 1)[c] * fx) * fy)
            })
            .collect();
        Self { w, h, v }
    }

    fn sums(&self) -> Sums {
        Sums::of(self.w, self.h, |i| f64::from(self.v[i][0].powi(2) + self.v[i][1].powi(2)))
    }
}

/// The sum over any rectangle at once.
pub(crate) struct Sums {
    w: usize,
    v: Vec<f64>,
}

impl Sums {
    pub(crate) fn of(w: usize, h: usize, value: impl Fn(usize) -> f64) -> Self {
        let mut v = vec![0.0; (w + 1) * (h + 1)];
        for y in 0..h {
            let mut line = 0.0;
            for x in 0..w {
                line += value(y * w + x);
                v[(y + 1) * (w + 1) + x + 1] = v[y * (w + 1) + x + 1] + line;
            }
        }
        Self { w: w + 1, v }
    }

    pub(crate) fn within(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
        self.v[y1 * self.w + x1] - self.v[y0 * self.w + x1] - self.v[y1 * self.w + x0] + self.v[y0 * self.w + x0]
    }
}

#[derive(Debug, Clone, Copy)]
struct Fit {
    scale: [f64; 2],
    shift: [f64; 2],
}

impl Fit {
    fn off(&self, m: &Match) -> f64 {
        [0, 1].map(|c| (self.scale[c] * m.from[c] + self.shift[c] - m.to[c]).abs()).into_iter().fold(0.0, f64::max)
    }
}

/// A block's middle, where it was found, and how alike the two are, there and where `look` began.
struct Match {
    from: [f64; 2],
    to: [f64; 2],
    alike: f32,
    unmoved: f32,
}

impl Match {
    /// Whether the block lies where `fit` says, from where `look` began. Along a straight line it's as alike a little further on.
    fn lies(&self, fit: &Fit) -> bool {
        fit.off(self) < 2.5 || (self.alike > 0.5 && self.unmoved > 0.9 * self.alike)
    }
}

/// Every block of `a` that has structure, at the place in `b` where it's most alike, up to `reach` pixels from where `fit` says.
fn look(a: &Field, b: &Field, fit: &Fit, block: usize, reach: usize) -> Vec<Match> {
    let (w, h) = (a.w, a.h);
    if w < block + 4 || h < block + 4 {
        return Vec::new();
    }
    let (other, own) = (b.seen_from(w, h, fit), a.sums());
    let sums = other.sums();
    let (nx, ny) = if w >= h { GRID } else { (GRID.1, GRID.0) };
    let at = |i: usize, n: usize, side: usize| 2 + i * (side - block - 4) / (n - 1);
    (0..nx * ny)
        .into_par_iter()
        .filter_map(|k| {
            let (x, y) = (at(k % nx, nx, w), at(k / nx, ny, h));
            let here = own.within(x, y, x + block, y + block);
            if here < f64::from(STRUCTURE) * (block * block) as f64 {
                return None;
            }
            let (x0, y0) = (x.saturating_sub(reach), y.saturating_sub(reach));
            let (cols, rows) = ((x + reach).min(w - block) - x0 + 1, (y + reach).min(h - block) - y0 + 1);
            let alike: Vec<f32> = (0..cols * rows)
                .map(|s| {
                    let (u, v) = (x0 + s % cols, y0 + s / cols);
                    let there = sums.within(u, v, u + block, v + block);
                    if there < 1e-6 {
                        return 0.0;
                    }
                    let both: f32 = (0..block).map(|r| dot(&a.v[(y + r) * w + x..][..block], &other.v[(v + r) * w + u..][..block])).sum();
                    both / (here * there).sqrt() as f32
                })
                .collect();
            // Along a straight line many places are as good as each other: then the nearest.
            let nearest = |s: usize| alike[s] - 0.001 * ((x0 + s % cols).abs_diff(x) + (y0 + s / cols).abs_diff(y)) as f32;
            let best = (0..alike.len()).max_by(|&i, &j| nearest(i).total_cmp(&nearest(j)))?;
            let (bx, by) = (best % cols, best / cols);
            // The top of the parabola through the best and its two neighbours.
            let between = |before: f32, top: f32, after: f32| { let bend = before - 2.0 * top + after; if bend < 0.0 { f64::from(0.5 * (before - after) / bend) } else { 0.0 } };
            let dx = if bx > 0 && bx + 1 < cols { between(alike[best - 1], alike[best], alike[best + 1]) } else { 0.0 };
            let dy = if by > 0 && by + 1 < rows { between(alike[best - cols], alike[best], alike[best + cols]) } else { 0.0 };
            let middle = block as f64 / 2.0;
            let found = [(x0 + bx) as f64 + dx + middle, (y0 + by) as f64 + dy + middle];
            Some(Match { from: [x as f64 + middle, y as f64 + middle], to: [0, 1].map(|c| fit.scale[c] * found[c] + fit.shift[c]), alike: alike[best], unmoved: alike[(y - y0) * cols + x - x0] })
        })
        .collect()
}

fn dot(a: &[[f32; 2]], b: &[[f32; 2]]) -> f32 {
    let (a, b) = (a.as_flattened(), b.as_flattened());
    let mut lanes = [0.0_f32; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum()
}

/// The scale and shift of each axis that most blocks agree on, within `tolerance`, and how alike those are in all.
fn agree(seen: &[Match], tolerance: f64, size: &Field) -> Option<(Fit, f32)> {
    const FEWEST: usize = 6;
    let sure = |fit: &Fit| seen.iter().filter(|m| fit.off(m) < tolerance).map(|m| m.alike).sum::<f32>();
    let far = [size.w as f64 * 0.15, size.h as f64 * 0.15];
    let (_, mut fit) = (0..seen.len())
        .into_par_iter()
        .flat_map_iter(|i| (0..i).map(move |j| (&seen[i], &seen[j])))
        .filter_map(|(p, q)| {
            let apart = [0, 1].map(|c| p.from[c] - q.from[c]);
            if apart[0].abs() < far[0] || apart[1].abs() < far[1] {
                return None;
            }
            let scale = [0, 1].map(|c| (p.to[c] - q.to[c]) / apart[c]);
            let (low, high) = (scale[0].min(scale[1]), scale[0].max(scale[1]));
            if low < 0.45 || high > 2.2 || high > low * 1.04 {
                return None;
            }
            let fit = Fit { scale, shift: [0, 1].map(|c| p.to[c] - scale[c] * p.from[c]) };
            Some((sure(&fit), fit))
        })
        .max_by(|x, y| x.0.total_cmp(&y.0).then_with(|| y.1.shift[0].total_cmp(&x.1.shift[0])))?;
    for _ in 0..4 {
        let good: Vec<&Match> = seen.iter().filter(|m| fit.off(m) < tolerance).collect();
        if good.len() < FEWEST {
            return None;
        }
        for c in 0..2 {
            // The straight line through them, each as heavy as it's alike.
            let [mut n, mut x, mut y, mut xx, mut xy] = [0.0; 5];
            for m in &good {
                let weight = f64::from(m.alike);
                n += weight;
                x += weight * m.from[c];
                y += weight * m.to[c];
                xx += weight * m.from[c] * m.from[c];
                xy += weight * m.from[c] * m.to[c];
            }
            let spread = n * xx - x * x;
            if spread <= 0.0 {
                return None;
            }
            fit.scale[c] = (n * xy - x * y) / spread;
            fit.shift[c] = (y - fit.scale[c] * x) / n;
        }
    }
    (seen.iter().filter(|m| fit.off(m) < tolerance).count() >= FEWEST).then(|| (fit, sure(&fit)))
}

/// The three likeliest scales and shifts of the whole picture in the other, of 28 scales from a half to twice the size.
fn whole(a: &Plane, b: &Plane) -> impl Iterator<Item = (f64, f64, f64)> {
    const N: usize = 256;
    let spectrum = |p: &Plane| {
        let field = Field::of(p);
        let mut v = vec![[0.0; 2]; N * N];
        for y in 0..field.h.min(N / 2) {
            for x in 0..field.w.min(N / 2) {
                v[y * N + x] = field.v[y * field.w + x];
            }
        }
        let energy: f32 = v.iter().map(|[x, y]| x * x + y * y).sum();
        fourier_2d(&mut v, N, -1.0);
        (v, energy)
    };
    let mut all: Vec<(f32, f64, f64, f64)> = (0..28)
        .into_par_iter()
        .map(|i| {
            let s = 2.0_f64.powf(i as f64 / 13.5 - 1.0);
            // The larger one is made smaller, never the smaller one larger.
            let ((fa, ea), (fb, eb)) = if s < 1.0 { (spectrum(&a.sized(s)), spectrum(b)) } else { (spectrum(a), spectrum(&b.sized(1.0 / s))) };
            let mut both: Vec<[f32; 2]> = fa.iter().zip(&fb).map(|(p, q)| [p[0] * q[0] + p[1] * q[1], p[0] * q[1] - p[1] * q[0]]).collect();
            fourier_2d(&mut both, N, 1.0);
            let best = (0..N * N).max_by(|&i, &j| both[i][0].total_cmp(&both[j][0])).unwrap_or(0);
            let signed = |k: usize| if k > N / 2 { k as f64 - N as f64 } else { k as f64 };
            let back = if s < 1.0 { 1.0 } else { s };
            (both[best][0] / ((N * N) as f32 * (ea * eb).sqrt().max(1e-6)), s, signed(best % N) * back, signed(best / N) * back)
        })
        .collect();
    all.sort_by(|x, y| y.0.total_cmp(&x.0));
    all.into_iter().take(3).map(|(_, s, x, y)| (s, x, y))
}

fn fourier_2d(v: &mut Vec<[f32; 2]>, n: usize, sign: f32) {
    for _ in 0..2 {
        v.chunks_mut(n).for_each(|line| fourier(line, sign));
        *v = (0..n * n).map(|i| v[i % n * n + i / n]).collect();
    }
}

/// In place, for a power of two.
fn fourier(v: &mut [[f32; 2]], sign: f32) {
    let n = v.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            v.swap(i, j);
        }
    }
    let mut half = 1;
    while half < n {
        let turn = sign * std::f32::consts::PI / half as f32;
        let turns: Vec<[f32; 2]> = (0..half).map(|k| { let (s, c) = (turn * k as f32).sin_cos(); [c, s] }).collect();
        for part in v.chunks_mut(2 * half) {
            let (low, high) = part.split_at_mut(half);
            for ((p, q), [c, s]) in low.iter_mut().zip(high).zip(&turns) {
                let t = [q[0] * c - q[1] * s, q[0] * s + q[1] * c];
                *q = [p[0] - t[0], p[1] - t[1]];
                *p = [p[0] + t[0], p[1] + t[1]];
            }
        }
        half *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 640;
    const H: usize = 480;

    /// 400 boxes and discs at places that `seed` gives, seen at `scale` and `shift`.
    fn scene(seed: u32, scale: [f64; 2], shift: [f64; 2]) -> Vec<u8> {
        let mut state = seed;
        let mut next = |n: u32| { state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); f64::from((state >> 8) % n) };
        let things: Vec<_> = (0..400).map(|i| ([next(800) - 80.0, next(640) - 80.0], [8.0 + next(50), 8.0 + next(50)], next(256), i % 2 == 0)).collect();
        let mut out = Vec::with_capacity(W * H * 3);
        for y in 0..H {
            for x in 0..W {
                let p = [(x as f64 + 0.5 - shift[0]) / scale[0], (y as f64 + 0.5 - shift[1]) / scale[1]];
                let mut v = 128.0;
                for (at, size, bright, round) in &things {
                    let d = [0, 1].map(|c| (p[c] - at[c]) / size[c]);
                    // How far inside, in pixels, so that edges are soft over one.
                    let inside = if *round { (1.0 - d[0].hypot(d[1])) * size[0].min(size[1]) } else { (1.0 - d[0].abs()).min(1.0 - d[1].abs()) * size[0].min(size[1]) };
                    let cover = (inside + 0.5).clamp(0.0, 1.0);
                    v += (bright - v) * cover;
                }
                out.extend([v as u8; 3]);
            }
        }
        out
    }

    fn pixels(data: &[u8]) -> Pixels<'_> {
        Pixels { data, width: W, height: H, channels: 3 }
    }

    #[test]
    fn a_picture_is_found_at_its_place_although_half_of_it_was_edited_and_the_light_changed() {
        let (scale, shift) = ([1.012, 1.004], [-7.3, 11.6]);
        let picture = scene(1, [1.0; 2], [0.0; 2]);
        let (mut other, edited) = (scene(1, scale, shift), scene(2, [1.0; 2], [0.0; 2]));
        for (i, px) in other.iter_mut().enumerate() {
            *px = if i / 3 % W < W / 2 { edited[i] } else { 200 - *px / 3 };
        }
        let place = place_of(pixels(&picture), pixels(&other), [0.0; 2]);
        assert!(place.lies([W, H], shift, 0.02) == Lies::There && place.scatter < 1.0, "{place:?}");
        for corner in [[0.0, 0.0], [W as f64, 0.0], [0.0, H as f64], [W as f64, H as f64]] {
            let (is, found) = ([0, 1].map(|c| scale[c] * corner[c] + shift[c]), place.of(corner));
            assert!((is[0] - found[0]).hypot(is[1] - found[1]) < 1.0, "{corner:?} lies at {is:?}, found at {found:?}");
        }
        // The left side moved farthest, by -7.3, and the lower one, by 480 * 0.004 + 11.6.
        let [x, y] = place.off([W, H], [0.0; 2]);
        assert!((x - 7.3).abs() < 0.6 && (y - 13.5).abs() < 0.6, "{place:?}");
    }

    #[test]
    fn a_picture_is_found_in_a_larger_one_beside_where_it_was_expected() {
        let (wide, high) = (1000, 700);
        let picture = scene(1, [1.0; 2], [0.0; 2]);
        let mut other = vec![90_u8; wide * high * 3];
        for y in 0..H {
            let at = ((y + 130) * wide + 215) * 3;
            other[at..at + W * 3].copy_from_slice(&picture[y * W * 3..][..W * 3]);
        }
        let place = place_of(pixels(&picture), Pixels { data: &other, width: wide, height: high, channels: 3 }, [200.0, 110.0]);
        assert_eq!(place.lies([W, H], [215.0, 130.0], 0.001), Lies::There, "{place:?}");
        let [x, y] = place.off([W, H], [200.0, 110.0]);
        assert!((x - 15.0).abs() < 0.5 && (y - 20.0).abs() < 0.5, "{place:?}");
    }

    #[test]
    fn with_nothing_but_a_horizon_it_lies_where_it_was_expected_and_a_blank_one_has_nothing_to_compare() {
        let sea = |line: usize| -> Vec<u8> { (0..W * H * 3).map(|i| if i / 3 / W < line { 200 } else { 60 }).collect() };
        let there = place_of(pixels(&sea(200)), pixels(&sea(200)), [0.0; 2]);
        assert_eq!(there.lies([W, H], [0.0; 2], 0.001), Lies::There, "{there:?}");
        let lower = place_of(pixels(&sea(200)), pixels(&sea(212)), [0.0; 2]);
        assert!(lower.fits >= Place::FITS && (lower.of([0.0, 200.0])[1] - 212.0).abs() < 1.0 && lower.of([0.0; 2])[0].abs() < 1.0, "{lower:?}");
        let far = place_of(pixels(&sea(200)), pixels(&sea(330)), [0.0; 2]);
        assert_eq!(far.lies([W, H], [0.0; 2], 0.02), Lies::NotThere, "{far:?}");
        assert_eq!(place_of(pixels(&sea(0)), pixels(&sea(0)), [0.0; 2]).blocks, 0);
        let strip = vec![0; 128 * 128 * 3];
        let small = Pixels { data: &strip, width: 128, height: 128, channels: 3 };
        assert_eq!(place_of(small, small, [0.0; 2]).blocks, 0);
    }

    /// Two fences have nothing in common but their planks. Block by block most of one lies in the other, only not where it was.
    #[test]
    fn a_fence_isnt_found_in_another_fence() {
        let fence = |mut plank: u32| {
            let mut wide = 0;
            let light: Vec<u8> = (0..W).map(|_| { if wide == 0 { plank = plank.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); wide = 24 + (plank >> 9) % 30; } wide -= 1; if wide < 5 { 40 } else { 120 + (plank >> 16) as u8 % 90 } }).collect();
            (0..W * H).flat_map(|i| [light[i % W].saturating_add(((i * 7919) >> 5) as u8 % 9); 3]).collect::<Vec<u8>>()
        };
        let place = place_of(pixels(&fence(3)), pixels(&fence(77)), [0.0; 2]);
        assert_ne!(place.lies([W, H], [0.0; 2], 0.02), Lies::There, "{place:?}");
    }

    #[test]
    fn another_framing_is_measured_and_another_picture_has_no_place() {
        let picture = scene(1, [1.0; 2], [0.0; 2]);
        let smaller = place_of(pixels(&picture), pixels(&scene(1, [0.7; 2], [90.0, 60.0])), [0.0; 2]);
        assert!(smaller.lies([W, H], [0.0; 2], 0.02) == Lies::NotThere && smaller.fits >= Place::FITS && (smaller.scale[0] - 0.7).abs() < 0.01 && (smaller.shift[0] - 90.0).abs() < 2.0, "{smaller:?}");
        assert_eq!(place_of(pixels(&picture), pixels(&scene(2, [1.0; 2], [0.0; 2])), [0.0; 2]).lies([W, H], [0.0; 2], 0.02), Lies::NotThere);
    }
}
