//! The suite's pictures, drawn here so no one's photos are used. Coordinates run from 0 to 100, y down.
use std::path::{Path, PathBuf};

use strassen_media::encode_png_rgb;

use crate::harness::JourneyError;

const SIDE: usize = 448;
/// Samples per pixel along each axis: edges come out smooth.
const FINE: usize = 3;

type Rgb = [u8; 3];
const WHITE: Rgb = [250, 250, 250];
const BLACK: Rgb = [20, 20, 20];
const RED: Rgb = [214, 40, 40];
const GREEN: Rgb = [38, 166, 65];
const BLUE: Rgb = [32, 92, 214];
const YELLOW: Rgb = [247, 201, 37];
const ORANGE: Rgb = [247, 127, 0];
const BROWN: Rgb = [121, 76, 42];

struct Canvas(Vec<Rgb>);

impl Canvas {
    fn new(back: Rgb) -> Self {
        Self(vec![back; (SIDE * FINE).pow(2)])
    }

    fn fill(&mut self, color: Rgb, inside: impl Fn(f32, f32) -> bool) {
        let side = SIDE * FINE;
        let at = |i: usize| (i as f32 + 0.5) * 100.0 / side as f32;
        for (i, pixel) in self.0.iter_mut().enumerate() {
            if inside(at(i % side), at(i / side)) {
                *pixel = color;
            }
        }
    }

    fn rect(&mut self, color: Rgb, [x0, y0, x1, y1]: [f32; 4]) {
        self.fill(color, |x, y| x >= x0 && x <= x1 && y >= y0 && y <= y1);
    }

    fn oval(&mut self, color: Rgb, [cx, cy, rx, ry]: [f32; 4]) {
        self.fill(color, |x, y| within(x, y, [cx, cy, rx, ry]));
    }

    /// The shape `corners` enclose, by the even-odd rule.
    fn shape(&mut self, color: Rgb, corners: &[(f32, f32)]) {
        self.fill(color, |x, y| {
            let ends = corners.iter().zip(corners.iter().cycle().skip(1));
            ends.filter(|((ax, ay), (bx, by))| {
                (*ay > y) != (*by > y) && x < (bx - ax) * (y - ay) / (by - ay) + ax
            })
            .count()
                % 2
                == 1
        });
    }

    fn png(&self) -> Result<Vec<u8>, JourneyError> {
        let side = SIDE * FINE;
        let mut rgb = Vec::with_capacity(SIDE * SIDE * 3);
        for y in 0..SIDE {
            for x in 0..SIDE {
                for channel in 0..3 {
                    let samples = (0..FINE * FINE).map(|s| {
                        self.0[(y * FINE + s / FINE) * side + x * FINE + s % FINE][channel]
                    });
                    rgb.push((samples.map(usize::from).sum::<usize>() / (FINE * FINE)) as u8);
                }
            }
        }
        encode_png_rgb(&rgb, SIDE as u32, SIDE as u32)
            .map_err(|e| JourneyError::Assertion(format!("could not encode a drawing: {e}")))
    }
}

fn within(x: f32, y: f32, [cx, cy, rx, ry]: [f32; 4]) -> bool {
    ((x - cx) / rx).powi(2) + ((y - cy) / ry).powi(2) <= 1.0
}

/// The drawing `name` as a PNG.
pub(super) fn png(name: &str) -> Result<Vec<u8>, JourneyError> {
    let mut canvas = Canvas::new(WHITE);
    match name {
        "sailboat" => {
            canvas.rect([205, 232, 250], [0.0, 0.0, 100.0, 70.0]);
            canvas.rect([120, 190, 205], [0.0, 70.0, 100.0, 100.0]);
            canvas.rect(BROWN, [49.0, 12.0, 50.5, 64.0]);
            canvas.shape(BLUE, &[(52.0, 14.0), (52.0, 60.0), (80.0, 60.0)]);
            canvas.shape(BLUE, &[(47.5, 20.0), (47.5, 60.0), (25.0, 60.0)]);
            canvas.shape(
                BLUE,
                &[(18.0, 64.0), (84.0, 64.0), (74.0, 78.0), (28.0, 78.0)],
            );
        }
        "teapot" => {
            canvas.rect([222, 196, 164], [0.0, 78.0, 100.0, 100.0]);
            canvas.fill(YELLOW, |x, y| {
                within(x, y, [76.0, 54.0, 15.0, 17.0]) && !within(x, y, [76.0, 54.0, 9.5, 11.5])
            });
            canvas.shape(
                YELLOW,
                &[
                    (30.0, 66.0),
                    (30.0, 50.0),
                    (13.0, 32.0),
                    (6.0, 34.0),
                    (18.0, 60.0),
                ],
            );
            canvas.oval(YELLOW, [50.0, 57.0, 26.0, 23.0]);
            canvas.fill([214, 166, 20], |x, y| {
                within(x, y, [50.0, 36.0, 15.0, 6.0]) && y < 37.0
            });
            canvas.oval([214, 166, 20], [50.0, 27.5, 3.5, 3.5]);
            canvas.rect([214, 166, 20], [36.0, 77.0, 64.0, 80.0]);
        }
        "shapes" => {
            canvas.oval(RED, [19.0, 50.0, 12.0, 12.0]);
            canvas.rect(GREEN, [38.0, 38.0, 62.0, 62.0]);
            canvas.shape(BLUE, &[(82.0, 37.0), (95.0, 62.0), (69.0, 62.0)]);
        }
        "dots" => {
            for (x, y) in [
                (22.0, 24.0),
                (74.0, 20.0),
                (50.0, 50.0),
                (24.0, 77.0),
                (78.0, 74.0),
            ] {
                canvas.oval(BLACK, [x, y, 8.0, 8.0]);
            }
        }
        "bars" => {
            for (i, (color, top)) in [(RED, 55.0), (BLUE, 40.0), (ORANGE, 14.0), (GREEN, 66.0)]
                .into_iter()
                .enumerate()
            {
                let left = 16.0 + i as f32 * 19.0;
                canvas.rect(color, [left, top, left + 13.0, 88.0]);
            }
            canvas.rect(BLACK, [10.0, 88.0, 94.0, 89.0]);
            canvas.rect(BLACK, [10.0, 8.0, 11.0, 89.0]);
        }
        "traffic-light" => {
            canvas.rect([170, 210, 235], [0.0, 0.0, 100.0, 100.0]);
            canvas.rect([90, 90, 90], [47.0, 80.0, 53.0, 100.0]);
            canvas.rect([35, 35, 35], [34.0, 8.0, 66.0, 82.0]);
            canvas.oval([80, 25, 25], [50.0, 21.0, 9.5, 9.5]);
            canvas.oval([85, 70, 20], [50.0, 45.0, 9.5, 9.5]);
            canvas.oval([40, 240, 90], [50.0, 69.0, 9.5, 9.5]);
        }
        "digits" => {
            canvas.rect([25, 25, 25], [6.0, 22.0, 94.0, 78.0]);
            let lit = [255, 70, 50];
            // A display's 4 then 2: each lit bar as left, top, right, bottom.
            for bar in [
                [18.0, 30.0, 23.0, 52.0],
                [38.0, 30.0, 43.0, 70.0],
                [18.0, 47.5, 43.0, 52.5],
                [57.0, 30.0, 82.0, 35.0],
                [77.0, 30.0, 82.0, 52.0],
                [57.0, 47.5, 82.0, 52.5],
                [57.0, 48.0, 62.0, 70.0],
                [57.0, 65.0, 82.0, 70.0],
            ] {
                canvas.rect(lit, bar);
            }
        }
        _ => {
            return Err(JourneyError::Assertion(format!(
                "no drawing is named {name:?}"
            )));
        }
    }
    canvas.png()
}

/// The drawing `name` as a file in `dir`, written once.
pub(super) fn file(dir: &Path, name: &str) -> Result<PathBuf, JourneyError> {
    let path = dir.join(format!("{name}.png"));
    if !path.is_file() {
        std::fs::create_dir_all(dir)?;
        std::fs::write(&path, png(name)?)?;
    }
    Ok(path)
}
