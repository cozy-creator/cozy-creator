//! Where each row lies, as the turns that its queries and keys take.
//!
//! A row has a place in time, line and column. Each of the three turns an eighth as many pairs as a row has numbers for each head, so the
//! last quarter of a head's numbers isn't turned. Lines and columns count from the picture's middle. The sound's rows lie along the picture's latent frames, eight to
//! one, and the words before them.
//!
//! The Flagship's rows have a fourth place, in front: 0 for the picture, 1 for the sound, and the words one after another behind them. Its
//! heads have more numbers than their share of a row, so a quarter stays as it is there too. Picture and sound share a clock there.

use strassen::prelude::*;

/// Of the Flagship's clock: units a second, and rows of sound a second.
const UNITS: f32 = 5.0;
const FLAGSHIP_SOUNDS: f32 = 43.066;

/// A clip's rows by kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rows {
    /// Latent frames, lines and columns.
    pub picture: [usize; 3],
    pub sound: usize,
    pub text: usize,
}

impl Rows {
    pub fn by_kind(&self) -> [usize; 3] {
        [self.picture.iter().product(), self.sound, self.text]
    }

    /// Pictures of the video.
    pub fn pictures(&self) -> usize {
        (self.picture[0] - 1) * crate::picture::FRAMES + 1
    }

    pub fn total(&self) -> usize {
        self.by_kind().iter().sum()
    }

    /// Each latent frame's place in time, then the picture's rows by line and column from the middle.
    fn of_picture(&self, times: impl Fn(usize) -> f32) -> Vec<[f32; 3]> {
        let [frames, lines, columns] = self.picture;
        let middle = |n: usize| (n as f32 - 1.0) / 2.0;
        let mut places = Vec::with_capacity(self.total());
        for frame in 0..frames {
            for line in 0..lines {
                places.extend((0..columns).map(|column| [times(frame), line as f32 - middle(lines), column as f32 - middle(columns)]));
            }
        }
        places
    }

    /// Picture, sound, text.
    fn places(&self) -> Vec<[f32; 3]> {
        let mut places = self.of_picture(|frame| frame as f32);
        // From the first latent frame to the last that the sound reaches.
        let reach = (self.sound.saturating_sub(1) / 8) as f32 / (self.sound.max(2) - 1) as f32;
        places.extend((0..self.sound).map(|row| [row as f32 * reach, 0.0, 0.0]));
        // The maker stretches the words' places by `(1 - 1) / (n - 1)`, so they all lie at 0; a single one isn't stretched.
        places.resize(self.total(), [if self.text == 1 { -1.0 } else { 0.0 }, 0.0, 0.0]);
        places
    }

    /// The same for the Flagship, at `fps` pictures a second.
    fn flagship_places(&self, fps: f32) -> Vec<[f32; 4]> {
        let seconds = (self.pictures() as f32 / fps).max(self.sound as f32 / FLAGSHIP_SOUNDS);
        // The first latent frame is a picture by itself, the others share the rest and lie in their shares' middle.
        let share = (seconds - 1.0 / fps) / (self.picture[0].max(2) - 1) as f32;
        let time = |frame: usize| if frame == 0 { 0.0 } else { (1.0 / fps + share * (frame as f32 - 0.5)) * UNITS };
        let mut places: Vec<_> = self.of_picture(time).into_iter().map(|[t, line, column]| [0.0, t, line, column]).collect();
        places.extend((0..self.sound).map(|row| [1.0, (row as f32 + 0.5) * (seconds / self.sound as f32) * UNITS, 0.0, 0.0]));
        places.extend((0..self.text).map(|row| [(2 + row) as f32, 0.0, 0.0, 0.0]));
        places
    }

    /// `[cos, sin]`, each `[rows, 3 * share / 8]` in F32. `share` is how many of a row's numbers come to each head.
    pub fn turns(&self, share: usize) -> Result<[HostTensor; 2]> {
        tables(&self.places(), share)
    }

    /// `[cos, sin]`, each `[rows, share / 2]` in F32.
    pub fn flagship_turns(&self, fps: f32, share: usize) -> Result<[HostTensor; 2]> {
        tables(&self.flagship_places(fps), share)
    }
}

fn tables<const N: usize>(places: &[[f32; N]], share: usize) -> Result<[HostTensor; 2]> {
    let bands = share / 8;
    let slowness: Vec<f32> = (0..bands).map(|i| 1.0 / 10_000_f32.powf(i as f32 / bands as f32)).collect();
    let angles: Vec<f32> = places.iter().flatten().flat_map(|place| slowness.iter().map(move |s| place * s)).collect();
    let table = |of: fn(f32) -> f32| HostTensor::from_f32(&angles.iter().map(|a| of(*a)).collect::<Vec<_>>(), [places.len(), N * bands]);
    Ok([table(f32::cos)?, table(f32::sin)?])
}
