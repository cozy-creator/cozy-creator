//! Where each row lies, as the turns that its queries and keys take.
//!
//! A row has a place in time, line and column. Each of the three turns `head_dim / 8` pairs of a head's numbers, so the last quarter of
//! them isn't turned. Lines and columns count from the picture's middle. The sound's rows lie along the picture's latent frames, eight to
//! one, and the words before them.

use strassen::prelude::*;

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

    /// Picture, sound, text.
    fn places(&self) -> Vec<[f32; 3]> {
        let [frames, lines, columns] = self.picture;
        let middle = |n: usize| (n as f32 - 1.0) / 2.0;
        let mut places = Vec::with_capacity(self.total());
        for frame in 0..frames {
            for line in 0..lines {
                places.extend((0..columns).map(|column| [frame as f32, line as f32 - middle(lines), column as f32 - middle(columns)]));
            }
        }
        // From the first latent frame to the last that the sound reaches.
        let reach = (self.sound.saturating_sub(1) / 8) as f32 / (self.sound.max(2) - 1) as f32;
        places.extend((0..self.sound).map(|row| [row as f32 * reach, 0.0, 0.0]));
        // The maker stretches the words' places by `(1 - 1) / (n - 1)`, so they all lie at 0; a single one isn't stretched.
        places.resize(self.total(), [if self.text == 1 { -1.0 } else { 0.0 }, 0.0, 0.0]);
        places
    }

    /// `[cos, sin]`, each `[rows, 3 * head_dim / 8]` in F32.
    pub fn turns(&self, head_dim: usize) -> Result<[HostTensor; 2]> {
        let bands = head_dim / 8;
        let slowness: Vec<f32> = (0..bands).map(|i| 1.0 / 10_000_f32.powf(i as f32 / bands as f32)).collect();
        let angles: Vec<f32> = self.places().iter().flatten().flat_map(|place| slowness.iter().map(move |s| place * s)).collect();
        let table = |of: fn(f32) -> f32| HostTensor::from_f32(&angles.iter().map(|a| of(*a)).collect::<Vec<_>>(), [self.total(), 3 * bands]);
        Ok([table(f32::cos)?, table(f32::sin)?])
    }
}
