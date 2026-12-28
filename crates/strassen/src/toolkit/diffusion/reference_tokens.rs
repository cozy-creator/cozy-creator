//! Which tokens of a reference a model reads (`cr-746`).
//!
//! A rule looks at a reference's pixels and answers with [`KeptTokens`]: [`thin_clip`](super::thin_clip) for the still parts of a
//! clip, [`cut_white_margins`](super::cut_white_margins) for the white around a character sheet. The model takes the kept rows of
//! everything it has one row per token of, and builds its sequence from those.

use crate::{Error, Result};

/// The tokens of one reference that a model reads, in their own order.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct KeptTokens {
    of: usize,
    /// Ascending: the makers' sparse attention computes with blocks of consecutive tokens, so another order changes the video even
    /// where nothing is left out (#6226).
    indices: Vec<u32>,
}

impl KeptTokens {
    /// Every one of `of` tokens.
    pub fn all(of: usize) -> Self {
        Self { of, indices: (0..of as u32).collect() }
    }

    /// The tokens that `keep` marks.
    pub fn from_mask(keep: &[bool]) -> Self {
        Self { of: keep.len(), indices: (0..keep.len() as u32).filter(|&at| keep[at as usize]).collect() }
    }

    pub fn len(&self) -> usize {
        self.indices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// How many tokens the whole reference has.
    pub fn of(&self) -> usize {
        self.of
    }

    pub fn is_all(&self) -> bool {
        self.indices.len() == self.of
    }

    /// Where the kept tokens lie in the whole reference, for `Ops::gather_rows`.
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// The kept rows of `rows`, which holds `width` values for each token of the whole reference: its latents, positions, time steps.
    pub fn rows<T: Copy>(&self, rows: &[T], width: usize) -> Result<Vec<T>> {
        if width == 0 || rows.len() != self.of * width {
            return Err(Error::Config(format!(
                "{} values aren't {} tokens of {width}",
                rows.len(),
                self.of
            )));
        }
        let mut kept = Vec::with_capacity(self.indices.len() * width);
        for &at in &self.indices {
            kept.extend_from_slice(&rows[at as usize * width..][..width]);
        }
        Ok(kept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_rows_are_the_references_own_in_their_order() {
        let kept = KeptTokens::from_mask(&[true, false, true, true, false]);
        assert_eq!((kept.len(), kept.of(), kept.is_all(), kept.indices()), (3, 5, false, &[0, 2, 3][..]));
        assert_eq!(kept.rows(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 2).unwrap(), [0, 1, 4, 5, 6, 7]);
        assert!(kept.rows(&[0; 9], 2).is_err() && kept.rows(&[0; 0], 0).is_err());

        let all = KeptTokens::all(5);
        assert_eq!(all, KeptTokens::from_mask(&[true; 5]));
        assert_eq!(all.rows(&['a', 'b', 'c', 'd', 'e'], 1).unwrap(), ['a', 'b', 'c', 'd', 'e']);
    }
}
