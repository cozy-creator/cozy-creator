//! Leaves the white around a character sheet out of what a model reads (`cr-677`): H3 paints white backgrounds if it reads much of it.

use super::spatial_prune::SpatialRgbGuide;
use super::KeptTokens;
use crate::{Error, Result};

// Studio white, by a token's mean colour: no channel under 240 of 255, their mean at least 242, and at most 12 between them, so a pale
// sky or a cream wall isn't white. `ROUNDING` is for means that lie right on a limit.
const ROUNDING: f32 = 1e-5;
const DARKEST_CHANNEL: f32 = 240.0 / 255.0 - ROUNDING;
const DARKEST_MEAN: f32 = 242.0 / 255.0 - ROUNDING;
const MOST_TINT: f32 = 12.0 / 255.0 + ROUNDING;
/// White with more detail than this has something in it.
const MOST_DETAIL: f32 = 0.02;
/// Only a picture with a margin of at least a quarter of its tokens is a sheet.
const SMALLEST_MARGIN: usize = 4;

/// The tokens to read of a picture: all but the white that reaches in from its edges. One token of it stays around what's drawn, for
/// hair and light clothes, and white inside of a figure stays as it isn't connected to the edge.
pub fn cut_white_margins(picture: &SpatialRgbGuide) -> Result<KeptTokens> {
    let (rows, columns) = (picture.height, picture.width);
    let tokens = rows * columns;
    if picture.mean_rgb.len() != tokens || picture.intra_detail.len() != tokens {
        return Err(Error::Config(format!(
            "{} colours aren't {rows} x {columns} tokens",
            picture.mean_rgb.len()
        )));
    }
    let white = |token: usize| {
        let [r, g, b] = picture.mean_rgb[token];
        let (darkest, lightest) = (r.min(g).min(b), r.max(g).max(b));
        darkest >= DARKEST_CHANNEL
            && (r + g + b) / 3.0 >= DARKEST_MEAN
            && lightest - darkest <= MOST_TINT
            && picture.intra_detail[token] < MOST_DETAIL
            && picture.mean_alpha.as_ref().is_none_or(|alpha| alpha[token] >= 0.98)
    };

    let at_edge = |token: &usize| {
        let (row, column) = (token / columns, token % columns);
        row == 0 || row + 1 == rows || column == 0 || column + 1 == columns
    };
    let (mut margin, mut seen) = (vec![false; tokens], vec![false; tokens]);
    for start in (0..tokens).filter(at_edge) {
        if seen[start] || !white(start) {
            continue;
        }
        seen[start] = true;
        let mut region = vec![start];
        let mut next = 0;
        while let Some(&token) = region.get(next) {
            next += 1;
            let (row, column) = (token / columns, token % columns);
            let beside = [
                (row > 0).then(|| token - columns),
                (row + 1 < rows).then_some(token + columns),
                (column > 0).then(|| token - 1),
                (column + 1 < columns).then_some(token + 1),
            ];
            for token in beside.into_iter().flatten() {
                if !seen[token] && white(token) {
                    seen[token] = true;
                    region.push(token);
                }
            }
        }
        // White that reaches the bottom but no edge of the upper half is clothes running out of the picture. The margin around somebody
        // reaches the upper half, or in a lower row of portraits ends at the shoulders.
        let upper = region.iter().any(|token| at_edge(token) && token / columns < rows.div_ceil(2));
        let bottom = region.iter().any(|token| token / columns + 1 == rows);
        if upper || !bottom {
            region.into_iter().for_each(|token| margin[token] = true);
        }
    }
    let size = margin.iter().filter(|&&margin| margin).count();
    if size * SMALLEST_MARGIN < tokens || size == tokens {
        return Ok(KeptTokens::all(tokens));
    }

    let beside_drawing = |token: usize| {
        let (row, column) = (token / columns, token % columns);
        (row.saturating_sub(1)..(row + 2).min(rows))
            .any(|y| (column.saturating_sub(1)..(column + 2).min(columns)).any(|x| !margin[y * columns + x]))
    };
    Ok(KeptTokens::from_mask(&(0..tokens).map(beside_drawing).collect::<Vec<_>>()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: usize = 16;

    fn picture(rows: usize, columns: usize, colour: impl Fn(usize, usize) -> [u8; 3]) -> SpatialRgbGuide {
        let (width, height) = (columns * TOKEN, rows * TOKEN);
        let rgb: Vec<u8> = (0..width * height).flat_map(|at| colour(at / width / TOKEN, at % width / TOKEN)).collect();
        SpatialRgbGuide::from_rgb8(&rgb, width, height, rows, columns).unwrap()
    }

    #[test]
    fn a_sheet_keeps_its_figure_a_white_shirt_and_one_token_around() {
        let sheet = picture(24, 24, |row, column| match (row, column) {
            (9..15, 9..15) => [255; 3],
            (6..18, 7..17) => [28, 65, 50],
            _ => [252; 3],
        });
        let kept = cut_white_margins(&sheet).unwrap();
        let expected: Vec<u32> = (0..24 * 24).filter(|at| (5..19).contains(&(at / 24)) && (6..18).contains(&(at % 24))).collect();
        assert_eq!(kept.indices(), expected);
    }

    /// All of a white sheet goes but the `person` and one token around, where only `dark` is drawn dark.
    fn only_the_margin_goes(rows: usize, columns: usize, person: impl Fn(usize, usize) -> bool, dark: impl Fn(usize, usize) -> bool) {
        let sheet = picture(rows, columns, |row, column| [if dark(row, column) { 60 } else { 252 }; 3]);
        let near = |at: &u32| {
            let (row, column) = (*at as usize / columns, *at as usize % columns);
            (row.saturating_sub(1)..rows.min(row + 2)).any(|y| (column.saturating_sub(1)..columns.min(column + 2)).any(|x| person(y, x)))
        };
        let expected: Vec<u32> = (0..(rows * columns) as u32).filter(near).collect();
        assert_eq!(cut_white_margins(&sheet).unwrap().indices(), expected);
    }

    #[test]
    fn white_clothes_that_run_out_at_the_bottom_stay() {
        // Two portraits side by side: a dark head, and a white coat with a dark outline.
        let head = |row: usize, column: usize| (3..11).contains(&row) && (9..15).contains(&(column % 24));
        let coat = |row: usize, column: usize| row >= 11 && (3..21).contains(&(column % 24));
        let outline = |row, column| coat(row, column) && (row == 11 || matches!(column % 24, 3 | 20));
        only_the_margin_goes(24, 48, |y, x| head(y, x) || coat(y, x), |y, x| head(y, x) || outline(y, x));
    }

    #[test]
    fn the_margin_of_a_lower_row_of_portraits_goes() {
        // Two rows of two. Shoulders as wide as their panel shut the lower row's margin off from the upper half.
        let person = |row: usize, column: usize| row % 24 >= 14 || (4..14).contains(&(row % 24)) && (8..16).contains(&(column % 24));
        only_the_margin_goes(48, 48, person, person);
    }

    #[test]
    fn a_margin_that_is_white_only_lower_down_still_goes() {
        // Grey above, white from a third of the height down, somebody standing in it, and a white floor to both corners.
        let person = |row: usize, column: usize| (4..21).contains(&row) && (9..15).contains(&column);
        let kept = cut_white_margins(&picture(24, 24, |row, column| match (person(row, column), row) {
            (true, _) => [60; 3],
            (_, 0..8) => [230; 3],
            _ => [252; 3],
        }));
        let kept = kept.unwrap();
        assert!([23 * 24, 23 * 24 + 12, 24 * 24 - 1].iter().all(|corner| !kept.indices().contains(corner)));
        assert!((0..24 * 24).filter(|at| person(at / 24, at % 24)).all(|at| kept.indices().contains(&(at as u32))));
    }

    #[test]
    fn other_pictures_stay_whole() {
        let around_a_figure = |wall: [u8; 3]| {
            picture(16, 16, move |row, column| if (5..11).contains(&row) && (5..11).contains(&column) { [90, 65, 55] } else { wall })
        };
        for wall in [[184, 200, 180], [210, 230, 250], [245, 239, 224]] {
            assert!(cut_white_margins(&around_a_figure(wall)).unwrap().is_all(), "{wall:?}");
        }
        assert!(!cut_white_margins(&around_a_figure([250; 3])).unwrap().is_all());
        // A white sky of 3 rows in 16 is less than a quarter, and nothing would be left of an empty sheet.
        assert!(cut_white_margins(&picture(16, 16, |row, _| if row < 3 { [250; 3] } else { [65, 95, 55] })).unwrap().is_all());
        assert!(cut_white_margins(&picture(16, 16, |_, _| [255; 3])).unwrap().is_all());
    }
}
