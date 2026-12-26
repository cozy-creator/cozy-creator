//! A Character's two sheets as one picture, for a model that draws a person once for each picture it gets (cm-016).

use crate::resize::{CropRegion, RoundingMode, resize_lanczos_rgba8_premultiplied};
use crate::{Result, crop_rgba8};

const HEIGHT: usize = 1024;

/// The body sheets of 24 December 2026 were drawn whole in this size, both views in one picture, and the front one may cross the middle.
const DRAWN_WHOLE: (u32, u32) = (2048, 2048);

/// The views it takes: the calm face, which is the left half of the face sheet, and the body from the front and from behind, the halves of
/// the body sheet. `workflows/character` puts both together so, whatever their shape is once the white around the figure is trimmed.
fn views(face: (u32, u32), body: (u32, u32)) -> (CropRegion, Vec<CropRegion>) {
    let whole = |(w, h): (u32, u32)| CropRegion { x: 0, y: 0, width: w as usize, height: h as usize };
    let halves = |sheet| {
        let all = whole(sheet);
        let left = all.width / 2;
        [CropRegion { width: left, ..all }, CropRegion { x: left, width: all.width - left, ..all }]
    };
    (halves(face)[0], if body == DRAWN_WHOLE { vec![whole(body)] } else { halves(body).to_vec() })
}

/// The width that `view` has at `height`.
fn width_at(view: CropRegion, height: usize) -> usize {
    ((view.width * height) as f64 / view.height.max(1) as f64).round().max(1.0) as usize
}

fn columns(face: CropRegion, body: &[CropRegion]) -> (usize, usize) {
    let views = body.iter().map(|view| width_at(*view, HEIGHT / body.len()));
    (width_at(face, HEIGHT), views.max().unwrap_or(0))
}

/// The size of [`character_picture`].
pub fn character_picture_size(face: (u32, u32), body: (u32, u32)) -> (u32, u32) {
    let (face, body) = views(face, body);
    let (left, right) = columns(face, &body);
    ((left + right) as u32, HEIGHT as u32)
}

/// The calm face large, and beside it the body from the front above the body from behind. In RGBA, each sheet with its width and height.
pub fn character_picture((face, face_size): (&[u8], (u32, u32)), (body, body_size): (&[u8], (u32, u32))) -> Result<(Vec<u8>, (u32, u32))> {
    let (face_view, body_views) = views(face_size, body_size);
    let (left, right) = columns(face_view, &body_views);
    let row = (left + right) * 4;
    let mut picture = vec![255u8; row * HEIGHT];
    let mut put = |sheet: &[u8], (w, h): (u32, u32), view: CropRegion, x: usize, y: usize, width: usize, height: usize| -> Result<()> {
        let cut = crop_rgba8(sheet, w as usize, h as usize, view)?;
        let cut = resize_lanczos_rgba8_premultiplied(&cut, view.width, view.height, width, height, RoundingMode::TiesToEven)?;
        for (n, line) in cut.chunks_exact(width * 4).enumerate() {
            picture[(y + n) * row + x * 4..][..width * 4].copy_from_slice(line);
        }
        Ok(())
    };
    put(face, face_size, face_view, 0, 0, left, HEIGHT)?;
    let height = HEIGHT / body_views.len();
    for (n, view) in body_views.iter().enumerate() {
        put(body, body_size, *view, left, n * height, width_at(*view, height), height)?;
    }
    Ok((picture, ((left + right) as u32, HEIGHT as u32)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: [u8; 4] = [200, 0, 0, 255];
    const GREEN: [u8; 4] = [0, 200, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 200, 255];
    const GRAY: [u8; 4] = [90, 90, 90, 255];

    fn sheet((w, h): (u32, u32), left: [u8; 4], right: [u8; 4]) -> Vec<u8> {
        (0..h).flat_map(|_| (0..w).flat_map(move |x| if x < w / 2 { left } else { right })).collect()
    }

    #[test]
    fn a_character_is_one_picture_of_the_calm_face_and_the_body_from_both_sides() {
        // The body sheet as it's stitched, 3:2, and with the white around a wide and around a slim figure trimmed.
        for (body_size, width) in [((360, 240), 384), ((284, 240), 303), ((180, 240), 192)] {
            let face_size = (400, 200);
            let (face, body) = (sheet(face_size, RED, GREEN), sheet(body_size, BLUE, GRAY));
            let (picture, size) = character_picture((&face, face_size), (&body, body_size)).unwrap();
            assert_eq!((size, character_picture_size(face_size, body_size)), ((1024 + width, 1024), size));
            let at = |x: u32, y: usize| <[u8; 4]>::try_from(&picture[(y * size.0 as usize + x as usize) * 4..][..4]).unwrap();
            assert_eq!([at(10, 10), at(1000, 1000)], [RED; 2]);
            assert_eq!([at(1040, 10), at(size.0 - 10, 500)], [BLUE; 2], "{body_size:?}");
            assert_eq!([at(1040, 530), at(size.0 - 10, 1010)], [GRAY; 2], "{body_size:?}");
            assert!(!picture.as_chunks::<4>().0.contains(&GREEN), "the smiling half stays out");
        }
    }

    #[test]
    fn a_body_sheet_drawn_whole_isnt_cut_through() {
        let body = sheet(DRAWN_WHOLE, BLUE, GRAY);
        let (picture, size) = character_picture((&sheet((400, 200), RED, GREEN), (400, 200)), (&body, DRAWN_WHOLE)).unwrap();
        assert_eq!(size, (2048, 1024));
        let at = |x: usize| <[u8; 4]>::try_from(&picture[(500 * 2048 + x) * 4..][..4]).unwrap();
        assert_eq!([at(1100), at(2000)], [BLUE, GRAY]);
    }
}
