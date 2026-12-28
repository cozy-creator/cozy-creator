//! TEMPORARY, never committed: the new rules against the old ones on random clips and pictures.
use super::*;
use super::pcrg::*;
use super::spatial_prune::*;

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13; *state ^= *state >> 7; *state ^= *state << 17; *state
}

/// The rule as it was judged (cr-685, `claude/trial-cr685-rules`), for tiles of 8 tokens, on H3's clips of 5, 10 and 15 s and random ones.
#[test]
fn as_judged() {
    let cfg = PcrgPruneConfig {
        anchor_every_frames: 8, l2_rel_threshold: 0.06, min_keep_ratio: 0.0, max_keep_ratio: 1.0, preserve_first_frame: true, preserve_last_frame: true,
        spatial_detail_sensitivity: 3.0, spatial_flat_floor: 0.08, auto_noise_floor_multiplier: 1.85, max_auto_threshold: 0.58, tile_size: 8,
        rgb_delta_threshold: 0.045, rgb_spatial_detail_sensitivity: 1.5, rgb_spatial_flat_floor: 0.04, rgb_detail_weight_cap: 2.5,
        tile_score_quantile: 0.80, require_rgb_guide: true,
    };
    let s = &mut 0x0fed_cba9_8765_4321_u64;
    let mut shares: Vec<f64> = Vec::new();
    for round in 0..160 {
        let latent = match round { 0..12 => 37, 12..15 => 72, 15..17 => 107, _ => 2 + next(s) as usize % 40 };
        let (rows, columns) = if round < 17 { (24, 42) } else { let short = 22 + next(s) as usize % 3; let long = short + next(s) as usize % 20; if next(s) % 2 == 0 { (short, long) } else { (long, short) } };
        let pixels = if round < 17 { 32 } else { 6 + next(s) as usize % 20 };
        shares.push(compare(s, &cfg, rows, columns, columns * pixels, rows * pixels, latent));
    }
    shares.sort_by(f64::total_cmp);
    eprintln!("as judged: {} clips the same; share kept from {:.2} to {:.2}, median {:.2}", shares.len(), shares[0], shares[159], shares[80]);
}

/// The same tokens from both? What share stays.
fn compare(s: &mut u64, cfg: &PcrgPruneConfig, rows: usize, columns: usize, width: usize, height: usize, latent: usize) -> f64 {
    let ranges: Vec<std::ops::Range<usize>> = (0..latent).map(|t| { let (b, r) = (t / 5 * 17, t % 5); if r == 0 { b..b + 1 } else { b + 1 + (r - 1) * 4..b + 1 + r * 4 } }).collect();
    let frames = ranges.last().unwrap().end;
    // Blocks that move by their own amounts over a still ground with noise.
    let noise = next(s) % 12; let speed = next(s) % 60; let share = next(s) % 100;
    let block = 1 + next(s) as usize % (width / columns * 8);
    let across = width / block + 1;
    let seeds: Vec<u64> = (0..(height / block + 1) * across).map(|_| next(s)).collect();
    let mut rgb = Vec::with_capacity(frames * height * width * 3);
    for f in 0..frames { for y in 0..height { for x in 0..width {
        let seed = seeds[(y / block) * across + x / block];
        let moving = seed % 100 < share;
        for c in 0..3u64 {
            let base = (seed >> (8 * (c + 1))) & 255;
            let m = if moving { (f as u64 * (seed >> 40) % 7 * speed) / 6 } else { 0 };
            let n = if noise > 0 { next(s) % noise } else { 0 };
            rgb.push(((base + m + n) % 256) as u8);
        }
    }}}
    let pairs: Vec<(usize, usize)> = ranges.iter().map(|r| (r.start, r.end)).collect();
    let guide = PcrgRgbVideoGuide::from_rgb8_with_frame_ranges(&rgb, frames, height, width, rows, columns, &pairs).unwrap();
    let old = prune_static_video_tokens_2d_with_rgb_guide(&vec![0.5; latent * rows * columns], latent, rows, columns, 1, None, Some(&guide), cfg).unwrap();
    let grid = ClipGrid { rows, columns, encoded_from: &ranges };
    let new = thin_clip(&grid, &rgb, width, height).unwrap();
    assert_eq!(new, KeptTokens::from_mask(&old.keep_mask), "{rows}x{columns} {width}x{height} {latent}");
    let (fewest, most) = thin_clip_range(&grid);
    assert!((fewest..=most).contains(&new.len()));
    new.len() as f64 / new.of() as f64
}
