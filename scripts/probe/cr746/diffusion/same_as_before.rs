//! TEMPORARY, never committed: the new rules against the old ones on random clips and pictures.
use super::*;
use super::pcrg::*;
use super::spatial_prune::*;

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13; *state ^= *state >> 7; *state ^= *state << 17; *state
}

#[test]
fn clips() {
    let cfg = PcrgPruneConfig {
        anchor_every_frames: 8, l2_rel_threshold: 0.08, min_keep_ratio: 0.20, max_keep_ratio: 0.65, preserve_first_frame: true,
        preserve_last_frame: false, spatial_detail_sensitivity: 1.5, spatial_flat_floor: 0.10, auto_noise_floor_multiplier: 1.90,
        max_auto_threshold: 0.65, tile_size: 8, rgb_delta_threshold: 0.060, rgb_spatial_detail_sensitivity: 1.2,
        rgb_spatial_flat_floor: 0.05, rgb_detail_weight_cap: 2.0, tile_score_quantile: 0.75, require_rgb_guide: false,
    };
    for all in 0..200_000 { let grid = [0..all]; let _ = &grid;
        assert_eq!(cfg.kept_range(all), (all.div_ceil(5), (all * 13).div_ceil(20)), "{all}"); }
    let s = &mut 0x1234_5678_9abc_def1_u64;
    let mut ends = [0; 3];
    for _ in 0..400 {
        let (rows, columns) = (3 + next(s) as usize % 22, 3 + next(s) as usize % 30);
        let (height, width) = (rows * (4 + next(s) as usize % 13) + next(s) as usize % 3, columns * (4 + next(s) as usize % 13) + next(s) as usize % 3);
        let latent = 2 + next(s) as usize % 24;
        ends[compare(s, &cfg, rows, columns, width, height, latent)] += 1;
    }
    eprintln!("clips: {} at the most, {} at the fewest, {} between", ends[0], ends[1], ends[2]);
    assert!(ends.iter().all(|&n| n > 20));
}

/// H3's own size, 32 pixels for each token.
#[test]
fn clips_of_h3() {
    let cfg = PcrgPruneConfig {
        anchor_every_frames: 8, l2_rel_threshold: 0.08, min_keep_ratio: 0.20, max_keep_ratio: 0.65, preserve_first_frame: true,
        preserve_last_frame: false, spatial_detail_sensitivity: 1.5, spatial_flat_floor: 0.10, auto_noise_floor_multiplier: 1.90,
        max_auto_threshold: 0.65, tile_size: 8, rgb_delta_threshold: 0.060, rgb_spatial_detail_sensitivity: 1.2,
        rgb_spatial_flat_floor: 0.05, rgb_detail_weight_cap: 2.0, tile_score_quantile: 0.75, require_rgb_guide: false,
    };
    let s = &mut 0x0fed_cba9_8765_4321_u64;
    let mut ends = [0; 3];
    for round in 0..60 {
        let (rows, columns, latent) = if round < 6 { (24, 42, 37) } else { (4 + next(s) as usize % 21, 4 + next(s) as usize % 21, 2 + next(s) as usize % 18) };
        ends[compare(s, &cfg, rows, columns, columns * 32, rows * 32, latent)] += 1;
    }
    eprintln!("clips of H3's size: {} at the most, {} at the fewest, {} between", ends[0], ends[1], ends[2]);
}

/// The same tokens from both? 0 where the clip keeps the most there may be, 1 the fewest, 2 between.
fn compare(s: &mut u64, cfg: &PcrgPruneConfig, rows: usize, columns: usize, width: usize, height: usize, latent: usize) -> usize {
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
    if new.len() < fewest + 64 { 1 } else if new.len() + 64 > most { 0 } else { 2 }
}

#[test]
fn margins() {
    let s = &mut 0x9876_5432_1fed_cba1_u64;
    let (mut whole, mut cut) = (0, 0);
    for round in 0..3000 {
        let (rows, columns, token) = (1 + next(s) as usize % 30, 1 + next(s) as usize % 30, 4 + next(s) as usize % 9);
        let (width, height) = (columns * token, rows * token);
        let dark = next(s) % 60;
        let colours: Vec<[u8; 3]> = (0..rows * columns).map(|_| if next(s) % 100 < dark { [next(s) as u8, next(s) as u8, next(s) as u8] }
            else { let base = 236 + next(s) % 20; [0, 1, 2].map(|_| (base + next(s) % 5).min(255) as u8) }).collect();
        let rgb: Vec<u8> = (0..width * height).flat_map(|at| colours[at / width / token * columns + at % width / token]).collect();
        let guide = SpatialRgbGuide::from_rgb8(&rgb, width, height, rows, columns).unwrap();
        let old = prune_white_margin_tokens_guide(&guide, &WhiteMarginPruneConfig::default()).unwrap();
        let new = cut_white_margins(&guide).unwrap();
        assert_eq!(new, KeptTokens::from_mask(&old.kept_mask), "round {round}");
        assert_eq!(new.is_all(), !old.activated);
        if new.is_all() { whole += 1 } else { cut += 1 }
    }
    eprintln!("margins: {whole} whole, {cut} cut");
    assert!(whole > 100 && cut > 100);
}

#[test]
fn time() {
    let ranges: Vec<std::ops::Range<usize>> = (0..107).map(|t| { let (b, r) = (t / 5 * 17, t % 5); if r == 0 { b..b + 1 } else { b + 1 + (r - 1) * 4..b + 1 + r * 4 } }).collect();
    let rgb = vec![77u8; 362 * 1344 * 768 * 3];
    let at = std::time::Instant::now();
    let kept = thin_clip(&ClipGrid { rows: 24, columns: 42, encoded_from: &ranges }, &rgb, 1344, 768).unwrap();
    eprintln!("new: {:?} for 15 s, {} kept", at.elapsed(), kept.len());
    let at = std::time::Instant::now();
    let pairs: Vec<(usize, usize)> = ranges.iter().map(|r| (r.start, r.end)).collect();
    PcrgRgbVideoGuide::from_rgb8_with_frame_ranges(&rgb, 362, 768, 1344, 24, 42, &pairs).unwrap();
    eprintln!("old: {:?}", at.elapsed());
}
