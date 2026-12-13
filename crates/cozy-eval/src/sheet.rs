//! Pure-Rust PNG **Contact Sheet Generator** built strictly on `strassen-media`.
//!
//! Renders dark-theme inspection grids with zero Python/PIL and zero external font crates:
//! - Per-model track grids (`<model>_<track>.png`): paired `INPUT REF | OUTPUT` tiles for
//!   `ref`/`edit`, single tiles for `t2i`, with bright red `COPY-PASTE!` borders & badges.
//! - Cross-model / cross-checkpoint comparison strips (`compare_<item_id>.png`):
//!   `INPUT REF | Model-A | Model-B | ...` side-by-side on the same prompt.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use strassen_media::{
    RgbImage, RoundingMode, decode_image_file_rgb, resize_lanczos3_rgb8, write_image_rgb,
};

use crate::manifest::{EvalItem, EvalTrack, ModelSpec, default_model_catalog};
use crate::metrics::video::{
    VideoEvalConfig, VideoExtractionOutcome, extract_video_data, render_filmstrip,
};
use crate::runner::validate_target_label;
use crate::validity::{FailureFlag, ItemEvalScore};
use crate::{EvalError, Result};

const BG_COLOR: [u8; 3] = [18, 20, 26];
const CARD_BG: [u8; 3] = [28, 31, 40];
const PLACEHOLDER_BG: [u8; 3] = [12, 13, 18];
const TEXT_PRIMARY: [u8; 3] = [242, 244, 248];
const TEXT_MUTED: [u8; 3] = [165, 174, 190];
const TEXT_GOOD: [u8; 3] = [120, 225, 150];
const BADGE_REF: [u8; 3] = [50, 95, 180];
const BADGE_OUT: [u8; 3] = [40, 95, 165];
const BADGE_BAD: [u8; 3] = [220, 53, 69];
const BORDER_NORMAL: [u8; 3] = [56, 62, 78];

/// Layout configuration for contact sheet generation.
#[derive(Debug, Clone)]
pub struct ContactSheetConfig {
    pub paired_tile_size: usize,
    pub single_tile_size: usize,
    pub compare_tile_size: usize,
    pub padding: usize,
}

impl Default for ContactSheetConfig {
    fn default() -> Self {
        Self {
            paired_tile_size: 256,
            single_tile_size: 320,
            compare_tile_size: 240,
            padding: 12,
        }
    }
}

/// Compact score overlay data shown in a contact sheet tile footer.
#[derive(Debug, Clone, Default)]
pub struct SheetTileScore {
    pub line1: String,
    pub line2: String,
    pub is_copy_paste: bool,
    pub is_error: bool,
}

impl SheetTileScore {
    /// Format an [`ItemEvalScore`] into two crisp overlay lines and alert flags.
    pub fn from_eval(score: &ItemEvalScore) -> Self {
        if score.status != "ok" {
            return Self {
                line1: format!("STATUS: {}", score.status.to_ascii_uppercase()),
                line2: String::new(),
                is_copy_paste: false,
                is_error: true,
            };
        }

        let is_copy_paste = score.failure_flags.contains(&FailureFlag::VerbatimCopy)
            || score
                .copy_paste
                .as_ref()
                .is_some_and(|c| c.verbatim_copy_suspected);

        let mut p1 = Vec::new();
        if let Some(ref vlm) = score.vlm {
            p1.push(format!("O={:.1} SC={:.1} PQ={:.1}", vlm.overall, vlm.sc, vlm.pq));
        }
        if let Some(sim) = score.face_id.as_ref().and_then(|f| f.similarity) {
            p1.push(format!("Face={sim:.2}"));
        }
        if let Some(sub) = score.subject_sim {
            p1.push(format!("Sub={sub:.2}"));
        }
        if p1.is_empty()
            && let Some(ref vid) = score.video
        {
            p1.push(format!(
                "Mot={:.2} TSSIM={:.2} Flk={:.3}",
                vid.motion_energy, vid.mean_temporal_ssim, vid.temporal_flicker
            ));
        }
        if p1.is_empty()
            && let Some(ref cp) = score.copy_paste
        {
            p1.push(format!("SSIM={:.2}", cp.ssim_luma));
        }

        let mut p2 = Vec::new();
        if let Some(ref vid) = score.video {
            p2.push(format!(
                "Frz={:.0}% Blk={:.0}%",
                vid.frozen_frame_ratio * 100.0,
                vid.blank_frame_ratio * 100.0
            ));
            if let Some(ref aud) = vid.audio
                && aud.has_audio
                && let Some(rms) = aud.rms_dbfs
            {
                p2.push(format!("Aud={rms:.1}dB"));
            }
        }
        if let Some(ref cp) = score.copy_paste {
            p2.push(format!("SSIM={:.2} L1={:.2}", cp.ssim_luma, cp.norm_l1));
        }
        if let Some(t) = score.elapsed_s {
            p2.push(format!("{t:.1}s"));
        }
        if is_copy_paste {
            p2.push("COPY-PASTE!".to_owned());
        } else if score.failure_flags.contains(&FailureFlag::MissingFace) {
            p2.push("NO-FACE!".to_owned());
        } else if score.failure_flags.contains(&FailureFlag::DegenerateOutput) {
            p2.push("DEGENERATE!".to_owned());
        }

        Self {
            line1: if p1.is_empty() {
                "SCORED".to_owned()
            } else {
                p1.join(" | ")
            },
            line2: p2.join(" | "),
            is_copy_paste,
            is_error: !score.failure_flags.is_empty(),
        }
    }
}

/// Simple pure-Rust RGB canvas supporting rectangles, borders, image blitting, and 5x7 bitmap text.
struct Canvas {
    width: usize,
    height: usize,
    data: Vec<u8>,
}

impl Canvas {
    fn new(width: usize, height: usize, bg: [u8; 3]) -> Result<Self> {
        let w = width.max(1);
        let h = height.max(1);
        let bytes = w
            .checked_mul(h)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| EvalError::Sheet(format!("contact sheet dimensions overflow: {w}x{h}")))?;
        let mut data = vec![0u8; bytes];
        for px in data.as_chunks_mut::<3>().0 {
            *px = bg;
        }
        Ok(Self {
            width: w,
            height: h,
            data,
        })
    }

    #[inline]
    fn set_px(&mut self, x: usize, y: usize, rgb: [u8; 3]) {
        if x < self.width && y < self.height {
            let i = (y * self.width + x) * 3;
            self.data[i] = rgb[0];
            self.data[i + 1] = rgb[1];
            self.data[i + 2] = rgb[2];
        }
    }

    fn fill_rect(&mut self, x: usize, y: usize, w: usize, h: usize, rgb: [u8; 3]) {
        let x2 = x.saturating_add(w).min(self.width);
        let y2 = y.saturating_add(h).min(self.height);
        for py in y.min(self.height)..y2 {
            let row = py * self.width;
            for px in x.min(self.width)..x2 {
                let i = (row + px) * 3;
                self.data[i] = rgb[0];
                self.data[i + 1] = rgb[1];
                self.data[i + 2] = rgb[2];
            }
        }
    }

    fn stroke_rect(
        &mut self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        thickness: usize,
        rgb: [u8; 3],
    ) {
        let t = thickness.max(1);
        self.fill_rect(x, y, w, t, rgb);
        self.fill_rect(x, y.saturating_add(h.saturating_sub(t)), w, t, rgb);
        self.fill_rect(x, y, t, h, rgb);
        self.fill_rect(x.saturating_add(w.saturating_sub(t)), y, t, h, rgb);
    }

    fn blit(&mut self, src: &RgbImage, dst_x: usize, dst_y: usize) {
        for sy in 0..src.height {
            let dy = dst_y + sy;
            if dy >= self.height {
                break;
            }
            for sx in 0..src.width {
                let dx = dst_x + sx;
                if dx >= self.width {
                    break;
                }
                let si = (sy * src.width + sx) * 3;
                let di = (dy * self.width + dx) * 3;
                self.data[di] = src.data[si];
                self.data[di + 1] = src.data[si + 1];
                self.data[di + 2] = src.data[si + 2];
            }
        }
    }

    fn draw_text(
        &mut self,
        x: usize,
        y: usize,
        text: &str,
        scale: usize,
        rgb: [u8; 3],
        max_w: usize,
    ) {
        let scale = scale.max(1);
        let step_x = 6 * scale;
        let mut cursor_x = x;
        for ch in text.chars() {
            if cursor_x + 5 * scale > x + max_w {
                break;
            }
            let glyph = glyph_5x7(ch);
            for (row_idx, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits & (1 << (4 - col))) != 0 {
                        for dy in 0..scale {
                            for dx in 0..scale {
                                self.set_px(
                                    cursor_x + col * scale + dx,
                                    y + row_idx * scale + dy,
                                    rgb,
                                );
                            }
                        }
                    }
                }
            }
            cursor_x += step_x;
        }
    }

    fn draw_badge(&mut self, x: usize, y: usize, text: &str, bg: [u8; 3], scale: usize) {
        let scale = scale.max(1);
        let pad_x = 5;
        let pad_y = 3;
        let text_w = text.chars().count() * 6 * scale;
        let text_h = 7 * scale;
        self.fill_rect(x, y, text_w + pad_x * 2, text_h + pad_y * 2, bg);
        self.draw_text(x + pad_x, y + pad_y, text, scale, [255, 255, 255], text_w + 8);
    }

    fn save_png(&self, out_path: &Path) -> Result<()> {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        write_image_rgb(out_path, &self.data, self.width as u32, self.height as u32)?;
        Ok(())
    }
}

fn fit_image_or_placeholder(
    path: Option<&Path>,
    box_w: usize,
    box_h: usize,
    placeholder: &str,
) -> RgbImage {
    let box_w = box_w.max(16);
    let box_h = box_h.max(16);
    let mut tile = Canvas::new(box_w, box_h, PLACEHOLDER_BG).expect("valid bounded tile");
    let text_x = 12usize.min(box_w.saturating_sub(4));
    let text_y = (box_h / 2).saturating_sub(4);
    let text_max_w = box_w.saturating_sub(text_x.saturating_mul(2));
    let Some(p) = path else {
        tile.draw_text(text_x, text_y, placeholder, 1, BADGE_BAD, text_max_w);
        return RgbImage::new(box_w, box_h, tile.data).expect("valid tile");
    };
    if !p.exists() {
        tile.draw_text(text_x, text_y, placeholder, 1, BADGE_BAD, text_max_w);
        return RgbImage::new(box_w, box_h, tile.data).expect("valid tile");
    }
    match decode_image_file_rgb(p) {
        Ok((w, h, data)) => {
            let w = w as usize;
            let h = h as usize;
            let scale = ((box_w as f64) / (w.max(1) as f64))
                .min((box_h as f64) / (h.max(1) as f64))
                .min(1.0);
            let nw = ((w as f64 * scale).round() as usize).clamp(1, box_w);
            let nh = ((h as f64 * scale).round() as usize).clamp(1, box_h);
            let resized = if nw == w && nh == h {
                data
            } else {
                resize_lanczos3_rgb8(&data, w, h, nw, nh, RoundingMode::HalfAwayFromZero)
                    .unwrap_or(data)
            };
            if let Ok(img) = RgbImage::new(nw, nh, resized) {
                let ox = (box_w - nw) / 2;
                let oy = (box_h - nh) / 2;
                tile.blit(&img, ox, oy);
            }
        }
        Err(_) => {
            tile.draw_text(text_x, text_y, "DECODE ERR", 1, BADGE_BAD, text_max_w);
        }
    }
    RgbImage::new(box_w, box_h, tile.data).expect("valid tile")
}

fn fit_rgb_into_box(img: &RgbImage, box_w: usize, box_h: usize) -> RgbImage {
    let box_w = box_w.max(16);
    let box_h = box_h.max(16);
    let mut tile = Canvas::new(box_w, box_h, PLACEHOLDER_BG).expect("valid bounded tile");
    let scale = ((box_w as f64) / (img.width.max(1) as f64))
        .min((box_h as f64) / (img.height.max(1) as f64))
        .min(1.0);
    let nw = ((img.width as f64 * scale).round() as usize).clamp(1, box_w);
    let nh = ((img.height as f64 * scale).round() as usize).clamp(1, box_h);
    let resized = if nw == img.width && nh == img.height {
        img.data.clone()
    } else {
        resize_lanczos3_rgb8(
            &img.data,
            img.width,
            img.height,
            nw,
            nh,
            RoundingMode::HalfAwayFromZero,
        )
        .unwrap_or_else(|_| img.data.clone())
    };
    if let Ok(fitted) = RgbImage::new(nw, nh, resized) {
        let ox = (box_w - nw) / 2;
        let oy = (box_h - nh) / 2;
        tile.blit(&fitted, ox, oy);
    }
    RgbImage::new(box_w, box_h, tile.data).expect("valid tile")
}

/// Resolve an item output into a tile image: supports `.png` images, cached `.filmstrip.png`, and
/// on-demand horizontal filmstrip rendering from `.mp4` videos.
fn fit_output_media_or_placeholder(
    results_dir: &Path,
    model: &str,
    track: EvalTrack,
    item_id: &str,
    box_w: usize,
    box_h: usize,
    placeholder: &str,
) -> RgbImage {
    let base = results_dir.join(model).join(track.as_str());
    if track == EvalTrack::VideoGeneration {
        let cached_strip = base.join(format!("{item_id}.filmstrip.png"));
        if cached_strip.is_file() {
            return fit_image_or_placeholder(Some(&cached_strip), box_w, box_h, placeholder);
        }
        let mp4_path = base.join(format!("{item_id}.mp4"));
        if mp4_path.is_file() {
            if let Ok(VideoExtractionOutcome::Extracted(data)) =
                extract_video_data(&mp4_path, &VideoEvalConfig::default())
                && let Ok(strip) = render_filmstrip(&data.keyframes, 160, 0, 4)
            {
                return fit_rgb_into_box(&strip, box_w, box_h);
            }
            let mut tile =
                Canvas::new(box_w.max(16), box_h.max(16), PLACEHOLDER_BG).expect("valid tile");
            tile.draw_text(
                12usize.min(box_w.saturating_sub(4)),
                (box_h / 2).saturating_sub(4),
                "VIDEO (NO FFMPEG)",
                1,
                TEXT_MUTED,
                box_w.saturating_sub(24),
            );
            return RgbImage::new(box_w.max(16), box_h.max(16), tile.data).expect("valid tile");
        }
    }
    let out_png = base.join(format!("{item_id}.png"));
    fit_image_or_placeholder(Some(&out_png), box_w, box_h, placeholder)
}

fn has_item_output_artifact(results_dir: &Path, model: &str, track: EvalTrack, item_id: &str) -> bool {
    let base = results_dir.join(model).join(track.as_str());
    base.join(format!("{item_id}.png")).exists()
        || base.join(format!("{item_id}.mp4")).exists()
        || base.join(format!("{item_id}.filmstrip.png")).exists()
}

/// Render a per-model track grid PNG (`<model>_<track>.png`).
#[allow(clippy::too_many_arguments)]
pub fn render_model_track_sheet(
    model: &str,
    track: EvalTrack,
    items: &[&EvalItem],
    datasets_dir: &Path,
    results_dir: &Path,
    scores: &BTreeMap<(String, String), ItemEvalScore>,
    out_path: &Path,
    cfg: &ContactSheetConfig,
) -> Result<PathBuf> {
    validate_target_label(model)?;
    for item in items {
        validate_target_label(&item.id)?;
    }
    let paired = track.expects_reference_image();
    let is_video = track == EvalTrack::VideoGeneration;
    let img_w = if paired {
        cfg.paired_tile_size.max(16)
    } else {
        cfg.single_tile_size.max(16)
    };
    let gap = 6;
    let (tile_w, tile_h, cols) = if is_video {
        let strip_w = cfg.single_tile_size.max(256).saturating_mul(3).min(1280);
        let strip_h = 168usize;
        (strip_w, strip_h, 1usize)
    } else if paired {
        (img_w * 2 + gap, img_w, 2usize)
    } else {
        (img_w, img_w, 3usize)
    };
    let img_h = tile_h;
    let header_h: usize = 46;
    let footer_h: usize = 56;
    let pad = cfg.padding.max(4);
    let rows = items.len().div_ceil(cols).max(1);

    let sheet_w = cols
        .checked_mul(tile_w.saturating_add(pad))
        .and_then(|v| v.checked_add(pad))
        .ok_or_else(|| EvalError::Sheet("contact sheet width overflow".into()))?;
    let sheet_h = rows
        .checked_mul(tile_h.saturating_add(footer_h).saturating_add(pad))
        .and_then(|v| v.checked_add(header_h.saturating_add(pad)))
        .ok_or_else(|| EvalError::Sheet("contact sheet height overflow".into()))?;
    let mut canvas = Canvas::new(sheet_w, sheet_h, BG_COLOR)?;

    let title = format!(
        "COZY EVAL - {} | {} ({} items)",
        model,
        track.as_str().to_ascii_uppercase(),
        items.len()
    );
    canvas.draw_text(pad, 14, &title, 2, TEXT_PRIMARY, sheet_w.saturating_sub(pad * 2));

    for (idx, item) in items.iter().enumerate() {
        let r = idx / cols;
        let c = idx % cols;
        let x = pad + c * (tile_w + pad);
        let y = header_h + r * (tile_h + footer_h + pad);

        let overlay = scores
            .get(&(model.to_owned(), item.id.clone()))
            .map(SheetTileScore::from_eval)
            .unwrap_or_else(|| SheetTileScore {
                line1: "NO SCORES".to_owned(),
                line2: String::new(),
                is_copy_paste: false,
                is_error: false,
            });

        let border = if overlay.is_copy_paste {
            BADGE_BAD
        } else {
            BORDER_NORMAL
        };
        canvas.fill_rect(x, y, tile_w, tile_h + footer_h, CARD_BG);
        canvas.stroke_rect(
            x.saturating_sub(2),
            y.saturating_sub(2),
            tile_w + 4,
            tile_h + footer_h + 4,
            if overlay.is_copy_paste { 3 } else { 1 },
            border,
        );

        if paired {
            let ref_path = item.reference_path().map(|rel| datasets_dir.join(rel));
            let im_ref = fit_image_or_placeholder(ref_path.as_deref(), img_w, img_h, "NO REF");
            let im_out = fit_output_media_or_placeholder(
                results_dir,
                model,
                track,
                &item.id,
                img_w,
                img_h,
                "MISSING",
            );
            canvas.blit(&im_ref, x, y);
            canvas.blit(&im_out, x + img_w + gap, y);
            canvas.draw_badge(x + 6, y + 6, "INPUT REF", BADGE_REF, 1);
            let out_badge = if overlay.is_copy_paste {
                "COPY-PASTE!"
            } else {
                "OUTPUT"
            };
            let out_bg = if overlay.is_copy_paste {
                BADGE_BAD
            } else {
                BADGE_OUT
            };
            canvas.draw_badge(x + img_w + gap + 6, y + 6, out_badge, out_bg, 1);
        } else {
            let im_out = fit_output_media_or_placeholder(
                results_dir,
                model,
                track,
                &item.id,
                tile_w,
                tile_h,
                "MISSING",
            );
            canvas.blit(&im_out, x, y);
            if is_video {
                canvas.draw_badge(x + 6, y + 6, "FILMSTRIP", BADGE_OUT, 1);
            }
        }

        let text_w = tile_w.saturating_sub(12);
        let id_line = format!("{} [{}]", item.id, item.category);
        canvas.draw_text(x + 6, y + tile_h + 6, &id_line, 1, TEXT_PRIMARY, text_w);
        canvas.draw_text(
            x + 6,
            y + tile_h + 20,
            item.effective_prompt_plain(),
            1,
            TEXT_MUTED,
            text_w,
        );
        let score_line = if overlay.line2.is_empty() {
            overlay.line1.clone()
        } else {
            format!("{} | {}", overlay.line1, overlay.line2)
        };
        let score_color = if overlay.is_copy_paste || overlay.is_error {
            BADGE_BAD
        } else {
            TEXT_GOOD
        };
        canvas.draw_text(x + 6, y + tile_h + 36, &score_line, 1, score_color, text_w);
    }

    canvas.save_png(out_path)?;
    Ok(out_path.to_path_buf())
}

/// Render a cross-model or cross-checkpoint comparison strip (`compare_<item_id>.png`).
#[allow(clippy::too_many_arguments)]
pub fn render_item_comparison_sheet(
    item: &EvalItem,
    models: &[String],
    datasets_dir: &Path,
    results_dir: &Path,
    scores: &BTreeMap<(String, String), ItemEvalScore>,
    out_path: &Path,
    cfg: &ContactSheetConfig,
) -> Result<PathBuf> {
    validate_target_label(&item.id)?;
    for m in models {
        validate_target_label(m)?;
    }
    struct Cell {
        label: String,
        img_path: Option<PathBuf>,
        overlay: SheetTileScore,
        is_ref: bool,
    }

    let mut cells = Vec::new();
    if let Some(rel) = item.reference_path() {
        cells.push(Cell {
            label: "INPUT REF".to_owned(),
            img_path: Some(datasets_dir.join(rel)),
            overlay: SheetTileScore {
                line1: "SOURCE REFERENCE".to_owned(),
                line2: item.source_dataset.clone(),
                is_copy_paste: false,
                is_error: false,
            },
            is_ref: true,
        });
    }
    for m in models {
        let img = results_dir
            .join(m)
            .join(item.track.as_str())
            .join(format!("{}.png", item.id));
        let overlay = scores
            .get(&(m.clone(), item.id.clone()))
            .map(SheetTileScore::from_eval)
            .unwrap_or_default();
        cells.push(Cell {
            label: m.clone(),
            img_path: Some(img),
            overlay,
            is_ref: false,
        });
    }

    let (tw, th, cols) = if item.track == EvalTrack::VideoGeneration {
        let strip_w = cfg.compare_tile_size.max(240).saturating_mul(3).min(1024);
        (strip_w, 150usize, 1usize)
    } else {
        let side = cfg.compare_tile_size.max(16);
        (side, side, cells.len().clamp(1, 6))
    };
    let header_h: usize = 54;
    let footer_h: usize = 46;
    let pad = cfg.padding.max(4);
    let rows = cells.len().div_ceil(cols).max(1);

    let sheet_w = cols
        .checked_mul(tw.saturating_add(pad))
        .and_then(|v| v.checked_add(pad))
        .ok_or_else(|| EvalError::Sheet("comparison sheet width overflow".into()))?;
    let sheet_h = rows
        .checked_mul(th.saturating_add(footer_h).saturating_add(pad))
        .and_then(|v| v.checked_add(header_h.saturating_add(pad)))
        .ok_or_else(|| EvalError::Sheet("comparison sheet height overflow".into()))?;
    let mut canvas = Canvas::new(sheet_w, sheet_h, BG_COLOR)?;

    let header = format!(
        "{} ({} / {})",
        item.id,
        item.track.as_str().to_ascii_uppercase(),
        item.category
    );
    canvas.draw_text(pad, 10, &header, 2, TEXT_PRIMARY, sheet_w.saturating_sub(pad * 2));
    canvas.draw_text(
        pad,
        32,
        item.effective_prompt_plain(),
        1,
        TEXT_MUTED,
        sheet_w.saturating_sub(pad * 2),
    );

    for (idx, cell) in cells.iter().enumerate() {
        let r = idx / cols;
        let c = idx % cols;
        let x = pad + c * (tw + pad);
        let y = header_h + r * (th + footer_h + pad);

        let border = if cell.is_ref {
            BADGE_REF
        } else if cell.overlay.is_copy_paste {
            BADGE_BAD
        } else {
            BORDER_NORMAL
        };
        canvas.fill_rect(x, y, tw, th + footer_h, CARD_BG);
        canvas.stroke_rect(
            x.saturating_sub(2),
            y.saturating_sub(2),
            tw + 4,
            th + footer_h + 4,
            if cell.is_ref || cell.overlay.is_copy_paste {
                3
            } else {
                1
            },
            border,
        );

        let im = if cell.is_ref {
            fit_image_or_placeholder(cell.img_path.as_deref(), tw, th, "NO REF")
        } else {
            fit_output_media_or_placeholder(
                results_dir,
                &cell.label,
                item.track,
                &item.id,
                tw,
                th,
                "MISSING",
            )
        };
        canvas.blit(&im, x, y);

        if cell.is_ref {
            canvas.draw_badge(x + 6, y + 6, "INPUT REF", BADGE_REF, 1);
        } else if cell.overlay.is_copy_paste {
            canvas.draw_badge(x + 6, y + 6, "COPY-PASTE!", BADGE_BAD, 1);
        }

        let max_w = tw.saturating_sub(10);
        canvas.draw_text(x + 5, y + th + 5, &cell.label, 1, TEXT_PRIMARY, max_w);
        let score_col = if cell.overlay.is_copy_paste || cell.overlay.is_error {
            BADGE_BAD
        } else if cell.is_ref {
            TEXT_MUTED
        } else {
            TEXT_GOOD
        };
        canvas.draw_text(x + 5, y + th + 18, &cell.overlay.line1, 1, score_col, max_w);
        canvas.draw_text(x + 5, y + th + 31, &cell.overlay.line2, 1, TEXT_MUTED, max_w);
    }

    canvas.save_png(out_path)?;
    Ok(out_path.to_path_buf())
}

/// Generate all per-model track sheets and cross-model comparison strips for a suite.
pub fn generate_all_contact_sheets(
    items: &[EvalItem],
    models: &[String],
    datasets_dir: &Path,
    results_dir: &Path,
    eval_rows: &[ItemEvalScore],
    out_dir: &Path,
    cfg: &ContactSheetConfig,
) -> Result<Vec<PathBuf>> {
    for model in models {
        validate_target_label(model)?;
    }
    for item in items {
        validate_target_label(&item.id)?;
    }

    let mut score_map = BTreeMap::new();
    for row in eval_rows {
        score_map.insert((row.model.clone(), row.item_id.clone()), row.clone());
    }

    let mut written = Vec::new();
    if models.is_empty() {
        return Ok(written);
    }

    let catalog_by_name: BTreeMap<String, ModelSpec> = default_model_catalog()
        .into_iter()
        .map(|spec| (spec.name.clone(), spec))
        .collect();

    let model_includes_item = |model: &str, item: &EvalItem| -> bool {
        if has_item_output_artifact(results_dir, model, item.track, &item.id)
            || score_map.contains_key(&(model.to_owned(), item.id.clone()))
        {
            return true;
        }
        catalog_by_name
            .get(model)
            .is_none_or(|spec| spec.supports_item(item))
    };

    let mut by_track: BTreeMap<EvalTrack, Vec<&EvalItem>> = BTreeMap::new();
    for item in items {
        by_track.entry(item.track).or_default().push(item);
    }

    for model in models {
        for (&track, t_items) in &by_track {
            let applicable_items: Vec<&EvalItem> = t_items
                .iter()
                .copied()
                .filter(|it| model_includes_item(model, it))
                .collect();
            let has_any = applicable_items.iter().any(|it| {
                has_item_output_artifact(results_dir, model, track, &it.id)
                    || score_map.contains_key(&(model.clone(), it.id.clone()))
            });
            if !has_any {
                continue;
            }
            let out_path = out_dir.join(format!("{}_{}.png", model, track.as_str()));
            written.push(render_model_track_sheet(
                model,
                track,
                &applicable_items,
                datasets_dir,
                results_dir,
                &score_map,
                &out_path,
                cfg,
            )?);
        }
    }

    for item in items {
        let applicable_models: Vec<String> = models
            .iter()
            .filter(|m| model_includes_item(m, item))
            .cloned()
            .collect();
        let has_any = applicable_models.iter().any(|m| {
            has_item_output_artifact(results_dir, m, item.track, &item.id)
                || score_map.contains_key(&(m.clone(), item.id.clone()))
        });
        if !has_any {
            continue;
        }
        let out_path = out_dir.join(format!("compare_{}.png", item.id));
        written.push(render_item_comparison_sheet(
            item,
            &applicable_models,
            datasets_dir,
            results_dir,
            &score_map,
            &out_path,
            cfg,
        )?);
    }

    Ok(written)
}

/// Compact built-in 5x7 ASCII bitmap font (each byte stores 5 pixels in bits `4..=0`).
/// Lowercase letters fold cleanly to crisp uppercase glyphs so captions stay readable at 1x.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        ' ' => [0, 0, 0, 0, 0, 0, 0],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0E, 0x11, 0x10, 0x0E, 0x01, 0x11, 0x0E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0E, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '%' => [0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13],
        '"' => [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
        '\'' => [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        _ => [0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E, 0x00],
    }
}
