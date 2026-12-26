//! Shared zero-stretch `EditFrame` crop & outpaint geometry helper (`#4465` Phase 1,
//! Owner decision 2026-12-13).
//!
//! `EditFrame` expresses a normalized output framing rectangle `(x, y, w, h)` in original source
//! image coordinates (`[0, 1] x [0, 1]`):
//! - `(0, 0, 1, 1)` is the identity frame (full source image).
//! - Any rectangle strictly contained in `[0, 1]^2` is a pure crop.
//! - Any rectangle extending outside `[0, 1]^2` on one or more sides is an outpaint or combined
//!   crop + outpaint.
//!
//! [`prepare_edit_frame`] NEVER stretches source pixels: it uniformly scales the overlap region
//! into its exact unstretched destination `overlap_rect` inside `(target_w, target_h)`, fills
//! outpaint margins cleanly with edge-extended pixels softly relaxed toward the perimeter tone,
//! and produces an exact `mask_gray` (`0` inside original overlap, `255` in outpaint margins,
//! with a smooth 4px internal-boundary feather by default) whenever outpainting is needed.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use crate::{
    RoundingMode, resize_cover_crop_rgb8, resize_cover_crop_rgba8, resize_lanczos3_rgb8,
    resize_lanczos_rgba8_premultiplied,
};

/// Floating-point tolerance used for identity, crop/outpaint boundary, and overlap checks.
const FRAME_EPS: f64 = 1e-6;
/// Maximum allowed normalized frame width or height (`8x` original dimension).
const MAX_FRAME_SPAN: f64 = 8.0;
/// Aspect-ratio mismatch threshold (`5%`) above which an unframed edit target switches from
/// zero-stretch identity cover-crop (`prepare_edit_frame(&EditFrame::identity())`, `mask_gray = None`)
/// to centered letterbox/outpaint framing (`mask_gray = Some(...)`). Even below this threshold,
/// callers must still resize via `prepare_edit_frame(&EditFrame::identity())` or
/// `strassen_media::resize::resize_cover_crop_*` — NEVER raw non-uniform stretch.
const ASPECT_MISMATCH_TOLERANCE: f64 = 0.05;
/// Default internal-boundary mask feather width in pixels for outpaint seams.
pub const DEFAULT_EDIT_FRAME_FEATHER_PX: u32 = 4;
/// Soft relaxation distance (in pixels) for edge-extended outpaint margin fill.
const OUTPAINT_FILL_RELAX_PX: f64 = 32.0;

/// Normalized framing rectangle in original source image coordinates (`[0, 1] x [0, 1]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EditFrame {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    /// Workflow (1) Pure Outpainting flag (Owner decision 2026-12-25 / `cr-584`):
    /// when `true` on a single-image outpaint, strictly preserve the overlap interior and only
    /// extend the outpaint margins. Defaults to `false` (Workflow (2): edit freely across canvas).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub preserve_interior: bool,
}

impl EditFrame {
    /// Identity frame covering the entire source image (`x=0, y=0, w=1, h=1`).
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        w: 1.0,
        h: 1.0,
        preserve_interior: false,
    };

    /// Returns the identity frame `(0, 0, 1, 1)`.
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    /// Construct a framing rectangle with `preserve_interior = false` (Workflow (2) default).
    pub const fn rect(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self {
            x,
            y,
            w,
            h,
            preserve_interior: false,
        }
    }

    /// Return this frame with `preserve_interior` set explicitly.
    pub const fn with_preserve_interior(mut self, preserve_interior: bool) -> Self {
        self.preserve_interior = preserve_interior;
        self
    }

    /// Parse an optional top-level `"edit_frame"` field from a JSON request object.
    pub fn parse_field(obj: &serde_json::Map<String, Value>) -> Result<Option<Self>, String> {
        match obj.get("edit_frame") {
            None | Some(Value::Null) => Ok(None),
            Some(val) => Self::from_value(val),
        }
    }

    /// Parse and validate an optional `edit_frame` JSON value (`null` -> `Ok(None)`).
    pub fn from_value(val: &Value) -> Result<Option<Self>, String> {
        if val.is_null() {
            return Ok(None);
        }
        let obj = val.as_object().ok_or_else(|| {
            "`edit_frame` must be a JSON object with numeric `x`, `y`, `w`, and `h` fields"
                .to_owned()
        })?;
        let read_num = |field: &str| -> Result<f64, String> {
            obj.get(field)
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("`edit_frame.{field}` must be a finite number"))
        };
        let preserve_interior = match obj.get("preserve_interior") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => {
                return Err("`edit_frame.preserve_interior` must be a boolean".to_owned());
            }
        };
        let frame = Self {
            x: read_num("x")?,
            y: read_num("y")?,
            w: read_num("w")?,
            h: read_num("h")?,
            preserve_interior,
        };
        frame.validate()?;
        Ok(Some(frame))
    }

    /// Validate that all coordinates are finite, dimensions are in `(0, 8.0]`, and the frame has
    /// strictly positive overlap with `[0, 1] x [0, 1]`.
    pub fn validate(&self) -> Result<(), String> {
        if !self.x.is_finite() || !self.y.is_finite() || !self.w.is_finite() || !self.h.is_finite()
        {
            return Err("`edit_frame` coordinates (`x`, `y`, `w`, `h`) must be finite".to_owned());
        }
        if self.w <= 0.0 || self.h <= 0.0 {
            return Err("`edit_frame` `w` and `h` must be strictly greater than 0".to_owned());
        }
        if self.w > MAX_FRAME_SPAN || self.h > MAX_FRAME_SPAN {
            return Err(format!(
                "`edit_frame` `w` and `h` must not exceed {MAX_FRAME_SPAN:.1}"
            ));
        }
        let ox0 = self.x.max(0.0);
        let oy0 = self.y.max(0.0);
        let ox1 = (self.x + self.w).min(1.0);
        let oy1 = (self.y + self.h).min(1.0);
        if ox1 - ox0 <= FRAME_EPS || oy1 - oy0 <= FRAME_EPS {
            return Err("`edit_frame` must overlap the source image `[0, 1] x [0, 1]`".to_owned());
        }
        Ok(())
    }

    /// Returns `true` when this frame is the full uncropped, unpadded source image `(0, 0, 1, 1)`.
    pub fn is_identity(&self) -> bool {
        self.x.abs() <= FRAME_EPS
            && self.y.abs() <= FRAME_EPS
            && (self.w - 1.0).abs() <= FRAME_EPS
            && (self.h - 1.0).abs() <= FRAME_EPS
    }

    /// Returns `true` when any side extends outside `[0, 1] x [0, 1]`, requiring outpainting.
    pub fn has_outpaint(&self) -> bool {
        self.x < -FRAME_EPS
            || self.y < -FRAME_EPS
            || (self.x + self.w) > 1.0 + FRAME_EPS
            || (self.y + self.h) > 1.0 + FRAME_EPS
    }

    /// Returns `true` when this frame strictly crops inside `[0, 1] x [0, 1]` with no outpaint.
    pub fn is_pure_crop(&self) -> bool {
        !self.has_outpaint() && !self.is_identity()
    }

    /// Exact unstretched output width / height aspect ratio for a source image of `(src_w, src_h)`.
    pub fn output_aspect_ratio(&self, src_w: u32, src_h: u32) -> f64 {
        if src_w == 0
            || src_h == 0
            || !self.w.is_finite()
            || !self.h.is_finite()
            || self.w <= 0.0
            || self.h <= 0.0
        {
            return 1.0;
        }
        (self.w * f64::from(src_w)) / (self.h * f64::from(src_h))
    }

    /// Framed pixel dimensions `(framed_w, framed_h)` for a source image of `(src_w, src_h)`.
    pub fn framed_dimensions(&self, src_w: u32, src_h: u32) -> (u32, u32) {
        if src_w == 0 || src_h == 0 {
            return (src_w, src_h);
        }
        let w = (self.w * f64::from(src_w))
            .round()
            .clamp(1.0, f64::from(u32::MAX)) as u32;
        let h = (self.h * f64::from(src_h))
            .round()
            .clamp(1.0, f64::from(u32::MAX)) as u32;
        (w, h)
    }

    /// Exact pixel `(crop_x, crop_y, crop_w, crop_h)` sub-rectangle of `(src_w, src_h)` that
    /// overlaps this frame (`[0, 1]^2 ∩ [x, x+w] × [y, y+h]`).
    pub fn overlap_crop_rect(&self, src_w: u32, src_h: u32) -> Result<(u32, u32, u32, u32), String> {
        if src_w == 0 || src_h == 0 {
            return Err("source image dimensions must be positive".to_owned());
        }
        self.validate()?;
        let src_wf = f64::from(src_w);
        let src_hf = f64::from(src_h);
        let ov_x0 = (self.x * src_wf).max(0.0);
        let ov_y0 = (self.y * src_hf).max(0.0);
        let ov_x1 = ((self.x + self.w) * src_wf).min(src_wf);
        let ov_y1 = ((self.y + self.h) * src_hf).min(src_hf);
        let crop_x = ov_x0.round().clamp(0.0, f64::from(src_w - 1)) as u32;
        let crop_y = ov_y0.round().clamp(0.0, f64::from(src_h - 1)) as u32;
        let crop_x1 = ov_x1.round().clamp(f64::from(crop_x + 1), src_wf) as u32;
        let crop_y1 = ov_y1.round().clamp(f64::from(crop_y + 1), src_hf) as u32;
        Ok((crop_x, crop_y, crop_x1 - crop_x, crop_y1 - crop_y))
    }

    /// Unpadded source-overlap pixel dimensions `(crop_w, crop_h)` for `(src_w, src_h)`.
    pub fn overlap_dimensions(&self, src_w: u32, src_h: u32) -> (u32, u32) {
        self.overlap_crop_rect(src_w, src_h)
            .map_or((src_w, src_h), |(_, _, w, h)| (w, h))
    }
}

/// Central edit-vs-reference canvas aspect-ratio inheritance policy (`xs-261`, Owner decision
/// 2026-12-17):
/// - If the caller explicitly supplied `width`, `height`, or `aspect_ratio` (`explicit_dimensions`),
///   never inherit — return `None` so the requested canvas stands (explicit `aspect_ratio` +
///   `edit_frame` enables outpaint).
/// - If the request has an edit target (`<edit:name>`), explicit `edit_frame`, or an inherent
///   single-image transform (`upscale`, `rmbg-3`, inpaint mask, structural control), return
///   `Some((fw, fh))` giving the framed source dimensions whose aspect ratio the output canvas
///   should inherit.
/// - On plain reference-only generations (`inherits_target == false` and `edit_frame.is_none()`),
///   NEVER silently inherit reference 1's aspect ratio — return `None` so the neutral `1:1`
///   default canvas (or an enhancer-suggested `aspect_ratio`) stands.
pub fn resolve_inherited_canvas_aspect(
    explicit_dimensions: bool,
    inherits_target: bool,
    edit_frame: Option<EditFrame>,
    target_dims: Option<(u32, u32)>,
) -> Option<(u32, u32)> {
    if explicit_dimensions || (!inherits_target && edit_frame.is_none()) {
        return None;
    }
    let (rw, rh) = target_dims?;
    if rw == 0 || rh == 0 {
        return None;
    }
    Some(edit_frame.map_or((rw, rh), |frame| frame.framed_dimensions(rw, rh)))
}

/// Whether an explicit outpaint may paste the original back inside its region: only with an
/// outpaint mask, and only when the canvas holds the picture at no more than
/// [`crate::KEEP_MAX_UPSCALE`] its own size. An enlarged copy is softer than the model's
/// pixels (quality audit ED-1). Every other edit keeps the model's output as decoded.
pub fn outpaint_paste_allowed(
    outpaint_mask: Option<&[u8]>,
    frame: &EditFrame,
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
) -> bool {
    if outpaint_mask.is_none() || src_w == 0 || src_h == 0 || frame.w <= 0.0 || frame.h <= 0.0 {
        return false;
    }
    let sx = f64::from(target_w) / (frame.w * f64::from(src_w));
    let sy = f64::from(target_h) / (frame.h * f64::from(src_h));
    sx.max(sy) <= crate::KEEP_MAX_UPSCALE
}

/// Whether a request only extends its picture ([`is_pure_outpaint`]), settled while it is prepared: `frame` then says so itself, and where the
/// person wrote nothing, `prompt` says what to do. With no words at all a model may frame the picture instead (cr-629).
pub fn settle_pure_outpaint(frame: &mut Option<EditFrame>, prompt: &mut String, reference_count: usize, picture: &str) -> bool {
    let pure = is_pure_outpaint(*frame, prompt, reference_count);
    if pure {
        *frame = frame.map(|f| f.with_preserve_interior(true));
        if is_blank_edit_prompt(prompt) {
            *prompt = format!("Extend {picture} naturally to expand the scene seamlessly to the edges of the frame, continuing the existing environment, lighting, textures, and background while keeping the original subject and composition unchanged.");
        }
    }
    pure
}

/// Returns `true` when `prompt` carries no edit instruction (empty, whitespace-only, or
/// only bare media/subject reference tags such as `<Picture 1>`, `<image1>`, `image 1`)
/// (`cr-584`).
pub fn is_blank_edit_prompt(prompt: &str) -> bool {
    let mut stripped = String::with_capacity(prompt.len());
    let bytes = prompt.as_bytes();
    let mut pos = 0usize;
    while pos < prompt.len() {
        if bytes[pos] == b'<' {
            let rest = &prompt[pos + 1..];
            if let Some(close_rel) = rest.find('>') {
                let inner = &rest[..close_rel];
                if !inner.contains('<') && !inner.contains('\n') {
                    stripped.push(' ');
                    pos += 1 + close_rel + 1;
                    continue;
                }
            }
        }
        let ch = prompt[pos..].chars().next().unwrap();
        stripped.push(ch);
        pos += ch.len_utf8();
    }
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in stripped.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if ch.is_alphanumeric() {
            // Any non-ASCII letter/digit (CJK, Cyrillic, Arabic, accented Latin, etc.)
            // outside a media reference tag is a real edit instruction (`cr-584`).
            return false;
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    let mut i = 0usize;
    while i < tokens.len() {
        if matches!(tokens[i].as_str(), "image" | "picture")
            && i + 1 < tokens.len()
            && tokens[i + 1].bytes().all(|b| b.is_ascii_digit())
        {
            i += 2;
            continue;
        }
        return false;
    }
    true
}

/// Two-workflow outpaint gate (Owner decision 2026-12-25 / `cr-584`):
/// - **Workflow (1) Pure Outpainting (`true`):** `edit_frame` has an outpaint margin,
///   `reference_count == 1`, AND (`frame.preserve_interior` OR `is_blank_edit_prompt(prompt)`).
///   Strictly preserves the original overlap interior (`LatentEarly`, `PixelPaste`, or Ideogram
///   hard `outpaint_mask`) and only extends the margins.
/// - **Workflow (2) Image editing that happens to involve outpainting (`false`):**
///   Multi-reference edits (`reference_count > 1`, e.g. Character/subject swaps) OR any edit
///   prompt with `preserve_interior == false`. Leaves the denoiser free across 100% of the canvas
///   with clean unpadded reference conditioning (zero latent locking, zero white/smear padding
///   slabs, zero hard interior mask lock).
pub fn is_pure_outpaint(
    edit_frame: Option<EditFrame>,
    prompt: &str,
    reference_count: usize,
) -> bool {
    let Some(frame) = edit_frame else {
        return false;
    };
    frame.has_outpaint()
        && reference_count == 1
        && (frame.preserve_interior || is_blank_edit_prompt(prompt))
}

/// Crop `src_rgb` (`src_w x src_h`, interleaved RGB8) to the clean unpadded overlap of `frame`
/// inside `[0, 1]^2` without adding any synthetic outpaint margin fill (`cr-584`).
pub fn crop_edit_frame_overlap_rgb8(
    src_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    frame: &EditFrame,
) -> Result<(Vec<u8>, u32, u32), String> {
    let expected = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| "source buffer dimensions overflow".to_owned())?;
    if src_rgb.len() != expected {
        return Err(format!(
            "source buffer length {} does not match {src_w}x{src_h}x3 ({expected})",
            src_rgb.len()
        ));
    }
    let (cx, cy, cw, ch) = frame.overlap_crop_rect(src_w, src_h)?;
    Ok((
        crop_interleaved_slice(src_rgb, src_w, src_h, 3, cx, cy, cw, ch),
        cw,
        ch,
    ))
}

/// Crop `src_rgba` (`src_w x src_h`, interleaved RGBA8) to the clean unpadded overlap of `frame`
/// inside `[0, 1]^2` without adding any synthetic outpaint margin fill (`cr-584`).
pub fn crop_edit_frame_overlap_rgba8(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    frame: &EditFrame,
) -> Result<(Vec<u8>, u32, u32), String> {
    let expected = (src_rgba.len())
        .eq(&((src_w as usize)
            .checked_mul(src_h as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| "source buffer dimensions overflow".to_owned())?));
    if !expected {
        return Err(format!(
            "source buffer length {} does not match {src_w}x{src_h}x4",
            src_rgba.len()
        ));
    }
    let (cx, cy, cw, ch) = frame.overlap_crop_rect(src_w, src_h)?;
    Ok((
        crop_interleaved_slice(src_rgba, src_w, src_h, 4, cx, cy, cw, ch),
        cw,
        ch,
    ))
}

/// Returns `true` when `(src_w, src_h)` and `(dst_w, dst_h)` differ in aspect ratio by more than
/// the grid-snapping tolerance (`5%`).
pub fn aspect_ratio_mismatches(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> bool {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return false;
    }
    let src_ar = f64::from(src_w) / f64::from(src_h);
    let dst_ar = f64::from(dst_w) / f64::from(dst_h);
    let ratio = (src_ar / dst_ar).max(dst_ar / src_ar);
    ratio - 1.0 > ASPECT_MISMATCH_TOLERANCE
}

/// Resolve the effective [`EditFrame`] for an edit/conditioning image of `(src_w, src_h)` targeting
/// `(target_w, target_h)`:
/// - Honors any explicit `edit_frame` verbatim (pure crop, outpaint, or combined crop + outpaint).
/// - When `explicit` is `None` and target aspect ratio matches `(src_w, src_h)` within grid-snapping
///   tolerance (`<= 5%`), returns [`EditFrame::identity()`] (zero outpaint mask).
/// - When `explicit` is `None` and target aspect ratio differs by `> 5%`, synthesizes a centered
///   contain/outpaint frame so the entire source subject fits unstretched with clean outpaint
///   margins and `mask_gray` instead of stretching or cropping off subjects.
pub fn resolve_effective_edit_frame(
    explicit: Option<EditFrame>,
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
) -> EditFrame {
    if let Some(frame) = explicit {
        return frame;
    }
    if !aspect_ratio_mismatches(src_w, src_h, target_w, target_h) {
        return EditFrame::identity();
    }
    let src_ar = f64::from(src_w) / f64::from(src_h);
    let dst_ar = f64::from(target_w) / f64::from(target_h);
    if dst_ar > src_ar {
        let w = (dst_ar / src_ar).clamp(1.0, MAX_FRAME_SPAN);
        EditFrame::rect((1.0 - w) * 0.5, 0.0, w, 1.0)
    } else {
        let h = (src_ar / dst_ar).clamp(1.0, MAX_FRAME_SPAN);
        EditFrame::rect(0.0, (1.0 - h) * 0.5, 1.0, h)
    }
}

/// What fills the added sides of an extended picture where a model is given the whole canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutpaintFill {
    /// Edge-extended pixels softly relaxed toward the perimeter ambient tone.
    EdgeSmear,
    /// Solid opaque white (`#FFFFFF`, alpha `255`).
    White,
    /// Solid neutral mid-gray (`#808080`, alpha `255`).
    NeutralGray,
}

/// Compositing / preservation blend mode applied to the original overlap region (`cl-1463`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutpaintBlendMode {
    /// Post-decode feathered pixel paste-back via `preserve_unchanged_*_masked`.
    PixelPaste,
    /// Rectified-flow early-step feathered latent compositing inside the denoising loop.
    LatentEarly,
    /// Pure model generation with neither latent clamping nor post-decode pixel paste.
    None,
}

/// Exact patch-aligned sub-rectangle placement for an unpadded source overlap inside a target
/// canvas (Workflow (2) Edit + Canvas Expansion, `cr-665`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnpaddedOverlapPlacement {
    /// Exact `(crop_x, crop_y, crop_w, crop_h)` sub-rectangle cropped from `(src_w, src_h)`
    /// (handles both pure outpaint and combined crop + outpaint).
    pub src_crop_rect: (u32, u32, u32, u32),
    /// Exact `(dst_x, dst_y, dst_w, dst_h)` pixel sub-rectangle inside `(target_w, target_h)`
    /// snapped cleanly to `patch_stride` (`dst_w >= patch_stride`, `dst_h >= patch_stride`,
    /// `dst_x + dst_w <= target_w`, `dst_y + dst_h <= target_h`).
    pub dst_rect: (u32, u32, u32, u32),
    /// Exact `(tok_x, tok_y, tok_w, tok_h)` patch-token rectangle inside `(target_w /
    /// patch_stride, target_h / patch_stride)`.
    pub tok_rect: (u32, u32, u32, u32),
}

impl UnpaddedOverlapPlacement {
    /// Target pixel dimensions `(dst_w, dst_h)` of the unpadded overlap reference.
    #[inline]
    pub const fn dst_dims(&self) -> (u32, u32) {
        (self.dst_rect.2, self.dst_rect.3)
    }

    /// Patch-token RoPE `(row_offset, col_offset)` = `(tok_y, tok_x)` inside the target canvas.
    #[inline]
    pub const fn rope_offset_hw(&self) -> (u32, u32) {
        (self.tok_rect.1, self.tok_rect.0)
    }
}
/// Result of preparing a source RGB8 image for crop / outpaint conditioning at `(width, height)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedEditFrame {
    /// Prepared interleaved RGB8 canvas (`width * height * 3` bytes).
    pub rgb: Vec<u8>,
    /// Optional outpaint mask (`width * height` bytes, `0` = keep original overlap, `255` = generate
    /// outpaint margin), present whenever `frame.has_outpaint()` is `true`.
    pub mask_gray: Option<Vec<u8>>,
    /// Output canvas width in pixels (`== target_w`).
    pub width: u32,
    /// Output canvas height in pixels (`== target_h`).
    pub height: u32,
    /// Exact `(x, y, w, h)` pixel rectangle inside `(width, height)` occupied by the uniformly
    /// scaled source overlap.
    pub overlap_rect: (u32, u32, u32, u32),
}

/// Prepare `src_rgb` (`src_w x src_h`, interleaved RGB8) for `frame` at `(target_w, target_h)`
/// with zero aspect distortion and the default 4px internal-boundary feather when outpainting.
pub fn prepare_edit_frame(
    src_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    frame: &EditFrame,
    target_w: u32,
    target_h: u32,
) -> Result<PreparedEditFrame, String> {
    prepare_edit_frame_with_feather(
        src_rgb,
        src_w,
        src_h,
        frame,
        target_w,
        target_h,
        DEFAULT_EDIT_FRAME_FEATHER_PX,
    )
}

enum FrameOp {
    Identity,
    PureCrop {
        crop_x: u32,
        crop_y: u32,
        crop_w: u32,
        crop_h: u32,
    },
    Outpaint {
        crop_x: u32,
        crop_y: u32,
        crop_w: u32,
        crop_h: u32,
        dst_x: u32,
        dst_y: u32,
        dst_w: u32,
        dst_h: u32,
    },
}

fn plan_edit_frame_geometry(
    src_w: u32,
    src_h: u32,
    frame: &EditFrame,
    target_w: u32,
    target_h: u32,
) -> Result<FrameOp, String> {
    if src_w == 0 || src_h == 0 {
        return Err("source image dimensions must be positive".to_owned());
    }
    if target_w == 0 || target_h == 0 {
        return Err("target image dimensions must be positive".to_owned());
    }
    frame.validate()?;

    let src_wf = f64::from(src_w);
    let src_hf = f64::from(src_h);
    let frame_x0 = frame.x * src_wf;
    let frame_y0 = frame.y * src_hf;
    let frame_w_px = frame.w * src_wf;
    let frame_h_px = frame.h * src_hf;

    if !frame.has_outpaint() {
        if frame.is_identity() {
            return Ok(FrameOp::Identity);
        }
        let sx = f64::from(target_w) / frame_w_px;
        let sy = f64::from(target_h) / frame_h_px;
        let s = sx.max(sy);

        let vis_w = (f64::from(target_w) / s).min(src_wf);
        let vis_h = (f64::from(target_h) / s).min(src_hf);
        let center_x = frame_x0 + frame_w_px * 0.5;
        let center_y = frame_y0 + frame_h_px * 0.5;
        let vx0 = (center_x - vis_w * 0.5).clamp(0.0, (src_wf - vis_w).max(0.0));
        let vy0 = (center_y - vis_h * 0.5).clamp(0.0, (src_hf - vis_h).max(0.0));

        let crop_x = vx0.round().clamp(0.0, f64::from(src_w - 1)) as u32;
        let crop_y = vy0.round().clamp(0.0, f64::from(src_h - 1)) as u32;
        let crop_w = vis_w.round().clamp(1.0, f64::from(src_w - crop_x)) as u32;
        let crop_h = vis_h.round().clamp(1.0, f64::from(src_h - crop_y)) as u32;
        return Ok(FrameOp::PureCrop {
            crop_x,
            crop_y,
            crop_w,
            crop_h,
        });
    }

    let (fw, fh) = frame.framed_dimensions(src_w, src_h);
    let (sx, sy) = (f64::from(target_w) / frame_w_px, f64::from(target_h) / frame_h_px);
    let x_open = [frame.x < -FRAME_EPS, frame.x + frame.w > 1.0 + FRAME_EPS];
    let y_open = [frame.y < -FRAME_EPS, frame.y + frame.h > 1.0 + FRAME_EPS];
    // A canvas on the model's grid has seldom exactly the frame's shape. A canvas of another shape on purpose has its own margins.
    let (s, x_open, y_open) = if aspect_ratio_mismatches(fw, fh, target_w, target_h) {
        (sx.min(sy), [true; 2], [true; 2])
    } else {
        let filled = [(sx, x_open), (sy, y_open)].iter().filter(|(_, open)| *open == [false; 2]).map(|(s, _)| *s).fold(0.0, f64::max);
        (sx.min(sy).max(filled), x_open, y_open)
    };
    let (crop_x, crop_w, dst_x, dst_w) = place_on_canvas((frame_x0, frame_w_px), src_w, target_w, s, x_open);
    let (crop_y, crop_h, dst_y, dst_h) = place_on_canvas((frame_y0, frame_h_px), src_h, target_h, s, y_open);

    Ok(FrameOp::Outpaint {
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        dst_x,
        dst_y,
        dst_w,
        dst_h,
    })
}

fn plan_edit_frame_op(
    src_len: usize,
    src_w: u32,
    src_h: u32,
    channels: usize,
    frame: &EditFrame,
    target_w: u32,
    target_h: u32,
) -> Result<(FrameOp, usize), String> {
    if src_w == 0 || src_h == 0 {
        return Err("source image dimensions must be positive".to_owned());
    }
    if target_w == 0 || target_h == 0 {
        return Err("target image dimensions must be positive".to_owned());
    }
    let expected_src = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|px| px.checked_mul(channels))
        .ok_or_else(|| "source buffer dimensions overflow".to_owned())?;
    if src_len != expected_src {
        return Err(format!(
            "source buffer length {src_len} does not match {src_w}x{src_h}x{channels} ({expected_src})"
        ));
    }
    let out_bytes = (target_w as usize)
        .checked_mul(target_h as usize)
        .and_then(|px| px.checked_mul(channels))
        .ok_or_else(|| "target byte count overflow".to_owned())?;
    let op = plan_edit_frame_geometry(src_w, src_h, frame, target_w, target_h)?;
    Ok((op, out_bytes))
}

/// Where the source goes on one axis of the canvas, at scale `s`: `(crop_start, crop_len, dst_start, dst_len)`. What the canvas has more or
/// less than the frame goes to the sides that are `open`, painted by the model anyway; on the others the source reaches the canvas's edge.
/// Two open sides give in proportion to their margins, so that neither cuts the source while the other has room.
fn place_on_canvas((frame_start, frame_len): (f64, f64), src: u32, target: u32, s: f64, open: [bool; 2]) -> (u32, u32, u32, u32) {
    let (srcf, targetf) = (f64::from(src), f64::from(target));
    let extra = targetf - frame_len * s;
    let margins = [(-frame_start).max(0.0), (frame_start + frame_len - srcf).max(0.0)];
    let lead = match open {
        [true, false] => extra,
        [false, true] => 0.0,
        _ if extra < 0.0 && margins[0] + margins[1] > 0.0 => extra * margins[0] / (margins[0] + margins[1]),
        _ => extra * 0.5,
    };
    let start = frame_start.max(0.0).max(frame_start - lead / s);
    let end = (frame_start + frame_len).min(srcf).min(frame_start + (targetf - lead) / s);
    let crop_start = start.round().clamp(0.0, srcf - 1.0);
    let crop_len = end.round().clamp(crop_start + 1.0, srcf) - crop_start;
    let len = (crop_len * s).round().clamp(1.0, targetf);
    let at = (lead + (crop_start - frame_start) * s).round().clamp(0.0, targetf - len);
    let (dst_start, dst_end) = (if open[0] { at } else { 0.0 }, if open[1] { at + len } else { targetf });
    (crop_start as u32, crop_len as u32, dst_start as u32, (dst_end - dst_start) as u32)
}

/// The patches of `patch_px` that lie wholly inside the source's place on the canvas (`overlap_rect`), as `(col, row, cols, rows)`: what a
/// lock on the latents may hold. None: the source fills no patch.
pub fn overlap_patches((x, y, w, h): (u32, u32, u32, u32), patch_px: u32) -> Option<(u32, u32, u32, u32)> {
    let p = patch_px.max(1);
    let (col, row) = (x.div_ceil(p), y.div_ceil(p));
    let (cols, rows) = (((x + w) / p).checked_sub(col)?, ((y + h) / p).checked_sub(row)?);
    (cols > 0 && rows > 0).then_some((col, row, cols, rows))
}

/// The row and column of each patch of [`overlap_patches`], in reading order.
pub fn patch_places((col, row, cols, rows): (u32, u32, u32, u32)) -> Vec<(f32, f32)> {
    (row..row + rows).flat_map(|y| (col..col + cols).map(move |x| (y as f32, x as f32))).collect()
}

#[allow(clippy::too_many_arguments)]
fn crop_interleaved_slice(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    px_x: u32,
    px_y: u32,
    px_w: u32,
    px_h: u32,
) -> Vec<u8> {
    debug_assert_eq!(src.len(), (src_w as usize) * (src_h as usize) * channels);
    debug_assert!(px_x + px_w <= src_w && px_y + px_h <= src_h);
    if px_x == 0 && px_y == 0 && px_w == src_w && px_h == src_h {
        return src.to_vec();
    }
    let src_stride = (src_w as usize) * channels;
    let dst_stride = (px_w as usize) * channels;
    let x_off = (px_x as usize) * channels;
    let mut out = Vec::with_capacity(dst_stride * (px_h as usize));
    for row in 0..(px_h as usize) {
        let start = ((px_y as usize) + row) * src_stride + x_off;
        out.extend_from_slice(&src[start..start + dst_stride]);
    }
    out
}

/// Prepare `src_rgb` (`src_w x src_h`, interleaved RGB8) for `frame` at `(target_w, target_h)`
/// with zero aspect distortion and an explicit `feather_px` internal-boundary mask feather (`0` for
/// a hard binary mask).
pub fn prepare_edit_frame_with_feather(
    src_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    frame: &EditFrame,
    target_w: u32,
    target_h: u32,
    feather_px: u32,
) -> Result<PreparedEditFrame, String> {
    prepare_edit_frame_with_options(
        src_rgb,
        src_w,
        src_h,
        frame,
        target_w,
        target_h,
        feather_px,
        OutpaintFill::EdgeSmear,
    )
}

/// Prepare `src_rgb` (`src_w x src_h`, interleaved RGB8) for `frame` at `(target_w, target_h)`
/// with configurable `feather_px` and [`OutpaintFill`].
#[allow(clippy::too_many_arguments)]
pub fn prepare_edit_frame_with_options(
    src_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    frame: &EditFrame,
    target_w: u32,
    target_h: u32,
    feather_px: u32,
    fill: OutpaintFill,
) -> Result<PreparedEditFrame, String> {
    let (op, out_bytes) = plan_edit_frame_op(src_rgb.len(), src_w, src_h, 3, frame, target_w, target_h)?;
    match op {
        FrameOp::Identity => {
            let resized = resize_cover_crop_rgb8(
                src_rgb,
                src_w as usize,
                src_h as usize,
                target_w as usize,
                target_h as usize,
                RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| e.to_string())?;
            Ok(PreparedEditFrame {
                rgb: resized,
                mask_gray: None,
                width: target_w,
                height: target_h,
                overlap_rect: (0, 0, target_w, target_h),
            })
        }
        FrameOp::PureCrop {
            crop_x,
            crop_y,
            crop_w,
            crop_h,
        } => {
            let cropped = crop_interleaved_slice(src_rgb, src_w, src_h, 3, crop_x, crop_y, crop_w, crop_h);
            let resized = resize_lanczos3_rgb8(
                &cropped,
                crop_w as usize,
                crop_h as usize,
                target_w as usize,
                target_h as usize,
                RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| e.to_string())?;
            Ok(PreparedEditFrame {
                rgb: resized,
                mask_gray: None,
                width: target_w,
                height: target_h,
                overlap_rect: (0, 0, target_w, target_h),
            })
        }
        FrameOp::Outpaint {
            crop_x,
            crop_y,
            crop_w,
            crop_h,
            dst_x,
            dst_y,
            dst_w,
            dst_h,
        } => {
            let cropped = crop_interleaved_slice(src_rgb, src_w, src_h, 3, crop_x, crop_y, crop_w, crop_h);
            let overlap_rgb = resize_lanczos3_rgb8(
                &cropped,
                crop_w as usize,
                crop_h as usize,
                dst_w as usize,
                dst_h as usize,
                RoundingMode::HalfAwayFromZero,
            )
            .map_err(|e| e.to_string())?;
            let bg_byte = match fill {
                OutpaintFill::White => 255u8,
                OutpaintFill::NeutralGray | OutpaintFill::EdgeSmear => 128u8,
            };
            let mut out_rgb = vec![bg_byte; out_bytes];
            let dst_stride = (target_w as usize) * 3;
            let ov_stride = (dst_w as usize) * 3;
            let x_off = (dst_x as usize) * 3;
            for row in 0..(dst_h as usize) {
                let dst_start = ((dst_y as usize) + row) * dst_stride + x_off;
                let src_start = row * ov_stride;
                out_rgb[dst_start..dst_start + ov_stride]
                    .copy_from_slice(&overlap_rgb[src_start..src_start + ov_stride]);
            }
            if fill == OutpaintFill::EdgeSmear {
                fill_outpaint_margins(&mut out_rgb, target_w, target_h, (dst_x, dst_y, dst_w, dst_h));
            }
            let mask_gray =
                build_outpaint_mask(target_w, target_h, (dst_x, dst_y, dst_w, dst_h), feather_px);
            Ok(PreparedEditFrame {
                rgb: out_rgb,
                mask_gray: Some(mask_gray),
                width: target_w,
                height: target_h,
                overlap_rect: (dst_x, dst_y, dst_w, dst_h),
            })
        }
    }
}

/// Prepare `src_rgba` (`src_w x src_h`, interleaved RGBA8) for `frame` at `(target_w, target_h)`
/// using the exact same zero-stretch crop/outpaint geometry as [`prepare_edit_frame`] while
/// preserving all 4 premultiplied RGBA channels (needed by RGBA VAEs such as Qwen-Image 2.1,
/// `QC-7`).
pub fn prepare_edit_frame_rgba8(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    frame: &EditFrame,
    target_w: u32,
    target_h: u32,
) -> Result<Vec<u8>, String> {
    prepare_edit_frame_rgba8_with_fill(
        src_rgba,
        src_w,
        src_h,
        frame,
        target_w,
        target_h,
        OutpaintFill::EdgeSmear,
    )
}

/// Prepare `src_rgba` (`src_w x src_h`, interleaved RGBA8) for `frame` at `(target_w, target_h)`
/// with configurable [`OutpaintFill`] (opaque alpha `255` in outpaint margins for solid fills).
pub fn prepare_edit_frame_rgba8_with_fill(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    frame: &EditFrame,
    target_w: u32,
    target_h: u32,
    fill: OutpaintFill,
) -> Result<Vec<u8>, String> {
    let (op, out_bytes) = plan_edit_frame_op(src_rgba.len(), src_w, src_h, 4, frame, target_w, target_h)?;
    match op {
        FrameOp::Identity => resize_cover_crop_rgba8(
            src_rgba,
            src_w as usize,
            src_h as usize,
            target_w as usize,
            target_h as usize,
            RoundingMode::TiesToEven,
        )
        .map_err(|e| e.to_string()),
        FrameOp::PureCrop {
            crop_x,
            crop_y,
            crop_w,
            crop_h,
        } => {
            let cropped = crop_interleaved_slice(src_rgba, src_w, src_h, 4, crop_x, crop_y, crop_w, crop_h);
            resize_lanczos_rgba8_premultiplied(
                &cropped,
                crop_w as usize,
                crop_h as usize,
                target_w as usize,
                target_h as usize,
                RoundingMode::TiesToEven,
            )
            .map_err(|e| e.to_string())
        }
        FrameOp::Outpaint {
            crop_x,
            crop_y,
            crop_w,
            crop_h,
            dst_x,
            dst_y,
            dst_w,
            dst_h,
        } => {
            let cropped = crop_interleaved_slice(src_rgba, src_w, src_h, 4, crop_x, crop_y, crop_w, crop_h);
            let overlap_rgba = resize_lanczos_rgba8_premultiplied(
                &cropped,
                crop_w as usize,
                crop_h as usize,
                dst_w as usize,
                dst_h as usize,
                RoundingMode::TiesToEven,
            )
            .map_err(|e| e.to_string())?;
            let mut out_rgba = vec![0u8; out_bytes];
            match fill {
                OutpaintFill::White => {
                    for px in out_rgba.chunks_exact_mut(4) {
                        px.copy_from_slice(&[255, 255, 255, 255]);
                    }
                }
                OutpaintFill::NeutralGray => {
                    for px in out_rgba.chunks_exact_mut(4) {
                        px.copy_from_slice(&[128, 128, 128, 255]);
                    }
                }
                OutpaintFill::EdgeSmear => {}
            }
            let dst_stride = (target_w as usize) * 4;
            let ov_stride = (dst_w as usize) * 4;
            let x_off = (dst_x as usize) * 4;
            for row in 0..(dst_h as usize) {
                let dst_start = ((dst_y as usize) + row) * dst_stride + x_off;
                let src_start = row * ov_stride;
                out_rgba[dst_start..dst_start + ov_stride]
                    .copy_from_slice(&overlap_rgba[src_start..src_start + ov_stride]);
            }
            if fill == OutpaintFill::EdgeSmear {
                fill_outpaint_margins_rgba8(
                    &mut out_rgba,
                    target_w,
                    target_h,
                    (dst_x, dst_y, dst_w, dst_h),
                );
            }
            Ok(out_rgba)
        }
    }
}

fn snap_overlap_to_stride(
    dst_x: u32,
    dst_y: u32,
    dst_w: u32,
    dst_h: u32,
    target_w: u32,
    target_h: u32,
    patch_stride: u32,
) -> Result<(u32, u32, u32, u32), String> {
    if patch_stride == 0 {
        return Err("patch_stride must be non-zero".to_owned());
    }
    if !target_w.is_multiple_of(patch_stride) || !target_h.is_multiple_of(patch_stride) {
        return Err(format!(
            "target dimensions ({target_w}x{target_h}) must be multiples of patch_stride {patch_stride}"
        ));
    }
    let snap = |v: u32, hi: u32| -> u32 {
        let q = ((u64::from(v) + u64::from(patch_stride) / 2) / u64::from(patch_stride)) as u32;
        (q * patch_stride).min(hi)
    };
    let sw = snap(dst_w, target_w).max(patch_stride);
    let sh = snap(dst_h, target_h).max(patch_stride);
    let sx = snap(dst_x, target_w - sw);
    let sy = snap(dst_y, target_h - sh);
    Ok((sx, sy, sw, sh))
}

/// Plan exact `patch_stride`-aligned unpadded overlap placement for an outpaint (or combined
/// crop + outpaint) `frame` inside `(target_w, target_h)` with ZERO border padding (`cr-665`).
pub fn plan_unpadded_overlap_placement(
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
    frame: &EditFrame,
    patch_stride: u32,
) -> Result<UnpaddedOverlapPlacement, String> {
    let FrameOp::Outpaint {
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        dst_x,
        dst_y,
        dst_w,
        dst_h,
    } = plan_edit_frame_geometry(src_w, src_h, frame, target_w, target_h)?
    else {
        return Err("plan_unpadded_overlap_placement requires an outpaint edit_frame".to_owned());
    };
    let (sx, sy, sw, sh) =
        snap_overlap_to_stride(dst_x, dst_y, dst_w, dst_h, target_w, target_h, patch_stride)?;
    Ok(UnpaddedOverlapPlacement {
        src_crop_rect: (crop_x, crop_y, crop_w, crop_h),
        dst_rect: (sx, sy, sw, sh),
        tok_rect: (
            sx / patch_stride,
            sy / patch_stride,
            sw / patch_stride,
            sh / patch_stride,
        ),
    })
}

fn validate_interleaved_src(src_len: usize, w: u32, h: u32, channels: usize) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err("source image dimensions must be positive".to_owned());
    }
    let expected = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(channels))
        .ok_or_else(|| "source buffer dimensions overflow".to_owned())?;
    if src_len != expected {
        return Err(format!(
            "source buffer length {src_len} does not match {w}x{h}x{channels} ({expected})"
        ));
    }
    Ok(())
}

/// Crop `src_rgb` (`src_w x src_h`, RGB8) to `placement.src_crop_rect` without adding any border
/// padding (`cr-665`).
pub fn crop_unpadded_overlap_rgb8(
    src_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    placement: &UnpaddedOverlapPlacement,
) -> Result<(Vec<u8>, u32, u32), String> {
    validate_interleaved_src(src_rgb.len(), src_w, src_h, 3)?;
    let (cx, cy, cw, ch) = placement.src_crop_rect;
    if cw == 0 || ch == 0 || cx.saturating_add(cw) > src_w || cy.saturating_add(ch) > src_h {
        return Err(format!(
            "src_crop_rect {:?} exceeds source dimensions {src_w}x{src_h}",
            placement.src_crop_rect
        ));
    }
    Ok((
        crop_interleaved_slice(src_rgb, src_w, src_h, 3, cx, cy, cw, ch),
        cw,
        ch,
    ))
}

/// Resize a cropped overlap RGB8 buffer (`crop_w x crop_h`) to `placement.dst_dims()` with
/// Lanczos-3 (zero-copy identity when dimensions already match, `cr-665`).
pub fn resize_unpadded_overlap_rgb8(
    cropped_rgb: &[u8],
    crop_w: u32,
    crop_h: u32,
    placement: &UnpaddedOverlapPlacement,
) -> Result<Vec<u8>, String> {
    validate_interleaved_src(cropped_rgb.len(), crop_w, crop_h, 3)?;
    let (dst_w, dst_h) = placement.dst_dims();
    if dst_w == 0 || dst_h == 0 {
        return Err("placement dst_dims must be positive".to_owned());
    }
    if crop_w == dst_w && crop_h == dst_h {
        return Ok(cropped_rgb.to_vec());
    }
    resize_lanczos3_rgb8(
        cropped_rgb,
        crop_w as usize,
        crop_h as usize,
        dst_w as usize,
        dst_h as usize,
        RoundingMode::HalfAwayFromZero,
    )
    .map_err(|e| e.to_string())
}

/// Crop `src_rgba` (`src_w x src_h`, RGBA8) to `placement.src_crop_rect` and resize with
/// premultiplied Lanczos-3 to `placement.dst_dims()` with ZERO border padding (`cr-665`).
pub fn prepare_unpadded_overlap_rgba8(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    placement: &UnpaddedOverlapPlacement,
) -> Result<Vec<u8>, String> {
    validate_interleaved_src(src_rgba.len(), src_w, src_h, 4)?;
    let (cx, cy, cw, ch) = placement.src_crop_rect;
    if cw == 0 || ch == 0 || cx.saturating_add(cw) > src_w || cy.saturating_add(ch) > src_h {
        return Err(format!(
            "src_crop_rect {:?} exceeds source dimensions {src_w}x{src_h}",
            placement.src_crop_rect
        ));
    }
    let (dst_w, dst_h) = placement.dst_dims();
    if dst_w == 0 || dst_h == 0 {
        return Err("placement dst_dims must be positive".to_owned());
    }
    let cropped = crop_interleaved_slice(src_rgba, src_w, src_h, 4, cx, cy, cw, ch);
    if cw == dst_w && ch == dst_h {
        return Ok(cropped);
    }
    resize_lanczos_rgba8_premultiplied(
        &cropped,
        cw as usize,
        ch as usize,
        dst_w as usize,
        dst_h as usize,
        RoundingMode::TiesToEven,
    )
    .map_err(|e| e.to_string())
}
/// Build per-token keep weights (`[rows * cols]`, `1.0` = interior original overlap, `0.0` =
/// outpaint margin) with optional cosine inward feathering (`inner_feather_tokens`) along sides
/// that touch an outpaint margin so early-step latent clamping blends smoothly without a hard box.
pub fn build_latent_keep_weights_f32(
    rows: u32,
    cols: u32,
    overlap_tok_rect: (u32, u32, u32, u32),
    inner_feather_tokens: u32,
) -> Vec<f32> {
    let (ox, oy, ow, oh) = overlap_tok_rect;
    let ox_end = (ox + ow).min(cols);
    let oy_end = (oy + oh).min(rows);
    let (has_l, has_r, has_t, has_b) = (ox > 0, ox_end < cols, oy > 0, oy_end < rows);
    let mut weights = vec![0.0_f32; (rows as usize) * (cols as usize)];
    for r in oy..oy_end {
        for c in ox..ox_end {
            let mut min_d = u32::MAX;
            if has_l { min_d = min_d.min(c - ox); }
            if has_r { min_d = min_d.min((ox_end - 1) - c); }
            if has_t { min_d = min_d.min(r - oy); }
            if has_b { min_d = min_d.min((oy_end - 1) - r); }
            let w = if inner_feather_tokens == 0 || min_d == u32::MAX || min_d >= inner_feather_tokens {
                1.0_f32
            } else {
                let frac = (min_d as f32 + 0.5) / (inner_feather_tokens as f32 + 0.5);
                0.5 - 0.5 * (std::f32::consts::PI * frac).cos()
            };
            weights[(r as usize) * (cols as usize) + (c as usize)] = w;
        }
    }
    weights
}

fn fill_outpaint_margins_rgba8(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    overlap_rect: (u32, u32, u32, u32),
) {
    let (ox, oy, ow, oh) = overlap_rect;
    let ox_end = ox + ow;
    let oy_end = oy + oh;
    if ox == 0 && oy == 0 && ox_end == width && oy_end == height {
        return;
    }

    let w_usize = width as usize;
    let mut sum = [0.0_f64; 3];
    let mut alpha_weight = 0.0_f64;
    let mut sample = |x: u32, y: u32| {
        let base = ((y as usize) * w_usize + (x as usize)) * 4;
        let a = f64::from(rgba[base + 3]) / 255.0;
        if a > 0.0 {
            sum[0] += f64::from(rgba[base]) * a;
            sum[1] += f64::from(rgba[base + 1]) * a;
            sum[2] += f64::from(rgba[base + 2]) * a;
            alpha_weight += a;
        }
    };
    for x in ox..ox_end {
        sample(x, oy);
        if oh > 1 {
            sample(x, oy_end - 1);
        }
    }
    if oh > 2 {
        for y in (oy + 1)..(oy_end - 1) {
            sample(ox, y);
            if ow > 1 {
                sample(ox_end - 1, y);
            }
        }
    }
    let ambient = if alpha_weight > 0.0 {
        [
            (sum[0] / alpha_weight) * 0.7 + 128.0 * 0.3,
            (sum[1] / alpha_weight) * 0.7 + 128.0 * 0.3,
            (sum[2] / alpha_weight) * 0.7 + 128.0 * 0.3,
        ]
    } else {
        [128.0, 128.0, 128.0]
    };

    let max_ox = ox_end - 1;
    let max_oy = oy_end - 1;
    for y in 0..height {
        let cy = y.clamp(oy, max_oy);
        let dy = f64::from(y.abs_diff(cy));
        let row_base = (y as usize) * w_usize;
        for x in 0..width {
            if (ox..ox_end).contains(&x) && (oy..oy_end).contains(&y) {
                continue;
            }
            let cx = x.clamp(ox, max_ox);
            let edge_base = ((cy as usize) * w_usize + (cx as usize)) * 4;
            let dst_base = (row_base + (x as usize)) * 4;
            let edge_a = rgba[edge_base + 3];
            if edge_a == 0 {
                rgba[dst_base..dst_base + 4].copy_from_slice(&[0, 0, 0, 0]);
                continue;
            }
            let dx = f64::from(x.abs_diff(cx));
            let dist = dx.hypot(dy);
            let relax = (dist / OUTPAINT_FILL_RELAX_PX).min(1.0) * 0.35;
            let keep = 1.0 - relax;
            for c in 0..3 {
                let v = f64::from(rgba[edge_base + c]) * keep + ambient[c] * relax;
                rgba[dst_base + c] = v.round().clamp(0.0, 255.0) as u8;
            }
            rgba[dst_base + 3] = edge_a;
        }
    }
}

/// Fills pixels outside `overlap_rect` with nearest-edge pixels softly relaxed toward a blended
/// perimeter/neutral tone so VAE encoding sees no hard seams or extreme black/white borders.
fn fill_outpaint_margins(
    rgb: &mut [u8],
    width: u32,
    height: u32,
    overlap_rect: (u32, u32, u32, u32),
) {
    let (ox, oy, ow, oh) = overlap_rect;
    let ox_end = ox + ow;
    let oy_end = oy + oh;
    if ox == 0 && oy == 0 && ox_end == width && oy_end == height {
        return;
    }

    let w_usize = width as usize;
    let mut sum = [0.0_f64; 3];
    let mut count = 0u64;
    let mut sample = |x: u32, y: u32| {
        let base = ((y as usize) * w_usize + (x as usize)) * 3;
        sum[0] += f64::from(rgb[base]);
        sum[1] += f64::from(rgb[base + 1]);
        sum[2] += f64::from(rgb[base + 2]);
        count += 1;
    };
    for x in ox..ox_end {
        sample(x, oy);
        if oh > 1 {
            sample(x, oy_end - 1);
        }
    }
    if oh > 2 {
        for y in (oy + 1)..(oy_end - 1) {
            sample(ox, y);
            if ow > 1 {
                sample(ox_end - 1, y);
            }
        }
    }
    let ambient = if count > 0 {
        [
            (sum[0] / count as f64) * 0.7 + 128.0 * 0.3,
            (sum[1] / count as f64) * 0.7 + 128.0 * 0.3,
            (sum[2] / count as f64) * 0.7 + 128.0 * 0.3,
        ]
    } else {
        [128.0, 128.0, 128.0]
    };

    let max_ox = ox_end - 1;
    let max_oy = oy_end - 1;
    for y in 0..height {
        let cy = y.clamp(oy, max_oy);
        let dy = f64::from(y.abs_diff(cy));
        let row_base = (y as usize) * w_usize;
        for x in 0..width {
            if (ox..ox_end).contains(&x) && (oy..oy_end).contains(&y) {
                continue;
            }
            let cx = x.clamp(ox, max_ox);
            let dx = f64::from(x.abs_diff(cx));
            let dist = dx.hypot(dy);
            let relax = (dist / OUTPAINT_FILL_RELAX_PX).min(1.0) * 0.35;
            let keep = 1.0 - relax;

            let edge_base = ((cy as usize) * w_usize + (cx as usize)) * 3;
            let dst_base = (row_base + (x as usize)) * 3;
            for c in 0..3 {
                let v = f64::from(rgb[edge_base + c]) * keep + ambient[c] * relax;
                rgb[dst_base + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Generates an outpaint mask (`0` inside original overlap, `255` in outpaint margins), applying
/// a smooth linear feather of up to `feather_px` pixels along internal boundaries only (never on
/// outer target canvas edges where no outpaint margin exists).
fn build_outpaint_mask(
    width: u32,
    height: u32,
    overlap_rect: (u32, u32, u32, u32),
    feather_px: u32,
) -> Vec<u8> {
    let (ox, oy, ow, oh) = overlap_rect;
    let ox_end = ox + ow;
    let oy_end = oy + oh;
    let has_left = ox > 0;
    let has_right = ox_end < width;
    let has_top = oy > 0;
    let has_bottom = oy_end < height;

    // Cap effective feather per axis so small overlap regions always keep a clean 0-valued core.
    let eff_fx = feather_px.min(ow / 4);
    let eff_fy = feather_px.min(oh / 4);

    let w_usize = width as usize;
    let mut mask = vec![255u8; w_usize * (height as usize)];

    for y in oy..oy_end {
        let row_base = (y as usize) * w_usize;
        let dy_int = {
            let mut d = u32::MAX;
            if has_top {
                d = d.min(y - oy);
            }
            if has_bottom {
                d = d.min((oy_end - 1) - y);
            }
            d
        };
        let fy_weight = if eff_fy > 0 && dy_int < eff_fy {
            1.0 - (f64::from(dy_int + 1) / f64::from(eff_fy + 1))
        } else {
            0.0
        };

        for x in ox..ox_end {
            let dx_int = {
                let mut d = u32::MAX;
                if has_left {
                    d = d.min(x - ox);
                }
                if has_right {
                    d = d.min((ox_end - 1) - x);
                }
                d
            };
            let fx_weight = if eff_fx > 0 && dx_int < eff_fx {
                1.0 - (f64::from(dx_int + 1) / f64::from(eff_fx + 1))
            } else {
                0.0
            };
            let weight = fx_weight.max(fy_weight);
            mask[row_base + (x as usize)] = (weight * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }

    mask
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn make_rgb_gradient(w: u32, h: u32) -> Vec<u8> {
        let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 255) / w.max(1)) as u8;
                let g = ((y * 255) / h.max(1)) as u8;
                let b = (((x + y) * 127) / (w + h).max(1)) as u8;
                rgb.extend_from_slice(&[r, g, b]);
            }
        }
        rgb
    }

    #[test]
    fn from_value_parses_and_validates_edit_frames() {
        assert_eq!(EditFrame::from_value(&Value::Null).unwrap(), None);

        let id = EditFrame::from_value(&json!({"x": 0, "y": 0, "w": 1, "h": 1}))
            .unwrap()
            .unwrap();
        assert!(id.is_identity());
        assert!(!id.is_pure_crop());
        assert!(!id.has_outpaint());

        let crop = EditFrame::from_value(&json!({"x": 0.1, "y": 0.2, "w": 0.5, "h": 0.6}))
            .unwrap()
            .unwrap();
        assert!(!crop.is_identity());
        assert!(crop.is_pure_crop());
        assert!(!crop.has_outpaint());

        let outpaint = EditFrame::from_value(&json!({"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0}))
            .unwrap()
            .unwrap();
        assert!(!outpaint.is_identity());
        assert!(!outpaint.is_pure_crop());
        assert!(outpaint.has_outpaint());

        // Reject invalid payloads.
        for bad in [
            json!("not-an-object"),
            json!({"x": 0, "y": 0, "w": 1}),
            json!({"x": 0, "y": 0, "w": 0, "h": 1}),
            json!({"x": 0, "y": 0, "w": -0.5, "h": 1}),
            json!({"x": 0, "y": 0, "w": 8.5, "h": 1}),
            json!({"x": 1.0, "y": 0.0, "w": 0.5, "h": 1.0}), // zero overlap on right
            json!({"x": -1.0, "y": 0.0, "w": 1.0, "h": 1.0}), // zero overlap on left
            json!({"x": 0.0, "y": 1.2, "w": 1.0, "h": 0.5}), // zero overlap below
        ] {
            assert!(
                EditFrame::from_value(&bad).is_err(),
                "expected invalid edit_frame to fail: {bad}"
            );
        }
        assert!(
            EditFrame::rect(f64::NAN, 0.0, 1.0, 1.0)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn identity_preserves_pixels_without_mask() {
        let src = make_rgb_gradient(64, 48);
        let prepared = prepare_edit_frame(&src, 64, 48, &EditFrame::IDENTITY, 64, 48).unwrap();
        assert_eq!(prepared.width, 64);
        assert_eq!(prepared.height, 48);
        assert_eq!(prepared.overlap_rect, (0, 0, 64, 48));
        assert!(prepared.mask_gray.is_none());
        assert_eq!(prepared.rgb, src);
    }

    #[test]
    fn pure_crop_extracts_exact_subregion_without_mask() {
        let src = make_rgb_gradient(64, 64);
        let frame = EditFrame::rect(0.25, 0.25, 0.5, 0.5);
        assert!(frame.is_pure_crop());
        let prepared = prepare_edit_frame(&src, 64, 64, &frame, 32, 32).unwrap();
        assert_eq!(prepared.width, 32);
        assert_eq!(prepared.height, 32);
        assert_eq!(prepared.overlap_rect, (0, 0, 32, 32));
        assert!(prepared.mask_gray.is_none());

        let expected = crop_interleaved_slice(&src, 64, 64, 3, 16, 16, 32, 32);
        assert_eq!(prepared.rgb, expected);
    }

    /// cr-584: Klein kept 11 rows of stretched edge at the top of a picture that was only extended to its sides.
    #[test]
    fn the_source_reaches_each_side_that_is_not_extended_and_the_lock_holds_nothing_else() {
        let sources = [(896, 1184), (1001, 1600), (1184, 896), (1920, 1080), (640, 640), (333, 1000), (1008, 756)];
        let frames = [
            [-0.4, 0.0, 1.8, 1.0], [0.0, -0.3, 1.0, 1.6], [-0.5, 0.0, 1.5, 1.0], [0.0, 0.0, 1.5, 1.0], [0.0, -0.25, 1.0, 1.25],
            [-0.0954, 0.0, 1.5155, 0.9354], [0.2, -0.3, 0.6, 1.3], [-0.2, -0.2, 1.4, 1.4], [-0.01, 0.0, 1.02, 1.0],
            [-0.01, 0.0, 1.51, 1.0], [0.0, -0.5, 1.0, 1.505],
        ];
        let mut unlike = 0;
        for (w, h) in sources {
            let src = vec![9; (w * h * 3) as usize];
            for [x, y, fw, fh] in frames {
                let frame = EditFrame::rect(x, y, fw, fh);
                for (grid, megapixels) in [(16u32, 1.0), (32, 0.25), (32, 1.0), (32, 4.0)] {
                    let shape = frame.output_aspect_ratio(w, h);
                    let side = |pixels: f64| ((pixels / f64::from(grid)).round() as u32).max(1) * grid;
                    let (tw, th) = (side((megapixels * 1048576.0 * shape).sqrt()), side((megapixels * 1048576.0 / shape).sqrt()));
                    let (fpw, fph) = frame.framed_dimensions(w, h);
                    if aspect_ratio_mismatches(fpw, fph, tw, th) {
                        continue;
                    }
                    let case = format!("{w}x{h}, frame {x} {y} {fw} {fh}, canvas {tw}x{th}");
                    unlike += usize::from((shape - f64::from(tw) / f64::from(th)).abs() > 1e-3);
                    let (FrameOp::Outpaint { crop_x, crop_y, crop_w, crop_h, dst_x, dst_y, dst_w, dst_h }, _) =
                        plan_edit_frame_op(src.len(), w, h, 3, &frame, tw, th).unwrap()
                    else {
                        panic!("{case}: not an outpaint")
                    };
                    assert!(crop_x + crop_w <= w && crop_y + crop_h <= h && dst_x + dst_w <= tw && dst_y + dst_h <= th, "{case}");
                    let reached = [x < 0.0 || dst_x == 0, y < 0.0 || dst_y == 0, x + fw > 1.0 || dst_x + dst_w == tw, y + fh > 1.0 || dst_y + dst_h == th];
                    assert_eq!(reached, [true; 4], "{case}: a side that isn't extended has padding");
                    let (sx, sy) = (f64::from(dst_w) / f64::from(crop_w), f64::from(dst_h) / f64::from(crop_h));
                    let off = |s: f64, len: u32| (s - sx.min(sy)) * f64::from(len);
                    assert!(off(sx, crop_w) <= 2.0 + sx && off(sy, crop_h) <= 2.0 + sy, "{case}: stretched {sx} {sy}");
                    let s = sx.min(sy);
                    for (name, start, len, src, target, crop) in [("wide", x, fw, w, tw, (crop_x, crop_w)), ("high", y, fh, h, th, (crop_y, crop_h))] {
                        let (start, len, src) = (start * f64::from(src), len * f64::from(src), f64::from(src));
                        let margins = (-start).max(0.0) + (start + len - src).max(0.0);
                        if len * s - f64::from(target) + 2.0 * s < margins * s {
                            let whole = (start.max(0.0).round() as u32, ((start + len).min(src).round() - start.max(0.0).round()) as u32);
                            assert_eq!(crop, whole, "{case}: the source is cut, {name}, though a margin has room");
                        }
                    }
                    let locked = overlap_patches((dst_x, dst_y, dst_w, dst_h), grid).unwrap();
                    let weights = build_latent_keep_weights_f32(th / grid, tw / grid, locked, 1);
                    for (at, _) in weights.iter().enumerate().filter(|(_, weight)| **weight > 0.0) {
                        let (px, py) = (at as u32 % (tw / grid) * grid, at as u32 / (tw / grid) * grid);
                        let inside = px >= dst_x && py >= dst_y && px + grid <= dst_x + dst_w && py + grid <= dst_y + dst_h;
                        assert!(inside, "{case}: the patch at {px} {py} is locked and has padding");
                    }
                }
            }
        }
        assert!(unlike > 50, "{unlike} canvases without exactly the frame's shape");

        let src = vec![9; 4032 * 3024 * 3];
        let (op, _) = plan_edit_frame_op(src.len(), 4032, 3024, 3, &EditFrame::rect(-0.01, 0.0, 1.51, 1.0), 1440, 736).unwrap();
        assert!(matches!(op, FrameOp::Outpaint { crop_x: 0, crop_w: 4032, crop_h: 3024, dst_y: 0, dst_h: 736, .. }), "a thin margin beside a wide one");

        let seen = prepare_edit_frame(&vec![9; 896 * 1184 * 3], 896, 1184, &EditFrame::rect(-0.4, 0.0, 1.8, 1.0), 2368, 1760).unwrap();
        assert_eq!(seen.overlap_rect, (518, 0, 1332, 1760));
        assert_eq!(overlap_patches(seen.overlap_rect, 16), Some((33, 0, 82, 110)));
        let mask = seen.mask_gray.unwrap();
        assert!([0, 1759].iter().all(|row| mask[row * 2368 + 1184] == 0), "the first and the last row are the source's");
        assert_eq!(overlap_patches((5, 5, 20, 20), 16), None);
    }

    /// A canvas of another shape on purpose: what it has more is painted on both sides, as before.
    #[test]
    fn a_canvas_of_another_shape_has_its_own_margins() {
        let src = make_rgb_gradient(64, 64);
        let prepared = prepare_edit_frame(&src, 64, 64, &EditFrame::rect(-0.5, 0.0, 2.0, 1.0), 128, 128).unwrap();
        assert_eq!(prepared.overlap_rect, (32, 32, 64, 64));
    }

    #[test]
    fn outpaint_right_preserves_left_half_and_feathers_only_internal_seam() {
        let src = make_rgb_gradient(64, 64);
        let frame = EditFrame::rect(0.0, 0.0, 2.0, 1.0);
        assert!(frame.has_outpaint());
        assert!((frame.output_aspect_ratio(64, 64) - 2.0).abs() < 1e-9);

        let prepared = prepare_edit_frame(&src, 64, 64, &frame, 128, 64).unwrap();
        assert_eq!(prepared.overlap_rect, (0, 0, 64, 64));
        let mask = prepared.mask_gray.as_ref().expect("outpaint mask expected");
        assert_eq!(mask.len(), 128 * 64);

        // Left, top, and bottom outer canvas edges must stay 0 (NOT feathered!).
        for y in 0..64 {
            assert_eq!(mask[y * 128], 0, "left outer edge must stay 0 at y={y}");
        }
        for x in 0..60 {
            assert_eq!(mask[x], 0, "top outer edge must stay 0 at x={x}");
            assert_eq!(
                mask[63 * 128 + x],
                0,
                "bottom outer edge must stay 0 at x={x}"
            );
        }
        // Right outpaint margin [64..128) must be strictly 255 everywhere.
        for y in 0..64 {
            for x in 64..128 {
                assert_eq!(
                    mask[y * 128 + x],
                    255,
                    "outpaint margin must be 255 at ({x}, {y})"
                );
            }
        }
        // Internal seam at x in 60..64 must ramp monotonically from 0 toward 255.
        let row = 32 * 128;
        assert_eq!(mask[row + 59], 0);
        assert!(mask[row + 60] > 0 && mask[row + 60] < mask[row + 61]);
        assert!(mask[row + 61] < mask[row + 62]);
        assert!(mask[row + 62] < mask[row + 63]);
        assert!(mask[row + 63] < 255);
        assert_eq!(mask[row + 64], 255);

        // Original overlap RGB pixels must be preserved bit-for-bit at 1:1 scale.
        for y in 0..64usize {
            let src_row = &src[y * 64 * 3..(y + 1) * 64 * 3];
            let dst_row = &prepared.rgb[y * 128 * 3..y * 128 * 3 + 64 * 3];
            assert_eq!(dst_row, src_row);
        }
    }

    #[test]
    fn outpaint_all_sides_centers_overlap_and_sets_mask_polarity() {
        let src = make_rgb_gradient(64, 64);
        let frame = EditFrame::rect(-0.5, -0.5, 2.0, 2.0);
        let prepared = prepare_edit_frame_with_feather(&src, 64, 64, &frame, 128, 128, 0).unwrap();
        assert_eq!(prepared.overlap_rect, (32, 32, 64, 64));
        let mask = prepared.mask_gray.as_ref().expect("outpaint mask expected");

        for y in 0..128usize {
            for x in 0..128usize {
                let inside = (32..96).contains(&x) && (32..96).contains(&y);
                let expected = if inside { 0u8 } else { 255u8 };
                assert_eq!(
                    mask[y * 128 + x],
                    expected,
                    "hard mask polarity mismatch at ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn combined_crop_and_outpaint_3_4_to_16_9_preserves_exact_uniform_scale() {
        // 3:4 portrait source (96x128) reframed to 16:9 landscape via vertical crop + horizontal outpaint.
        // frame_w_px = 2.0 * 96 = 192, frame_h_px = 0.84375 * 128 = 108 -> 192 / 108 = 16 / 9!
        let src_w = 96u32;
        let src_h = 128u32;
        let src = make_rgb_gradient(src_w, src_h);
        let frame = EditFrame::rect(-0.5, 0.078_125, 2.0, 0.843_75);
        assert!(frame.has_outpaint());
        assert!((frame.output_aspect_ratio(src_w, src_h) - (16.0 / 9.0)).abs() < 1e-9);

        // Exact 16:9 target (192x108): overlap should be 96x108 centered horizontally at x=48..144.
        let exact = prepare_edit_frame(&src, src_w, src_h, &frame, 192, 108).unwrap();
        assert_eq!(exact.overlap_rect, (48, 0, 96, 108));
        let mask = exact.mask_gray.as_ref().unwrap();
        assert_eq!(mask[54 * 192 + 10], 255); // left outpaint margin
        assert_eq!(mask[54 * 192 + 96], 0); // overlap interior
        assert_eq!(mask[54 * 192 + 180], 255); // right outpaint margin
        // Top & bottom touch canvas edge -> no vertical feather!
        assert_eq!(mask[96], 0);
        assert_eq!(mask[107 * 192 + 96], 0);

        // Bucket-snapped target (168x96, aspect 1.75 instead of 1.7778): MUST NOT stretch!
        let snapped = prepare_edit_frame(&src, src_w, src_h, &frame, 168, 96).unwrap();
        let (ox, oy, ow, oh) = snapped.overlap_rect;
        let scale_x = f64::from(ow) / f64::from(src_w);
        let scale_y = f64::from(oh) / 108.0;
        assert!(
            ((scale_x / scale_y) - 1.0).abs() < 0.015,
            "overlap must scale uniformly without aspect distortion: scale_x={scale_x}, scale_y={scale_y}, overlap_rect={:?}",
            snapped.overlap_rect
        );
        assert!(ox + ow <= 168 && oy + oh <= 96);
    }

    #[test]
    fn mismatched_target_aspect_never_stretches_source_pixels() {
        let src = make_rgb_gradient(80, 120); // 2:3 portrait
        let frame = EditFrame::rect(-0.25, 0.0, 1.5, 1.0);
        // Even with a wildly different square 120x120 target, overlap stays 2:3 (80x120 scaled uniformly).
        let prepared = prepare_edit_frame(&src, 80, 120, &frame, 120, 120).unwrap();
        let (_, _, ow, oh) = prepared.overlap_rect;
        let src_ratio = 80.0 / 120.0;
        let dst_ratio = f64::from(ow) / f64::from(oh);
        assert!(
            ((dst_ratio / src_ratio) - 1.0).abs() < 0.02,
            "outpaint overlap ratio {dst_ratio} drifted from source ratio {src_ratio}"
        );
    }

    #[test]
    fn resolve_effective_edit_frame_handles_explicit_snapped_and_mismatched_ratios() {
        // Explicit frame is always honored verbatim.
        let crop = EditFrame::rect(0.1, 0.2, 0.5, 0.5);
        assert_eq!(
            resolve_effective_edit_frame(Some(crop), 1000, 1000, 1024, 1024),
            crop
        );

        // Within 5% grid-snapping tolerance (1920x1080 -> 1344x768, ~1.6% delta) stays identity,
        // and `prepare_edit_frame(&EditFrame::identity())` still applies zero-stretch cover-crop.
        let snapped = resolve_effective_edit_frame(None, 1920, 1080, 1344, 768);
        assert_eq!(snapped, EditFrame::identity());
        assert!(!snapped.has_outpaint());
        let mut barred = vec![0u8; 102 * 100 * 3];
        for y in 0..100usize {
            for x in 0..102usize {
                let off = (y * 102 + x) * 3;
                if x == 0 || x == 101 {
                    barred[off] = 255;
                } else {
                    barred[off + 1] = 255;
                }
            }
        }
        // 102x100 -> 100x100 (2% delta, below 5% tolerance): identity cover-crop trims 1px
        // left/right border cleanly with zero stretch and no outpaint mask.
        let id_prep = prepare_edit_frame(&barred, 102, 100, &EditFrame::identity(), 100, 100)
            .expect("identity cover-crop");
        assert!(id_prep.mask_gray.is_none());
        assert!(id_prep.rgb.chunks_exact(3).all(|px| px == [0, 255, 0]));

        // 3:4 portrait forced to 16:9 landscape -> centered horizontal outpaint preserving full subject.
        let wide = resolve_effective_edit_frame(None, 768, 1024, 1344, 768);
        assert!(wide.has_outpaint());
        assert!(wide.validate().is_ok());
        assert!((wide.y).abs() < 1e-9 && (wide.h - 1.0).abs() < 1e-9);
        assert!(wide.x < 0.0 && wide.x + wide.w > 1.0);
        let prepared_wide =
            prepare_edit_frame(&make_rgb_gradient(72, 96), 72, 96, &wide, 168, 96).unwrap();
        let (_, _, ow, oh) = prepared_wide.overlap_rect;
        assert_eq!(oh, 96);
        assert_eq!(ow, 72);
        assert!(prepared_wide.mask_gray.is_some());

        // 16:9 landscape forced to 3:4 portrait -> centered vertical outpaint preserving full subject.
        let tall = resolve_effective_edit_frame(None, 1344, 768, 768, 1024);
        assert!(tall.has_outpaint());
        assert!(tall.validate().is_ok());
        assert!((tall.x).abs() < 1e-9 && (tall.w - 1.0).abs() < 1e-9);
        assert!(tall.y < 0.0 && tall.y + tall.h > 1.0);

        // Extreme aspect mismatch clamps cleanly to MAX_FRAME_SPAN so validate() always succeeds.
        let extreme = resolve_effective_edit_frame(None, 100, 1000, 1000, 50);
        assert!(extreme.validate().is_ok());
        assert!((extreme.w - MAX_FRAME_SPAN).abs() < 1e-9);

        // `framed_dimensions` and `parse_field` helpers.
        assert_eq!(
            EditFrame::rect(-0.5, 0.0, 2.0, 0.5).framed_dimensions(100, 200),
            (200, 100)
        );
        let map = json!({"edit_frame": {"x": -0.25, "y": 0.0, "w": 1.5, "h": 1.0}})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(
            EditFrame::parse_field(&map).unwrap(),
            Some(EditFrame::rect(-0.25, 0.0, 1.5, 1.0))
        );
        let map_pure = json!({"edit_frame": {"x": -0.25, "y": 0.0, "w": 1.5, "h": 1.0, "preserve_interior": true}})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(
            EditFrame::parse_field(&map_pure).unwrap(),
            Some(EditFrame::rect(-0.25, 0.0, 1.5, 1.0).with_preserve_interior(true))
        );
        let empty = serde_json::Map::new();
        assert_eq!(EditFrame::parse_field(&empty).unwrap(), None);
    }

    #[test]
    fn resolve_inherited_canvas_aspect_gates_edit_vs_plain_reference() {
        let outpaint = EditFrame::rect(-0.5, 0.0, 2.0, 1.0);
        // Plain reference-only (no edit target, no edit_frame) NEVER inherits ref aspect ratio.
        assert_eq!(
            resolve_inherited_canvas_aspect(false, false, None, Some((1920, 1080))),
            None
        );
        // Explicit dimensions/aspect_ratio always take precedence over inheritance.
        assert_eq!(
            resolve_inherited_canvas_aspect(true, true, Some(outpaint), Some((1920, 1080))),
            None
        );
        // Edit target without explicit dimensions inherits source aspect ratio verbatim.
        assert_eq!(
            resolve_inherited_canvas_aspect(false, true, None, Some((1920, 1080))),
            Some((1920, 1080))
        );
        // Explicit edit_frame inherits framed aspect ratio even without `has_edit_target`.
        assert_eq!(
            resolve_inherited_canvas_aspect(false, false, Some(outpaint), Some((768, 1024))),
            Some((1536, 1024))
        );
        // Zero or missing dimensions return None cleanly.
        assert_eq!(
            resolve_inherited_canvas_aspect(false, true, None, Some((0, 1080))),
            None
        );
        assert_eq!(
            resolve_inherited_canvas_aspect(false, true, None, None),
            None
        );
    }

    #[test]
    fn prepare_edit_frame_rgba8_preserves_alpha_across_identity_crop_and_outpaint() {
        // 32x32 RGBA: left half opaque red `(255, 0, 0, 255)`, right half transparent `(0, 0, 0, 0)`.
        let mut src = Vec::with_capacity(32 * 32 * 4);
        for _y in 0..32 {
            for x in 0..32 {
                if x < 16 {
                    src.extend_from_slice(&[255, 0, 0, 255]);
                } else {
                    src.extend_from_slice(&[0, 0, 0, 0]);
                }
            }
        }

        // Identity downscale preserves alpha with zero dark-fringe bleeding.
        let id = prepare_edit_frame_rgba8(&src, 32, 32, &EditFrame::identity(), 16, 16).unwrap();
        assert_eq!(id.len(), 16 * 16 * 4);
        for px in id.chunks_exact(4) {
            if px[3] > 0 {
                assert!(px[0] >= 250 && px[1] == 0 && px[2] == 0, "dark fringe in {px:?}");
            } else {
                assert_eq!(px, &[0, 0, 0, 0]);
            }
        }

        // Pure crop on the transparent half stays transparent.
        let crop_r = EditFrame::rect(0.5, 0.0, 0.5, 1.0);
        let cropped = prepare_edit_frame_rgba8(&src, 32, 32, &crop_r, 16, 16).unwrap();
        assert!(cropped.chunks_exact(4).all(|px| px == [0, 0, 0, 0]));

        // Outpaint to 64x32 preserves left opaque red edge & extends transparent right edge cleanly.
        let out_f = EditFrame::rect(-0.5, 0.0, 2.0, 1.0);
        let out = prepare_edit_frame_rgba8(&src, 32, 32, &out_f, 64, 32).unwrap();
        assert_eq!(&out[(16 * 64 + 16) * 4..(16 * 64 + 16) * 4 + 4], &[255, 0, 0, 255]);
        assert_eq!(&out[(16 * 64 + 47) * 4..(16 * 64 + 47) * 4 + 4], &[0, 0, 0, 0]);
        assert_eq!(&out[(16 * 64 + 60) * 4..(16 * 64 + 60) * 4 + 4], &[0, 0, 0, 0]);
    }

    #[test]
    fn outpaint_fills_and_latent_keep_weights() {
        let src_rgb = vec![40u8; 32 * 32 * 3];
        let src_rgba = vec![40u8, 80, 120, 255].repeat(32 * 32);
        let ef = EditFrame::rect(-0.5, 0.0, 2.0, 1.0);

        let white_rgb = prepare_edit_frame_with_options(&src_rgb, 32, 32, &ef, 64, 32, 0, OutpaintFill::White).unwrap();
        assert_eq!(&white_rgb.rgb[0..3], &[255, 255, 255]);
        assert_eq!(&white_rgb.rgb[(16 * 64 + 32) * 3..(16 * 64 + 32) * 3 + 3], &[40, 40, 40]);

        let gray_rgba = prepare_edit_frame_rgba8_with_fill(&src_rgba, 32, 32, &ef, 64, 32, OutpaintFill::NeutralGray).unwrap();
        assert_eq!(&gray_rgba[0..4], &[128, 128, 128, 255]);
        let white_rgba = prepare_edit_frame_rgba8_with_fill(&src_rgba, 32, 32, &ef, 64, 32, OutpaintFill::White).unwrap();
        assert_eq!(&white_rgba[0..4], &[255, 255, 255, 255]);

        let w = build_latent_keep_weights_f32(4, 8, (2, 0, 4, 4), 1);
        assert_eq!(w[0], 0.0);
        assert_eq!(w[7], 0.0);
        assert!(w[2] > 0.0 && w[2] < 1.0, "feathered left boundary token");
        assert_eq!(w[3], 1.0, "interior overlap token");
        assert_eq!(w[3 * 8 + 3], 1.0, "bottom edge without margin stays 1.0");
    }

    #[test]
    fn two_workflow_outpaint_gate_separates_pure_outpaint_from_edit_with_outpainting() {
        let headlock_frame = EditFrame::rect(-0.0954, 0.0, 1.5155, 0.9354);
        let pure_frame = headlock_frame.with_preserve_interior(true);
        let crop_only = EditFrame::rect(0.1, 0.1, 0.5, 0.5).with_preserve_interior(true);

        // Workflow (1) Pure Outpainting: explicit `preserve_interior: true` OR blank/tag-only
        // prompt on a single-image outpaint.
        assert!(is_pure_outpaint(Some(pure_frame), "extend the stone wall and lanterns", 1));
        assert!(is_pure_outpaint(Some(pure_frame), "", 1));
        assert!(is_pure_outpaint(Some(headlock_frame), "", 1));
        assert!(is_pure_outpaint(Some(headlock_frame), "   ", 1));
        assert!(is_pure_outpaint(Some(headlock_frame), "<Picture 1>", 1));
        assert!(is_pure_outpaint(Some(headlock_frame), "<image1>", 1));
        assert!(is_pure_outpaint(Some(headlock_frame), "<edit:写真>", 1));
        assert!(is_pure_outpaint(Some(headlock_frame), "image 1", 1));

        // Non-ASCII / CJK / Unicode prompts and unmatched `<` MUST be treated as real edit
        // instructions, NEVER misclassified as blank prompts (`cr-584`).
        assert!(!is_blank_edit_prompt("<image1> 把背景换成暗黑地牢"));
        assert!(!is_blank_edit_prompt("<edit:写真> 背景を暗黒の地下牢に変更"));
        assert!(!is_blank_edit_prompt("<image1> café"));
        assert!(!is_blank_edit_prompt("<image1> < 20°C"));
        assert!(!is_blank_edit_prompt("< 20°C"));
        assert!(!is_blank_edit_prompt("<a < b>"));
        assert!(!is_pure_outpaint(Some(headlock_frame), "<image1> 把背景换成暗黑地牢", 1));
        assert!(!is_pure_outpaint(Some(headlock_frame), "< 20°C", 1));

        // Workflow (2) Edit-with-outpainting: multi-ref edits ALWAYS disable interior locking
        // (even if `preserve_interior: true`), and non-empty prompts with `preserve_interior: false`
        // disable interior locking.
        assert!(!is_pure_outpaint(Some(pure_frame), "", 2));
        assert!(!is_pure_outpaint(Some(pure_frame), "extend the scene", 4));
        assert!(!is_pure_outpaint(
            Some(headlock_frame),
            "Replace both women with <Picture 2>/<Picture 3> and <Picture 4> in a dungeon",
            4,
        ));
        assert!(!is_pure_outpaint(
            Some(headlock_frame),
            "Replace the grey studio with a dark stone dungeon and remove watermarks",
            1,
        ));
        assert!(!is_pure_outpaint(Some(headlock_frame), "extend horizon", 1));
        assert!(!is_pure_outpaint(Some(crop_only), "", 1));
        assert!(!is_pure_outpaint(None, "", 1));

        // Clean unpadded overlap crop extracts the exact framed source region with zero padding.
        let src = make_rgb_gradient(100, 160);
        let (ov_rgb, ov_w, ov_h) =
            crop_edit_frame_overlap_rgb8(&src, 100, 160, &headlock_frame).unwrap();
        assert_eq!((ov_w, ov_h), (100, 150));
        assert_eq!(ov_rgb, &src[..100 * 150 * 3]);
    }

    #[test]
    fn unpadded_overlap_placement_handles_all_geometries_and_strides() {
        // 1. Symmetric horizontal expand (`-0.25..+1.25`) on both H3 (32px) and Klein (16px) grids.
        let sym = EditFrame::rect(-0.25, 0.0, 1.50, 1.0);
        let p32 = plan_unpadded_overlap_placement(1024, 1024, 2496, 1664, &sym, 32).unwrap();
        assert_eq!(p32.src_crop_rect, (0, 0, 1024, 1024));
        assert_eq!(p32.dst_rect, (416, 0, 1664, 1664));
        assert_eq!(p32.tok_rect, (13, 0, 52, 52));
        assert_eq!(p32.rope_offset_hw(), (0, 13));
        let p16 = plan_unpadded_overlap_placement(1024, 1024, 2496, 1664, &sym, 16).unwrap();
        assert_eq!(p16.dst_rect, (416, 0, 1664, 1664));
        assert_eq!(p16.tok_rect, (26, 0, 104, 104));
        assert_eq!(p16.rope_offset_hw(), (0, 26));

        // 2. Right-only expand pins left edge at `dst_x = 0` (`tok_x = 0`).
        let right = EditFrame::rect(0.0, 0.0, 1.50, 1.0);
        let pr = plan_unpadded_overlap_placement(1024, 1024, 2496, 1664, &right, 32).unwrap();
        assert_eq!(pr.dst_rect, (0, 0, 1664, 1664));
        assert_eq!(pr.tok_rect, (0, 0, 52, 52));

        // 3. Left-only expand reaches the exact right canvas edge (`dst_x + dst_w == target_w`).
        let left = EditFrame::rect(-0.50, 0.0, 1.50, 1.0);
        let pl = plan_unpadded_overlap_placement(1024, 1024, 2496, 1664, &left, 32).unwrap();
        assert_eq!(pl.dst_rect, (832, 0, 1664, 1664));
        assert_eq!(pl.dst_rect.0 + pl.dst_rect.2, 2496);
        assert_eq!(pl.tok_rect, (26, 0, 52, 52));

        // 4. 4-sided zoom-out (`-0.25, -0.10, 1.50, 1.20`) centers cleanly with < 1% aspect drift.
        let zoom4 = EditFrame::rect(-0.25, -0.10, 1.50, 1.20);
        let pz = plan_unpadded_overlap_placement(1000, 1200, 2112, 2016, &zoom4, 32).unwrap();
        assert_eq!(pz.src_crop_rect, (0, 0, 1000, 1200));
        assert_eq!(pz.dst_rect, (352, 160, 1408, 1696));
        assert_eq!(pz.tok_rect, (11, 5, 44, 53));
        assert_eq!(pz.rope_offset_hw(), (5, 11));
        let dst_ar = f64::from(pz.dst_rect.2) / f64::from(pz.dst_rect.3);
        let src_ar = 1000.0 / 1200.0;
        assert!(((dst_ar / src_ar) - 1.0).abs() < 0.01);

        // 5. Combined crop + outpaint (`x=0.20, w=1.20`: crops left 20%, extends right 40%).
        let combo = EditFrame::rect(0.20, 0.0, 1.20, 1.0);
        let pc = plan_unpadded_overlap_placement(1000, 1000, 2240, 1856, &combo, 32).unwrap();
        assert_eq!(pc.src_crop_rect, (200, 0, 800, 1000));
        assert_eq!(pc.dst_rect.0, 0);
        assert_eq!(pc.dst_rect.1, 0);
        assert_eq!(pc.dst_rect.3, 1856);
        assert_eq!(pc.dst_rect.2, 1472);
        assert_eq!(pc.tok_rect, (0, 0, 46, 58));

        // Verify RGB8 & RGBA8 crop/resize helpers preserve only the right 80% (no left 20% leak).
        let mut split_rgb = Vec::with_capacity(100 * 100 * 3);
        let mut split_rgba = Vec::with_capacity(100 * 100 * 4);
        for _y in 0..100 {
            for x in 0..100 {
                if x < 20 {
                    split_rgb.extend_from_slice(&[255, 0, 0]);
                    split_rgba.extend_from_slice(&[255, 0, 0, 255]);
                } else {
                    split_rgb.extend_from_slice(&[0, 220, 0]);
                    split_rgba.extend_from_slice(&[0, 220, 0, 255]);
                }
            }
        }
        let pc_small = plan_unpadded_overlap_placement(100, 100, 192, 160, &combo, 32).unwrap();
        let (ov_rgb, cw, ch) = crop_unpadded_overlap_rgb8(&split_rgb, 100, 100, &pc_small).unwrap();
        assert_eq!((cw, ch), (80, 100));
        assert!(ov_rgb.chunks_exact(3).all(|px| px == [0, 220, 0]));
        let resized_rgb = resize_unpadded_overlap_rgb8(&ov_rgb, cw, ch, &pc_small).unwrap();
        assert_eq!(resized_rgb.len(), (pc_small.dst_rect.2 * pc_small.dst_rect.3 * 3) as usize);
        assert!(resized_rgb.chunks_exact(3).all(|px| px[1] > 200 && px[0] < 20));
        let resized_rgba = prepare_unpadded_overlap_rgba8(&split_rgba, 100, 100, &pc_small).unwrap();
        assert_eq!(resized_rgba.len(), (pc_small.dst_rect.2 * pc_small.dst_rect.3 * 4) as usize);
        assert!(resized_rgba.chunks_exact(4).all(|px| px[1] > 200 && px[0] < 20 && px[3] == 255));

        // 6. Pure crop and non-aligned target fail cleanly.
        let pure_crop = EditFrame::rect(0.20, 0.05, 0.55, 0.65);
        assert!(plan_unpadded_overlap_placement(1000, 1000, 1024, 1024, &pure_crop, 32).is_err());
        assert!(plan_unpadded_overlap_placement(1000, 1000, 1000, 1000, &sym, 32).is_err());
    }
}
