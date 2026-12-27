//! Pure-Rust image containers (`RgbImage`, `RgbaImage`), PNG RGB/RGBA encoders, RFC 9649
//! lossless WebP (`VP8L`) encoder/decoder, binary PPM `P6` encoder/decoder, float-domain
//! [`PixelIntegrityStats`] & [`check_finite_rgb`], NCHW/HWC pixel conversions, and
//! (under `feature = "ffmpeg"`) hardened local single-frame image decoding.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{Read as _, Seek as _, SeekFrom, Write};
use std::path::Path;
use std::sync::OnceLock;

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};

use crate::{MediaError, Result};

// ============================================================================
// Pixel-Count Limit & Header-First Image Probing (cl-1365)
// ============================================================================

/// Maximum decoded image/frame pixel count (200 MP): above 200 MP camera sensors
/// (`16320x12240 = 199.7 MP`) and below WebP's `16384x16384` (`268.4 MP`) bomb ceiling.
pub const MAX_IMAGE_PIXELS: u64 = 200_000_000;
/// Maximum raw compressed file size read into memory by pure-Rust image decoders (512 MiB).
pub const MAX_IMAGE_FILE_BYTES: u64 = 512 * 1024 * 1024;
/// Bounded prefix read from an open `File` when probing image headers (64 KiB).
const PROBE_HEAD_BYTES: usize = 64 * 1024;
/// Maximum number of container chunks/segments scanned while probing a header.
const PROBE_MAX_SEGMENTS: usize = 256;

/// Requested output pixel layout for single-pass image decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelLayout {
    Rgb,
    Rgba,
}

impl PixelLayout {
    #[inline]
    pub fn channels(self) -> usize {
        match self {
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }

    #[cfg(feature = "ffmpeg")]
    #[inline]
    fn ffmpeg_pix_fmt(self) -> &'static str {
        match self {
            Self::Rgb => "rgb24",
            Self::Rgba => "rgba",
        }
    }
}

/// Image container format detected by [`probe_file`] / [`probe_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    Png,
    Jpeg,
    WebpVp8,
    WebpVp8l,
    WebpVp8x,
    Gif,
    Ppm,
    Pam,
}

/// Header metadata probed from an image file or prefix without decoding pixels.
///
/// `width` and `height` are the displayed dimensions (already EXIF-swapped for JPEG orientations
/// `5..=8`, matching browser rendering).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageHeader {
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
    /// EXIF orientation (`1..=8`; `1` when upright or absent).
    pub orientation: u8,
    /// `true` when the header indicates the image may contain alpha/transparency.
    pub alpha: bool,
}

impl ImageHeader {
    /// Total pixel count (`width * height`).
    #[inline]
    pub fn pixels(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }
}

/// Validate `(width, height)` against [`MAX_IMAGE_PIXELS`], refusing oversized headers with
/// `image_too_large` before any pixel buffer is allocated.
pub fn check_pixel_limit(width: u32, height: u32, label: &str) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(MediaError::Geometry(format!(
            "image {label} has zero dimension ({width}x{height})"
        )));
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(MediaError::Geometry(format!(
            "image_too_large: {label} is {width}x{height} ({:.1} MP); images decode up to {} MP",
            pixels as f64 / 1_000_000.0,
            MAX_IMAGE_PIXELS / 1_000_000
        )));
    }
    usize::try_from(pixels).map_err(|_| {
        MediaError::Geometry(format!(
            "image_too_large: {label} pixel count {width}x{height} overflows usize"
        ))
    })
}

/// Probe image header metadata from an open file without reading the full file into memory
/// (reads only up to 64 KiB + bounded chunk/segment seeks).
pub fn probe_file(path: &Path) -> Option<ImageHeader> {
    let mut file = File::open(path).ok()?;
    let mut head = [0u8; 32];
    let mut read = 0usize;
    while read < head.len() {
        match file.read(&mut head[read..]).ok()? {
            0 => break,
            n => read += n,
        }
    }
    let head = &head[..read];
    let u16_le = |at: usize| {
        head.get(at..at + 2)
            .map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])))
    };
    let u24_le = |at: usize| {
        head.get(at..at + 3)
            .map(|b| u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16))
    };
    let u32_be = |at: usize| {
        head.get(at..at + 4)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    };

    let header = if head.starts_with(b"\x89PNG\r\n\x1a\n") && head.get(12..16) == Some(b"IHDR") {
        let ihdr_len = u32_be(8)?;
        if ihdr_len < 13 {
            return None;
        }
        let width = u32_be(16)?;
        let height = u32_be(20)?;
        let color_type = *head.get(25)?;
        let alpha = match color_type {
            0 | 2 => png_file_has_trns(&mut file, 8 + 12 + u64::from(ihdr_len)),
            _ => true,
        };
        ImageHeader {
            format: ImageFormat::Png,
            width,
            height,
            orientation: 1,
            alpha,
        }
    } else if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
        ImageHeader {
            format: ImageFormat::Gif,
            width: u16_le(6)?,
            height: u16_le(8)?,
            orientation: 1,
            alpha: true,
        }
    } else if head.starts_with(b"RIFF") && head.get(8..12) == Some(b"WEBP") {
        match head.get(12..16)? {
            b"VP8 " if head.get(23..26) == Some(&[0x9d, 0x01, 0x2a]) => ImageHeader {
                format: ImageFormat::WebpVp8,
                width: u16_le(26)? & 0x3fff,
                height: u16_le(28)? & 0x3fff,
                orientation: 1,
                alpha: false,
            },
            b"VP8L" if head.get(20) == Some(&0x2f) => {
                let bits = u32::from_le_bytes(head.get(21..25)?.try_into().ok()?);
                ImageHeader {
                    format: ImageFormat::WebpVp8l,
                    width: (bits & 0x3fff) + 1,
                    height: ((bits >> 14) & 0x3fff) + 1,
                    orientation: 1,
                    alpha: ((bits >> 28) & 1) != 0,
                }
            }
            b"VP8X" => {
                let flags = *head.get(20)?;
                ImageHeader {
                    format: ImageFormat::WebpVp8x,
                    width: u24_le(24)? + 1,
                    height: u24_le(27)? + 1,
                    orientation: 1,
                    alpha: (flags & 0x10) != 0,
                }
            }
            _ => return None,
        }
    } else if head.starts_with(&[0xff, 0xd8]) {
        probe_jpeg_file(&mut file)?
    } else if head.starts_with(b"P6")
        && head.get(2).is_some_and(u8::is_ascii_whitespace)
    {
        file.seek(SeekFrom::Start(0)).ok()?;
        let mut buf = Vec::with_capacity(1024);
        (&file).take(PROBE_HEAD_BYTES as u64).read_to_end(&mut buf).ok()?;
        probe_ppm_p6_bytes(&buf)?
    } else if head.starts_with(b"P7\n") || head.starts_with(b"P7\r\n") {
        file.seek(SeekFrom::Start(0)).ok()?;
        let mut buf = Vec::with_capacity(1024);
        (&file).take(PROBE_HEAD_BYTES as u64).read_to_end(&mut buf).ok()?;
        probe_pam_p7_bytes(&buf)?
    } else {
        return None;
    };

    (header.width > 0 && header.height > 0).then_some(header)
}

/// Probe image header metadata from an in-memory byte slice/prefix.
pub fn probe_bytes(bytes: &[u8]) -> Option<ImageHeader> {
    let u16_le = |at: usize| {
        bytes
            .get(at..at + 2)
            .map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])))
    };
    let u24_le = |at: usize| {
        bytes
            .get(at..at + 3)
            .map(|b| u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16))
    };
    let u32_be = |at: usize| {
        bytes
            .get(at..at + 4)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    };
    let header = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") && bytes.get(12..16) == Some(b"IHDR") {
        let ihdr_len = u32_be(8)?;
        if ihdr_len < 13 {
            return None;
        }
        let width = u32_be(16)?;
        let height = u32_be(20)?;
        let color_type = *bytes.get(25)?;
        let alpha = match color_type {
            0 | 2 => png_bytes_has_trns(bytes, 8 + 12 + ihdr_len as usize),
            _ => true,
        };
        ImageHeader {
            format: ImageFormat::Png,
            width,
            height,
            orientation: 1,
            alpha,
        }
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        ImageHeader {
            format: ImageFormat::Gif,
            width: u16_le(6)?,
            height: u16_le(8)?,
            orientation: 1,
            alpha: true,
        }
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        match bytes.get(12..16)? {
            b"VP8 " if bytes.get(23..26) == Some(&[0x9d, 0x01, 0x2a]) => ImageHeader {
                format: ImageFormat::WebpVp8,
                width: u16_le(26)? & 0x3fff,
                height: u16_le(28)? & 0x3fff,
                orientation: 1,
                alpha: false,
            },
            b"VP8L" if bytes.get(20) == Some(&0x2f) => {
                let bits = u32::from_le_bytes(bytes.get(21..25)?.try_into().ok()?);
                ImageHeader {
                    format: ImageFormat::WebpVp8l,
                    width: (bits & 0x3fff) + 1,
                    height: ((bits >> 14) & 0x3fff) + 1,
                    orientation: 1,
                    alpha: ((bits >> 28) & 1) != 0,
                }
            }
            b"VP8X" => {
                let flags = *bytes.get(20)?;
                ImageHeader {
                    format: ImageFormat::WebpVp8x,
                    width: u24_le(24)? + 1,
                    height: u24_le(27)? + 1,
                    orientation: 1,
                    alpha: (flags & 0x10) != 0,
                }
            }
            _ => return None,
        }
    } else if bytes.starts_with(&[0xff, 0xd8]) {
        probe_jpeg_bytes(bytes)?
    } else if bytes.starts_with(b"P6") && bytes.get(2).is_some_and(u8::is_ascii_whitespace) {
        probe_ppm_p6_bytes(bytes)?
    } else if bytes.starts_with(b"P7\n") || bytes.starts_with(b"P7\r\n") {
        probe_pam_p7_bytes(bytes)?
    } else {
        return None;
    };
    (header.width > 0 && header.height > 0).then_some(header)
}

/// Read a JPEG's EXIF orientation (`1..=8`, defaulting to `1`) from an open file without reading
/// the full file into memory.
pub fn probe_jpeg_orientation_file(path: &Path) -> u8 {
    let Ok(mut file) = File::open(path) else {
        return 1;
    };
    let mut sig = [0u8; 2];
    if file.read_exact(&mut sig).is_err() || sig != [0xff, 0xd8] {
        return 1;
    }
    probe_jpeg_file(&mut file).map_or(1, |h| h.orientation)
}

fn png_file_has_trns(file: &mut File, offset: u64) -> bool {
    if file.seek(SeekFrom::Start(offset)).is_err() {
        return true;
    }
    let mut header = [0u8; 8];
    for _ in 0..PROBE_MAX_SEGMENTS {
        if file.read_exact(&mut header).is_err() {
            return true;
        }
        let chunk_len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        match &header[4..8] {
            b"tRNS" => return true,
            b"IDAT" | b"IEND" => return false,
            _ => {
                if file.seek(SeekFrom::Current(i64::from(chunk_len) + 4)).is_err() {
                    return true;
                }
            }
        }
    }
    true
}

fn png_bytes_has_trns(bytes: &[u8], mut pos: usize) -> bool {
    for _ in 0..PROBE_MAX_SEGMENTS {
        let Some(hdr) = bytes.get(pos..pos + 8) else {
            return true;
        };
        let chunk_len = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        match &hdr[4..8] {
            b"tRNS" => return true,
            b"IDAT" | b"IEND" => return false,
            _ => {
                let Some(next) = pos.checked_add(8).and_then(|n| n.checked_add(chunk_len)).and_then(|n| n.checked_add(4)) else {
                    return true;
                };
                pos = next;
            }
        }
    }
    true
}

fn parse_exif_orientation(app1_payload: &[u8]) -> Option<u8> {
    if !app1_payload.starts_with(b"Exif\0\0") {
        return None;
    }
    let tiff = &app1_payload[6..];
    let little = match tiff.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |at: usize| {
        tiff.get(at..at + 2).map(|b| {
            if little {
                u16::from_le_bytes([b[0], b[1]])
            } else {
                u16::from_be_bytes([b[0], b[1]])
            }
        })
    };
    let ifd_offset = tiff.get(4..8).map(|b| {
        if little {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        }
    })? as usize;
    let entries = usize::from(u16_at(ifd_offset)?);
    for i in 0..entries.min(256) {
        let entry = ifd_offset.checked_add(2)?.checked_add(i.checked_mul(12)?)?;
        if entry + 12 > tiff.len() {
            break;
        }
        if u16_at(entry) == Some(0x0112) {
            return u16_at(entry + 8)
                .and_then(|turn| u8::try_from(turn).ok())
                .filter(|turn| (1..=8).contains(turn));
        }
    }
    None
}

fn probe_jpeg_file(file: &mut File) -> Option<ImageHeader> {
    file.seek(SeekFrom::Start(2)).ok()?;
    let mut orientation = 1u8;
    let mut marker = [0u8; 4];
    for _ in 0..PROBE_MAX_SEGMENTS {
        file.read_exact(&mut marker[..2]).ok()?;
        if marker[0] != 0xff {
            return None;
        }
        let mut kind = marker[1];
        while kind == 0xff {
            let mut next = [0u8; 1];
            file.read_exact(&mut next).ok()?;
            kind = next[0];
        }
        match kind {
            0x01 | 0xd0..=0xd7 => continue,
            0xd9 | 0xda => return None,
            _ => {}
        }
        file.read_exact(&mut marker[2..]).ok()?;
        let length = usize::from(u16::from_be_bytes([marker[2], marker[3]]));
        if length < 2 {
            return None;
        }
        let payload_len = length - 2;
        if kind == 0xe1 && orientation == 1 && payload_len >= 14 {
            let to_read = payload_len.min(PROBE_HEAD_BYTES);
            let mut app1 = vec![0u8; to_read];
            file.read_exact(&mut app1).ok()?;
            if let Some(turn) = parse_exif_orientation(&app1) {
                orientation = turn;
            }
            if payload_len > to_read {
                file.seek(SeekFrom::Current((payload_len - to_read) as i64)).ok()?;
            }
            continue;
        }
        if (0xc0..=0xcf).contains(&kind) && ![0xc4, 0xc8, 0xcc].contains(&kind) {
            if payload_len < 5 {
                return None;
            }
            let mut frame = [0u8; 5];
            file.read_exact(&mut frame).ok()?;
            let coded_h = u32::from(u16::from_be_bytes([frame[1], frame[2]]));
            let coded_w = u32::from(u16::from_be_bytes([frame[3], frame[4]]));
            let (width, height) = if orientation >= 5 {
                (coded_h, coded_w)
            } else {
                (coded_w, coded_h)
            };
            return Some(ImageHeader {
                format: ImageFormat::Jpeg,
                width,
                height,
                orientation,
                alpha: false,
            });
        }
        file.seek(SeekFrom::Current(payload_len as i64)).ok()?;
    }
    None
}

fn probe_jpeg_bytes(bytes: &[u8]) -> Option<ImageHeader> {
    if bytes.get(..2) != Some(&[0xff, 0xd8][..]) {
        return None;
    }
    let mut orientation = 1u8;
    let mut at = 2usize;
    for _ in 0..PROBE_MAX_SEGMENTS {
        if at + 2 > bytes.len() || bytes[at] != 0xff {
            return None;
        }
        at += 1;
        while at < bytes.len() && bytes[at] == 0xff {
            at += 1;
        }
        let kind = *bytes.get(at)?;
        at += 1;
        match kind {
            0x01 | 0xd0..=0xd7 => continue,
            0xd9 | 0xda => return None,
            _ => {}
        }
        let len_bytes = bytes.get(at..at + 2)?;
        let length = usize::from(u16::from_be_bytes([len_bytes[0], len_bytes[1]]));
        if length < 2 {
            return None;
        }
        let payload_start = at + 2;
        let payload_end = payload_start.checked_add(length - 2)?;
        if kind == 0xe1 && orientation == 1 {
            let slice_end = payload_end.min(bytes.len());
            if let Some(turn) = parse_exif_orientation(&bytes[payload_start..slice_end]) {
                orientation = turn;
            }
        } else if (0xc0..=0xcf).contains(&kind) && ![0xc4, 0xc8, 0xcc].contains(&kind) {
            let frame = bytes.get(payload_start..payload_start + 5)?;
            let coded_h = u32::from(u16::from_be_bytes([frame[1], frame[2]]));
            let coded_w = u32::from(u16::from_be_bytes([frame[3], frame[4]]));
            let (width, height) = if orientation >= 5 {
                (coded_h, coded_w)
            } else {
                (coded_w, coded_h)
            };
            return Some(ImageHeader {
                format: ImageFormat::Jpeg,
                width,
                height,
                orientation,
                alpha: false,
            });
        }
        at = payload_end;
    }
    None
}

fn probe_ppm_p6_bytes(bytes: &[u8]) -> Option<ImageHeader> {
    if bytes.len() < 9 || &bytes[0..2] != b"P6" || !bytes[2].is_ascii_whitespace() {
        return None;
    }
    let mut pos = 2usize;
    let mut tokens = Vec::with_capacity(3);
    while tokens.len() < 3 && pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < bytes.len() && bytes[pos] == b'#' {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if start < pos {
            tokens.push(std::str::from_utf8(&bytes[start..pos]).ok()?);
        }
    }
    if tokens.len() != 3 {
        return None;
    }
    let width: u32 = tokens[0].parse().ok()?;
    let height: u32 = tokens[1].parse().ok()?;
    let maxval: u32 = tokens[2].parse().ok()?;
    if width == 0 || height == 0 || maxval != 255 {
        return None;
    }
    Some(ImageHeader {
        format: ImageFormat::Ppm,
        width,
        height,
        orientation: 1,
        alpha: false,
    })
}

fn probe_pam_p7_bytes(bytes: &[u8]) -> Option<ImageHeader> {
    if !bytes.starts_with(b"P7\n") && !bytes.starts_with(b"P7\r\n") {
        return None;
    }
    let mut pos = if bytes.starts_with(b"P7\r\n") { 4 } else { 3 };
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut depth: Option<usize> = None;
    let mut maxval: Option<u32> = None;
    let mut saw_endhdr = false;
    while pos < bytes.len() {
        let line_start = pos;
        let nl_rel = bytes[pos..].iter().position(|&b| b == b'\n')?;
        let line_end = pos + nl_rel;
        pos = line_end + 1;
        let line = std::str::from_utf8(&bytes[line_start..line_end]).ok()?.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "ENDHDR" {
            saw_endhdr = true;
            break;
        }
        let mut parts = line.split_whitespace();
        let key = parts.next()?;
        let val = parts.next()?;
        match key {
            "WIDTH" => width = Some(val.parse().ok()?),
            "HEIGHT" => height = Some(val.parse().ok()?),
            "DEPTH" => depth = Some(val.parse().ok()?),
            "MAXVAL" => maxval = Some(val.parse().ok()?),
            _ => {}
        }
    }
    if !saw_endhdr || maxval != Some(255) {
        return None;
    }
    let width = width.filter(|&v| v > 0)?;
    let height = height.filter(|&v| v > 0)?;
    let alpha = matches!(depth?, 2 | 4);
    Some(ImageHeader {
        format: ImageFormat::Pam,
        width,
        height,
        orientation: 1,
        alpha,
    })
}

// ============================================================================
// Packed Image Buffers (`RgbImage`, `RgbaImage`)
// ============================================================================

/// Packed RGB8 image buffer (`[H, W, 3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        let img = Self {
            width,
            height,
            data,
        };
        img.validate()?;
        Ok(img)
    }

    /// Validate that `width > 0`, `height > 0`, and `data.len() == width * height * 3`.
    pub fn validate(&self) -> Result<()> {
        let expected = self
            .width
            .checked_mul(self.height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::Geometry("RgbImage dimension overflow".into()))?;
        if self.width == 0 || self.height == 0 || self.data.len() != expected {
            return Err(MediaError::Geometry(format!(
                "RgbImage invalid buffer: len={} for {}x{}x3",
                self.data.len(),
                self.width,
                self.height
            )));
        }
        Ok(())
    }
}

/// Packed RGBA8 image buffer (`[H, W, 4]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbaImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        let img = Self {
            width,
            height,
            data,
        };
        img.validate()?;
        Ok(img)
    }

    /// Validate that `width > 0`, `height > 0`, and `data.len() == width * height * 4`.
    pub fn validate(&self) -> Result<()> {
        let expected = self
            .width
            .checked_mul(self.height)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MediaError::Geometry("RgbaImage dimension overflow".into()))?;
        if self.width == 0 || self.height == 0 || self.data.len() != expected {
            return Err(MediaError::Geometry(format!(
                "RgbaImage invalid buffer: len={} for {}x{}x4",
                self.data.len(),
                self.width,
                self.height
            )));
        }
        Ok(())
    }

    /// Split packed RGBA8 into an [`RgbImage`] and a single-channel alpha plane (`width * height`).
    pub fn split_rgb_alpha(&self) -> (RgbImage, Vec<u8>) {
        let pixels = self.width * self.height;
        let mut rgb = Vec::with_capacity(pixels * 3);
        let mut alpha = Vec::with_capacity(pixels);
        for px in self.data.as_chunks::<4>().0 {
            rgb.extend_from_slice(&px[0..3]);
            alpha.push(px[3]);
        }
        (
            RgbImage {
                width: self.width,
                height: self.height,
                data: rgb,
            },
            alpha,
        )
    }

    /// Lift an opaque [`RgbImage`] into a packed [`RgbaImage`] with `alpha = 255`.
    pub fn from_rgb_opaque(rgb: &RgbImage) -> Self {
        Self {
            width: rgb.width,
            height: rgb.height,
            data: rgb8_to_rgba8(&rgb.data),
        }
    }

    /// Returns `true` when any pixel carries non-opaque alpha (`a < 255`).
    #[inline]
    pub fn has_transparency(&self) -> bool {
        rgba8_has_transparency(&self.data)
    }

    /// Drop the alpha channel and return an [`RgbImage`].
    pub fn to_rgb_drop_alpha(&self) -> RgbImage {
        RgbImage {
            width: self.width,
            height: self.height,
            data: rgba8_to_rgb8(&self.data),
        }
    }
}

/// Convert packed RGB8 (`[H, W, 3]`) into packed RGBA8 (`[H, W, 4]`) with `A = 255`.
pub fn rgb8_to_rgba8(rgb: &[u8]) -> Vec<u8> {
    let mut rgba = vec![0; rgb.len() / 3 * 4];
    for (out, &[r, g, b]) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(rgb.as_chunks::<3>().0) {
        *out = [r, g, b, 255];
    }
    rgba
}

/// Strip the alpha channel from packed RGBA8 (`[H, W, 4]`) into packed RGB8 (`[H, W, 3]`).
pub fn rgba8_to_rgb8(rgba: &[u8]) -> Vec<u8> {
    let pixels = rgba.len() / 4;
    let mut rgb = Vec::with_capacity(pixels * 3);
    for px in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[..3]);
    }
    rgb
}

/// Split packed RGBA8 (`[H, W, 4]`) into packed RGB8 (`[H, W, 3]`), a single-channel alpha plane
/// (`[H, W]`), and a boolean indicating whether any pixel carries non-opaque alpha (`a < 255`).
pub fn split_rgba8_to_rgb_and_alpha(rgba: &[u8]) -> Result<(Vec<u8>, Vec<u8>, bool)> {
    if !rgba.len().is_multiple_of(4) {
        return Err(MediaError::Geometry(format!(
            "split_rgba8_to_rgb_and_alpha expects byte length divisible by 4, got {}",
            rgba.len()
        )));
    }
    let pixels = rgba.len() / 4;
    let mut rgb = Vec::with_capacity(pixels * 3);
    let mut alpha = Vec::with_capacity(pixels);
    let mut has_transparency = false;
    for px in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[..3]);
        alpha.push(px[3]);
        if px[3] < 255 {
            has_transparency = true;
        }
    }
    Ok((rgb, alpha, has_transparency))
}

/// Merge packed RGB8 (`[H, W, 3]`) and an optional single-channel alpha plane (`[H, W]`) into
/// packed RGBA8 (`[H, W, 4]`), using opaque `255` when `alpha` is `None`.
pub fn merge_rgb8_and_alpha_to_rgba8(rgb: &[u8], alpha: Option<&[u8]>) -> Result<Vec<u8>> {
    if !rgb.len().is_multiple_of(3) {
        return Err(MediaError::Geometry(format!(
            "merge_rgb8_and_alpha_to_rgba8 expects RGB byte length divisible by 3, got {}",
            rgb.len()
        )));
    }
    let pixels = rgb.len() / 3;
    if let Some(a) = alpha
        && a.len() != pixels
    {
        return Err(MediaError::Geometry(format!(
            "merge_rgb8_and_alpha_to_rgba8 alpha length {} != pixel count {pixels}",
            a.len()
        )));
    }
    let mut rgba = Vec::with_capacity(pixels * 4);
    match alpha {
        Some(a) => {
            for (px, &av) in rgb.as_chunks::<3>().0.iter().zip(a.iter()) {
                rgba.extend_from_slice(&[px[0], px[1], px[2], av]);
            }
        }
        None => {
            for px in rgb.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
    }
    Ok(rgba)
}

/// Composite a single straight-alpha channel `c` with alpha `a` over white (`255`).
#[inline]
pub fn composite_channel_over_white(c: u8, a: u8) -> u8 {
    match a {
        255 => c,
        0 => 255,
        _ => {
            let af = u16::from(a);
            let inv = 255 - af;
            ((u16::from(c) * af + 255 * inv + 127) / 255) as u8
        }
    }
}

/// Convert packed RGBA8 (`[H, W, 4]`) into packed RGB8 (`[H, W, 3]`), compositing straight-alpha
/// transparency over pure white `(255, 255, 255)`. Opaque pixels (`alpha == 255`) remain bit-exact.
pub fn composite_rgba8_over_white(rgba: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
    for px in rgba.as_chunks::<4>().0 {
        match px[3] {
            255 => rgb.extend_from_slice(&px[..3]),
            0 => rgb.extend_from_slice(&[255, 255, 255]),
            a => {
                rgb.push(composite_channel_over_white(px[0], a));
                rgb.push(composite_channel_over_white(px[1], a));
                rgb.push(composite_channel_over_white(px[2], a));
            }
        }
    }
    rgb
}

/// In-place variant of [`composite_rgba8_over_white`], compacting `rgba` (`[H, W, 4]`) down to
/// RGB8 (`[H, W, 3]`) without a second allocation.
pub fn composite_rgba8_over_white_in_place(mut rgba: Vec<u8>) -> Vec<u8> {
    let pixels = rgba.len() / 4;
    for i in 0..pixels {
        let r = rgba[i * 4];
        let g = rgba[i * 4 + 1];
        let b = rgba[i * 4 + 2];
        let a = rgba[i * 4 + 3];
        match a {
            255 => {
                rgba[i * 3] = r;
                rgba[i * 3 + 1] = g;
                rgba[i * 3 + 2] = b;
            }
            0 => {
                rgba[i * 3] = 255;
                rgba[i * 3 + 1] = 255;
                rgba[i * 3 + 2] = 255;
            }
            a => {
                rgba[i * 3] = composite_channel_over_white(r, a);
                rgba[i * 3 + 1] = composite_channel_over_white(g, a);
                rgba[i * 3 + 2] = composite_channel_over_white(b, a);
            }
        }
    }
    rgba.truncate(pixels * 3);
    rgba
}

/// Returns `true` when any pixel in packed RGBA8 (`[H, W, 4]`) has `alpha < 255`.
#[inline]
pub fn rgba8_has_transparency(rgba: &[u8]) -> bool {
    rgba.as_chunks::<4>().0.iter().any(|px| px[3] < 255)
}

// ============================================================================
// Float Pixel Integrity & NCHW/HWC Conversions
// ============================================================================

/// Float-domain pixel integrity statistics computed BEFORE uint8 quantization
/// (quantization erases `NaN`/`±Inf` evidence).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PixelIntegrityStats {
    pub width: u32,
    pub height: u32,
    pub elements: usize,
    pub non_finite: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    pub std: f64,
}

/// Integrity gate for decoded VAE float RGB buffers (`[C, H, W]` or `[N, C, H, W]`):
/// refuses any `NaN` or `±Inf` value loudly BEFORE uint8 quantization.
pub fn check_finite_rgb(pixels: &[f32]) -> Result<()> {
    let mut non_finite_count = 0usize;
    let mut first_bad: Option<(usize, f32)> = None;
    for (idx, &v) in pixels.iter().enumerate() {
        if !v.is_finite() {
            if first_bad.is_none() {
                first_bad = Some((idx, v));
            }
            non_finite_count += 1;
        }
    }
    if let Some((first_idx, first_val)) = first_bad {
        return Err(MediaError::Runtime(format!(
            "VAE output integrity failure: decoded RGB contains {non_finite_count}/{} non-finite values (first at index {first_idx}: {first_val})",
            pixels.len()
        )));
    }
    Ok(())
}

/// Convert decoded VAE `[3, H, W]` f32 pixels in `[-1, 1]` to interleaved RGB `[H, W, 3]` u8
/// while computing float-domain integrity stats BEFORE clamping/quantization.
pub fn f32_chw_to_rgb_u8(
    pixels_chw: &[f32],
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, PixelIntegrityStats)> {
    let hw = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| MediaError::Geometry("image pixel count overflow".into()))?;
    let expected = hw
        .checked_mul(3)
        .ok_or_else(|| MediaError::Geometry("image RGB element count overflow".into()))?;
    if pixels_chw.len() != expected {
        return Err(MediaError::Geometry(format!(
            "expected {expected} CHW floats for {width}x{height} RGB image, got {}",
            pixels_chw.len()
        )));
    }

    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut non_finite = 0usize;
    for &v in pixels_chw {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            let vf = f64::from(v);
            sum += vf;
            sum_sq += vf * vf;
        } else {
            non_finite += 1;
        }
    }
    let finite = expected.saturating_sub(non_finite);
    let mean = if finite > 0 {
        sum / (finite as f64)
    } else {
        0.0
    };
    let var = if finite > 0 {
        (sum_sq / (finite as f64) - mean * mean).max(0.0)
    } else {
        0.0
    };
    let stats = PixelIntegrityStats {
        width,
        height,
        elements: expected,
        non_finite,
        min: if finite > 0 { min_v } else { 0.0 },
        max: if finite > 0 { max_v } else { 0.0 },
        mean,
        std: var.sqrt(),
    };

    let mut rgb = vec![0u8; expected];
    let r_plane = &pixels_chw[0..hw];
    let g_plane = &pixels_chw[hw..2 * hw];
    let b_plane = &pixels_chw[2 * hw..3 * hw];
    for p in 0..hw {
        rgb[p * 3] = quantize_vae_pixel(r_plane[p]);
        rgb[p * 3 + 1] = quantize_vae_pixel(g_plane[p]);
        rgb[p * 3 + 2] = quantize_vae_pixel(b_plane[p]);
    }
    Ok((rgb, stats))
}

#[inline]
fn quantize_vae_pixel(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let unit = (v * 0.5 + 0.5).clamp(0.0, 1.0);
    (unit * 255.0).round() as u8
}

fn parallel_workers(work_items: usize, min_items: usize) -> usize {
    if work_items < min_items {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(1)
}

/// Convert decoded VAE `[C, H, W]` (`C == 3` or `C == 4`) f32 pixels in `[-1, 1]` to uniform
/// interleaved RGBA8 `[H, W, 4]` u8 while computing float-domain integrity stats BEFORE
/// clamping/quantization:
/// - `channels == 4` (e.g. `AlphaVAE` / `trmz/flux2-klein-alpha` / 4-ch VAE): preserves native
///   `(R, G, B, A)` quantized linearly from `[-1, 1] -> [0, 255]`.
/// - `channels == 3`: emits `(R, G, B, 255)` (opaque alpha).
pub fn f32_chw_to_rgba_u8(
    pixels_chw: &[f32],
    channels: usize,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, PixelIntegrityStats)> {
    if channels != 3 && channels != 4 {
        return Err(MediaError::Geometry(format!(
            "f32_chw_to_rgba_u8 expects 3 or 4 channels, got {channels}"
        )));
    }
    let hw = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| MediaError::Geometry("image pixel count overflow".into()))?;
    let expected = hw
        .checked_mul(channels)
        .ok_or_else(|| MediaError::Geometry("image element count overflow".into()))?;
    if pixels_chw.len() != expected {
        return Err(MediaError::Geometry(format!(
            "expected {expected} CHW floats for {width}x{height}x{channels} image, got {}",
            pixels_chw.len()
        )));
    }

    let rgba_bytes = hw
        .checked_mul(4)
        .ok_or_else(|| MediaError::Geometry("image RGBA byte count overflow".into()))?;
    let mut rgba = vec![0u8; rgba_bytes];
    let r_plane = &pixels_chw[0..hw];
    let g_plane = &pixels_chw[hw..2 * hw];
    let b_plane = &pixels_chw[2 * hw..3 * hw];
    let a_plane = if channels == 4 {
        Some(&pixels_chw[3 * hw..4 * hw])
    } else {
        None
    };

    #[inline]
    fn accum_stat(
        v: f32,
        min_v: &mut f32,
        max_v: &mut f32,
        sum: &mut f64,
        sum_sq: &mut f64,
        non_finite: &mut usize,
    ) {
        if v.is_finite() {
            if v < *min_v {
                *min_v = v;
            }
            if v > *max_v {
                *max_v = v;
            }
            let vf = f64::from(v);
            *sum += vf;
            *sum_sq += vf * vf;
        } else {
            *non_finite += 1;
        }
    }

    let run_chunk = |out: &mut [u8], r: &[f32], g: &[f32], b: &[f32], a: Option<&[f32]>| {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let mut non_finite = 0usize;
        if let Some(a) = a {
            for (p, dst) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let (rv, gv, bv, av) = (r[p], g[p], b[p], a[p]);
                accum_stat(rv, &mut min_v, &mut max_v, &mut sum, &mut sum_sq, &mut non_finite);
                accum_stat(gv, &mut min_v, &mut max_v, &mut sum, &mut sum_sq, &mut non_finite);
                accum_stat(bv, &mut min_v, &mut max_v, &mut sum, &mut sum_sq, &mut non_finite);
                accum_stat(av, &mut min_v, &mut max_v, &mut sum, &mut sum_sq, &mut non_finite);
                dst[0] = quantize_vae_pixel(rv);
                dst[1] = quantize_vae_pixel(gv);
                dst[2] = quantize_vae_pixel(bv);
                dst[3] = quantize_vae_pixel(av);
            }
        } else {
            for (p, dst) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let (rv, gv, bv) = (r[p], g[p], b[p]);
                accum_stat(rv, &mut min_v, &mut max_v, &mut sum, &mut sum_sq, &mut non_finite);
                accum_stat(gv, &mut min_v, &mut max_v, &mut sum, &mut sum_sq, &mut non_finite);
                accum_stat(bv, &mut min_v, &mut max_v, &mut sum, &mut sum_sq, &mut non_finite);
                dst[0] = quantize_vae_pixel(rv);
                dst[1] = quantize_vae_pixel(gv);
                dst[2] = quantize_vae_pixel(bv);
                dst[3] = 255;
            }
        }
        (min_v, max_v, sum, sum_sq, non_finite)
    };

    let workers = parallel_workers(hw, 65_536);
    let (min_v, max_v, sum, sum_sq, non_finite) = if workers <= 1 {
        run_chunk(&mut rgba, r_plane, g_plane, b_plane, a_plane)
    } else {
        let chunk_px = hw.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for (idx, out_chunk) in rgba.chunks_mut(chunk_px * 4).enumerate() {
                let start = idx * chunk_px;
                let end = (start + out_chunk.len() / 4).min(hw);
                let r_s = &r_plane[start..end];
                let g_s = &g_plane[start..end];
                let b_s = &b_plane[start..end];
                let a_s = a_plane.map(|p| &p[start..end]);
                handles.push(scope.spawn(move || run_chunk(out_chunk, r_s, g_s, b_s, a_s)));
            }
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            let mut sum = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            let mut non_finite = 0usize;
            for h in handles {
                let (lo, hi, s, sq, nf) = h.join().expect("f32_chw_to_rgba_u8 worker panicked");
                if lo < min_v {
                    min_v = lo;
                }
                if hi > max_v {
                    max_v = hi;
                }
                sum += s;
                sum_sq += sq;
                non_finite += nf;
            }
            (min_v, max_v, sum, sum_sq, non_finite)
        })
    };

    let finite = expected.saturating_sub(non_finite);
    let mean = if finite > 0 {
        sum / (finite as f64)
    } else {
        0.0
    };
    let var = if finite > 0 {
        (sum_sq / (finite as f64) - mean * mean).max(0.0)
    } else {
        0.0
    };
    let stats = PixelIntegrityStats {
        width,
        height,
        elements: expected,
        non_finite,
        min: if finite > 0 { min_v } else { 0.0 },
        max: if finite > 0 { max_v } else { 0.0 },
        mean,
        std: var.sqrt(),
    };
    Ok((rgba, stats))
}

/// Convert interleaved RGBA8 `[H, W, 4]` pixels into `[-1, 1]` NCHW FP32 `[1, out_channels, H, W]`:
/// - `out_channels == 4`: maps `(R, G, B, A)` directly to `[-1, 1]` for 4-channel `AlphaVAE` encoders.
/// - `out_channels == 3`: composites semi-transparent pixels cleanly over white (identical to raw
///   RGB when `alpha == 255`) and maps `(R, G, B)` to `[-1, 1]`.
pub fn rgba8_to_nchw_neg1_1(
    rgba: &[u8],
    out_channels: usize,
    width: u32,
    height: u32,
) -> Result<Vec<f32>> {
    if out_channels != 3 && out_channels != 4 {
        return Err(MediaError::Geometry(format!(
            "rgba8_to_nchw_neg1_1 expects 3 or 4 output channels, got {out_channels}"
        )));
    }
    let hw = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| MediaError::Geometry("rgba8_to_nchw_neg1_1 pixel count overflow".into()))?;
    let expected_in = hw
        .checked_mul(4)
        .ok_or_else(|| MediaError::Geometry("rgba8_to_nchw_neg1_1 byte count overflow".into()))?;
    if rgba.len() != expected_in {
        return Err(MediaError::Geometry(format!(
            "rgba8_to_nchw_neg1_1 expected {expected_in} bytes for {width}x{height}x4, got {}",
            rgba.len()
        )));
    }
    let mut nchw = vec![0.0_f32; hw * out_channels];
    if out_channels == 4 {
        let (r_plane, rest) = nchw.split_at_mut(hw);
        let (g_plane, rest) = rest.split_at_mut(hw);
        let (b_plane, a_plane) = rest.split_at_mut(hw);
        for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
            r_plane[i] = f32::from(px[0]) / 127.5 - 1.0;
            g_plane[i] = f32::from(px[1]) / 127.5 - 1.0;
            b_plane[i] = f32::from(px[2]) / 127.5 - 1.0;
            a_plane[i] = f32::from(px[3]) / 127.5 - 1.0;
        }
    } else {
        let (r_plane, rest) = nchw.split_at_mut(hw);
        let (g_plane, b_plane) = rest.split_at_mut(hw);
        for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
            let a = px[3];
            let r = composite_channel_over_white(px[0], a);
            let g = composite_channel_over_white(px[1], a);
            let b = composite_channel_over_white(px[2], a);
            r_plane[i] = f32::from(r) / 127.5 - 1.0;
            g_plane[i] = f32::from(g) / 127.5 - 1.0;
            b_plane[i] = f32::from(b) / 127.5 - 1.0;
        }
    }
    Ok(nchw)
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    // Preserve NaNs as quiet NaNs.
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff_u32 + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// The byte of each 16-bit float in `[-1, 1]` (`round(clamp(v * 0.5 + 0.5, 0, 1) * 255)`), `value` giving the float of its bits.
fn half_neg1_1_to_u8_lut(value: impl Fn(u16) -> f32) -> Box<[u8; 65_536]> {
    let table: Vec<u8> = (0..=u16::MAX).map(|bits| ((value(bits) * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8).collect();
    table.into_boxed_slice().try_into().expect("65,536 entries")
}

pub(crate) fn bf16_neg1_1_to_u8_lut() -> &'static [u8; 65_536] {
    static LUT: OnceLock<Box<[u8; 65_536]>> = OnceLock::new();
    LUT.get_or_init(|| half_neg1_1_to_u8_lut(|bits| f32::from_bits(u32::from(bits) << 16)))
}

fn f16_neg1_1_to_u8_lut() -> &'static [u8; 65_536] {
    static LUT: OnceLock<Box<[u8; 65_536]>> = OnceLock::new();
    LUT.get_or_init(|| half_neg1_1_to_u8_lut(crate::tiling::f16_bits_to_f32))
}

/// Convert RGB8 (`src_channels == 3`) or straight RGBA8 (`src_channels == 4`) directly to planar
/// `[dst_channels, H, W]` 16-bit half-float little-endian bytes in `[-1, 1]`, compositing straight
/// alpha over white when narrowing `4 -> 3` channels and preserving FP32 normalization before RNE
/// half-float rounding with zero intermediate full-image allocations.
fn rgb_or_rgba_bytes_to_planar_half_neg1_pos1(
    pixels: &[u8],
    src_channels: usize,
    dst_channels: usize,
    width: u32,
    height: u32,
    lut: &[[u8; 2]; 256],
    label: &str,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(MediaError::Geometry(format!(
            "{label} requires positive dims, got {width}x{height}"
        )));
    }
    if !matches!(src_channels, 3 | 4) || !matches!(dst_channels, 3 | 4) {
        return Err(MediaError::Geometry(format!(
            "{label} expects channels in {{3, 4}}, got {src_channels} -> {dst_channels}"
        )));
    }
    let hw = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| MediaError::Geometry(format!("{label} pixel overflow")))?;
    let expected_in = hw
        .checked_mul(src_channels)
        .ok_or_else(|| MediaError::Geometry(format!("{label} input byte overflow")))?;
    let out_bytes = hw
        .checked_mul(dst_channels)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| MediaError::Geometry(format!("{label} output byte overflow")))?;
    if pixels.len() != expected_in {
        return Err(MediaError::Geometry(format!(
            "{label} {width}x{height}x{src_channels} expects {expected_in} bytes, got {}",
            pixels.len()
        )));
    }
    let one = lut[255];
    let (mut out, plane) = (vec![0u8; out_bytes], hw * 2);
    for i in 0..hw {
        let p = &pixels[i * src_channels..i * src_channels + src_channels];
        let (r, g, b) = if src_channels == 4 && dst_channels == 3 {
            (
                composite_channel_over_white(p[0], p[3]),
                composite_channel_over_white(p[1], p[3]),
                composite_channel_over_white(p[2], p[3]),
            )
        } else {
            (p[0], p[1], p[2])
        };
        let o = i * 2;
        out[o..o + 2].copy_from_slice(&lut[r as usize]);
        out[plane + o..plane + o + 2].copy_from_slice(&lut[g as usize]);
        out[2 * plane + o..2 * plane + o + 2].copy_from_slice(&lut[b as usize]);
        if dst_channels == 4 {
            let a_bytes = if src_channels == 4 {
                lut[p[3] as usize]
            } else {
                one
            };
            out[3 * plane + o..3 * plane + o + 2].copy_from_slice(&a_bytes);
        }
    }
    Ok(out)
}

pub fn rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(
    pixels: &[u8],
    src_channels: usize,
    dst_channels: usize,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let lut: [[u8; 2]; 256] =
        std::array::from_fn(|b| f32_to_bf16_bits(f32::from(b as u8) / 127.5 - 1.0).to_le_bytes());
    rgb_or_rgba_bytes_to_planar_half_neg1_pos1(
        pixels,
        src_channels,
        dst_channels,
        width,
        height,
        &lut,
        "rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1",
    )
}

/// Convert interleaved RGB8 or RGBA8 bytes into planar FP16 CHW bytes normalized to `[-1, 1]`.
/// Preserves all 256 8-bit levels without BF16's 7-bit mantissa truncation.
pub fn rgb_or_rgba_bytes_to_planar_f16_neg1_pos1(
    pixels: &[u8],
    src_channels: usize,
    dst_channels: usize,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let lut: [[u8; 2]; 256] = std::array::from_fn(|b| {
        crate::tiling::f32_to_f16_bits(f32::from(b as u8) / 127.5 - 1.0).to_le_bytes()
    });
    rgb_or_rgba_bytes_to_planar_half_neg1_pos1(
        pixels,
        src_channels,
        dst_channels,
        width,
        height,
        &lut,
        "rgb_or_rgba_bytes_to_planar_f16_neg1_pos1",
    )
}

/// Planar `[-1, 1]` BF16 (`[C, H, W]`, little-endian) to packed RGBA8 in one pass, by a table. Refuses a value that isn't finite.
pub fn planar_bf16_neg1_pos1_to_rgba8(raw: &[u8], channels: usize, width: u32, height: u32) -> Result<Vec<u8>> {
    planar_half_neg1_pos1_to_rgba8(raw, channels, width, height, bf16_neg1_1_to_u8_lut(), 0x7f80)
}

/// The same from FP16.
pub fn planar_f16_neg1_pos1_to_rgba8(raw: &[u8], channels: usize, width: u32, height: u32) -> Result<Vec<u8>> {
    planar_half_neg1_pos1_to_rgba8(raw, channels, width, height, f16_neg1_1_to_u8_lut(), 0x7c00)
}

/// `exponent`: the type's exponent bits, all set in a value that isn't finite.
fn planar_half_neg1_pos1_to_rgba8(raw: &[u8], channels: usize, width: u32, height: u32, lut: &[u8; 65_536], exponent: u16) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(MediaError::Geometry(format!(
            "planar RGBA8 requires positive dims, got {width}x{height}"
        )));
    }
    if channels < 3 {
        return Err(MediaError::Geometry(format!(
            "decoded picture expects >= 3 channels, got {channels}"
        )));
    }
    let plane = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| MediaError::Geometry("planar picture pixel overflow".into()))?;
    let need_bytes = channels
        .checked_mul(plane)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| MediaError::Geometry("planar picture byte overflow".into()))?;
    if raw.len() < need_bytes {
        return Err(MediaError::Geometry(format!(
            "decoded picture byte length {} < expected {need_bytes} ({channels}x{height}x{width})",
            raw.len()
        )));
    }
    let plane_bytes = plane * 2;
    let r_plane = &raw[..plane_bytes];
    let g_plane = &raw[plane_bytes..2 * plane_bytes];
    let b_plane = &raw[2 * plane_bytes..3 * plane_bytes];
    let a_plane = (channels >= 4).then(|| &raw[3 * plane_bytes..4 * plane_bytes]);
    let mut non_finite = 0usize;
    let mut rgba = vec![255u8; plane * 4];
    for i in 0..plane {
        let off = i * 2;
        let rb = u16::from_le_bytes([r_plane[off], r_plane[off + 1]]);
        let gb = u16::from_le_bytes([g_plane[off], g_plane[off + 1]]);
        let bb = u16::from_le_bytes([b_plane[off], b_plane[off + 1]]);
        let ab = a_plane.map(|p| u16::from_le_bytes([p[off], p[off + 1]]));
        if (rb & exponent) == exponent
            || (gb & exponent) == exponent
            || (bb & exponent) == exponent
            || ab.is_some_and(|v| (v & exponent) == exponent)
        {
            non_finite += 1;
        }
        let dst = i * 4;
        rgba[dst] = lut[rb as usize];
        rgba[dst + 1] = lut[gb as usize];
        rgba[dst + 2] = lut[bb as usize];
        if let Some(v) = ab {
            rgba[dst + 3] = lut[v as usize];
        }
    }
    if non_finite > 0 {
        return Err(MediaError::Codec(format!(
            "decoded picture RGBA has {non_finite}/{plane} non-finite pixels"
        )));
    }
    Ok(rgba)
}

/// Convert interleaved RGB8 `[H, W, 3]` pixels into `[-1, 1]` NCHW FP32 `[1, 3, H, W]`.
pub fn rgb8_to_nchw_neg1_1(rgb: &[u8], width: u32, height: u32) -> Result<Vec<f32>> {
    let hw = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| MediaError::Geometry("rgb8_to_nchw_neg1_1 pixel count overflow".into()))?;
    let expected = hw
        .checked_mul(3)
        .ok_or_else(|| MediaError::Geometry("rgb8_to_nchw_neg1_1 byte count overflow".into()))?;
    if rgb.len() != expected {
        return Err(MediaError::Geometry(format!(
            "rgb8_to_nchw_neg1_1 expected {expected} bytes for {width}x{height}, got {}",
            rgb.len()
        )));
    }
    let mut nchw = vec![0.0_f32; expected];
    let (r_plane, rest) = nchw.split_at_mut(hw);
    let (g_plane, b_plane) = rest.split_at_mut(hw);
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        r_plane[i] = f32::from(px[0]) / 127.5 - 1.0;
        g_plane[i] = f32::from(px[1]) / 127.5 - 1.0;
        b_plane[i] = f32::from(px[2]) / 127.5 - 1.0;
    }
    Ok(nchw)
}

/// Convert packed RGB8 `[H, W, 3]` pixels into NCHW `[1, 3, H, W]` `f32` normalized to `[0, 1]`.
pub fn rgb8_to_nchw_f32(rgb: &[u8], width: usize, height: usize) -> Result<Vec<f32>> {
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| MediaError::Geometry("rgb8_to_nchw_f32 dimension overflow".into()))?;
    let expected = pixels
        .checked_mul(3)
        .ok_or_else(|| MediaError::Geometry("rgb8_to_nchw_f32 byte length overflow".into()))?;
    if rgb.len() != expected {
        return Err(MediaError::Geometry(format!(
            "rgb8_to_nchw_f32 expected {expected} bytes for {width}x{height} RGB8, got {}",
            rgb.len()
        )));
    }
    let mut nchw = vec![0.0_f32; expected];
    let inv255 = 1.0_f32 / 255.0_f32;
    let (r_plane, rest) = nchw.split_at_mut(pixels);
    let (g_plane, b_plane) = rest.split_at_mut(pixels);
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        r_plane[i] = f32::from(px[0]) * inv255;
        g_plane[i] = f32::from(px[1]) * inv255;
        b_plane[i] = f32::from(px[2]) * inv255;
    }
    Ok(nchw)
}

/// Convert NCHW `[1, 3, H, W]` `f32` in `[0, 1]` back into packed RGB8 (`clamp(0,1)*255 -> round_ties_even`).
pub fn nchw_f32_to_rgb8(nchw: &[f32], width: usize, height: usize) -> Result<Vec<u8>> {
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| MediaError::Geometry("nchw_f32_to_rgb8 dimension overflow".into()))?;
    let expected = pixels
        .checked_mul(3)
        .ok_or_else(|| MediaError::Geometry("nchw_f32_to_rgb8 element length overflow".into()))?;
    if nchw.len() != expected {
        return Err(MediaError::Geometry(format!(
            "nchw_f32_to_rgb8 expected {expected} floats for {width}x{height} NCHW, got {}",
            nchw.len()
        )));
    }
    let r_plane = &nchw[0..pixels];
    let g_plane = &nchw[pixels..2 * pixels];
    let b_plane = &nchw[2 * pixels..expected];
    let mut rgb = vec![0u8; expected];
    for i in 0..pixels {
        rgb[3 * i] = (r_plane[i].clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
        rgb[3 * i + 1] = (g_plane[i].clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
        rgb[3 * i + 2] = (b_plane[i].clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
    }
    Ok(rgb)
}

/// Scale packed RGB8 `[H, W, 3]` to `[0, 1]` and normalize with `(v - mean[c]) / std[c]`
/// in `f64` into NCHW `[1, 3, H, W]` `f32`.
pub fn rgb8_to_nchw_imagenet(
    rgb: &[u8],
    width: usize,
    height: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<f32>> {
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| MediaError::Geometry("rgb8_to_nchw_imagenet pixel overflow".into()))?;
    let expected = pixels
        .checked_mul(3)
        .ok_or_else(|| MediaError::Geometry("rgb8_to_nchw_imagenet element overflow".into()))?;
    if rgb.len() != expected {
        return Err(MediaError::Geometry(format!(
            "rgb8_to_nchw_imagenet expected {expected} bytes for {width}x{height}x3, got {}",
            rgb.len()
        )));
    }
    for (c, (&m, &s)) in mean.iter().zip(std.iter()).enumerate() {
        if !m.is_finite() || !s.is_finite() || s <= 0.0 {
            return Err(MediaError::Config(format!(
                "rgb8_to_nchw_imagenet invalid mean/std at channel {c}: mean={m}, std={s}"
            )));
        }
    }
    let mut nchw = vec![0.0_f32; expected];
    let inv255 = 1.0_f64 / 255.0_f64;
    let (r_p, rest) = nchw.split_at_mut(pixels);
    let (g_p, b_p) = rest.split_at_mut(pixels);
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        r_p[i] = ((f64::from(px[0]) * inv255 - f64::from(mean[0])) / f64::from(std[0])) as f32;
        g_p[i] = ((f64::from(px[1]) * inv255 - f64::from(mean[1])) / f64::from(std[1])) as f32;
        b_p[i] = ((f64::from(px[2]) * inv255 - f64::from(mean[2])) / f64::from(std[2])) as f32;
    }
    Ok(nchw)
}

/// Exact `(min, max)` extrema of a `u8` plane (matching PIL `alpha.getextrema()`).
pub fn plane_extrema_u8(plane: &[u8]) -> Option<(u8, u8)> {
    let mut iter = plane.iter().copied();
    let first = iter.next()?;
    let mut lo = first;
    let mut hi = first;
    for v in iter {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    Some((lo, hi))
}

// ============================================================================
// Pure-Rust PNG (RGB & RGBA) & PPM (`P6`) Codecs
// ============================================================================

/// Output image container format supported by pure-Rust encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageOutputFormat {
    Png,
    Webp,
    Ppm,
}

impl ImageOutputFormat {
    /// Infer image output format from a file path extension (`.webp` -> WebP, `.ppm` -> PPM,
    /// everything else -> PNG).
    pub fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("webp") => Self::Webp,
            Some("ppm") => Self::Ppm,
            _ => Self::Png,
        }
    }

    pub const fn media_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Webp => "image/webp",
            Self::Ppm => "image/x-portable-pixmap",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Webp => "webp",
            Self::Ppm => "ppm",
        }
    }
}

fn encode_png_with_color_type(
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    color_type: u8,
) -> Result<Vec<u8>> {
    let row_bytes = (width as usize)
        .checked_mul(channels)
        .ok_or_else(|| MediaError::Codec("PNG row byte count overflow".into()))?;
    let expected = row_bytes
        .checked_mul(height as usize)
        .ok_or_else(|| MediaError::Codec("PNG total byte count overflow".into()))?;
    if width == 0 || height == 0 || pixels.len() != expected {
        return Err(MediaError::Codec(format!(
            "invalid PNG buffer ({channels} ch): {width}x{height} expects {expected} bytes, got {}",
            pixels.len()
        )));
    }

    let mut raw_scanlines = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw_scanlines.push(0u8);
        raw_scanlines.extend_from_slice(&pixels[y * row_bytes..(y + 1) * row_bytes]);
    }

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(&raw_scanlines)?;
    let compressed = encoder.finish()?;
    if u32::try_from(compressed.len()).is_err() {
        return Err(MediaError::Codec("PNG IDAT exceeds u32 chunk limit".into()));
    }

    let mut out = Vec::with_capacity(64 + compressed.len());
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = color_type;
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &compressed);
    write_png_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Encode interleaved 8-bit RGB pixels (`width * height * 3` bytes) into a valid PNG byte stream
/// (`color_type = 2`, `Compression::fast()`, IEEE-802.3 CRC32).
pub fn encode_png_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    encode_png_with_color_type(rgb, width, height, 3, 2)
}

/// Encode interleaved 8-bit RGBA pixels (`width * height * 4` bytes) into a valid PNG byte stream
/// (`color_type = 6`, `Compression::fast()`, IEEE-802.3 CRC32).
pub fn encode_png_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    encode_png_with_color_type(rgba, width, height, 4, 6)
}

/// Encode interleaved 8-bit RGBA pixels (`width * height * 4` bytes) into a compact PNG byte stream:
/// - Writes full 8-bit RGBA (`color_type = 6`) whenever any pixel has `alpha < 255`.
/// - Writes compact 8-bit RGB (`color_type = 2`) when every pixel is opaque (`alpha == 255`).
pub fn encode_png_rgba_auto(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| MediaError::Codec("PNG RGBA total byte count overflow".into()))?;
    if width == 0 || height == 0 || rgba.len() != expected {
        return Err(MediaError::Codec(format!(
            "invalid PNG buffer (4 ch): {width}x{height} expects {expected} bytes, got {}",
            rgba.len()
        )));
    }
    if rgba8_has_transparency(rgba) {
        encode_png_rgba(rgba, width, height)
    } else {
        let rgb = rgba8_to_rgb8(rgba);
        encode_png_rgb(&rgb, width, height)
    }
}

/// Encode interleaved 8-bit RGB pixels into binary PPM (`P6`).
pub fn encode_ppm_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| MediaError::Codec("PPM RGB total byte count overflow".into()))?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err(MediaError::Codec(format!(
            "invalid PPM RGB buffer: {width}x{height} expects {expected} bytes, got {}",
            rgb.len()
        )));
    }
    let header = format!("P6\n{width} {height}\n255\n");
    let mut out = Vec::with_capacity(header.len() + rgb.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(rgb);
    Ok(out)
}

/// Pure-Rust decoder for binary `P6` (`maxval = 255`) PPM images.
pub fn try_decode_ppm_p6(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    if !bytes.starts_with(b"P6") {
        return None;
    }
    let mut pos = 2usize;
    let mut tokens = Vec::with_capacity(3);
    while tokens.len() < 3 && pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < bytes.len() && bytes[pos] == b'#' {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if start < pos {
            tokens.push(std::str::from_utf8(&bytes[start..pos]).ok()?);
        }
    }
    if tokens.len() != 3 || pos >= bytes.len() {
        return None;
    }
    let w: u32 = tokens[0].parse().ok()?;
    let h: u32 = tokens[1].parse().ok()?;
    let maxval: u32 = tokens[2].parse().ok()?;
    if w == 0 || h == 0 || maxval != 255 {
        return None;
    }
    if u64::from(w) * u64::from(h) > MAX_IMAGE_PIXELS {
        return None;
    }
    pos += 1; // single whitespace delimiter after maxval
    let expected = (w as usize).checked_mul(h as usize)?.checked_mul(3)?;
    let end = pos.checked_add(expected)?;
    if bytes.len() < end {
        return None;
    }
    Some((w, h, bytes[pos..end].to_vec()))
}

/// Encode interleaved 8-bit RGB pixels (`width * height * 3` bytes) in `format`.
pub fn encode_image_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    format: ImageOutputFormat,
) -> Result<Vec<u8>> {
    match format {
        ImageOutputFormat::Png => encode_png_rgb(rgb, width, height),
        ImageOutputFormat::Webp => encode_webp_rgb(rgb, width, height),
        ImageOutputFormat::Ppm => encode_ppm_rgb(rgb, width, height),
    }
}

/// Encode interleaved 8-bit RGBA pixels (`width * height * 4` bytes) in `format`:
/// compact RGB/opaque when all pixels have `alpha == 255`, full 8-bit alpha otherwise.
pub fn encode_image_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    format: ImageOutputFormat,
) -> Result<Vec<u8>> {
    match format {
        ImageOutputFormat::Png => encode_png_rgba_auto(rgba, width, height),
        ImageOutputFormat::Webp => encode_webp_rgba(rgba, width, height),
        ImageOutputFormat::Ppm => {
            let expected = (width as usize)
                .checked_mul(height as usize)
                .and_then(|p| p.checked_mul(4))
                .ok_or_else(|| MediaError::Codec("PPM RGBA total byte count overflow".into()))?;
            if width == 0 || height == 0 || rgba.len() != expected {
                return Err(MediaError::Codec(format!(
                    "invalid PPM RGBA buffer: {width}x{height} expects {expected} bytes, got {}",
                    rgba.len()
                )));
            }
            encode_ppm_rgb(&rgba8_to_rgb8(rgba), width, height)
        }
    }
}

/// Write an interleaved RGB image to `path` as PNG (default), lossless WebP (`.webp`),
/// or PPM (`.ppm`).
pub fn write_image_rgb(path: &Path, rgb: &[u8], width: u32, height: u32) -> Result<()> {
    let bytes = encode_image_rgb(rgb, width, height, ImageOutputFormat::from_path(path))?;
    let mut f = File::create(path)?;
    f.write_all(&bytes)?;
    f.flush()?;
    Ok(())
}

// ============================================================================
// Pure-Rust RFC 9649 Lossless WebP (`RIFF` / `WEBP` / `VP8L`) Encoder & Decoder
// ============================================================================

/// Maximum width or height encodable in a VP8L 14-bit lossless WebP header (`2^14 = 16384`).
pub const WEBP_VP8L_MAX_DIMENSION: u32 = 16_384;
const VP8L_SIGNATURE: u8 = 0x2f;
const VP8L_TRANSFORM_PREDICTOR: u32 = 0;
const VP8L_TRANSFORM_SUBTRACT_GREEN: u32 = 2;
const VP8L_PREDICTOR_CANDIDATES: [u8; 5] = [1, 2, 7, 11, 12];
const VP8L_CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Parsed lossless WebP (`VP8L`) container & bitstream header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebpHeader {
    pub width: u32,
    pub height: u32,
    pub alpha_is_used: bool,
    pub version: u8,
    pub vp8l_payload_len: usize,
}

/// Encode interleaved 8-bit RGB pixels (`width * height * 3` bytes) into a valid RFC 9649
/// lossless WebP (`RIFF` / `WEBP` / `VP8L`) byte stream (`alpha_is_used = false`).
pub fn encode_webp_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let pixel_count = validate_webp_dims(width, height)?;
    let expected = pixel_count
        .checked_mul(3)
        .ok_or_else(|| MediaError::Codec("WebP RGB buffer size overflow".into()))?;
    if rgb.len() != expected {
        return Err(MediaError::Codec(format!(
            "invalid WebP RGB buffer: {width}x{height} expects {expected} bytes, got {}",
            rgb.len()
        )));
    }
    let mut pixels = Vec::with_capacity(pixel_count);
    for px in rgb.as_chunks::<3>().0 {
        pixels.push([px[0], px[1], px[2], 255u8]);
    }
    encode_vp8l_pixels(width, height, false, &pixels)
}

/// Encode interleaved 8-bit RGBA pixels (`width * height * 4` bytes) into a valid RFC 9649
/// lossless WebP (`RIFF` / `WEBP` / `VP8L`) byte stream.
pub fn encode_webp_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let pixel_count = validate_webp_dims(width, height)?;
    let expected = pixel_count
        .checked_mul(4)
        .ok_or_else(|| MediaError::Codec("WebP RGBA buffer size overflow".into()))?;
    if rgba.len() != expected {
        return Err(MediaError::Codec(format!(
            "invalid WebP RGBA buffer: {width}x{height} expects {expected} bytes, got {}",
            rgba.len()
        )));
    }
    let pixels = rgba.as_chunks::<4>().0;
    let alpha_is_used = pixels.iter().any(|px| px[3] != 255);
    encode_vp8l_pixels(width, height, alpha_is_used, pixels)
}

fn validate_webp_dims(width: u32, height: u32) -> Result<usize> {
    if width == 0
        || height == 0
        || width > WEBP_VP8L_MAX_DIMENSION
        || height > WEBP_VP8L_MAX_DIMENSION
    {
        return Err(MediaError::Codec(format!(
            "WebP dimensions must be in 1..={WEBP_VP8L_MAX_DIMENSION}, got {width}x{height}"
        )));
    }
    (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| MediaError::Codec("WebP pixel count overflow".into()))
}

enum Vp8lTransform {
    Predictor {
        size_bits: usize,
        bw: usize,
        modes: Vec<u8>,
    },
    SubtractGreen,
}

#[inline]
fn vp8l_avg2_ch(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b)) / 2) as u8
}

#[inline]
fn vp8l_avg2(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    [
        vp8l_avg2_ch(a[0], b[0]),
        vp8l_avg2_ch(a[1], b[1]),
        vp8l_avg2_ch(a[2], b[2]),
        vp8l_avg2_ch(a[3], b[3]),
    ]
}

#[inline]
fn vp8l_clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn vp8l_select_predictor(l: [u8; 4], t: [u8; 4], tl: [u8; 4]) -> [u8; 4] {
    let mut pl = 0i32;
    let mut pt = 0i32;
    for c in 0..4 {
        let lv = i32::from(l[c]);
        let tv = i32::from(t[c]);
        let tlv = i32::from(tl[c]);
        let p = lv + tv - tlv;
        pl += (p - lv).abs();
        pt += (p - tv).abs();
    }
    if pl < pt { l } else { t }
}

#[inline]
fn vp8l_clamp_add_subtract_full(l: [u8; 4], t: [u8; 4], tl: [u8; 4]) -> [u8; 4] {
    [
        vp8l_clamp_u8(i32::from(l[0]) + i32::from(t[0]) - i32::from(tl[0])),
        vp8l_clamp_u8(i32::from(l[1]) + i32::from(t[1]) - i32::from(tl[1])),
        vp8l_clamp_u8(i32::from(l[2]) + i32::from(t[2]) - i32::from(tl[2])),
        vp8l_clamp_u8(i32::from(l[3]) + i32::from(t[3]) - i32::from(tl[3])),
    ]
}

#[inline]
fn vp8l_clamp_add_subtract_half(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    [
        vp8l_clamp_u8(i32::from(a[0]) + (i32::from(a[0]) - i32::from(b[0])) / 2),
        vp8l_clamp_u8(i32::from(a[1]) + (i32::from(a[1]) - i32::from(b[1])) / 2),
        vp8l_clamp_u8(i32::from(a[2]) + (i32::from(a[2]) - i32::from(b[2])) / 2),
        vp8l_clamp_u8(i32::from(a[3]) + (i32::from(a[3]) - i32::from(b[3])) / 2),
    ]
}

#[cfg(test)]
#[inline]
fn vp8l_predict_pixel(
    mode: u8,
    l: [u8; 4],
    t: [u8; 4],
    tr: [u8; 4],
    tl: [u8; 4],
) -> Result<[u8; 4]> {
    if mode > 13 {
        return Err(MediaError::Codec(format!(
            "invalid VP8L predictor mode {mode} (expected 0..=13)"
        )));
    }
    Ok(vp8l_predict_pixel_valid(mode, l, t, tr, tl))
}

#[inline]
fn vp8l_predict_candidate(mode: u8, l: [u8; 4], t: [u8; 4], tl: [u8; 4]) -> [u8; 4] {
    match mode {
        1 => l,
        2 => t,
        7 => vp8l_avg2(l, t),
        11 => vp8l_select_predictor(l, t, tl),
        _ => vp8l_clamp_add_subtract_full(l, t, tl),
    }
}

#[inline]
fn vp8l_predict_pixel_valid(
    mode: u8,
    l: [u8; 4],
    t: [u8; 4],
    tr: [u8; 4],
    tl: [u8; 4],
) -> [u8; 4] {
    match mode {
        0 => [0, 0, 0, 255],
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => vp8l_avg2(vp8l_avg2(l, tr), t),
        6 => vp8l_avg2(l, tl),
        7 => vp8l_avg2(l, t),
        8 => vp8l_avg2(tl, t),
        9 => vp8l_avg2(t, tr),
        10 => vp8l_avg2(vp8l_avg2(l, tl), vp8l_avg2(t, tr)),
        11 => vp8l_select_predictor(l, t, tl),
        12 => vp8l_clamp_add_subtract_full(l, t, tl),
        _ => vp8l_clamp_add_subtract_half(vp8l_avg2(l, t), tl),
    }
}

struct Vp8lHistograms {
    g: [u32; 280],
    r: [u32; 256],
    b: [u32; 256],
    a: [u32; 256],
}

impl Vp8lHistograms {
    fn new() -> Self {
        Self {
            g: [0u32; 280],
            r: [0u32; 256],
            b: [0u32; 256],
            a: [0u32; 256],
        }
    }

    fn merge(&mut self, other: &Self) {
        for (dst, &src) in self.g.iter_mut().zip(other.g.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.r.iter_mut().zip(other.r.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.b.iter_mut().zip(other.b.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.a.iter_mut().zip(other.a.iter()) {
            *dst += src;
        }
    }
}

/// Fused parallel block predictor selection + lossless residual/SubtractGreen transform + channel
/// histogramming. Subsamples 1/4 of interior pixels (2x2 stride) during mode scoring for ~4x less
/// search work while computing exact bit-for-bit lossless residuals across every pixel.
fn compute_vp8l_predictor_and_residuals(
    pixels: &[[u8; 4]],
    w: usize,
    h: usize,
    size_bits: usize,
    alpha_is_used: bool,
) -> (Vec<u8>, Vec<[u8; 4]>, Vp8lHistograms) {
    let block_size = 1usize << size_bits;
    let bw = w.div_ceil(block_size);
    let bh = h.div_ceil(block_size);
    let mut modes = vec![1u8; bw * bh];
    let mut residuals = vec![[0u8; 4]; w * h];

    let process_band = |by_start: usize,
                        by_end: usize,
                        modes_band: &mut [u8],
                        res_band: &mut [[u8; 4]]|
     -> Vp8lHistograms {
        let mut hist = Vp8lHistograms::new();
        let band_y0 = by_start << size_bits;
        for by in by_start..by_end {
            let y0 = by << size_bits;
            let y1 = (y0 + block_size).min(h);
            let iy0 = y0.max(1);
            let step_y = if y1.saturating_sub(iy0) >= 4 { 2 } else { 1 };
            let mode_row = (by - by_start) * bw;

            for bx in 0..bw {
                let x0 = bx << size_bits;
                let x1 = (x0 + block_size).min(w);
                let ix0 = x0.max(1);
                let step_x = if x1.saturating_sub(ix0) >= 4 { 2 } else { 1 };

                let mut best_mode = VP8L_PREDICTOR_CANDIDATES[0];
                let mut best_cost = u64::MAX;
                for &cand in &VP8L_PREDICTOR_CANDIDATES {
                    let mut cost = 0u64;
                    let mut y = iy0;
                    while y < y1 {
                        let row = y * w;
                        let mut x = ix0;
                        while x < x1 {
                            let idx = row + x;
                            let pred = vp8l_predict_candidate(
                                cand,
                                pixels[idx - 1],
                                pixels[idx - w],
                                pixels[idx - w - 1],
                            );
                            let px = pixels[idx];
                            let dr = px[0].wrapping_sub(pred[0]);
                            let dg = px[1].wrapping_sub(pred[1]);
                            let db = px[2].wrapping_sub(pred[2]);
                            let dr_sg = dr.wrapping_sub(dg);
                            let db_sg = db.wrapping_sub(dg);
                            cost += u64::from(dr_sg.min(dr_sg.wrapping_neg()));
                            cost += u64::from(dg.min(dg.wrapping_neg()));
                            cost += u64::from(db_sg.min(db_sg.wrapping_neg()));
                            if alpha_is_used {
                                let da = px[3].wrapping_sub(pred[3]);
                                cost += u64::from(da.min(da.wrapping_neg()));
                            }
                            x += step_x;
                        }
                        if cost >= best_cost {
                            break;
                        }
                        y += step_y;
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_mode = cand;
                    }
                }
                modes_band[mode_row + bx] = best_mode;

                // Compute exact lossless residuals for this block while source rows are hot in L1/L2.
                for y in y0..y1 {
                    let row = y * w;
                    let res_row = (y - band_y0) * w;
                    for x in x0..x1 {
                        let idx = row + x;
                        let pred = if y == 0 && x == 0 {
                            [0, 0, 0, 255]
                        } else if y == 0 {
                            pixels[idx - 1]
                        } else if x == 0 {
                            pixels[idx - w]
                        } else {
                            vp8l_predict_candidate(
                                best_mode,
                                pixels[idx - 1],
                                pixels[idx - w],
                                pixels[idx - w - 1],
                            )
                        };
                        let p = pixels[idx];
                        let dr = p[0].wrapping_sub(pred[0]);
                        let dg = p[1].wrapping_sub(pred[1]);
                        let db = p[2].wrapping_sub(pred[2]);
                        let da = p[3].wrapping_sub(pred[3]);
                        let r_sg = dr.wrapping_sub(dg);
                        let b_sg = db.wrapping_sub(dg);
                        res_band[res_row + x] = [r_sg, dg, b_sg, da];
                        hist.g[usize::from(dg)] += 1;
                        hist.r[usize::from(r_sg)] += 1;
                        hist.b[usize::from(b_sg)] += 1;
                        hist.a[usize::from(da)] += 1;
                    }
                }
            }
        }
        hist
    };

    let workers = parallel_workers(w * h, 65_536).min(bh.max(1));
    let hist = if workers <= 1 {
        process_band(0, bh, &mut modes, &mut residuals)
    } else {
        let block_rows_per_worker = bh.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            let mut rem_modes = modes.as_mut_slice();
            let mut rem_res = residuals.as_mut_slice();
            let mut by_start = 0usize;
            while by_start < bh {
                let by_end = (by_start + block_rows_per_worker).min(bh);
                let m_len = (by_end - by_start) * bw;
                let (m_band, next_m) = rem_modes.split_at_mut(m_len);
                rem_modes = next_m;
                let y_start = by_start << size_bits;
                let y_end = (by_end << size_bits).min(h);
                let r_len = (y_end - y_start) * w;
                let (r_band, next_r) = rem_res.split_at_mut(r_len);
                rem_res = next_r;
                handles.push(
                    scope.spawn(move || process_band(by_start, by_end, m_band, r_band)),
                );
                by_start = by_end;
            }
            let mut total = Vp8lHistograms::new();
            for handle in handles {
                let part = handle.join().expect("vp8l predictor worker panicked");
                total.merge(&part);
            }
            total
        })
    };

    (modes, residuals, hist)
}

fn write_vp8l_image_data(bw: &mut BitWriter, pixels: &[[u8; 4]], is_main_image: bool) {
    let mut hist = Vp8lHistograms::new();
    for &[r, g, b, a] in pixels {
        hist.g[usize::from(g)] += 1;
        hist.r[usize::from(r)] += 1;
        hist.b[usize::from(b)] += 1;
        hist.a[usize::from(a)] += 1;
    }
    write_vp8l_image_data_with_hist(bw, pixels, &hist, is_main_image);
}

fn write_vp8l_image_data_with_hist(
    bw: &mut BitWriter,
    pixels: &[[u8; 4]],
    hist: &Vp8lHistograms,
    is_main_image: bool,
) {
    // No color cache (0); main `spatially-coded-image` also carries `use_meta` (0), while
    // transform sub-images (`entropy-coded-image`) omit `use_meta` per RFC 9649 §4.
    bw.write_bits(0, 1);
    if is_main_image {
        bw.write_bits(0, 1);
    }

    let g_table = write_vp8l_prefix_code(bw, &hist.g);
    let r_table = write_vp8l_prefix_code(bw, &hist.r);
    let b_table = write_vp8l_prefix_code(bw, &hist.b);
    let a_table = write_vp8l_prefix_code(bw, &hist.a);
    let mut dist_counts = [0u32; 40];
    dist_counts[0] = 1;
    let _ = write_vp8l_prefix_code(bw, &dist_counts);

    let alpha_constant = a_table.lengths.iter().all(|&l| l == 0);
    if alpha_constant {
        for &[r, g, b, _] in pixels {
            g_table.write(bw, usize::from(g));
            r_table.write(bw, usize::from(r));
            b_table.write(bw, usize::from(b));
        }
    } else {
        for &[r, g, b, a] in pixels {
            g_table.write(bw, usize::from(g));
            r_table.write(bw, usize::from(r));
            b_table.write(bw, usize::from(b));
            a_table.write(bw, usize::from(a));
        }
    }
}

fn read_vp8l_image_data(
    br: &mut BitReader<'_>,
    pixel_count: usize,
    is_main_image: bool,
) -> Result<Vec<u8>> {
    if (pixel_count as u64) > MAX_IMAGE_PIXELS {
        return Err(MediaError::Geometry(format!(
            "image_too_large: VP8L pixel count {pixel_count} exceeds {} MP limit",
            MAX_IMAGE_PIXELS / 1_000_000
        )));
    }
    if br.read_bits(1)? != 0 {
        return Err(MediaError::Codec(
            "decode_webp_lossless_rgba does not support VP8L color cache".into(),
        ));
    }
    if is_main_image && br.read_bits(1)? != 0 {
        return Err(MediaError::Codec(
            "decode_webp_lossless_rgba does not support VP8L meta prefix codes".into(),
        ));
    }

    let g_dec = read_vp8l_prefix_code(br, 280)?;
    let r_dec = read_vp8l_prefix_code(br, 256)?;
    let b_dec = read_vp8l_prefix_code(br, 256)?;
    let a_dec = read_vp8l_prefix_code(br, 256)?;
    let _d_dec = read_vp8l_prefix_code(br, 40)?;

    let mut rgba = Vec::with_capacity(pixel_count * 4);
    for _ in 0..pixel_count {
        let g = g_dec.decode(br)?;
        if g >= 256 {
            return Err(MediaError::Codec(
                "decode_webp_lossless_rgba encountered LZ77 length symbol".into(),
            ));
        }
        let r = r_dec.decode(br)?;
        let b = b_dec.decode(br)?;
        let a = a_dec.decode(br)?;
        rgba.push(r as u8);
        rgba.push(g as u8);
        rgba.push(b as u8);
        rgba.push(a as u8);
    }
    Ok(rgba)
}

#[inline]
fn rgba_pixel_at(rgba: &[u8], idx: usize) -> [u8; 4] {
    let base = idx * 4;
    [rgba[base], rgba[base + 1], rgba[base + 2], rgba[base + 3]]
}

fn encode_vp8l_pixels(
    width: u32,
    height: u32,
    alpha_is_used: bool,
    pixels: &[[u8; 4]],
) -> Result<Vec<u8>> {
    let pixel_count = pixels.len();
    let mut bw = BitWriter::with_capacity(64 + pixel_count * 2);
    // VP8L 5-byte header: signature + 14b width-1 + 14b height-1 + 1b alpha_is_used (bit 28) + 3b version=0.
    bw.write_bits(u32::from(VP8L_SIGNATURE), 8);
    bw.write_bits(width - 1, 14);
    bw.write_bits(height - 1, 14);
    bw.write_bits(u32::from(alpha_is_used), 1);
    bw.write_bits(0, 3);

    let w = width as usize;
    let h = height as usize;
    if w >= 4 && h >= 4 {
        // RFC 9649 §3: transforms are listed in forward-application order and inverted in reverse
        // order on decode. Applying Predictor first on real `[0, 255]` pixels avoids wrap-around
        // distortion in averaging/clamping predictors, and SubtractGreen second decorrelates the
        // RGB residuals (`dR - dG`, `dG`, `dB - dG`).
        let size_bits = if w >= 32 && h >= 32 { 4usize } else { 3usize };
        let (modes, residuals, hist) =
            compute_vp8l_predictor_and_residuals(pixels, w, h, size_bits, alpha_is_used);

        // 1. Predictor transform (`transform_type = 0`, 3-bit `size_bits - 2`, sub-image of modes).
        bw.write_bits(1, 1);
        bw.write_bits(VP8L_TRANSFORM_PREDICTOR, 2);
        bw.write_bits((size_bits - 2) as u32, 3);
        let mode_pixels: Vec<[u8; 4]> = modes.iter().map(|&m| [0, m, 0, 255]).collect();
        write_vp8l_image_data(&mut bw, &mode_pixels, false);

        // 2. SubtractGreen transform (`transform_type = 2`, zero payload).
        bw.write_bits(1, 1);
        bw.write_bits(VP8L_TRANSFORM_SUBTRACT_GREEN, 2);

        // End of transforms (0) + main `spatially-coded-image`.
        bw.write_bits(0, 1);
        write_vp8l_image_data_with_hist(&mut bw, &residuals, &hist, true);
    } else if pixel_count >= 4 {
        let mut transformed: Vec<[u8; 4]> = pixels.to_vec();
        for px in &mut transformed {
            px[0] = px[0].wrapping_sub(px[1]);
            px[2] = px[2].wrapping_sub(px[1]);
        }
        bw.write_bits(1, 1);
        bw.write_bits(VP8L_TRANSFORM_SUBTRACT_GREEN, 2);
        bw.write_bits(0, 1);
        write_vp8l_image_data(&mut bw, &transformed, true);
    } else {
        bw.write_bits(0, 1);
        write_vp8l_image_data(&mut bw, pixels, true);
    }

    let vp8l = bw.finish();
    let pad = vp8l.len() & 1;
    let vp8l_len_u32 = u32::try_from(vp8l.len())
        .map_err(|_| MediaError::Codec("WebP VP8L payload exceeds u32 RIFF limit".into()))?;
    let riff_size = (4usize)
        .checked_add(8)
        .and_then(|n| n.checked_add(vp8l.len()))
        .and_then(|n| n.checked_add(pad))
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| MediaError::Codec("WebP RIFF container exceeds u32 limit".into()))?;

    let mut out = Vec::with_capacity(20 + vp8l.len() + pad);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(b"VP8L");
    out.extend_from_slice(&vp8l_len_u32.to_le_bytes());
    out.extend_from_slice(&vp8l);
    if pad == 1 {
        out.push(0);
    }
    Ok(out)
}

/// Validate and parse the RIFF/WEBP/VP8L header of a lossless WebP byte stream.
pub fn decode_webp_lossless_header(data: &[u8]) -> Result<WebpHeader> {
    if data.len() < 25 {
        return Err(MediaError::Codec(format!(
            "WebP buffer too short ({} bytes, minimum 25)",
            data.len()
        )));
    }
    if &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return Err(MediaError::Codec(
            "invalid WebP container: missing RIFF/WEBP signature".into(),
        ));
    }
    let riff_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let total_riff_len = riff_size
        .checked_add(8)
        .ok_or_else(|| MediaError::Codec("WebP RIFF size overflow".into()))?;
    if total_riff_len != data.len() {
        return Err(MediaError::Codec(format!(
            "invalid WebP RIFF size: header says {riff_size} bytes (+8), actual buffer is {} bytes",
            data.len()
        )));
    }
    if &data[12..16] != b"VP8L" {
        return Err(MediaError::Codec(format!(
            "expected lossless VP8L chunk, found {:?}",
            &data[12..16]
        )));
    }
    let vp8l_len = u32::from_le_bytes([data[16], data[17], data[18], data[19]]) as usize;
    let pad = vp8l_len & 1;
    let chunk_end = 20usize
        .checked_add(vp8l_len)
        .and_then(|n| n.checked_add(pad))
        .ok_or_else(|| MediaError::Codec("WebP VP8L chunk length overflow".into()))?;
    if vp8l_len < 5 || chunk_end > data.len() {
        return Err(MediaError::Codec(format!(
            "invalid VP8L chunk length {vp8l_len} for buffer of {} bytes",
            data.len()
        )));
    }
    let payload = &data[20..20 + vp8l_len];
    if payload[0] != VP8L_SIGNATURE {
        return Err(MediaError::Codec(format!(
            "invalid VP8L signature byte 0x{:02x}, expected 0x{:02x}",
            payload[0], VP8L_SIGNATURE
        )));
    }
    let bits = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
    let width = (bits & 0x3fff) + 1;
    let height = ((bits >> 14) & 0x3fff) + 1;
    let alpha_is_used = ((bits >> 28) & 1) != 0;
    let version = ((bits >> 29) & 0x7) as u8;
    if version != 0 {
        return Err(MediaError::Codec(format!(
            "unsupported VP8L bitstream version {version} (expected 0)"
        )));
    }
    Ok(WebpHeader {
        width,
        height,
        alpha_is_used,
        version,
        vp8l_payload_len: vp8l_len,
    })
}

/// Pure-Rust decoder for RFC 9649 lossless WebP (`VP8L`) streams supporting Predictor
/// (`transform_type = 0`, all 14 RFC 9649 modes) and SubtractGreen (`transform_type = 2`)
/// transforms (returns interleaved RGBA `[height * width * 4]` + `(width, height)`).
pub fn decode_webp_lossless_rgba(data: &[u8]) -> Result<(Vec<u8>, u32, u32)> {
    let hdr = decode_webp_lossless_header(data)?;
    let pixel_count = check_pixel_limit(hdr.width, hdr.height, "webp")?;
    let payload = &data[20..20 + hdr.vp8l_payload_len];
    let mut br = BitReader::new(&payload[5..]);

    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let mut transforms = Vec::new();
    let mut seen_transforms: u8 = 0;

    while br.read_bits(1)? == 1 {
        let ttype = br.read_bits(2)?;
        let bit = 1u8 << ttype;
        if (seen_transforms & bit) != 0 {
            return Err(MediaError::Codec(format!(
                "duplicate VP8L transform type {ttype}"
            )));
        }
        seen_transforms |= bit;
        match ttype {
            VP8L_TRANSFORM_PREDICTOR => {
                let size_bits = (br.read_bits(3)? as usize) + 2;
                let block_size = 1usize << size_bits;
                let bw = w.div_ceil(block_size);
                let bh = h.div_ceil(block_size);
                let mode_rgba = read_vp8l_image_data(&mut br, bw * bh, false)?;
                let mut modes = Vec::with_capacity(bw * bh);
                for px in mode_rgba.as_chunks::<4>().0 {
                    modes.push(px[1]);
                }
                transforms.push(Vp8lTransform::Predictor {
                    size_bits,
                    bw,
                    modes,
                });
            }
            VP8L_TRANSFORM_SUBTRACT_GREEN => {
                transforms.push(Vp8lTransform::SubtractGreen);
            }
            other => {
                return Err(MediaError::Codec(format!(
                    "decode_webp_lossless_rgba does not support VP8L transform type {other}"
                )));
            }
        }
    }

    let mut rgba = read_vp8l_image_data(&mut br, pixel_count, true)?;

    // RFC 9649 §3: apply inverse transforms in reverse order of appearance in the bitstream.
    for transform in transforms.into_iter().rev() {
        match transform {
            Vp8lTransform::SubtractGreen => {
                for px in rgba.as_chunks_mut::<4>().0 {
                    px[0] = px[0].wrapping_add(px[1]);
                    px[2] = px[2].wrapping_add(px[1]);
                }
            }
            Vp8lTransform::Predictor {
                size_bits,
                bw,
                modes,
            } => {
                if let Some(&bad) = modes.iter().find(|&&m| m > 13) {
                    return Err(MediaError::Codec(format!(
                        "invalid VP8L predictor mode {bad} (expected 0..=13)"
                    )));
                }
                for y in 0..h {
                    let row = y * w;
                    let mode_row = (y >> size_bits) * bw;
                    for x in 0..w {
                        let idx = row + x;
                        let pred = if y == 0 && x == 0 {
                            [0, 0, 0, 255]
                        } else if y == 0 {
                            rgba_pixel_at(&rgba, idx - 1)
                        } else if x == 0 {
                            rgba_pixel_at(&rgba, idx - w)
                        } else {
                            let mode = modes[mode_row + (x >> size_bits)];
                            vp8l_predict_pixel_valid(
                                mode,
                                rgba_pixel_at(&rgba, idx - 1),
                                rgba_pixel_at(&rgba, idx - w),
                                rgba_pixel_at(&rgba, idx - w + 1),
                                rgba_pixel_at(&rgba, idx - w - 1),
                            )
                        };
                        let base = idx * 4;
                        rgba[base] = rgba[base].wrapping_add(pred[0]);
                        rgba[base + 1] = rgba[base + 1].wrapping_add(pred[1]);
                        rgba[base + 2] = rgba[base + 2].wrapping_add(pred[2]);
                        rgba[base + 3] = rgba[base + 3].wrapping_add(pred[3]);
                    }
                }
            }
        }
    }

    Ok((rgba, hdr.width, hdr.height))
}

struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, nbits: u8) {
        if nbits == 0 {
            return;
        }
        let mask = (1u64 << nbits) - 1;
        self.acc |= (u64::from(val) & mask) << self.bits;
        self.bits += u32::from(nbits);
        if self.bits >= 32 {
            self.buf.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.bits -= 32;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        while self.bits >= 8 {
            self.buf.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
        if self.bits > 0 {
            self.buf.push((self.acc & 0xff) as u8);
        }
        self.buf
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn refill(&mut self, needed: u32) {
        if self.bits >= needed {
            return;
        }
        while self.bits <= 56 && self.byte_pos < self.data.len() {
            self.acc |= u64::from(self.data[self.byte_pos]) << self.bits;
            self.byte_pos += 1;
            self.bits += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, nbits: u8) -> Result<u32> {
        let need = u32::from(nbits);
        if need == 0 {
            return Ok(0);
        }
        self.refill(need);
        if self.bits < need {
            return Err(MediaError::Codec("unexpected EOF in VP8L bitstream".into()));
        }
        let mask = (1u64 << need) - 1;
        let val = (self.acc & mask) as u32;
        self.acc >>= need;
        self.bits -= need;
        Ok(val)
    }
}

struct PrefixEncodeTable {
    codes: Vec<u32>,
    lengths: Vec<u8>,
}

impl PrefixEncodeTable {
    #[inline]
    fn write(&self, bw: &mut BitWriter, sym: usize) {
        bw.write_bits(self.codes[sym], self.lengths[sym]);
    }
}

#[inline]
fn reverse_bits(mut val: u32, nbits: u8) -> u32 {
    let mut out = 0u32;
    for _ in 0..nbits {
        out = (out << 1) | (val & 1);
        val >>= 1;
    }
    out
}

fn build_limited_huffman_lengths(counts: &[u32], max_bits: u8) -> Vec<u8> {
    let n = counts.len();
    let mut active: Vec<(usize, u64)> = counts
        .iter()
        .enumerate()
        .filter_map(|(s, &c)| (c > 0).then_some((s, u64::from(c))))
        .collect();
    if active.is_empty() {
        return vec![0u8; n];
    }
    if active.len() == 1 {
        let mut lens = vec![0u8; n];
        lens[active[0].0] = 1;
        return lens;
    }

    loop {
        let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
        let mut left = Vec::with_capacity(active.len() * 2);
        let mut right = Vec::with_capacity(active.len() * 2);
        let mut sym_of = Vec::with_capacity(active.len() * 2);
        for &(s, c) in &active {
            let id = left.len();
            left.push(usize::MAX);
            right.push(usize::MAX);
            sym_of.push(s);
            heap.push(Reverse((c, id)));
        }
        while heap.len() > 1 {
            let Reverse((w1, i1)) = heap.pop().expect("heap len > 1");
            let Reverse((w2, i2)) = heap.pop().expect("heap len > 0");
            let id = left.len();
            left.push(i1);
            right.push(i2);
            sym_of.push(usize::MAX);
            heap.push(Reverse((w1 + w2, id)));
        }
        let root = heap.pop().expect("non-empty heap").0.1;
        let mut lens = vec![0u8; n];
        let mut max_depth = 0u8;
        let mut stack = vec![(root, 0u8)];
        while let Some((node, depth)) = stack.pop() {
            if sym_of[node] != usize::MAX {
                lens[sym_of[node]] = depth;
                max_depth = max_depth.max(depth);
            } else {
                stack.push((left[node], depth + 1));
                stack.push((right[node], depth + 1));
            }
        }
        if max_depth <= max_bits {
            return lens;
        }
        for (_, w) in &mut active {
            *w = ((*w + 1) >> 1).max(1);
        }
    }
}

fn canonical_lsb_codes(lengths: &[u8], max_bits: usize) -> Vec<u32> {
    let mut bl_count = vec![0u32; max_bits + 1];
    for &l in lengths {
        if l > 0 {
            bl_count[usize::from(l)] += 1;
        }
    }
    let mut next_code = vec![0u32; max_bits + 1];
    let mut code = 0u32;
    for bits in 1..=max_bits {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut out = vec![0u32; lengths.len()];
    for (sym, &l) in lengths.iter().enumerate() {
        if l > 0 {
            let msb = next_code[usize::from(l)];
            next_code[usize::from(l)] += 1;
            out[sym] = reverse_bits(msb, l);
        }
    }
    out
}

fn write_vp8l_prefix_code(bw: &mut BitWriter, counts: &[u32]) -> PrefixEncodeTable {
    let n = counts.len();
    let mut active: Vec<usize> = counts
        .iter()
        .enumerate()
        .filter_map(|(s, &c)| (c > 0).then_some(s))
        .collect();
    if active.is_empty() {
        active.push(0);
    }

    if active.len() <= 2 && active.iter().all(|&s| s < 256) {
        bw.write_bits(1, 1);
        let mut codes = vec![0u32; n];
        let mut lengths = vec![0u8; n];
        let s0 = active[0];
        if active.len() == 1 {
            bw.write_bits(0, 1);
            if s0 < 2 {
                bw.write_bits(0, 1);
                bw.write_bits(s0 as u32, 1);
            } else {
                bw.write_bits(1, 1);
                bw.write_bits(s0 as u32, 8);
            }
            codes[s0] = 0;
            lengths[s0] = 0;
        } else {
            let s1 = active[1];
            bw.write_bits(1, 1);
            if s0 < 2 {
                bw.write_bits(0, 1);
                bw.write_bits(s0 as u32, 1);
            } else {
                bw.write_bits(1, 1);
                bw.write_bits(s0 as u32, 8);
            }
            bw.write_bits(s1 as u32, 8);
            codes[s0] = 0;
            lengths[s0] = 1;
            codes[s1] = 1;
            lengths[s1] = 1;
        }
        return PrefixEncodeTable { codes, lengths };
    }

    bw.write_bits(0, 1);
    let lengths = build_limited_huffman_lengths(counts, 15);
    let codes = canonical_lsb_codes(&lengths, 15);

    let mut rle: Vec<(usize, u8, u32)> = Vec::with_capacity(n);
    let mut i = 0usize;
    let mut prev_nonzero = 8u8;
    while i < n {
        let len = lengths[i];
        let mut run = 1usize;
        while i + run < n && lengths[i + run] == len {
            run += 1;
        }
        if len == 0 {
            let mut rem = run;
            while rem > 0 {
                if rem >= 11 {
                    let take = rem.min(138);
                    rle.push((18, 7, (take - 11) as u32));
                    rem -= take;
                } else if rem >= 3 {
                    let take = rem.min(10);
                    rle.push((17, 3, (take - 3) as u32));
                    rem -= take;
                } else {
                    rle.push((0, 0, 0));
                    rem -= 1;
                }
            }
        } else {
            let mut rem = run;
            if len != prev_nonzero {
                rle.push((usize::from(len), 0, 0));
                prev_nonzero = len;
                rem -= 1;
            }
            while rem > 0 {
                if rem >= 3 {
                    let take = rem.min(6);
                    rle.push((16, 2, (take - 3) as u32));
                    rem -= take;
                } else {
                    rle.push((usize::from(len), 0, 0));
                    rem -= 1;
                }
            }
        }
        i += run;
    }

    let mut cl_counts = [0u32; 19];
    for &(sym, _, _) in &rle {
        cl_counts[sym] += 1;
    }
    let cl_active_count = cl_counts.iter().filter(|&&c| c > 0).count();
    let cl_lengths = build_limited_huffman_lengths(&cl_counts, 7);
    let cl_codes = canonical_lsb_codes(&cl_lengths, 7);

    let last_nonzero = VP8L_CODE_LENGTH_ORDER
        .iter()
        .rposition(|&sym| cl_lengths[sym] > 0)
        .unwrap_or(0);
    let num_code_lengths = (last_nonzero + 1).max(4);
    bw.write_bits((num_code_lengths - 4) as u32, 4);
    for &sym in &VP8L_CODE_LENGTH_ORDER[..num_code_lengths] {
        bw.write_bits(u32::from(cl_lengths[sym]), 3);
    }

    bw.write_bits(0, 1);
    for &(sym, extra_bits, extra_val) in &rle {
        if cl_active_count > 1 {
            bw.write_bits(cl_codes[sym], cl_lengths[sym]);
        }
        if extra_bits > 0 {
            bw.write_bits(extra_val, extra_bits);
        }
    }

    PrefixEncodeTable { codes, lengths }
}

const VP8L_FAST_BITS: usize = 9;
const VP8L_FAST_SIZE: usize = 1 << VP8L_FAST_BITS;
const VP8L_FAST_MASK: u64 = (VP8L_FAST_SIZE as u64) - 1;

enum PrefixDecoder {
    Single(usize),
    Canonical {
        max_len: usize,
        by_len: Vec<(u32, Vec<usize>)>,
        /// 9-bit flat LSB-first Huffman lookup table packing `((len as u16) << 12) | (sym as u16)`.
        fast: Box<[u16; VP8L_FAST_SIZE]>,
    },
}

impl PrefixDecoder {
    fn from_two(sym0: usize, sym1: usize) -> Self {
        debug_assert!(sym0 < 4096 && sym1 < 4096);
        let mut by_len = vec![(0u32, Vec::new()); 2];
        by_len[1] = (0, vec![sym0, sym1]);
        let mut fast = Box::new([0u16; VP8L_FAST_SIZE]);
        let e0 = (1u16 << 12) | (sym0 as u16);
        let e1 = (1u16 << 12) | (sym1 as u16);
        for pair in fast.chunks_exact_mut(2) {
            pair[0] = e0;
            pair[1] = e1;
        }
        Self::Canonical {
            max_len: 1,
            by_len,
            fast,
        }
    }

    fn from_lengths(lengths: &[u8], max_bits: usize) -> Result<Self> {
        let active: Vec<usize> = lengths
            .iter()
            .enumerate()
            .filter_map(|(s, &l)| (l > 0).then_some(s))
            .collect();
        if active.is_empty() {
            return Err(MediaError::Codec("empty VP8L Huffman table".into()));
        }
        if active.len() == 1 {
            return Ok(Self::Single(active[0]));
        }

        let mut by_len: Vec<(u32, Vec<usize>)> = vec![(0, Vec::new()); max_bits + 1];
        let mut max_len = 0usize;
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let lu = usize::from(l);
                if lu > max_bits {
                    return Err(MediaError::Codec(format!(
                        "VP8L code length {lu} exceeds max_bits {max_bits}"
                    )));
                }
                by_len[lu].1.push(sym);
                max_len = max_len.max(lu);
            }
        }
        let mut code = 0u32;
        for bits in 1..=max_len {
            code = (code + by_len[bits - 1].1.len() as u32) << 1;
            by_len[bits].0 = code;
        }
        let mut fast = Box::new([0u16; VP8L_FAST_SIZE]);
        for (bits, (first, syms)) in by_len
            .iter()
            .enumerate()
            .take(max_len.min(VP8L_FAST_BITS) + 1)
            .skip(1)
        {
            let step = 1usize << bits;
            for (offset, &sym) in syms.iter().enumerate() {
                debug_assert!(sym < 4096);
                let msb = *first + offset as u32;
                let rev = reverse_bits(msb, bits as u8) as usize;
                let entry = ((bits as u16) << 12) | (sym as u16);
                let mut idx = rev;
                while idx < VP8L_FAST_SIZE {
                    fast[idx] = entry;
                    idx += step;
                }
            }
        }
        Ok(Self::Canonical {
            max_len,
            by_len,
            fast,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<usize> {
        match self {
            Self::Single(sym) => Ok(*sym),
            Self::Canonical {
                max_len,
                by_len,
                fast,
            } => {
                br.refill(15);
                let entry = fast[(br.acc & VP8L_FAST_MASK) as usize];
                if entry != 0 {
                    let len = u32::from(entry >> 12);
                    if br.bits >= len {
                        br.acc >>= len;
                        br.bits -= len;
                        return Ok((entry & 0x0fff) as usize);
                    }
                }
                let mut code = 0u32;
                for (first, syms) in by_len.iter().take(*max_len + 1).skip(1) {
                    code = (code << 1) | br.read_bits(1)?;
                    if !syms.is_empty() && code >= *first {
                        let offset = (code - *first) as usize;
                        if offset < syms.len() {
                            return Ok(syms[offset]);
                        }
                    }
                }
                Err(MediaError::Codec(
                    "invalid VP8L Huffman code in bitstream".into(),
                ))
            }
        }
    }
}

fn read_vp8l_prefix_code(br: &mut BitReader<'_>, alphabet_size: usize) -> Result<PrefixDecoder> {
    let is_simple = br.read_bits(1)?;
    if is_simple == 1 {
        let num_symbols_m1 = br.read_bits(1)?;
        let is_first_8bits = br.read_bits(1)?;
        let sym0 = br.read_bits(if is_first_8bits == 1 { 8 } else { 1 })? as usize;
        if num_symbols_m1 == 0 {
            return Ok(PrefixDecoder::Single(sym0));
        }
        let sym1 = br.read_bits(8)? as usize;
        return Ok(PrefixDecoder::from_two(sym0, sym1));
    }

    let num_code_lengths = (br.read_bits(4)? as usize) + 4;
    if num_code_lengths > VP8L_CODE_LENGTH_ORDER.len() {
        return Err(MediaError::Codec(format!(
            "invalid VP8L num_code_lengths {num_code_lengths}"
        )));
    }
    let mut cl_lengths = [0u8; 19];
    for &sym in &VP8L_CODE_LENGTH_ORDER[..num_code_lengths] {
        cl_lengths[sym] = br.read_bits(3)? as u8;
    }
    let cl_dec = PrefixDecoder::from_lengths(&cl_lengths, 7)?;

    let max_symbol = if br.read_bits(1)? == 1 {
        let length_nbits = 2 + 2 * (br.read_bits(3)? as u8);
        let ms = (br.read_bits(length_nbits)? as usize) + 2;
        if ms > alphabet_size {
            return Err(MediaError::Codec(format!(
                "VP8L max_symbol {ms} exceeds alphabet size {alphabet_size}"
            )));
        }
        ms
    } else {
        alphabet_size
    };

    let mut lengths = vec![0u8; alphabet_size];
    let mut prev_nonzero = 8u8;
    let mut idx = 0usize;
    let mut rem_tokens = max_symbol;
    while idx < alphabet_size && rem_tokens > 0 {
        rem_tokens -= 1;
        let code = cl_dec.decode(br)?;
        match code {
            0..=15 => {
                lengths[idx] = code as u8;
                if code > 0 {
                    prev_nonzero = code as u8;
                }
                idx += 1;
            }
            16 => {
                let repeat = (br.read_bits(2)? as usize) + 3;
                if idx + repeat > alphabet_size {
                    return Err(MediaError::Codec(
                        "VP8L code-length repeat 16 overflow".into(),
                    ));
                }
                for _ in 0..repeat {
                    lengths[idx] = prev_nonzero;
                    idx += 1;
                }
            }
            17 => {
                let repeat = (br.read_bits(3)? as usize) + 3;
                if idx + repeat > alphabet_size {
                    return Err(MediaError::Codec(
                        "VP8L code-length repeat 17 overflow".into(),
                    ));
                }
                idx += repeat;
            }
            18 => {
                let repeat = (br.read_bits(7)? as usize) + 11;
                if idx + repeat > alphabet_size {
                    return Err(MediaError::Codec(
                        "VP8L code-length repeat 18 overflow".into(),
                    ));
                }
                idx += repeat;
            }
            other => {
                return Err(MediaError::Codec(format!(
                    "unexpected VP8L code-length symbol {other}"
                )));
            }
        }
    }
    PrefixDecoder::from_lengths(&lengths, 15)
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    let len = data.len() as u32;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_chunk(chunk_type, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320_u32;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc32_chunk(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &b in chunk_type.iter() {
        crc = CRC32_TABLE[((crc ^ u32::from(b)) & 0xff) as usize] ^ (crc >> 8);
    }
    for &b in data.iter() {
        crc = CRC32_TABLE[((crc ^ u32::from(b)) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = i32::from(a);
    let b = i32::from(b);
    let c = i32::from(c);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Pure-Rust fast-path decoder for standard 8-bit non-interlaced PNG images (color types
/// 0=Gray, 2=RGB, 4=GrayAlpha, 6=RGBA; all 5 PNG scanline filters) returning `(width, height,
/// pixels)` in either 3-channel RGB8 (`want_alpha == false`, compositing straight-alpha
/// GrayAlpha/RGBA pixels over white `(255, 255, 255)`) or 4-channel RGBA8 (`want_alpha == true`).
/// Returns `None` for exotic/unsupported PNGs or oversized images.
pub fn try_decode_png(bytes: &[u8], want_alpha: bool) -> Option<(u32, u32, Vec<u8>)> {
    decode_png_checked(bytes, want_alpha, "png").ok().flatten()
}

fn decode_png_checked(
    bytes: &[u8],
    want_alpha: bool,
    label: &str,
) -> Result<Option<(u32, u32, Vec<u8>)>> {
    const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if bytes.len() < 33 || bytes[0..8] != PNG_SIG {
        return Ok(None);
    }

    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut color_type = 0u8;
    let mut saw_ihdr = false;
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let Ok(len_arr) = bytes[pos..pos + 4].try_into() else {
            return Ok(None);
        };
        let len = u32::from_be_bytes(len_arr) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(len) else {
            return Ok(None);
        };
        let Some(crc_end) = data_end.checked_add(4) else {
            return Ok(None);
        };
        if crc_end > bytes.len() {
            return Ok(None);
        }
        let chunk_data = &bytes[data_start..data_end];
        match ctype {
            b"IHDR" => {
                if len != 13 || saw_ihdr {
                    return Ok(None);
                }
                width = u32::from_be_bytes(chunk_data[0..4].try_into().unwrap());
                height = u32::from_be_bytes(chunk_data[4..8].try_into().unwrap());
                check_pixel_limit(width, height, label)?;
                let bit_depth = chunk_data[8];
                color_type = chunk_data[9];
                let compression = chunk_data[10];
                let filter_method = chunk_data[11];
                let interlace = chunk_data[12];
                if bit_depth != 8
                    || compression != 0
                    || filter_method != 0
                    || interlace != 0
                    || !matches!(color_type, 0 | 2 | 4 | 6)
                {
                    return Ok(None);
                }
                saw_ihdr = true;
            }
            b"tRNS" => {
                // Fall back to ffmpeg for transparency-keyed RGB/Gray PNGs.
                return Ok(None);
            }
            b"IDAT" => {
                idat.extend_from_slice(chunk_data);
            }
            b"IEND" => break,
            _ => {}
        }
        pos = crc_end;
    }

    if !saw_ihdr || idat.is_empty() {
        return Ok(None);
    }

    let bpp: usize = match color_type {
        0 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return Ok(None),
    };
    let w = width as usize;
    let h = height as usize;
    let Some(row_bytes) = w.checked_mul(bpp) else {
        return Ok(None);
    };
    let Some(expected_raw) = row_bytes.checked_add(1).and_then(|r| h.checked_mul(r)) else {
        return Ok(None);
    };

    let mut raw = Vec::with_capacity(expected_raw);
    let mut decoder = ZlibDecoder::new(idat.as_slice()).take((expected_raw + 1) as u64);
    if decoder.read_to_end(&mut raw).is_err() || raw.len() != expected_raw {
        return Ok(None);
    }

    let out_ch = if want_alpha { 4 } else { 3 };
    let Some(out_len) = w.checked_mul(h).and_then(|p| p.checked_mul(out_ch)) else {
        return Ok(None);
    };
    let mut out = vec![0u8; out_len];
    let mut prev = vec![0u8; row_bytes];
    let mut cur = vec![0u8; row_bytes];

    for y in 0..h {
        let row_in = &raw[y * (row_bytes + 1)..(y + 1) * (row_bytes + 1)];
        let filter = row_in[0];
        let src = &row_in[1..];
        match filter {
            0 => cur.copy_from_slice(src),
            1 => {
                for i in 0..row_bytes {
                    let left = if i >= bpp { cur[i - bpp] } else { 0 };
                    cur[i] = src[i].wrapping_add(left);
                }
            }
            2 => {
                for i in 0..row_bytes {
                    cur[i] = src[i].wrapping_add(prev[i]);
                }
            }
            3 => {
                for i in 0..row_bytes {
                    let left = if i >= bpp { u16::from(cur[i - bpp]) } else { 0 };
                    let up = u16::from(prev[i]);
                    cur[i] = src[i].wrapping_add(((left + up) >> 1) as u8);
                }
            }
            4 => {
                for i in 0..row_bytes {
                    let left = if i >= bpp { cur[i - bpp] } else { 0 };
                    let up = prev[i];
                    let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
                    cur[i] = src[i].wrapping_add(paeth_predictor(left, up, up_left));
                }
            }
            _ => return Ok(None),
        }

        let dst_row = &mut out[y * w * out_ch..(y + 1) * w * out_ch];
        match (color_type, want_alpha) {
            (2, false) | (6, true) => dst_row.copy_from_slice(&cur),
            (2, true) => {
                for x in 0..w {
                    dst_row[x * 4] = cur[x * 3];
                    dst_row[x * 4 + 1] = cur[x * 3 + 1];
                    dst_row[x * 4 + 2] = cur[x * 3 + 2];
                    dst_row[x * 4 + 3] = 255;
                }
            }
            (6, false) => {
                for x in 0..w {
                    match cur[x * 4 + 3] {
                        255 => {
                            dst_row[x * 3] = cur[x * 4];
                            dst_row[x * 3 + 1] = cur[x * 4 + 1];
                            dst_row[x * 3 + 2] = cur[x * 4 + 2];
                        }
                        0 => {
                            dst_row[x * 3] = 255;
                            dst_row[x * 3 + 1] = 255;
                            dst_row[x * 3 + 2] = 255;
                        }
                        a => {
                            dst_row[x * 3] = composite_channel_over_white(cur[x * 4], a);
                            dst_row[x * 3 + 1] = composite_channel_over_white(cur[x * 4 + 1], a);
                            dst_row[x * 3 + 2] = composite_channel_over_white(cur[x * 4 + 2], a);
                        }
                    }
                }
            }
            (0, false) => {
                for x in 0..w {
                    let g = cur[x];
                    dst_row[x * 3] = g;
                    dst_row[x * 3 + 1] = g;
                    dst_row[x * 3 + 2] = g;
                }
            }
            (0, true) => {
                for x in 0..w {
                    let g = cur[x];
                    dst_row[x * 4] = g;
                    dst_row[x * 4 + 1] = g;
                    dst_row[x * 4 + 2] = g;
                    dst_row[x * 4 + 3] = 255;
                }
            }
            (4, false) => {
                for x in 0..w {
                    let g = composite_channel_over_white(cur[x * 2], cur[x * 2 + 1]);
                    dst_row[x * 3] = g;
                    dst_row[x * 3 + 1] = g;
                    dst_row[x * 3 + 2] = g;
                }
            }
            (4, true) => {
                for x in 0..w {
                    let g = cur[x * 2];
                    let a = cur[x * 2 + 1];
                    dst_row[x * 4] = g;
                    dst_row[x * 4 + 1] = g;
                    dst_row[x * 4 + 2] = g;
                    dst_row[x * 4 + 3] = a;
                }
            }
            _ => return Ok(None),
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    Ok(Some((width, height, out)))
}

/// Pure-Rust decoder for binary PAM (`P7`, `MAXVAL 255`) images with exact depth and length checks.
pub fn try_decode_pam_p7(bytes: &[u8], expected_depth: usize) -> Option<(u32, u32, Vec<u8>)> {
    if !bytes.starts_with(b"P7\n") && !bytes.starts_with(b"P7\r\n") {
        return None;
    }
    let mut pos = if bytes.starts_with(b"P7\r\n") { 4 } else { 3 };
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut depth: Option<usize> = None;
    let mut maxval: Option<u32> = None;
    let mut saw_endhdr = false;

    while pos < bytes.len() {
        let line_start = pos;
        let nl_rel = bytes[pos..].iter().position(|&b| b == b'\n')?;
        let line_end = pos + nl_rel;
        pos = line_end + 1;
        let line = std::str::from_utf8(&bytes[line_start..line_end])
            .ok()?
            .trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "ENDHDR" {
            saw_endhdr = true;
            break;
        }
        let mut parts = line.split_whitespace();
        let key = parts.next()?;
        let val = parts.next()?;
        match key {
            "WIDTH" => width = Some(val.parse().ok()?),
            "HEIGHT" => height = Some(val.parse().ok()?),
            "DEPTH" => depth = Some(val.parse().ok()?),
            "MAXVAL" => maxval = Some(val.parse().ok()?),
            _ => {}
        }
    }

    if !saw_endhdr {
        return None;
    }
    let w = width.filter(|&v| v > 0)?;
    let h = height.filter(|&v| v > 0)?;
    if u64::from(w) * u64::from(h) > MAX_IMAGE_PIXELS {
        return None;
    }
    if depth != Some(expected_depth) || maxval != Some(255) {
        return None;
    }
    let expected = (w as usize)
        .checked_mul(h as usize)?
        .checked_mul(expected_depth)?;
    let payload = &bytes[pos..];
    if payload.len() != expected {
        return None;
    }
    Some((w, h, payload.to_vec()))
}

// ============================================================================
// Hardened Local Single-Frame Image Decoding (`feature = "ffmpeg"`)
// ============================================================================

#[cfg(feature = "ffmpeg")]
fn exif_upright_filter(orientation: u8) -> Option<&'static str> {
    match orientation {
        2 => Some("hflip"),
        3 => Some("hflip,vflip"),
        4 => Some("vflip"),
        5 => Some("transpose=cclock_flip"),
        6 => Some("transpose=clock"),
        7 => Some("transpose=clock_flip"),
        8 => Some("transpose=cclock"),
        _ => None,
    }
}

#[cfg(feature = "ffmpeg")]
fn decode_image_via_ffmpeg_pix_fmt(
    path: &Path,
    layout: PixelLayout,
    ffmpeg_bin: Option<&Path>,
    probed: Option<ImageHeader>,
) -> Result<(u32, u32, Vec<u8>)> {
    use std::process::Command;

    crate::mux::validate_local_path_no_nul(path)?;
    crate::mux::reject_if_symlink(path)?;

    let label = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let header = probed.or_else(|| probe_file(path));
    if let Some(hdr) = header {
        check_pixel_limit(hdr.width, hdr.height, &label)?;
    }

    let channels = layout.channels();
    let pix_fmt = layout.ffmpeg_pix_fmt();
    let input_args = crate::mux::ffmpeg_input_args(path, true, true)?;
    let mut cmd = match ffmpeg_bin {
        Some(bin) => Command::new(bin),
        None => Command::new("ffmpeg"),
    };
    cmd.args(["-v", "error", "-nostdin"]);
    let orientation = header.map_or(1, |h| h.orientation);
    let upright = exif_upright_filter(orientation);
    if upright.is_some() {
        // Apply EXIF rotation explicitly via `-vf` so behavior is identical across FFmpeg builds.
        cmd.arg("-noautorotate");
    }
    cmd.args(&input_args);
    cmd.args(["-frames:v", "1"]);
    if let Some(vf) = upright {
        cmd.args(["-vf", vf]);
    }
    cmd.args([
        "-sws_flags",
        "bicubic+accurate_rnd+full_chroma_int",
        "-f",
        "image2pipe",
        "-vcodec",
        "pam",
        "-pix_fmt",
        pix_fmt,
        "pipe:1",
    ]);

    let max_stdout_bytes = match header {
        Some(hdr) => hdr
            .pixels()
            .saturating_mul(channels as u64)
            .saturating_add(1024),
        None => MAX_IMAGE_PIXELS
            .saturating_mul(channels as u64)
            .saturating_add(1024),
    };
    let out = crate::mux::run_ffmpeg_stdout_bounded(
        cmd,
        max_stdout_bytes,
        &format!("ffmpeg {pix_fmt} decode for {label}"),
    )?;
    let (w, h, pixels) = try_decode_pam_p7(&out, channels).ok_or_else(|| {
        MediaError::Runtime(format!(
            "ffmpeg returned invalid PAM ({pix_fmt}, {} bytes) for {}",
            out.len(),
            path.display()
        ))
    })?;
    check_pixel_limit(w, h, &label)?;
    Ok((w, h, pixels))
}

/// Decode a local image file to `(width, height, rgb8)` via hardened `ffmpeg`
/// (`-max_pixels 200000000`, `-protocol_whitelist file,pipe`, `-format_whitelist`, bounded stdout).
#[cfg(feature = "ffmpeg")]
pub fn decode_image_rgb_via_ffmpeg(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    decode_image_via_ffmpeg_pix_fmt(path, PixelLayout::Rgb, None, None)
}

/// Decode a local image file to `(width, height, rgba8)` via hardened `ffmpeg`
/// (`-max_pixels 200000000`, `-protocol_whitelist file,pipe`, `-format_whitelist`, bounded stdout).
#[cfg(feature = "ffmpeg")]
pub fn decode_image_rgba_via_ffmpeg(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    decode_image_via_ffmpeg_pix_fmt(path, PixelLayout::Rgba, None, None)
}

/// Header-first, bomb-proof image decoder (cl-1365):
/// 1. Validates path & rejects symlinks.
/// 2. Probes header from an open `File` (first ~64 KiB — NEVER `std::fs::read` whole file first)
///    and enforces [`MAX_IMAGE_PIXELS`] (`image_too_large`).
/// 3. Decodes supported formats (PNG, VP8L WebP, PPM P6, PAM P7) in pure Rust directly into the
///    requested [`PixelLayout`] with zero second copy (in-place white-compositing for transparent
///    RGBA -> RGB).
/// 4. Falls back to hardened `ffmpeg` (using `ffmpeg_bin` if provided, else `"ffmpeg"` on `PATH`),
///    preserving EXIF orientation and reading stdout through a header-bounded `take`.
#[cfg(feature = "ffmpeg")]
pub fn decode_image_file_with_ffmpeg(
    path: &Path,
    layout: PixelLayout,
    ffmpeg_bin: Option<&Path>,
) -> Result<(u32, u32, Vec<u8>)> {
    crate::mux::validate_local_path_no_nul(path)?;
    crate::mux::reject_if_symlink(path)?;
    let label = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());

    let meta = std::fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() {
        return Err(MediaError::Config(format!(
            "image path `{}` is not a regular file",
            path.display()
        )));
    }

    // 1. Header-first probe from an open File before ever reading the file body.
    let probed = probe_file(path);
    if let Some(hdr) = probed {
        check_pixel_limit(hdr.width, hdr.height, &label)?;
    }

    // 2. Pure-Rust direct decode when header indicates a pure-Rust format and file size is bounded.
    if let Some(hdr) = probed
        && matches!(
            hdr.format,
            ImageFormat::Png | ImageFormat::WebpVp8l | ImageFormat::Ppm | ImageFormat::Pam
        )
        && meta.len() > 0
        && meta.len() <= MAX_IMAGE_FILE_BYTES
        && let Ok(file) = File::open(path)
    {
        let mut raw = Vec::new();
        if file.take(MAX_IMAGE_FILE_BYTES + 1).read_to_end(&mut raw).is_ok()
            && (raw.len() as u64) <= MAX_IMAGE_FILE_BYTES
        {
            match hdr.format {
                ImageFormat::Png => {
                    if let Some(decoded) =
                        decode_png_checked(&raw, layout == PixelLayout::Rgba, &label)?
                    {
                        return Ok(decoded);
                    }
                }
                ImageFormat::WebpVp8l => match decode_webp_lossless_rgba(&raw) {
                    Ok((rgba, w, h)) => {
                        let out = if layout == PixelLayout::Rgb {
                            composite_rgba8_over_white_in_place(rgba)
                        } else {
                            rgba
                        };
                        return Ok((w, h, out));
                    }
                    Err(e) if e.is_image_too_large() => return Err(e),
                    Err(_) => {}
                },
                ImageFormat::Ppm => {
                    if let Some((w, h, rgb)) = try_decode_ppm_p6(&raw) {
                        return Ok(match layout {
                            PixelLayout::Rgb => (w, h, rgb),
                            PixelLayout::Rgba => (w, h, rgb8_to_rgba8(&rgb)),
                        });
                    }
                }
                ImageFormat::Pam => {
                    if layout == PixelLayout::Rgb && hdr.alpha {
                        if let Some((w, h, rgba)) = try_decode_pam_p7(&raw, 4) {
                            return Ok((w, h, composite_rgba8_over_white_in_place(rgba)));
                        }
                    } else if let Some(decoded) = try_decode_pam_p7(&raw, layout.channels()) {
                        return Ok(decoded);
                    }
                }
                _ => {}
            }
        }
    }

    // 3. Hardened ffmpeg fallback (JPEG with EXIF, lossy WebP, VP8X, GIF, TIFF, BMP, 16-bit/palette PNG, LZ77 VP8L).
    // When RGB is requested for an image that may carry alpha, decode RGBA and white-composite in-place.
    if layout == PixelLayout::Rgb && !probed.is_some_and(|h| !h.alpha) {
        let (w, h, rgba) =
            decode_image_via_ffmpeg_pix_fmt(path, PixelLayout::Rgba, ffmpeg_bin, probed)?;
        return Ok((w, h, composite_rgba8_over_white_in_place(rgba)));
    }
    decode_image_via_ffmpeg_pix_fmt(path, layout, ffmpeg_bin, probed)
}

/// Decode a local image file to `(width, height, rgb8)` with header-first 200 MP limit enforcement,
/// compositing straight-alpha transparency over white `(255, 255, 255)`.
#[cfg(feature = "ffmpeg")]
pub fn decode_image_file_rgb(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    decode_image_file_with_ffmpeg(path, PixelLayout::Rgb, None)
}

/// Decode a local image file to `(width, height, rgba8)` with header-first 200 MP limit enforcement.
#[cfg(feature = "ffmpeg")]
pub fn decode_image_file_rgba(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    decode_image_file_with_ffmpeg(path, PixelLayout::Rgba, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_ppm_webp_and_integrity_round_trip() {
        // Float integrity before clamping catches NaN/Inf.
        let bad = vec![0.0_f32, f32::NAN, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(check_finite_rgb(&bad).is_err());
        let (rgb, stats) = f32_chw_to_rgb_u8(&bad, 2, 2).unwrap();
        assert_eq!(stats.non_finite, 1);
        assert_eq!(rgb.len(), 12);

        // PNG RGB & RGBA signatures + IHDR color types.
        let png_rgb = encode_png_rgb(&rgb, 2, 2).unwrap();
        assert_eq!(&png_rgb[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(png_rgb[25], 2);
        let rgba = [10u8, 20, 30, 128].repeat(4);
        let png_rgba = encode_png_rgba(&rgba, 2, 2).unwrap();
        assert_eq!(png_rgba[25], 6);

        // PPM P6 round-trip
        let ppm = encode_ppm_rgb(&rgb, 2, 2).unwrap();
        let (pw, ph, pdec) = try_decode_ppm_p6(&ppm).unwrap();
        assert_eq!((pw, ph), (2, 2));
        assert_eq!(pdec, rgb);

        // WebP VP8L RGB & RGBA round-trip with alpha_is_used bit 28 + odd-length pad.
        let w_rgb = encode_webp_rgb(&[42, 128, 250], 1, 1).unwrap();
        let h_rgb = decode_webp_lossless_header(&w_rgb).unwrap();
        assert!(!h_rgb.alpha_is_used);
        assert_eq!(w_rgb.len() % 2, 0);
        let (dec_rgba, dw, dh) = decode_webp_lossless_rgba(&w_rgb).unwrap();
        assert_eq!((dw, dh), (1, 1));
        assert_eq!(dec_rgba, vec![42, 128, 250, 255]);

        let w_rgba = encode_webp_rgba(&rgba, 2, 2).unwrap();
        let h_rgba = decode_webp_lossless_header(&w_rgba).unwrap();
        assert!(h_rgba.alpha_is_used);
        let (dec2, dw2, dh2) = decode_webp_lossless_rgba(&w_rgba).unwrap();
        assert_eq!((dw2, dh2), (2, 2));
        assert_eq!(dec2, rgba);
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn ffmpeg_image_decode_round_trip_and_symlink_rejection() {
        if !crate::mux::ffmpeg_available() || !crate::mux::ffprobe_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let rgb = vec![10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let png_path = dir.path().join("-weird:img.png");
        write_image_rgb(&png_path, &rgb, 2, 2).unwrap();
        let (w, h, dec) = decode_image_file_rgb(&png_path).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(dec, rgb);

        let (wa, ha, dec_a) = decode_image_file_rgba(&png_path).unwrap();
        assert_eq!((wa, ha), (2, 2));
        assert_eq!(dec_a.len(), 2 * 2 * 4);
        assert_eq!(&dec_a[0..4], &[10, 20, 30, 255]);

        // Also verify `ffmpeg` (libwebp) decodes our transformed VP8L RGB & RGBA streams bit-for-bit!
        let mut grad_rgb = Vec::with_capacity(64 * 64 * 3);
        for y in 0..64u32 {
            for x in 0..64u32 {
                grad_rgb.push((x * 4) as u8);
                grad_rgb.push((y * 4) as u8);
                grad_rgb.push(((x + y) * 2) as u8);
            }
        }
        let webp_rgb_path = dir.path().join("transformed_rgb.webp");
        std::fs::write(&webp_rgb_path, encode_webp_rgb(&grad_rgb, 64, 64).unwrap()).unwrap();
        let (fw, fh, fdec) = decode_image_rgb_via_ffmpeg(&webp_rgb_path).unwrap();
        assert_eq!((fw, fh), (64, 64));
        assert_eq!(fdec, grad_rgb);

        let mut grad_rgba = Vec::with_capacity(17 * 19 * 4);
        for y in 0..19u32 {
            for x in 0..17u32 {
                grad_rgba.push(((x * 13 + y * 5) & 0xff) as u8);
                grad_rgba.push(((x * 7 + y * 11) & 0xff) as u8);
                grad_rgba.push(((x * 3 + y * 17) & 0xff) as u8);
                grad_rgba.push(((x * 15 + y * 3) & 0xff) as u8);
            }
        }
        let webp_rgba_path = dir.path().join("transformed_rgba.webp");
        std::fs::write(&webp_rgba_path, encode_webp_rgba(&grad_rgba, 17, 19).unwrap()).unwrap();
        let (faw, fah, fadec) = decode_image_rgba_via_ffmpeg(&webp_rgba_path).unwrap();
        assert_eq!((faw, fah), (17, 19));
        assert_eq!(fadec, grad_rgba);

        #[cfg(unix)]
        {
            let link = dir.path().join("link.png");
            std::os::unix::fs::symlink(&png_path, &link).unwrap();
            assert!(decode_image_file_rgb(&link).is_err());
        }
    }

    #[test]
    fn vp8l_transforms_bit_exact_round_trip_and_compression() {
        let assert_rgb_round_trip = |rgb: &[u8], w: u32, h: u32| -> Vec<u8> {
            let webp = encode_webp_rgb(rgb, w, h).unwrap();
            let hdr = decode_webp_lossless_header(&webp).unwrap();
            assert_eq!((hdr.width, hdr.height, hdr.alpha_is_used, hdr.version), (w, h, false, 0));
            assert_eq!(webp.len() % 2, 0);
            let (dec_rgba, dw, dh) = decode_webp_lossless_rgba(&webp).unwrap();
            assert_eq!((dw, dh), (w, h));
            let expected_pixels = (w as usize) * (h as usize);
            assert_eq!(dec_rgba.len(), expected_pixels * 4);
            for i in 0..expected_pixels {
                assert_eq!(&dec_rgba[i * 4..i * 4 + 3], &rgb[i * 3..i * 3 + 3]);
                assert_eq!(dec_rgba[i * 4 + 3], 255);
            }
            webp
        };

        let assert_rgba_round_trip = |rgba: &[u8], w: u32, h: u32, expect_alpha: bool| -> Vec<u8> {
            let webp = encode_webp_rgba(rgba, w, h).unwrap();
            let hdr = decode_webp_lossless_header(&webp).unwrap();
            assert_eq!(
                (hdr.width, hdr.height, hdr.alpha_is_used, hdr.version),
                (w, h, expect_alpha, 0)
            );
            assert_eq!(webp.len() % 2, 0);
            let (dec_rgba, dw, dh) = decode_webp_lossless_rgba(&webp).unwrap();
            assert_eq!((dw, dh), (w, h));
            assert_eq!(dec_rgba, rgba);
            webp
        };

        // 1x1 (no transforms), 2x2 and 3x3 (SubtractGreen only), 7x13 and 17x19 (Predictor 8x8 + SubtractGreen).
        assert_rgb_round_trip(&[17, 129, 243], 1, 1);
        assert_rgba_round_trip(&[17, 129, 243, 64], 1, 1, true);

        let rgb_2x2 = [10u8, 20, 30, 200, 150, 100, 5, 250, 128, 99, 88, 77];
        assert_rgb_round_trip(&rgb_2x2, 2, 2);

        let mut rgb_3x3 = Vec::with_capacity(3 * 3 * 3);
        for i in 0..9u8 {
            rgb_3x3.extend_from_slice(&[i * 27, 255 - i * 19, i * 13 + 7]);
        }
        assert_rgb_round_trip(&rgb_3x3, 3, 3);

        for (w, h) in [(7u32, 13u32), (17u32, 19u32)] {
            let mut rgb = Vec::with_capacity((w * h * 3) as usize);
            let mut rgba = Vec::with_capacity((w * h * 4) as usize);
            let mut st = 0x9e37_79b9_7f4a_7c15_u64 ^ u64::from(w * 31 + h);
            for y in 0..h {
                for x in 0..w {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let r = ((x * 11 + y * 7) as u8).wrapping_add((st >> 56) as u8 & 0x1f);
                    let g = ((x * 5 + y * 13) as u8).wrapping_add((st >> 48) as u8 & 0x1f);
                    let b = ((x * 9 + y * 3) as u8).wrapping_add((st >> 40) as u8 & 0x1f);
                    let a = ((x * 14 + y * 9) & 0xff) as u8;
                    rgb.extend_from_slice(&[r, g, b]);
                    rgba.extend_from_slice(&[r, g, b, a]);
                }
            }
            assert_rgb_round_trip(&rgb, w, h);
            assert_rgba_round_trip(&rgba, w, h, true);
        }

        // 64x64 smooth RGB gradient: must round-trip bit-exact and compress >= 2x vs raw 64*64*3.
        let raw_64_bytes = 64 * 64 * 3;
        let mut grad = Vec::with_capacity(raw_64_bytes);
        for y in 0..64u32 {
            for x in 0..64u32 {
                grad.push((x * 4) as u8);
                grad.push((y * 4) as u8);
                grad.push(((x + y) * 2) as u8);
            }
        }
        let grad_webp = assert_rgb_round_trip(&grad, 64, 64);
        assert!(
            grad_webp.len() * 2 <= raw_64_bytes,
            "64x64 smooth gradient VP8L ({} B) must be at least 2x smaller than raw ({raw_64_bytes} B)",
            grad_webp.len()
        );

        // 64x64 checkerboard: must round-trip bit-exact and compress >= 2x vs raw 64*64*3.
        let mut checker = Vec::with_capacity(raw_64_bytes);
        for y in 0..64u32 {
            for x in 0..64u32 {
                if ((x / 8) + (y / 8)) % 2 == 0 {
                    checker.extend_from_slice(&[24, 96, 180]);
                } else {
                    checker.extend_from_slice(&[230, 190, 60]);
                }
            }
        }
        let checker_webp = assert_rgb_round_trip(&checker, 64, 64);
        assert!(
            checker_webp.len() * 2 <= raw_64_bytes,
            "64x64 checkerboard VP8L ({} B) must be at least 2x smaller than raw ({raw_64_bytes} B)",
            checker_webp.len()
        );

        // 64x64 mixed photographic noise + sharp step edges + RGBA alpha gradient.
        let mut noisy = Vec::with_capacity(raw_64_bytes);
        let mut rgba_grad = Vec::with_capacity(64 * 64 * 4);
        let mut st = 0xfeed_face_cafe_beef_u64;
        for y in 0..64u32 {
            for x in 0..64u32 {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let edge = if x < 32 && y < 32 {
                    [20u8, 40, 210]
                } else if x >= 32 && y < 32 {
                    [240u8, 220, 30]
                } else {
                    [(x * 3) as u8, (y * 3) as u8, ((x ^ y) * 3) as u8]
                };
                let n = ((st >> 56) as u8) % 17;
                let r = edge[0].wrapping_add(n);
                let g = edge[1].wrapping_add(((st >> 48) as u8) % 17);
                let b = edge[2].wrapping_add(((st >> 40) as u8) % 17);
                let a = ((x * 2 + y * 2) & 0xff) as u8;
                noisy.extend_from_slice(&[r, g, b]);
                rgba_grad.extend_from_slice(&[r, g, b, a]);
            }
        }
        assert_rgb_round_trip(&noisy, 64, 64);
        assert_rgba_round_trip(&rgba_grad, 64, 64, true);

        // Validate all 14 RFC 9649 predictor modes (0..=13) and reject mode 14.
        let l = [100, 120, 140, 255];
        let t = [110, 90, 160, 200];
        let tr = [130, 80, 150, 180];
        let tl = [95, 115, 135, 220];
        for mode in 0..=13u8 {
            assert!(vp8l_predict_pixel(mode, l, t, tr, tl).is_ok());
        }
        assert!(vp8l_predict_pixel(14, l, t, tr, tl).is_err());
    }

    #[test]
    fn pam_p7_parser_validates_dims_depth_and_length() {
        let mut pam_rgb = b"P7\n# comment\nWIDTH 2\nHEIGHT 1\nDEPTH 3\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n".to_vec();
        pam_rgb.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        let (w, h, px) = try_decode_pam_p7(&pam_rgb, 3).expect("valid RGB PAM");
        assert_eq!((w, h), (2, 1));
        assert_eq!(px, vec![1, 2, 3, 4, 5, 6]);
        assert!(try_decode_pam_p7(&pam_rgb, 4).is_none());
        assert!(try_decode_pam_p7(&pam_rgb[..pam_rgb.len() - 1], 3).is_none());

        let mut pam_rgba = b"P7\nWIDTH 1\nHEIGHT 2\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n".to_vec();
        pam_rgba.extend_from_slice(&[10, 20, 30, 255, 40, 50, 60, 128]);
        let (wa, ha, pxa) = try_decode_pam_p7(&pam_rgba, 4).expect("valid RGBA PAM");
        assert_eq!((wa, ha), (1, 2));
        assert_eq!(pxa, vec![10, 20, 30, 255, 40, 50, 60, 128]);
    }

    #[test]
    fn uniform_rgba_vae_conversions_and_auto_png_compactness() {
        // 3-channel CHW [-1, 1] -> RGBA8 with opaque alpha=255.
        let chw3 = vec![
            -1.0_f32, 1.0, // R
            0.0, 0.0, // G
            1.0, -1.0, // B
        ];
        let (rgba_from_3, stats3) = f32_chw_to_rgba_u8(&chw3, 3, 2, 1).unwrap();
        assert_eq!(stats3.elements, 6);
        assert_eq!(rgba_from_3, vec![0, 128, 255, 255, 255, 128, 0, 255]);
        assert!(!rgba8_has_transparency(&rgba_from_3));
        let png_compact = encode_png_rgba_auto(&rgba_from_3, 2, 1).unwrap();
        assert_eq!(png_compact[25], 2); // compact RGB PNG for opaque RGBA8

        // 4-channel CHW [-1, 1] (AlphaVAE) -> RGBA8 preserving exact 0..=255 alpha.
        let chw4 = vec![
            1.0_f32, -1.0, // R
            -1.0, 1.0, // G
            0.0, 0.0, // B
            -1.0, 0.0, // A -> 0, 128
        ];
        let (rgba_from_4, stats4) = f32_chw_to_rgba_u8(&chw4, 4, 2, 1).unwrap();
        assert_eq!(stats4.elements, 8);
        assert_eq!(rgba_from_4, vec![255, 0, 128, 0, 0, 255, 128, 128]);
        assert!(rgba8_has_transparency(&rgba_from_4));
        let png_alpha = encode_png_rgba_auto(&rgba_from_4, 2, 1).unwrap();
        assert_eq!(png_alpha[25], 6); // full 8-bit RGBA PNG

        // Encode RGBA8 -> 4-ch NCHW preserves alpha; -> 3-ch NCHW composites cleanly over white.
        let nchw4 = rgba8_to_nchw_neg1_1(&rgba_from_4, 4, 2, 1).unwrap();
        assert_eq!(nchw4.len(), 8);
        assert!((nchw4[6] - (-1.0)).abs() < 1e-5); // alpha=0 -> -1.0
        assert!((nchw4[7] - (128.0 / 127.5 - 1.0)).abs() < 1e-5);

        let nchw3 = rgba8_to_nchw_neg1_1(&rgba_from_4, 3, 2, 1).unwrap();
        assert_eq!(nchw3.len(), 6);
        // Pixel 0 has alpha=0 -> composited over white -> (255, 255, 255) -> +1.0.
        assert!((nchw3[0] - 1.0).abs() < 1e-5);
        assert!((nchw3[2] - 1.0).abs() < 1e-5);
        assert!((nchw3[4] - 1.0).abs() < 1e-5);

        // PPM encoding from RGBA8 rejects trailing/wrong-length buffers before stripping alpha.
        let mut bad_rgba = rgba_from_3.clone();
        bad_rgba.push(0);
        assert!(encode_image_rgba(&bad_rgba, 2, 1, ImageOutputFormat::Ppm).is_err());
        assert!(encode_image_rgba(&rgba_from_3, 2, 1, ImageOutputFormat::Ppm).is_ok());
    }

    #[test]
    fn decode_rgb_composites_transparent_rgba_over_white_and_keeps_opaque_exact() {
        let rgba: Vec<u8> = vec![
            0, 0, 0, 0, // transparent black cutout -> white
            20, 40, 60, 0, // transparent hidden background -> white
            17, 134, 241, 255, // opaque pixel -> bit-exact
            100, 0, 200, 128, // semi-transparent -> (177, 127, 227)
        ];
        let expected_rgb: Vec<u8> = vec![
            255, 255, 255, //
            255, 255, 255, //
            17, 134, 241, //
            177, 127, 227, //
        ];

        let png_bytes = encode_png_rgba(&rgba, 2, 2).unwrap();
        let (pw, ph, png_rgb) = try_decode_png(&png_bytes, false).unwrap();
        assert_eq!((pw, ph), (2, 2));
        assert_eq!(png_rgb, expected_rgb);
        let (pwa, pha, png_rgba_dec) = try_decode_png(&png_bytes, true).unwrap();
        assert_eq!((pwa, pha), (2, 2));
        assert_eq!(png_rgba_dec, rgba);

        #[cfg(feature = "ffmpeg")]
        {
            let dir = tempfile::tempdir().unwrap();
            let png_path = dir.path().join("cutout.png");
            std::fs::write(&png_path, &png_bytes).unwrap();
            let (w, h, dec_png_rgb) = decode_image_file_rgb(&png_path).unwrap();
            assert_eq!((w, h), (2, 2));
            assert_eq!(dec_png_rgb, expected_rgb);
            let (_, _, dec_png_rgba) = decode_image_file_rgba(&png_path).unwrap();
            assert_eq!(dec_png_rgba, rgba);

            let webp_bytes = encode_webp_rgba(&rgba, 2, 2).unwrap();
            let webp_path = dir.path().join("cutout.webp");
            std::fs::write(&webp_path, &webp_bytes).unwrap();
            let (ww, wh, dec_webp_rgb) = decode_image_file_rgb(&webp_path).unwrap();
            assert_eq!((ww, wh), (2, 2));
            assert_eq!(dec_webp_rgb, expected_rgb);
            let (_, _, dec_webp_rgba) = decode_image_file_rgba(&webp_path).unwrap();
            assert_eq!(dec_webp_rgba, rgba);
        }
    }

    #[test]
    fn cl_1365_decompression_bombs_refused_from_header_without_allocating() {
        // 1. Crafted ~30-byte WebP VP8L claiming 16384x16384 (268.4 MP > 200 MP).
        let mut vp8l_payload = vec![VP8L_SIGNATURE];
        let bits: u32 = 16_383 | (16_383 << 14);
        vp8l_payload.extend_from_slice(&bits.to_le_bytes());
        // Zero-bit prefix codes (no transforms, no color cache, no meta) -> would allocate 1 GiB without check!
        vp8l_payload.extend_from_slice(&[0u8; 8]);
        let mut webp_bomb = Vec::new();
        let riff_size = (4 + 8 + vp8l_payload.len() + (vp8l_payload.len() & 1)) as u32;
        webp_bomb.extend_from_slice(b"RIFF");
        webp_bomb.extend_from_slice(&riff_size.to_le_bytes());
        webp_bomb.extend_from_slice(b"WEBP");
        webp_bomb.extend_from_slice(b"VP8L");
        webp_bomb.extend_from_slice(&(vp8l_payload.len() as u32).to_le_bytes());
        webp_bomb.extend_from_slice(&vp8l_payload);
        if vp8l_payload.len() & 1 == 1 {
            webp_bomb.push(0);
        }

        let probed = probe_bytes(&webp_bomb).expect("WebP bomb header must probe cleanly");
        assert_eq!(probed.format, ImageFormat::WebpVp8l);
        assert_eq!((probed.width, probed.height), (16_384, 16_384));

        let err = decode_webp_lossless_rgba(&webp_bomb).unwrap_err();
        assert!(err.is_image_too_large(), "expected image_too_large, got {err}");

        let dir = tempfile::tempdir().unwrap();
        let webp_path = dir.path().join("bomb.webp");
        std::fs::write(&webp_path, &webp_bomb).unwrap();
        assert_eq!(probe_file(&webp_path), Some(probed));

        // 2. Crafted tiny PNG claiming 23000x23000 (529 MP > 200 MP).
        let mut png_bomb = vec![137, 80, 78, 71, 13, 10, 26, 10];
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&23_000u32.to_be_bytes());
        ihdr.extend_from_slice(&23_000u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 0, 0, 0, 0]); // 8-bit grayscale
        write_png_chunk(&mut png_bomb, b"IHDR", &ihdr);
        write_png_chunk(&mut png_bomb, b"IDAT", &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01]);
        write_png_chunk(&mut png_bomb, b"IEND", &[]);

        let png_probed = probe_bytes(&png_bomb).expect("PNG bomb header must probe cleanly");
        assert_eq!(png_probed.format, ImageFormat::Png);
        assert_eq!((png_probed.width, png_probed.height), (23_000, 23_000));
        assert!(!png_probed.alpha);
        let png_err = decode_png_checked(&png_bomb, false, "bomb.png").unwrap_err();
        assert!(png_err.is_image_too_large(), "expected image_too_large, got {png_err}");

        let png_path = dir.path().join("bomb.png");
        std::fs::write(&png_path, &png_bomb).unwrap();

        // 3. Crafted tiny PPM claiming 20000x20000 (400 MP > 200 MP).
        let ppm_bomb = b"P6\n20000 20000\n255\n\x00\x00\x00";
        let ppm_path = dir.path().join("bomb.ppm");
        std::fs::write(&ppm_path, ppm_bomb).unwrap();
        assert!(try_decode_ppm_p6(ppm_bomb).is_none());

        #[cfg(feature = "ffmpeg")]
        {
            for path in [&webp_path, &png_path, &ppm_path] {
                let err_rgb = decode_image_file_rgb(path).unwrap_err();
                assert!(err_rgb.is_image_too_large(), "{}: {err_rgb}", path.display());
                let err_rgba = decode_image_file_rgba(path).unwrap_err();
                assert!(err_rgba.is_image_too_large(), "{}: {err_rgba}", path.display());
            }
        }

        // 4. 200 MP camera sensor (16320x12240 = 199.7 MP) is allowed by check_pixel_limit.
        assert_eq!(
            check_pixel_limit(16_320, 12_240, "camera_200mp.jpg").unwrap(),
            199_756_800
        );
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn cl_1365_exif_orientation_preserved_on_probe_and_decode() {
        if !crate::mux::ffmpeg_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let raw_path = dir.path().join("raw.jpg");
        // Create 16x8 JPEG: top half red, bottom half blue.
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=16x4:d=1[a];color=c=blue:s=16x4:d=1[b];[a][b]vstack",
                "-frames:v",
                "1",
            ])
            .arg(&raw_path)
            .status()
            .unwrap();
        assert!(status.success());

        // Inject minimal little-endian EXIF APP1 with Orientation = 6 (90 deg CW -> 8x16, left=blue, right=red).
        let raw = std::fs::read(&raw_path).unwrap();
        assert_eq!(&raw[0..2], &[0xff, 0xd8]);
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        tiff.extend_from_slice(&1u16.to_le_bytes());
        tiff.extend_from_slice(&0x0112u16.to_le_bytes()); // Orientation tag
        tiff.extend_from_slice(&3u16.to_le_bytes()); // SHORT
        tiff.extend_from_slice(&1u32.to_le_bytes()); // count = 1
        tiff.extend_from_slice(&6u32.to_le_bytes()); // value = 6
        tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
        let mut app1_payload = b"Exif\0\0".to_vec();
        app1_payload.extend_from_slice(&tiff);
        let mut rot6 = vec![0xff, 0xd8, 0xff, 0xe1];
        rot6.extend_from_slice(&((app1_payload.len() + 2) as u16).to_be_bytes());
        rot6.extend_from_slice(&app1_payload);
        rot6.extend_from_slice(&raw[2..]);

        let rot6_path = dir.path().join("rot6.jpg");
        std::fs::write(&rot6_path, &rot6).unwrap();

        let hdr = probe_file(&rot6_path).expect("probe rot6.jpg");
        assert_eq!(hdr.format, ImageFormat::Jpeg);
        assert_eq!(hdr.orientation, 6);
        assert_eq!((hdr.width, hdr.height), (8, 16));
        assert!(!hdr.alpha);

        let (w, h, rgba) = decode_image_file_rgba(&rot6_path).expect("decode rot6.jpg upright");
        assert_eq!((w, h), (8, 16));
        // After 90 deg CW rotation, left side (x=1) is blue and right side (x=6) is red.
        let left_idx = (8 * w as usize + 1) * 4;
        let right_idx = (8 * w as usize + 6) * 4;
        assert!(rgba[left_idx + 2] > 180 && rgba[left_idx] < 80, "expected blue on left, got {:?}", &rgba[left_idx..left_idx + 4]);
        assert!(rgba[right_idx] > 180 && rgba[right_idx + 2] < 80, "expected red on right, got {:?}", &rgba[right_idx..right_idx + 4]);
    }

    #[test]
    fn split_and_merge_rgba8_roundtrip_and_validation() {
        let opaque = vec![10u8, 20, 30, 255, 40, 50, 60, 255];
        let (rgb, alpha, has_alpha) = split_rgba8_to_rgb_and_alpha(&opaque).unwrap();
        assert_eq!(rgb, vec![10, 20, 30, 40, 50, 60]);
        assert_eq!(alpha, vec![255, 255]);
        assert!(!has_alpha);
        assert_eq!(merge_rgb8_and_alpha_to_rgba8(&rgb, None).unwrap(), opaque);

        let trans = vec![10u8, 20, 30, 128, 40, 50, 60, 0];
        let (rgb2, alpha2, has_alpha2) = split_rgba8_to_rgb_and_alpha(&trans).unwrap();
        assert_eq!(rgb2, vec![10, 20, 30, 40, 50, 60]);
        assert_eq!(alpha2, vec![128, 0]);
        assert!(has_alpha2);
        assert_eq!(
            merge_rgb8_and_alpha_to_rgba8(&rgb2, Some(&alpha2)).unwrap(),
            trans
        );

        assert!(split_rgba8_to_rgb_and_alpha(&[1, 2, 3]).is_err());
        assert!(merge_rgb8_and_alpha_to_rgba8(&[1, 2], None).is_err());
        assert!(merge_rgb8_and_alpha_to_rgba8(&[1, 2, 3, 4, 5, 6], Some(&[255])).is_err());
    }

    #[test]
    fn planar_bf16_roundtrip_white_composite_and_nonfinite_rejection() {
        // Half-transparent edges (a = 0, 1, 127, 128, 254, 255) match rgba8_to_nchw_neg1_1 + RNE BF16 bit-for-bit.
        let rgba = [
            17u8, 134, 241, 0,
            17, 134, 241, 1,
            100, 0, 200, 127,
            100, 0, 200, 128,
            10, 200, 50, 254,
            10, 200, 50, 255,
        ];
        for dst_ch in [3usize, 4usize] {
            let direct = rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(&rgba, 4, dst_ch, 6, 1).unwrap();
            let expected: Vec<u8> = rgba8_to_nchw_neg1_1(&rgba, dst_ch, 6, 1)
                .unwrap()
                .into_iter()
                .flat_map(|v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            assert_eq!(direct, expected, "dst_ch={dst_ch} must match FP32 -> BF16 bit-for-bit");
        }
        // 3->4 promotes alpha plane to +1.0 (decoded A = 255), 3->3 decodes with A = 255.
        let rgb = [10u8, 20, 30, 240, 128, 0];
        let bf16_3to4 = rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(&rgb, 3, 4, 2, 1).unwrap();
        let dec_4 = planar_bf16_neg1_pos1_to_rgba8(&bf16_3to4, 4, 2, 1).unwrap();
        assert_eq!([dec_4[3], dec_4[7]], [255, 255]);
        let bf16_3to3 = rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(&rgb, 3, 3, 2, 1).unwrap();
        let dec_3 = planar_bf16_neg1_pos1_to_rgba8(&bf16_3to3, 3, 2, 1).unwrap();
        assert_eq!(dec_3, dec_4);

        // 4-ch decode preserves exact alpha channel across all half-transparent edges.
        let bf16_4 = rgb_or_rgba_bytes_to_planar_bf16_neg1_pos1(&rgba, 4, 4, 6, 1).unwrap();
        let dec_4a = planar_bf16_neg1_pos1_to_rgba8(&bf16_4, 4, 6, 1).unwrap();
        assert_eq!(
            [dec_4a[3], dec_4a[7], dec_4a[11], dec_4a[15], dec_4a[19], dec_4a[23]],
            [0, 1, 127, 128, 254, 255]
        );

        // Shared LUT matches direct formula for all 65,536 BF16 bit patterns.
        let lut = bf16_neg1_1_to_u8_lut();
        for bits in 0..=u16::MAX {
            let v = f32::from_bits(u32::from(bits) << 16);
            let exp = ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8;
            assert_eq!(lut[bits as usize], exp);
            if v.is_finite() {
                let alt = ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8;
                assert_eq!(lut[bits as usize], alt);
            }
        }

        // FP16 takes the byte that its value in F32 takes.
        let finite: Vec<u16> = (0..=u16::MAX).filter(|bits| bits & 0x7c00 != 0x7c00).chain([0; 2]).collect();
        let raw: Vec<u8> = finite.iter().flat_map(|bits| bits.to_le_bytes()).collect();
        let floats: Vec<f32> = finite.iter().map(|&bits| crate::tiling::f16_bits_to_f32(bits)).collect();
        let width = (finite.len() / 3) as u32;
        assert_eq!(planar_f16_neg1_pos1_to_rgba8(&raw[..width as usize * 6], 3, width, 1).unwrap(), f32_chw_to_rgba_u8(&floats[..width as usize * 3], 3, width, 1).unwrap().0);
        for bad_bits in [0x7e00u16, 0x7c00, 0xfc00] {
            assert!(planar_f16_neg1_pos1_to_rgba8(&[[0; 2], bad_bits.to_le_bytes(), [0; 2]].concat(), 3, 1, 1).is_err());
        }

        // Rejects NaN, +Inf, and -Inf on both RGB and A planes.
        for bad_bits in [0x7fc0u16, 0x7f80u16, 0xff80u16] {
            for plane in 0..4usize {
                let mut bad = bf16_4.clone();
                let off = plane * 6 * 2 + 2;
                bad[off..off + 2].copy_from_slice(&bad_bits.to_le_bytes());
                assert!(
                    planar_bf16_neg1_pos1_to_rgba8(&bad, 4, 6, 1).is_err(),
                    "non-finite bits {bad_bits:#06x} on plane {plane} must be rejected"
                );
            }
        }
    }
}
