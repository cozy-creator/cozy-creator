//! Optional native command-line recognizer. Use single-line mode only on isolated lines.
use std::ffi::OsString;
use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::Duration;

use clap::ValueEnum;
use sha2::{Digest, Sha256};
use strassen_media::{RgbImage, encode_png_rgb};

use super::{MAX_OCR_CHARS, MAX_OCR_WORDS, OcrItemResult, score_ocr_targets};
use crate::metrics::video::bounded_text_output;
use crate::{EvalError, Result};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Layout {
    /// Search for text throughout a scene (PSM 11).
    Sparse,
    /// One isolated line of text, with no detection of other regions (PSM 7).
    SingleLine,
}

pub struct Tesseract {
    language: String,
    tessdata: PathBuf,
    psm: &'static str,
    fingerprint: String,
}

fn run(args: &[OsString]) -> Result<String> {
    // Bound each independent CLI invocation, including metadata queries.
    bounded_text_output("tesseract", args, Duration::from_secs(30))
}

impl Tesseract {
    pub fn load(language: String, layout: Layout) -> Result<Self> {
        if language.is_empty()
            || language.len() > 64
            || !language
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_')
        {
            return Err(EvalError::Config(
                "specify one installed Tesseract language (for example eng or chi_sim)".into(),
            ));
        }
        let psm = match layout {
            Layout::Sparse => "11",
            Layout::SingleLine => "7",
        };
        let version = run(&["--version".into()])?;
        let release = version
            .lines()
            .next()
            .and_then(|s| s.strip_prefix("tesseract "))
            .filter(|s| s.starts_with("5."))
            .ok_or_else(|| EvalError::Config("expected Tesseract 5 on PATH".into()))?;
        // Tesseract 5 prints the resolved data directory in the first line.
        // Bind that exact directory to each call, and stamp the actual language asset.
        let langs = run(&["--list-langs".into()])?;
        let mut lines = langs.lines();
        let tessdata = lines
            .next()
            .and_then(|s| s.strip_prefix("List of available languages in \""))
            .and_then(|s| s.rsplit_once("\" ("))
            .map(|(path, _)| PathBuf::from(path))
            .ok_or_else(|| {
                EvalError::Config(
                    "could not resolve Tesseract data directory from --list-langs".into(),
                )
            })?
            .canonicalize()?;
        if !lines.any(|s| s.trim() == language) {
            return Err(EvalError::Config(format!(
                "Tesseract language {language} is not installed"
            )));
        }
        let mut data = File::open(tessdata.join(format!("{language}.traineddata")))?;
        let expected = data.metadata()?.len();
        if !(1..=128 * 1024 * 1024).contains(&expected) {
            return Err(EvalError::Config(
                "invalid Tesseract language asset size".into(),
            ));
        }
        let mut buf = [0u8; 64 * 1024];
        let mut hash = Sha256::new();
        let mut seen = 0;
        while seen < expected {
            let n = data.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
            seen += n as u64;
        }
        if seen != expected || data.read(&mut [0u8; 1])? != 0 {
            return Err(EvalError::Config(
                "Tesseract language asset changed during preflight".into(),
            ));
        }
        let fingerprint = format!(
            "tesseract/{release} lang={language} psm={psm} oem=1 rgb8@1 traineddata={} build={}",
            hex::encode(hash.finalize()),
            hex::encode(Sha256::digest(version.as_bytes()))
        );
        Ok(Self {
            language,
            tessdata,
            psm,
            fingerprint,
        })
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub fn grade(&self, image: &RgbImage, expected: &[String]) -> Result<OcrItemResult> {
        if self.psm == "7" && expected.iter().any(|s| s.contains(['\n', '\r'])) {
            return Err(EvalError::Config(
                "single-line OCR cannot measure multiline targets, use --ocr-layout sparse".into(),
            ));
        }
        // Use the same decoded raster that every other metric saw. Do not let
        // Tesseract reinterpret the original container or follow a list of files.
        image.validate()?;
        if image.width.max(image.height) > 16_384 || image.width * image.height > 32 * 1024 * 1024 {
            return Err(EvalError::Metric("image exceeds the OCR size limit".into()));
        }
        let mut scratch = tempfile::Builder::new().suffix(".png").tempfile()?;
        scratch.write_all(&encode_png_rgb(
            &image.data,
            image.width as u32,
            image.height as u32,
        )?)?;
        let path = scratch.into_temp_path();
        let text = run(&[
            path.as_os_str().to_owned(),
            "stdout".into(),
            "--tessdata-dir".into(),
            self.tessdata.clone().into_os_string(),
            "-l".into(),
            self.language.clone().into(),
            "--oem".into(),
            "1".into(),
            "--psm".into(),
            self.psm.into(),
        ])?;
        if text.chars().count() > MAX_OCR_CHARS || text.split_whitespace().count() > MAX_OCR_WORDS {
            return Err(EvalError::Metric(
                "Tesseract transcript exceeds OCR scoring limits".into(),
            ));
        }
        Ok(score_ocr_targets(expected, text.trim()))
    }
}
