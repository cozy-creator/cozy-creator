//! Local review of one published take. Zero-based frames, seconds relative to the first picture.
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inspect {
    pub take: String,
    pub frames: Option<usize>,
    pub at: Option<String>,
    pub frame: Option<usize>,
    #[serde(default)]
    pub audio: bool,
    #[serde(default)]
    pub motion: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Sample {
    /// The requested time. Absent for frame-index and evenly-spaced samples.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_s: Option<f64>,
    pub frame: usize,
    pub time_s: f64,
    /// Row-major index in the contact sheet. Repeated requests can share a cell.
    pub cell: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Audio {
    pub present: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channels: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_dbfs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integrated_lufs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub silence_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub waveform: Option<PathBuf>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Motion {
    pub mean_change: f64,
    pub peak_frame: usize,
    pub peak_time_s: f64,
    pub peak_change: f64,
    pub possible_cuts_s: Vec<f64>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Inspection {
    pub take: String,
    pub take_id: String,
    pub sha256: String,
    pub rev: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frames: Option<usize>,
    pub samples: Vec<Sample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheet: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub columns: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub motion: Option<Motion>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<Audio>,
}
