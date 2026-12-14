use std::process::ExitCode;

use api::{
    calcifer::inspect::{Inspect, Inspection},
    error::Error,
};

use crate::{Context, calcifer_client::path, output};

#[derive(clap::Args, Debug)]
#[command(after_help = "Examples
  cozy inspect shot_1.3 --frames 12
  cozy inspect shot_1 --at 3s,7s,12s --audio
  cozy inspect film.2 --frame 190 --motion --json

Samples follow request order. The sheet shows distinct frames in time order, read left to right.
Uses local media only. Pin NAME.N for reproducible review. No model runs or uploads.")]
pub(crate) struct Args {
    /// NAME.N or NAME for the approved take, otherwise the newest completed take.
    take: String,
    /// Spread 1 to 32 frames across the take. Without any options, sample up to six.
    #[arg(long, conflicts_with_all = ["at", "frame"])]
    frames: Option<usize>,
    /// Comma-separated source times in seconds (up to 32). Uses the frame visible at each time.
    #[arg(long, conflicts_with = "frame")]
    at: Option<String>,
    /// Single zero-based frame index.
    #[arg(long)]
    frame: Option<usize>,
    /// Measure the first audio stream and draw a waveform.
    #[arg(long)]
    audio: bool,
    /// Estimate image change and likely cuts from adjacent frames.
    #[arg(long)]
    motion: bool,
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    let project = crate::project::identity(ctx).await?;
    let route = path(&["v1", "projects", &project.id, "inspect"]);
    let Args {
        take,
        frames,
        at,
        frame,
        audio,
        motion,
    } = args;
    let request = Inspect {
        take,
        frames,
        at,
        frame,
        audio,
        motion,
    };
    let report: Inspection = ctx.calcifer().await?.get_query(&route, &request).await?;
    if ctx.json {
        output::json(&report);
    } else {
        let mut title = report.take.clone();
        if let Some(seconds) = report.duration_s {
            title.push_str(&format!(" · {seconds:.3} s"));
        }
        if let Some(n) = report.frames {
            title.push_str(&format!(" · {n} frames"));
        }
        output::say(ctx, &title);
        if let Some(sheet) = report.sheet {
            output::say(ctx, &format!("Sheet  {}", sheet.display()));
            for s in report.samples {
                output::say(
                    ctx,
                    &format!(
                        "  cell {:>2}  frame {:>6}  {:.6} s",
                        s.cell, s.frame, s.time_s
                    ),
                );
            }
        }
        if let Some(a) = report.audio {
            if a.present {
                let level =
                    |n: Option<f64>| n.map_or_else(|| "unknown".into(), |v| format!("{v:.1}"));
                output::say(
                    ctx,
                    &format!(
                        "Audio  {} LUFS · peak {} dBFS · {} s silence",
                        level(a.integrated_lufs),
                        level(a.peak_dbfs),
                        level(a.silence_s)
                    ),
                );
                if let Some(wave) = a.waveform {
                    output::say(ctx, &format!("Waveform  {}", wave.display()));
                }
            } else {
                output::say(ctx, "No audio stream");
            }
        }
        if let Some(m) = report.motion {
            output::say(
                ctx,
                &format!(
                    "Motion  largest change {:.3} at frame {} ({:.6} s)",
                    m.peak_change, m.peak_frame, m.peak_time_s
                ),
            );
            if !m.possible_cuts_s.is_empty() {
                output::say(ctx, &format!("Possible cuts (s)  {:?}", m.possible_cuts_s));
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}
