use std::{
    io::{self, Write as _},
    process::ExitCode,
};

use api::{
    calcifer::inspect::{Inspect, Inspection},
    error::{Error, Kind},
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
    match print(ctx.json, &report, &mut anstream::stdout().lock()) {
        // The usual JSON refusal uses stdout, which has just failed.
        Err(error) if ctx.json && error.code == "stdout_write" => Ok(output::refuse(false, &error)),
        other => other,
    }
}

fn print(json: bool, report: &Inspection, out: &mut impl io::Write) -> Result<ExitCode, Error> {
    let rendered = if json {
        output::format_json(report)
    } else {
        toon_format::encode_default(report).map_err(|_| {
            Error::new(
                Kind::Internal,
                "output_encoding",
                "could not format the command's response",
            )
            .next("cozy --help")
        })?
    };
    output::stdout_result(writeln!(out, "{rendered}").and_then(|()| out.flush())).map_err(
        |error| {
            Error::internal(
                "stdout_write",
                format!("Could not write the inspection: {error}"),
            )
        },
    )?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_handles_closed_pipe_and_reports_other_stdout_errors() {
        let report = Inspection {
            take: "shot.1".into(),
            take_id: "take-1".into(),
            sha256: "sha256:abc".into(),
            rev: "rev-1".into(),
            duration_s: Some(2.0),
            frames: Some(12),
            samples: vec![],
            sheet: None,
            columns: None,
            motion: None,
            audio: None,
        };
        for json in [false, true] {
            let (reader, mut writer) = io::pipe().unwrap();
            drop(reader);
            assert_eq!(
                print(json, &report, &mut writer).unwrap(),
                ExitCode::SUCCESS
            );
            // A buffered writer sees the closed reader only on flush.
            let mut buffered = io::BufWriter::with_capacity(65536, writer);
            assert_eq!(
                print(json, &report, &mut buffered).unwrap(),
                ExitCode::SUCCESS
            );
            let mut full_device = &mut [][..];
            assert_eq!(
                print(json, &report, &mut full_device).unwrap_err().code,
                "stdout_write"
            );
        }
    }
}
