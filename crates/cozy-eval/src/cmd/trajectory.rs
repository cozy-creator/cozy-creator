use std::path::Path;
use std::process::ExitCode;

use clap::Args;
use cozy_eval::report::{load_json_report, render_trajectory_markdown};
use cozy_eval::validity::{CheckpointPoint, EvalSeries, analyze_trajectory};
use cozy_eval::{EvalError, Result};

use super::ReportOutArgs;

#[derive(Debug, Args)]
pub(crate) struct TrajectoryArgs {
    /// Name of the training/fine-tune series.
    #[arg(long, default_value = "checkpoint-sweep")]
    name: String,
    /// Repeatable `<label>:<step>:<scores.json>` entries (e.g. `base:0:base.json`, `step_500:500:s500.json`).
    #[arg(long = "checkpoint", required = true)]
    checkpoints: Vec<String>,
    /// Optional model key inside each `scores.json` (defaults to the first model in each file).
    #[arg(long)]
    model: Option<String>,
    #[command(flatten)]
    out: ReportOutArgs,
}

impl TrajectoryArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        let mut points = Vec::new();
        for spec in self.checkpoints {
            let mut parts = spec.splitn(3, ':');
            let label = parts
                .next()
                .ok_or_else(|| EvalError::Config(format!("invalid --checkpoint `{spec}`")))?;
            let step_str = parts
                .next()
                .ok_or_else(|| EvalError::Config(format!("invalid --checkpoint `{spec}`")))?;
            let path_str = parts
                .next()
                .ok_or_else(|| EvalError::Config(format!("invalid --checkpoint `{spec}`")))?;
            let step: u64 = step_str
                .parse()
                .map_err(|_| EvalError::Config(format!("invalid step `{step_str}` in `{spec}`")))?;
            let report = load_json_report(Path::new(path_str))?;
            let agg = match &self.model {
                Some(m) => report.aggregates.get(m).ok_or_else(|| {
                    EvalError::Config(format!("model `{m}` not found in `{path_str}`"))
                })?,
                None => report.aggregates.values().next().ok_or_else(|| {
                    EvalError::Config(format!("report `{path_str}` has no model aggregates"))
                })?,
            };
            points.push(CheckpointPoint::from_aggregate(label, step, agg));
        }

        let series = EvalSeries {
            series_name: self.name,
            checkpoints: points,
        };
        let traj = analyze_trajectory(&series);
        let md = render_trajectory_markdown(&traj);
        self.out.write(&md, &traj)?;
        print!("{md}");
        Ok(ExitCode::SUCCESS)
    }
}
