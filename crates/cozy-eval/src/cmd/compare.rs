use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;
use cozy_eval::Result;
use cozy_eval::report::{load_json_report, render_comparison_markdown};
use cozy_eval::validity::{ComparisonConfig, Verdict, compare_reports};

use super::ReportOutArgs;

#[derive(Debug, Args)]
pub(crate) struct CompareArgs {
    /// Path to baseline `scores.json`.
    #[arg(long)]
    baseline: PathBuf,
    /// Path to candidate `scores.json`.
    #[arg(long)]
    candidate: PathBuf,
    #[command(flatten)]
    out: ReportOutArgs,
    /// Maximum tolerated VIEScore O drop before failing.
    #[arg(long, default_value_t = 0.5)]
    max_drop: f64,
    /// Allow comparing reports with mismatched suite or lane (emits warning instead of error).
    #[arg(long)]
    allow_protocol_mismatch: bool,
    /// Exit with non-zero code whenever the comparison verdict is not `PASS` (`FAIL`, `INDETERMINATE`, or `DEGENERATE`).
    #[arg(long)]
    fail_on_regression: bool,
}

impl CompareArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        let base = load_json_report(&self.baseline)?;
        let cand = load_json_report(&self.candidate)?;
        let cfg = ComparisonConfig {
            max_vlm_overall_drop: self.max_drop,
            strict_protocol_match: !self.allow_protocol_mismatch,
            ..ComparisonConfig::default()
        };
        let cmp = compare_reports(&base, &cand, &cfg)?;
        let md = render_comparison_markdown(&cmp);
        self.out.write(&md, &cmp)?;
        print!("{md}");
        if self.fail_on_regression && cmp.verdict != Verdict::Pass {
            Ok(ExitCode::FAILURE)
        } else {
            Ok(ExitCode::SUCCESS)
        }
    }
}
