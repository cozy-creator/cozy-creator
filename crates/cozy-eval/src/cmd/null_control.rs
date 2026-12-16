use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;
use cozy_eval::Result;
use cozy_eval::manifest::ChangeKind;
use cozy_eval::report::{load_json_report, render_null_control_markdown};
use cozy_eval::validity::measure_null_control;

use super::ReportOutArgs;

#[derive(Debug, Args)]
pub(crate) struct NullControlArgs {
    /// Path to Arm A `scores.json` (seed A).
    #[arg(long)]
    arm_a: PathBuf,
    /// Path to Arm B `scores.json` (seed B).
    #[arg(long)]
    arm_b: PathBuf,
    /// Maximum tolerated VIEScore O seed-only delta before disregarding `vlm_overall`.
    #[arg(long, default_value_t = 0.5)]
    max_vlm_noise: f64,
    /// Maximum tolerated FaceID seed-only delta before disregarding `face_id`.
    #[arg(long, default_value_t = 0.05)]
    max_face_noise: f64,
    #[command(flatten)]
    out: ReportOutArgs,
}

impl NullControlArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        let rep_a = load_json_report(&self.arm_a)?;
        let rep_b = load_json_report(&self.arm_b)?;
        if rep_a.protocol.suite_name != rep_b.protocol.suite_name {
            eprintln!(
                "warning: null-control arm suites differ (`{}` vs `{}`)",
                rep_a.protocol.suite_name, rep_b.protocol.suite_name
            );
        }
        let mut proto = rep_a.protocol.clone();
        proto.changes = vec![ChangeKind::SeedOnly];
        let nc = measure_null_control(
            &rep_a.items,
            &rep_b.items,
            &proto,
            self.max_vlm_noise,
            self.max_face_noise,
        )?;
        let md = render_null_control_markdown(&nc, self.max_vlm_noise, self.max_face_noise);
        self.out.write(&md, &nc)?;
        print!("{md}");
        Ok(ExitCode::SUCCESS)
    }
}
