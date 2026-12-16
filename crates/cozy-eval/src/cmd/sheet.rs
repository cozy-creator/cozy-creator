use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;
use cozy_eval::Result;
use cozy_eval::report::load_json_report;
use cozy_eval::runner::validate_target_label;
use cozy_eval::sheet::{ContactSheetConfig, generate_all_contact_sheets};

use super::{SuiteArgs, discover_models, parse_csv_list};

#[derive(Debug, Args)]
pub(crate) struct SheetArgs {
    #[command(flatten)]
    suite: SuiteArgs,
    /// Directory containing `<model>/<track>/<item_id>.png` results.
    #[arg(long, default_value = "eval_results")]
    results_dir: PathBuf,
    /// Optional path to `scores.json` for metric badge overlays.
    #[arg(long)]
    scores: Option<PathBuf>,
    /// Output directory for generated PNG contact sheets.
    #[arg(long, default_value = "eval_reports/contact_sheets")]
    out_dir: PathBuf,
    /// Optional comma-separated models to render.
    #[arg(long)]
    models: Option<String>,
}

impl SheetArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        let (suite, ds_dir) = self.suite.load()?;
        let eval_rows = match self.scores {
            Some(ref p) if p.is_file() => {
                let loaded = load_json_report(p)?.items;
                for r in &loaded {
                    validate_target_label(&r.model)?;
                    validate_target_label(&r.item_id)?;
                }
                loaded
            }
            _ => Vec::new(),
        };
        let selected_models = match self.models {
            Some(csv) => parse_csv_list(&csv),
            None => {
                let from_scores: BTreeSet<String> =
                    eval_rows.iter().map(|r| r.model.clone()).collect();
                if !from_scores.is_empty() {
                    from_scores.into_iter().collect()
                } else {
                    discover_models(&self.results_dir)
                }
            }
        };
        for model in &selected_models {
            validate_target_label(model)?;
        }
        let written = generate_all_contact_sheets(
            &suite.items,
            &selected_models,
            &ds_dir,
            &self.results_dir,
            &eval_rows,
            &self.out_dir,
            &ContactSheetConfig::default(),
        )?;
        println!(
            "Generated {} contact sheet PNG(s) in {}",
            written.len(),
            self.out_dir.display()
        );
        Ok(ExitCode::SUCCESS)
    }
}
