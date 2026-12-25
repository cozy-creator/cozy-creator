use std::process::ExitCode;

use clap::Args;
use cozy_eval::manifest::{ModelModality, default_model_catalog};
use cozy_eval::{EvalError, Result};

#[derive(Debug, Args)]
pub(crate) struct ListModelsArgs {
    /// Include non-primary entrypoint variants (`-turbo`, `-base`).
    #[arg(long)]
    all: bool,
    /// Optional modality filter (`image`, `video`, or `text`).
    #[arg(long)]
    modality: Option<String>,
    /// Emit machine-readable JSON.
    #[arg(long)]
    json: bool,
}

impl ListModelsArgs {
    pub(crate) fn run(self) -> Result<ExitCode> {
        let modality_filter = match self.modality.as_deref().map(str::trim) {
            None | Some("") => None,
            Some(m) if m.eq_ignore_ascii_case("image") => Some(ModelModality::Image),
            Some(m) if m.eq_ignore_ascii_case("video") => Some(ModelModality::Video),
            Some(m) if m.eq_ignore_ascii_case("text") => Some(ModelModality::Text),
            Some(other) => {
                return Err(EvalError::Config(format!(
                    "unknown --modality `{other}` (expected: image, video, text)"
                )));
            }
        };
        let catalog: Vec<_> = default_model_catalog()
            .into_iter()
            .filter(|m| self.all || m.primary)
            .filter(|m| modality_filter.is_none_or(|f| m.modality == f))
            .collect();
        if self.json {
            println!("{}", serde_json::to_string_pretty(&catalog)?);
        } else {
            println!(
                "{:<20} {:<8} {:<30} {:<12} Notes",
                "Model", "Modality", "Target", "PromptField"
            );
            println!("{}", "-".repeat(102));
            for m in &catalog {
                let pf = if m.prompt_field.is_empty() {
                    "—"
                } else {
                    m.prompt_field.as_str()
                };
                println!(
                    "{:<20} {:<8} {:<30} {:<12} {}",
                    m.name, m.modality, m.target, pf, m.notes
                );
            }
        }
        Ok(ExitCode::SUCCESS)
    }
}
