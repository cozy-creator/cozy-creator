//! Catalog table assembly combining one Hub page with local machine inventory.
use api::calcifer::{
    HeldModel, MachineModels,
    hub::{FoundModel, ModelSearch},
};

use super::catalog::Searching;
use crate::{Context, output};

pub(super) struct Catalog {
    query: Searching,
    page: ModelSearch,
    local: Option<Vec<HeldModel>>,
}

impl Catalog {
    pub(super) fn new(query: Searching, page: ModelSearch, local: Option<Vec<HeldModel>>) -> Self {
        Self { query, page, local }
    }

    pub(super) fn title(&self) -> String {
        let known = self.local_models(&self.local_records(false).unwrap_or_default());
        let local = known.len();
        let unknown = self
            .local_models(&self.local_records(true).unwrap_or_default())
            .iter()
            .filter(|row| !known.iter().any(|held| same_model(&held.model, &row.model)))
            .count();
        let local_count = if self.local.is_some() { local.to_string() } else { "unknown".into() };
        let first = if self.page.models.is_empty() { 0 } else { self.query.offset as usize + 1 };
        let last = if self.page.models.is_empty() { 0 } else { self.query.offset as usize + self.page.models.len() };
        format!("{} · Local {local_count} (+{unknown} unclassified) · Hub {first}–{last} of {}", self.label(), self.page.total)
    }

    fn label(&self) -> &str {
        if self.query.role == "lora" { "LoRAs" } else { "models" }
    }

    fn local_records(&self, unknown: bool) -> Option<Vec<HeldModel>> {
        let words: Vec<String> = self.query.q.split_whitespace().map(str::to_owned).collect();
        self.local.as_ref().map(|rows| {
            rows.iter()
                .filter(|row| {
                    let role = if unknown {
                        !matches!(row.role.as_str(), "model" | "lora")
                    } else {
                        row.role == self.query.role
                    };
                    role && output::names(&row.model, &words)
                })
                .cloned()
                .collect()
        })
    }

    fn local_models(&self, records: &[HeldModel]) -> Vec<FoundModel> {
        let mut models = std::collections::BTreeMap::new();
        for held in records {
            let key = api::model_ref::ModelId::parse(&held.model).map_or_else(|_| held.model.clone(), |model_id| model_id.to_string());
            models.entry(key).or_insert_with(|| {
                self.page
                    .models
                    .iter()
                    .find(|row| same_model(&row.model, &held.model))
                    .cloned()
                    .unwrap_or_else(|| FoundModel {
                        model: held.model.clone(),
                        role: Some(held.role.clone()),
                        release: Some(held.release.clone()),
                        lanes: vec![held.lane.clone()],
                        ..Default::default()
                    })
            });
        }
        models.into_values().collect()
    }

    fn sections(&self) -> Vec<(String, Vec<FoundModel>)> {
        let local = self.local_models(&self.local_records(false).unwrap_or_default());
        let unknown: Vec<_> = self
            .local_models(&self.local_records(true).unwrap_or_default())
            .into_iter()
            .filter(|row| !local.iter().any(|known| same_model(&known.model, &row.model)))
            .collect();
        let hub: Vec<_> = self
            .page
            .models
            .iter()
            .filter(|row| !local.iter().chain(&unknown).any(|held| same_model(&held.model, &row.model)))
            .cloned()
            .collect();
        let label = if self.local.is_some() { format!("LOCAL ({})", local.len()) } else { "LOCAL (unknown)".into() };
        let mut sections = vec![(label, local)];
        if !unknown.is_empty() {
            sections.push((format!("UNCLASSIFIED ({})", unknown.len()), unknown));
        }
        sections.push((format!("HUB PAGE ({})", hub.len()), hub));
        sections
    }

    fn fields(&self, row: &FoundModel) -> Vec<String> {
        let (local, bytes) = local_state(self.local.as_deref(), &row.model);
        // An unreleased model reads only to its owner, its org and admins (xs-173).
        let model = if row.private { format!("{} (private)", row.model) } else { row.model.clone() };
        let mut cols = vec![
            model,
            row.family.clone().unwrap_or_else(|| "—".into()),
            bytes.map_or_else(|| "—".into(), output::bytes),
            local.into(),
        ];
        if self.query.include_expert {
            cols.push(format_expert_cell(row.expert.as_ref()));
        }
        cols
    }

    pub(super) fn tables(&self) -> Vec<(String, Vec<Vec<String>>)> {
        self.sections()
            .into_iter()
            .map(|(title, rows)| (title, rows.iter().map(|row| self.fields(row)).collect()))
            .collect()
    }

    pub(super) fn document(&self) -> serde_json::Value {
        let mut document = serde_json::to_value(&self.page).expect("a catalog page serializes");
        document["local_models"] = serde_json::to_value(self.local_records(false)).expect("local inventory serializes");
        document["unclassified_local"] = serde_json::to_value(self.local_records(true)).expect("local inventory serializes");
        document
    }
}

fn format_expert_cell(expert: Option<&api::calcifer::hub::ModelExpert>) -> String {
    let Some(expert) = expert else {
        return "—".into();
    };
    let mut parts = Vec::new();
    if let Some(summary) = expert.summary.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        parts.push(summary.to_owned());
    }
    let mut meta = Vec::new();
    if !expert.capabilities.is_empty() {
        meta.push(expert.capabilities.join(", "));
    }
    if !expert.styles.is_empty() {
        meta.push(expert.styles.join(", "));
    }
    if !meta.is_empty() {
        parts.push(format!("[{}]", meta.join(" · ")));
    }
    if parts.is_empty() {
        "—".into()
    } else {
        parts.join(" ")
    }
}

fn local_state(models: Option<&[HeldModel]>, model: &str) -> (&'static str, Option<u64>) {
    let Some(models) = models else { return ("unknown", None) };
    let mut bytes = None;
    let (mut complete, mut partial, mut unknown) = (false, false, false);
    for held in models.iter().filter(|held| same_model(&held.model, model)) {
        bytes = Some(bytes.map_or(held.bytes, |size: u64| size.max(held.bytes)));
        match held.complete {
            Some(true) => complete = true,
            Some(false) => partial = true,
            None => unknown = true,
        }
    }
    let state = if complete { "yes" } else if unknown { "cached" } else if partial { "partial" } else { "no" };
    (state, bytes)
}

fn same_model(left: &str, right: &str) -> bool {
    left == right || api::model_ref::ModelId::parse(left).ok().zip(api::model_ref::ModelId::parse(right).ok()).is_some_and(|(left, right)| left == right)
}

pub(super) async fn local_inventory(ctx: &Context) -> Option<Vec<HeldModel>> {
    let inventory: MachineModels = ctx.calcifer().await.ok()?.get("/v1/machines/local/models").await.ok()?;
    (!inventory.silent).then_some(inventory.models)
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::calcifer::hub::FoundModel;

    // Owner decision (2026-12-09): interactive TUI browsing was retired from `cozy model ls` and
    // `cozy lora ls` in favor of clean non-interactive scrollback text (`cozy top` is the single
    // live TUI). The former TUI-only tests (`preview_is_concise_and_install_requires_destination_choice`,
    // `terminal_navigation_and_explicit_install_use_fixtures_only`,
    // `local_catalog_uses_authoritative_roles_and_lists_local_aliases`, and
    // `refresh_preserves_selected_model_when_rows_are_inserted`) and key-action assertions were
    // retired with those interactive screens; static catalog deduplication, inventory, and JSON
    // document invariants are preserved below.

    fn catalog() -> Catalog {
        Catalog::new(
            Searching {
                hub: "https://example.test".into(),
                q: String::new(),
                family: Some("sdxl".into()),
                tag: "art".into(),
                no_tag: "nsfw".into(),
                role: "model".into(),
                limit: 2,
                offset: 2,
                include_expert: false,
            },
            ModelSearch {
                models: vec![
                    FoundModel { model: "author/one".into(), ..Default::default() },
                    FoundModel { model: "author/two".into(), ..Default::default() },
                ],
                total: 5,
                older: 1,
                kept: false,
            },
            Some(vec![HeldModel {
                model: "author/two".into(),
                role: "model".into(),
                complete: Some(true),
                bytes: 1024,
                ..Default::default()
            }]),
        )
    }

    #[test]
    fn tables_deduplicate_local_and_hub_rows_and_show_local_sizes() {
        let catalog = catalog();
        let tables = catalog.tables();
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[0].0, "LOCAL (1)");
        assert_eq!(tables[0].1.len(), 1);
        assert_eq!(tables[0].1[0][0], "author/two");
        assert_eq!(tables[0].1[0][2], output::bytes(1024));
        assert_eq!(tables[0].1[0][3], "yes");
        assert_eq!(tables[1].0, "HUB PAGE (1)");
        assert_eq!(tables[1].1.len(), 1);
        assert_eq!(tables[1].1[0][0], "author/one");
        assert_eq!(tables[1].1[0][3], "no");
    }

    #[test]
    fn local_presence_requires_a_complete_checkpoint() {
        let row = |complete, bytes| HeldModel { model: "author/model".into(), complete, bytes, ..Default::default() };
        assert_eq!(local_state(None, "author/model"), ("unknown", None));
        assert_eq!(local_state(Some(&[]), "author/model"), ("no", None));
        assert_eq!(local_state(Some(&[row(Some(false), 4)]), "author/model"), ("partial", Some(4)));
        assert_eq!(local_state(Some(&[row(None, 6)]), "author/model"), ("cached", Some(6)));
        assert_eq!(local_state(Some(&[row(Some(false), 4), row(None, 6)]), "author/model"), ("cached", Some(6)));
        assert_eq!(local_state(Some(&[row(None, 6), row(Some(true), 10)]), "author/model"), ("yes", Some(10)));
    }

    #[test]
    fn default_catalog_includes_local_only_copies_without_changing_hub_page() {
        let mut view = catalog();
        view.local = Some(vec![
            HeldModel { model: "local/external".into(), role: "model".into(), complete: Some(true), bytes: 50, ..Default::default() },
            HeldModel { model: "author/two".into(), role: "model".into(), complete: Some(false), bytes: 10, ..Default::default() },
            HeldModel { model: "local/unknown".into(), bytes: 4, ..Default::default() },
            HeldModel { model: "local/adapter".into(), role: "lora".into(), bytes: 2, ..Default::default() },
        ]);
        let tables = view.tables();
        assert!(tables.iter().any(|(title, _)| title == "UNCLASSIFIED (1)"));
        let all_models: Vec<&str> = tables.iter().flat_map(|(_, rows)| rows.iter().map(|row| row[0].as_str())).collect();
        assert!(all_models.contains(&"local/external"));
        assert!(!all_models.contains(&"local/adapter"));
        assert_eq!(all_models.iter().filter(|&&name| name == "author/two").count(), 1);
        let document = view.document();
        assert_eq!(document["models"].as_array().unwrap().len(), 2);
        assert_eq!(document["total"], 5);
        assert_eq!(document["older"], 1);
        assert_eq!(document["local_models"].as_array().unwrap().len(), 2);
        assert_eq!(document["unclassified_local"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn local_name_filter_and_unavailable_inventory_are_explicit() {
        let mut view = catalog();
        view.query.q = "external".into();
        view.local = Some(vec![
            HeldModel { model: "local/external".into(), role: "model".into(), ..Default::default() },
            HeldModel { model: "local/other".into(), role: "model".into(), ..Default::default() },
        ]);
        assert_eq!(view.document()["local_models"].as_array().unwrap().len(), 1);
        assert!(view.tables().iter().flat_map(|(_, rows)| rows).any(|row| row[0] == "local/external"));
        view.local = None;
        assert!(view.document()["local_models"].is_null());
        assert!(view.tables().iter().any(|(title, _)| title == "LOCAL (unknown)"));
    }

    #[test]
    fn expert_column_is_shown_when_include_expert_is_set() {
        let mut view = catalog();
        view.query.include_expert = true;
        view.page.models[0].expert = Some(api::calcifer::hub::ModelExpert {
            summary: Some("Crisp anime fine-tune".into()),
            capabilities: vec!["t2i".into()],
            styles: vec!["anime".into()],
            ..Default::default()
        });
        let tables = view.tables();
        let hub_rows = &tables.iter().find(|(t, _)| t.starts_with("HUB PAGE")).unwrap().1;
        assert_eq!(hub_rows[0].len(), 5);
        assert_eq!(hub_rows[0][4], "Crisp anime fine-tune [t2i · anime]");
        assert_eq!(
            view.document()["models"][0]["expert"]["summary"],
            "Crisp anime fine-tune"
        );
    }
}
