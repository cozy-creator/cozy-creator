//! Catalog listing: local installation state is read once per page, never per package.
use api::calcifer::{HeldPackage, MachinePackages, hub::PackageSearch};
use serde::Serialize;

use crate::Context;

pub(crate) const HEADERS: [&str; 4] = ["PACKAGE", "LATEST", "INSTALLED", "UPDATED"];

fn display_package(package: &str) -> &str {
    match package {
        "flux-2" | "_/flux-2" => "flux.2",
        _ => package,
    }
}

#[derive(Clone, Serialize)]
pub(super) struct Searching {
    pub hub: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub q: String,
    pub limit: u32,
    pub offset: u32,
}

pub(crate) struct Catalog {
    query: Searching,
    page: PackageSearch,
    local: Option<Vec<HeldPackage>>,
}

impl Catalog {
    pub(super) fn new(query: Searching, page: PackageSearch, local: Option<Vec<HeldPackage>>) -> Self {
        Self { query, page, local }
    }

    pub(crate) fn title(&self) -> String {
        if self.page.packages.is_empty() {
            "packages on the Hub — no matches".into()
        } else {
            format!(
                "packages {}–{} of {} · installed on local",
                self.query.offset + 1,
                self.query.offset as usize + self.page.packages.len(),
                self.page.total
            )
        }
    }

    fn installed(&self, name: &str) -> Option<bool> {
        Some(self.local.as_ref()?.iter().any(|held| same(&held.package, name)))
    }

    pub(crate) fn rows(&self) -> Vec<Vec<String>> {
        self.page
            .packages
            .iter()
            .map(|row| {
                vec![
                    display_package(&row.package).into(),
                    row.latest_release.clone().unwrap_or_else(|| "—".into()),
                    match self.installed(&row.package) {
                        Some(true) => "yes",
                        Some(false) => "no",
                        None => "unknown",
                    }
                    .into(),
                    date(row.updated_at.as_deref()),
                ]
            })
            .collect()
    }
}

pub(super) async fn local_inventory(ctx: &Context) -> Option<Vec<HeldPackage>> {
    let listed: MachinePackages = ctx.calcifer().await.ok()?.get("/v1/machines/local/packages?fresh=true").await.ok()?;
    Some(listed.packages)
}

fn same(left: &str, right: &str) -> bool {
    super::PackageRef::parse(left)
        .ok()
        .zip(super::PackageRef::parse(right).ok())
        .is_some_and(|(left, right)| left.package() == right.package())
}

fn date(value: Option<&str>) -> String {
    value
        .and_then(|value| value.parse::<jiff::Timestamp>().ok())
        .map_or_else(|| "—".into(), |timestamp| timestamp.strftime("%Y-%m-%d").to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::calcifer::hub::FoundPackage;

    // Owner decision (2026-12-09): interactive TUI browsing was retired from `cozy package ls`
    // in favor of clean scrollback output (`cozy top` is the single live TUI). The former
    // TUI-navigation test (`terminal_navigation_never_installs_or_uninstalls`) and keyboard
    // action assertions were retired with that feature; static catalog rendering and identity
    // invariants are preserved below.

    fn catalog() -> Catalog {
        Catalog::new(
            Searching {
                hub: "https://example.invalid".into(),
                q: "image".into(),
                limit: 2,
                offset: 2,
            },
            PackageSearch {
                packages: vec![
                    FoundPackage {
                        package: "first".into(),
                        latest_release: Some("1.0".into()),
                        created_at: "2025-01-01T00:00:00Z".into(),
                        updated_at: None,
                    },
                    FoundPackage {
                        package: "author/second".into(),
                        latest_release: Some("2.0".into()),
                        created_at: "2025-01-01T00:00:00Z".into(),
                        updated_at: Some("2026-11-10T12:34:56.123Z".into()),
                    },
                ],
                total: 5,
                older: 1,
            },
            Some(vec![HeldPackage {
                package: "author/second".into(),
                ..Default::default()
            }]),
        )
    }

    #[test]
    fn catalog_rows_and_dates_are_truthful() {
        let catalog = catalog();
        let rows = catalog.rows();
        assert_eq!(&rows[0][2..], ["no", "—"]);
        assert_eq!(&rows[1][2..], ["yes", "2026-11-10"]);
        let query = serde_json::to_value(&catalog.query).unwrap();
        assert_eq!(query["q"], "image");
        assert_eq!(query["offset"], 2);
        assert_eq!(catalog.title(), "packages 3–4 of 5 · installed on local");
    }

    #[test]
    fn dotted_flux_labels_keep_repository_identity() {
        let mut catalog = catalog();
        catalog.page.packages = ["flux-2", "_/flux-2", "author/flux-2", "local/flux-2", "flux-unknown"]
            .into_iter()
            .map(|package| FoundPackage {
                package: package.into(),
                latest_release: Some("1.0".into()),
                created_at: "2026-11-10T00:00:00Z".into(),
                updated_at: None,
            })
            .collect();
        catalog.local = Some(vec![HeldPackage {
            package: "_/flux-2".into(),
            ..Default::default()
        }]);
        let rows = catalog.rows();
        let labels: Vec<_> = rows.iter().map(|row| row[0].clone()).collect();
        assert_eq!(labels, ["flux.2", "flux.2", "author/flux-2", "local/flux-2", "flux-unknown"]);
        assert_eq!(rows[0][2], "yes");
        assert_eq!(rows[1][2], "yes");
        assert_eq!(rows[2][2], "no");
        let json = serde_json::to_value(&catalog.page).unwrap();
        assert_eq!(json["packages"][0]["package"], "flux-2");
        assert_eq!(json["packages"][1]["package"], "_/flux-2");
    }
}
