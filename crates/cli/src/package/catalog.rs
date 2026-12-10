//! `cozy package ls`: the Hub's catalog, as this computer's account sees it (anonymous when
//! signed out), through Calcifer (CALCIFER-API.md "Packages").
use std::{io::IsTerminal as _, process::ExitCode};

use api::{
    calcifer::hub::{PackageDetail, PackageSearch},
    error::Error,
};

use super::PackageRef;
use crate::{
    Context,
    calcifer_client::path,
    output::{self, Record, Table},
};

pub(crate) async fn search(ctx: &Context, query: &str, limit: u32, offset: u32) -> Result<ExitCode, Error> {
    let request = super::browse::Searching { hub: ctx.hub().to_string(), q: query.trim().to_owned(), limit, offset };
    let result = read(ctx, &request).await?;
    if ctx.json {
        output::json(&result);
        return Ok(ExitCode::SUCCESS);
    }
    let view = super::browse::Catalog::new(request, result, super::browse::local_inventory(ctx).await);
    if ctx.term.stdout && std::io::stdin().is_terminal() {
        return crate::tui::show(ctx, crate::tui::Screen::PackageCatalog(view)).await;
    }
    let mut table = Table::new(ctx, super::browse::HEADERS);
    for row in view.rows() { table = table.row(row); }
    table.note(view.title()).print();
    Ok(ExitCode::SUCCESS)
}

pub(super) async fn read(ctx: &Context, request: &super::browse::Searching) -> Result<PackageSearch, Error> {
    ctx.calcifer().await?.get_query("/v1/packages", request).await
}

/// `cozy package show <PKG>`: releases and warnings for a Hub package (`GET /v1/packages/{org}/{name}`).
pub(crate) async fn show(ctx: &Context, package: &PackageRef) -> Result<ExitCode, Error> {
    let at = path(&["v1", "packages", &package.org, &package.name]);
    let mut query = vec![("hub", ctx.hub().to_string())];
    if let Some(release) = &package.release {
        query.push(("release", release.clone()));
    }
    let detail: PackageDetail = ctx.calcifer().await?.get_query(&at, &query).await?;
    if ctx.json {
        output::json(&detail);
        return Ok(ExitCode::SUCCESS);
    }
    Record::new()
        .field("package", &detail.package)
        .field("latest", detail.latest_release.as_deref().unwrap_or("—"))
        .field("releases", detail.releases.len())
        .print(ctx);
    for warning in &detail.warnings {
        output::warn(warning);
    }
    if !detail.releases.is_empty() {
        let mut table = Table::new(ctx, ["RELEASE", "PUBLISHED", "STATUS"]);
        for release in &detail.releases {
            let status = if release.yanked {
                "yanked"
            } else if detail.latest_release.as_deref() == Some(release.release.as_str()) {
                "latest"
            } else {
                "published"
            };
            table = table.row([
                release.release.as_str(),
                release.published.as_deref().unwrap_or("—"),
                status,
            ]);
        }
        table.print();
    }
    output::next(ctx, &[&format!("cozy package install {}", detail.package)]);
    Ok(ExitCode::SUCCESS)
}
