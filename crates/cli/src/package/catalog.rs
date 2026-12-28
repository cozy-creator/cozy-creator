//! `cozy package ls`: what's built in, then the Hub's catalog, as this computer's account sees it (anonymous when
//! signed out), through Calcifer (CALCIFER-API.md "Packages").
use std::process::ExitCode;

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

pub(crate) async fn search(ctx: &Context, words: &[String], limit: u32, offset: u32) -> Result<ExitCode, Error> {
    let request = super::browse::Searching { hub: ctx.hub().to_string(), q: words.join(" ").trim().to_owned(), limit, offset };
    let built_in = if offset == 0 { super::built_in::matching(words) } else { Vec::new() };
    if ctx.json {
        output::json(&Listed { built_in, hub: read(ctx, &request).await? });
        return Ok(ExitCode::SUCCESS);
    }
    // Before the Hub is asked, so that they show without it too.
    super::built_in::print(ctx, &built_in);
    let mut result = read(ctx, &request).await?;
    result.packages.retain(|row| super::built_in::named(&row.package).is_none());
    let view = super::browse::Catalog::new(request, result, super::browse::local_inventory(ctx).await);
    let rows = view.rows();
    if rows.is_empty() {
        println!("{}", view.title());
        return Ok(ExitCode::SUCCESS);
    }
    let mut table = Table::new(ctx, super::browse::HEADERS);
    for row in rows { table = table.row(row); }
    table.note(view.title()).print();
    Ok(ExitCode::SUCCESS)
}

#[derive(serde::Serialize)]
struct Listed {
    built_in: Vec<super::built_in::BuiltIn>,
    #[serde(flatten)]
    hub: PackageSearch,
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
        output::next(ctx, &[&format!("cozy package install {}", detail.package)]);
    }
    Ok(ExitCode::SUCCESS)
}
