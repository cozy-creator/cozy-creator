//! What can be dropped on a canvas (`GET /v1/tools`) and local `.wasm` package management
//! (`/v1/packages/installed`, `/v1/packages/install`, `/v1/packages/installed/{org}/{name}`).
//!
//! `GET /v1/tools` returns **only installed tools**:
//! 1. Built-in `cozy/edit`,
//! 2. Project local code (when `project` is specified),
//! 3. Dev-home checkout overrides (when configured),
//! 4. Embedded built-in Strassen and native LLM packages (`api::builtins`), and
//! 5. Locally installed `.wasm` packages from `~/.cozy/packages/<sha256>/`.
//!
//! TensorHub catalog browsing stays separated under `GET /v1/tools/browse` so uninstalled Hub
//! packages (including legacy Python-only packages) never leak into the canvas tool menu.

use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex},
    time::{Duration, Instant},
};

use axum::{
    Json,
    body::Bytes,
    extract::{
        Path as AxumPath, Query, State,
        rejection::{BytesRejection, QueryRejection},
    },
    response::Response,
};
use base64::Engine as _;
use futures_util::{StreamExt as _, stream};
use ::api::hub::cards;
use api::{
    builtins,
    calcifer::tool::{
        self, Browsed, BrowsedPackage, CatalogCheckpoint, CatalogLora, CatalogTool,
        CatalogToolField, CatalogToolSlot, InstallPackageRequest, InstalledPackage,
        InstalledPackages, Tool, ToolCatalog, Tools, UninstalledPackage,
    },
    choices::{self, Choices},
    config::Origin,
    error::{Error, Kind},
    interface::Interface,
    names::shown,
    target::Published,
};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{
    api::{Api, Refusal, parse},
    checkout, local_code,
    packages_store::{InstallInput, MAX_WASM_BYTES, PackagesStore},
    private_io,
    project::{self, vault},
    runs::{self, target},
};

/// The most `browse` reads of the Hub, and how many packages one page of the Hub's list holds.
const MOST_BROWSED: u32 = 200;
/// Default page size for `GET /v1/tools/browse`.
const LISTED: u32 = 50;
/// How many cards `browse` reads at once; each is read once, then kept.
const READS: usize = 8;
/// A Hub slower than this leaves callers with local facts.
pub(crate) const HUB_LATE: Duration = Duration::from_secs(5);
/// Body limit for `POST /v1/packages/install` (accommodates 32 MiB `.wasm` base64-encoded + JSON metadata).
pub(crate) const MAX_INSTALL_BODY: usize = 48 << 20;
/// Timeout for downloading a `.wasm` artifact from TensorHub during `POST /v1/packages/install`.
const WASM_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Default, Deserialize)]
pub(crate) struct Asked {
    /// Words: filters installed tools by package name, title, or label.
    q: Option<String>,
    hub: Option<String>,
    /// A project: includes local code referenced by that project's boxes.
    project: Option<String>,
}

/// `GET /v1/tools`: installed tools only — `cozy/edit`, project local code, dev-home checkout
/// overrides, embedded built-in Strassen/LLM packages, and locally installed `.wasm` packages.
pub(crate) async fn list(
    State(api): State<Arc<Api>>,
    query: Result<Query<Asked>, QueryRejection>,
) -> Result<Response, Refusal> {
    let Query(asked) = query?;
    let project = asked.project.clone();
    vault::project_reply(&api, project.as_deref(), list_tools(&api, asked)).await
}

/// Every installed tool `GET /v1/tools` lists with nothing asked: those `GET /v1/openai/models` names (xs-209).
pub(crate) async fn listed(api: &Arc<Api>) -> Result<Vec<Tool>, Refusal> {
    Ok(list_tools(api, Asked::default()).await?.0.tools)
}

/// Installed tools visible to an optional `project` and `hub`, with checkpoint families populated.
pub(crate) async fn listed_for(
    api: &Arc<Api>,
    project: Option<&str>,
    hub: Option<&str>,
) -> Result<Vec<Tool>, Error> {
    let asked = Asked {
        q: None,
        hub: hub
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        project: project.map(str::to_owned),
    };
    list_tools(api, asked)
        .await
        .map(|Json(Tools { tools })| tools)
        .map_err(|refusal| refusal.0)
}

async fn list_tools(api: &Arc<Api>, asked: Asked) -> Result<Json<Tools>, Refusal> {
    let hub = runs::hub(api, asked.hub.as_deref().unwrap_or_default());
    let q = asked.q.as_deref().map(str::trim).filter(|q| !q.is_empty());
    let local = match asked.project.as_deref() {
        Some(named) => {
            let root = project::named(api, named).map_err(Refusal)?;
            let scope = private_io::of_output(&project::landing(&root)).map_err(Refusal)?;
            private_io::context(scope, async {
                let local = project::local_code_named(api, named)?;
                Ok::<_, Refusal>(Box::pin(read_local(api, &hub, local)).await)
            })
            .await?
        }
        None => vec![],
    };
    // A dev home's checkout overrides matching first-party built-ins (xs-195).
    let source = crate::source_tools::listed(api, &hub);
    let source_packages: BTreeSet<String> = source.iter().map(|tool| tool.package.clone()).collect();
    let built_in: Vec<Tool> = builtins::tools()
        .into_iter()
        .filter(|tool| !checkout::holds(&tool.package) && !source_packages.contains(&tool.package))
        .collect();
    let seen_packages: BTreeSet<String> = source_packages
        .into_iter()
        .chain(built_in.iter().map(|tool| tool.package.clone()))
        .collect();
    let wasm_tools: Vec<Tool> = api
        .packages
        .tools()
        .into_iter()
        .filter(|tool| !seen_packages.contains(&tool.package))
        .collect();

    let mut tools: Vec<Tool> = [tool::edit(), tool::auto_tool("image")]
        .into_iter()
        .chain(local)
        .chain(source)
        .chain(built_in)
        .chain(wasm_tools)
        .collect();

    if let Some(q) = q {
        tools.retain(|tool| says(tool, q));
    }

    crate::hub::checkpoints::families(api, &hub, &mut tools);
    Ok(Json(Tools { tools }))
}

#[derive(Default, Deserialize)]
pub(crate) struct CatalogAsked {
    hub: Option<String>,
    project: Option<String>,
    kind: Option<String>,
    #[serde(default)]
    refresh: bool,
}

/// `GET /v1/tools/catalog`: unified expert catalog for agents and Auto routing — installed tools
/// filtered by optional `kind` and joined with TensorHub `expert` metadata for their default
/// checkpoints, plus compatible TensorHub fine-tunes (`checkpoints`) and LoRAs (`loras`).
pub(crate) async fn catalog(
    State(api): State<Arc<Api>>,
    query: Result<Query<CatalogAsked>, QueryRejection>,
) -> Result<Response, Refusal> {
    let Query(asked) = query?;
    let kind = asked
        .kind
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .map(str::to_ascii_lowercase);
    if kind
        .as_deref()
        .is_some_and(|k| !matches!(k, "image" | "video" | "audio" | "text" | "edit"))
    {
        return Err(Refusal(Error::new(
            Kind::Usage,
            "catalog_kind_invalid",
            "The kind must be image, video, audio, text or edit.",
        )));
    }
    let project = asked.project.clone();
    vault::project_reply(&api, project.as_deref(), list_catalog(&api, asked, kind)).await
}

async fn list_catalog(
    api: &Arc<Api>,
    asked: CatalogAsked,
    kind: Option<String>,
) -> Result<Json<ToolCatalog>, Refusal> {
    let hub = runs::hub(api, asked.hub.as_deref().unwrap_or_default());
    if let Ok(origin) = Origin::parse(&hub) {
        let _ = crate::hub::models::sync_expert_catalog(api, &origin, asked.refresh).await;
    }
    let Json(Tools { tools }) = list_tools(
        api,
        Asked {
            q: None,
            hub: asked.hub,
            project: asked.project,
        },
    )
    .await?;
    let entries = api.model_tags.entries_for_hub(&hub);
    Ok(Json(build_tool_catalog(&tools, &entries, kind.as_deref())))
}

fn canonical_model_slug(reference: &str) -> Option<String> {
    let (raw, _) = api::model_ref::components(reference.trim());
    match api::model_ref::ModelRef::parse(raw).ok()? {
        api::model_ref::ModelRef::Hub { model, .. }
        | api::model_ref::ModelRef::Checkpoint { model, .. } => Some(model.to_string()),
        api::model_ref::ModelRef::Local(_) | api::model_ref::ModelRef::Provider(_) => None,
    }
}

fn entry_matches_kind(
    entry: &crate::hub::models::CatalogModelEntry,
    kind: Option<&str>,
    active_families: &BTreeSet<String>,
) -> bool {
    let Some(kind) = kind else {
        return true;
    };
    if let Some(fam) = entry.family.as_deref() {
        let norm = fam.trim().to_ascii_lowercase();
        if !norm.is_empty() && active_families.contains(&norm) {
            return true;
        }
    }
    let Some(expert) = entry.expert.as_ref() else {
        return false;
    };
    expert.capabilities.iter().any(|cap| {
        let norm = cap.trim().to_ascii_lowercase();
        match kind {
            "image" => matches!(
                norm.as_str(),
                "t2i" | "i2i" | "edit" | "inpaint" | "outpaint" | "text_render" | "upscale" | "image"
            ),
            "video" => matches!(norm.as_str(), "t2v" | "i2v" | "ref2v" | "v2v" | "video"),
            "audio" => matches!(norm.as_str(), "audio" | "t2a" | "tts" | "music" | "sfx"),
            "text" => matches!(norm.as_str(), "text" | "llm" | "vlm" | "chat"),
            _ => false,
        }
    })
}

/// Assembles a [`ToolCatalog`] from installed `tools` and cached Hub `entries`, optionally
/// filtered to a single media `kind` (`image`, `video`, `audio`, `text`, or `edit`).
pub(crate) fn build_tool_catalog(
    tools: &[Tool],
    entries: &[crate::hub::models::CatalogModelEntry],
    kind: Option<&str>,
) -> ToolCatalog {
    let by_slug: HashMap<String, &crate::hub::models::CatalogModelEntry> = entries
        .iter()
        .filter_map(|entry| Some((canonical_model_slug(&entry.model)?, entry)))
        .collect();

    let filtered_tools: Vec<&Tool> = tools
        .iter()
        .filter(|tool| {
            !tool::is_auto(&tool.id)
                && kind.is_none_or(|wanted| {
                    api::calcifer::node::kind_of(&tool.makes, Some(&tool.id))
                        .eq_ignore_ascii_case(wanted)
                })
        })
        .collect();

    let mut active_families: BTreeSet<String> = BTreeSet::new();
    for tool in &filtered_tools {
        if let Some(fam) = tool.model.as_ref().and_then(|m| m.family.as_deref()) {
            let norm = fam.trim().to_ascii_lowercase();
            if !norm.is_empty() {
                active_families.insert(norm);
            }
        }
        for slot in &tool.models {
            if let Some(fam) = slot.family.as_deref() {
                let norm = fam.trim().to_ascii_lowercase();
                if !norm.is_empty() {
                    active_families.insert(norm);
                }
            }
        }
        let pkg = shown(&tool.package).to_ascii_lowercase();
        if !pkg.is_empty() {
            active_families.insert(pkg);
        }
    }

    let catalog_tools: Vec<CatalogTool> = filtered_tools
        .into_iter()
        .map(|tool| {
            let default_model = tool
                .model
                .as_ref()
                .and_then(|m| m.default.clone())
                .or_else(|| tool.models.iter().find_map(|m| m.default.clone()));
            let family = tool
                .model
                .as_ref()
                .and_then(|m| m.family.clone())
                .or_else(|| tool.models.iter().find_map(|m| m.family.clone()));
            let guide =
                api::guides::for_tool(&tool.id, family.as_deref(), default_model.as_deref());
            let lineage = guide.map(|g| g.lineage.clone());
            let expert = default_model
                .as_deref()
                .and_then(canonical_model_slug)
                .and_then(|slug| by_slug.get(&slug))
                .and_then(|entry| entry.expert.clone())
                .or_else(|| guide.map(api::guides::LineageGuide::to_model_expert));
            let slots: Vec<CatalogToolSlot> = if !tool.models.is_empty() {
                tool.models
                    .iter()
                    .map(|m| CatalogToolSlot {
                        slot: m.slot.clone(),
                        default: m.default.clone(),
                        family: m.family.clone(),
                    })
                    .collect()
            } else {
                tool.model
                    .iter()
                    .map(|m| CatalogToolSlot {
                        slot: m.slot.clone(),
                        default: m.default.clone(),
                        family: m.family.clone(),
                    })
                    .collect()
            };
            let fields: Vec<CatalogToolField> = tool
                .fields
                .iter()
                .filter(|f| !f.hidden)
                .map(|f| CatalogToolField {
                    field: f.field.clone(),
                    ty: f.ty,
                    required: f.required,
                    default: f.default.clone(),
                    accept: f.accept.clone(),
                })
                .collect();
            CatalogTool {
                id: tool.id.clone(),
                package: tool.package.clone(),
                function: tool.function.clone(),
                label: tool.label.clone(),
                package_title: tool.package_title.clone(),
                makes: api::calcifer::node::kind_of(&tool.makes, Some(&tool.id)).to_owned(),
                description: tool.description.clone(),
                supports_negative_prompt: tool.fields.iter().any(|f| f.field == "negative_prompt"),
                default_model,
                family,
                lineage,
                slots,
                fields,
                expert,
            }
        })
        .collect();

    let mut checkpoints = Vec::new();
    let mut loras = Vec::new();
    for entry in entries {
        if !entry_matches_kind(entry, kind, &active_families) {
            continue;
        }
        match entry.role.as_deref() {
            Some("model") => checkpoints.push(CatalogCheckpoint {
                model: entry.model.clone(),
                family: entry.family.clone(),
                lineage: api::guides::infer_lineage(
                    entry.family.as_deref(),
                    Some(&entry.model),
                    &entry.tags,
                )
                .map(str::to_owned),
                tags: entry.tags.clone(),
                expert: entry.expert.clone(),
            }),
            Some("lora") => loras.push(CatalogLora {
                model: entry.model.clone(),
                family: entry.family.clone(),
                tags: entry.tags.clone(),
                triggers: entry.triggers.clone(),
                strength: entry.strength,
                expert: entry.expert.clone(),
            }),
            _ => {}
        }
    }
    checkpoints.sort_by(|a, b| a.model.cmp(&b.model));
    loras.sort_by(|a, b| a.model.cmp(&b.model));

    ToolCatalog {
        tools: catalog_tools,
        checkpoints,
        loras,
    }
}

/// Retired `POST /v1/tools/list`: fails loudly with HTTP 410 Gone now that `GET /v1/tools` serves
/// installed packages only and package installation/removal lives at `/v1/packages/install` and
/// `/v1/packages/installed/{org}/{name}`.
pub(crate) async fn change(
    State(_api): State<Arc<Api>>,
    _body: Result<Bytes, BytesRejection>,
) -> Result<Response, Refusal> {
    let mut err = Error::new(
        Kind::Usage,
        "tool_list_retired",
        "POST /v1/tools/list has been retired: GET /v1/tools now lists only installed tools (built-in Strassen packages and installed .wasm packages).",
    )
    .remedy("Use POST /v1/packages/install to install a .wasm package and DELETE /v1/packages/installed/{org}/{name} to uninstall one.");
    err.status = Some(410);
    Err(Refusal(err))
}

#[derive(Deserialize)]
pub(crate) struct Browsing {
    q: Option<String>,
    limit: Option<u32>,
    hub: Option<String>,
}

/// `GET /v1/tools/browse`: the Hub's packages that make media, for the separate Browse & Install
/// menu. Reports install status, built-in status, and whether the Hub release carries a `.wasm`
/// artifact.
pub(crate) async fn browse(
    State(api): State<Arc<Api>>,
    query: Result<Query<Browsing>, QueryRejection>,
) -> Result<Json<Browsed>, Refusal> {
    let Query(asked) = query?;
    let hub = runs::hub(&api, asked.hub.as_deref().unwrap_or_default());
    let q = asked.q.as_deref().map(str::trim).filter(|q| !q.is_empty());
    let limit = asked.limit.unwrap_or(LISTED).clamp(1, MOST_BROWSED);
    let reader = api.machines.hubs.reader(&hub).map_err(Refusal)?;
    let found = reader
        .search_packages(q, limit)
        .await
        .map_err(|why| Refusal(cards::refusal(why)))?;
    let older = (found.search.total - found.packages.len() as i64).max(0);
    let root = api.machines.hubs.home().root();
    let installed_wasm = Arc::new(api.packages.installed_package_names());
    let rows = found
        .packages
        .into_iter()
        .filter_map(|row| Some((format!("{}/{}", row.org, row.name), row.latest_release?)));
    let reads = rows.map(|(package, release)| {
        let hub = hub.clone();
        let api = api.clone();
        let installed_wasm = Arc::clone(&installed_wasm);
        async move {
            let card = cards::card(
                || api.machines.hubs.reader(&hub),
                root,
                &hub,
                &package,
                &release,
            )
            .await
            .ok()?;
            let tools: Vec<String> =
                tool::tools_of(&package, &card.release, &card.interface, card.summary())
                    .into_iter()
                    .map(|tool| tool.id)
                    .collect();
            let is_builtin = builtins::is_builtin(&package);
            let is_installed = is_builtin
                || crate::packages_store::validate_package_name(&package)
                    .is_ok_and(|canonical| installed_wasm.contains(&canonical));
            let is_wasm = card.has_wasm_artifact();
            let summary = card.summary().to_owned();
            (!tools.is_empty()).then(|| BrowsedPackage {
                package: shown(&package),
                release: card.release,
                summary,
                tools,
                installed: is_installed,
                builtin: is_builtin,
                wasm: is_wasm,
            })
        }
    });
    let packages = stream::iter(reads)
        .buffered(READS)
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .flatten()
        .collect();
    Ok(Json(Browsed { packages, older }))
}

/// `GET /v1/packages/installed`: every built-in Strassen/LLM package and locally installed `.wasm`
/// package under `~/.cozy/packages/<sha256>/`.
pub(crate) async fn installed_packages(
    State(api): State<Arc<Api>>,
) -> Result<Json<InstalledPackages>, Refusal> {
    let packages = api.packages.list_installed().map_err(Refusal)?;
    Ok(Json(InstalledPackages { packages }))
}

/// `POST /v1/packages/install`: validate and install a `.wasm` package from a local file path,
/// inline base64 bytes, or a TensorHub release carrying a `.wasm` artifact, then emit
/// `tools.changed`.
pub(crate) async fn install_package(
    State(api): State<Arc<Api>>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<InstalledPackage>, Refusal> {
    let asked: InstallPackageRequest = parse(&body?)?;
    let install_input = resolve_install_input(&api, asked).await.map_err(Refusal)?;
    let packages = api.packages.clone();
    let installed = tokio::task::spawn_blocking(move || packages.install(install_input))
        .await
        .map_err(|e| Refusal(Error::internal("package_install_task", e.to_string())))?
        .map_err(Refusal)?;
    crate::events::tools_changed();
    Ok(Json(installed))
}

/// `DELETE /v1/packages/installed/{org}/{name}`: uninstall a `.wasm` package and garbage-collect
/// its `<sha256>/` directory if unreferenced. Loudly refuses built-ins with HTTP 409.
pub(crate) async fn uninstall_package(
    State(api): State<Arc<Api>>,
    AxumPath((org, name)): AxumPath<(String, String)>,
) -> Result<Json<UninstalledPackage>, Refusal> {
    let packages = api.packages.clone();
    let removed = tokio::task::spawn_blocking(move || packages.uninstall(&org, &name))
        .await
        .map_err(|e| Refusal(Error::internal("package_uninstall_task", e.to_string())))?
        .map_err(Refusal)?;
    crate::events::tools_changed();
    Ok(Json(removed))
}

async fn resolve_install_input(
    api: &Arc<Api>,
    asked: InstallPackageRequest,
) -> Result<InstallInput, Error> {
    let has_path = asked.path.as_deref().is_some_and(|p| !p.trim().is_empty());
    let has_b64 = asked
        .wasm_base64
        .as_deref()
        .is_some_and(|b| !b.trim().is_empty());

    if has_path && has_b64 {
        return Err(Error::validation(
            "package_install_ambiguous",
            "Specify either `path` or `wasm_base64`, not both.",
        ));
    }

    if let Some(raw_path) = asked.path.as_deref().map(str::trim).filter(|p| !p.is_empty()) {
        let wasm_path = PathBuf::from(raw_path);
        let iface_override = asked
            .interface_path
            .as_deref()
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(PathBuf::from);
        let inline_iface = asked.package_interface;

        let (wasm_bytes, interface_doc) = tokio::task::spawn_blocking(move || -> Result<_, Error> {
            let wasm_bytes = PackagesStore::read_local_wasm(&wasm_path)?;
            let interface_doc = match inline_iface {
                Some(doc) => doc,
                None => {
                    let iface_path = match iface_override {
                        Some(p) => p,
                        None => discover_sibling_interface(&wasm_path)?,
                    };
                    PackagesStore::read_local_interface(&iface_path)?
                }
            };
            Ok((wasm_bytes, interface_doc))
        })
        .await
        .map_err(|e| Error::internal("package_read_local", e.to_string()))??;

        return Ok(InstallInput {
            package: asked.package,
            version: asked.version.unwrap_or_else(|| "0.1.0".to_owned()),
            summary: asked.summary.unwrap_or_default(),
            wasm_bytes,
            expected_sha256: asked.sha256,
            interface_doc,
            wit_version: asked.wit_version,
            signature: asked.signature,
            origin: Some("local".to_owned()),
        });
    }

    if let Some(raw_b64) = asked
        .wasm_base64
        .as_deref()
        .map(str::trim)
        .filter(|b| !b.is_empty())
    {
        // Fast upper bound before decoding: base64 expands by 4/3.
        if raw_b64.len() > (MAX_WASM_BYTES / 3 + 2) * 4 {
            return Err(Error::validation(
                "wasm_too_large",
                format!(
                    "Encoded Wasm payload exceeds the {} MiB maximum.",
                    MAX_WASM_BYTES / (1024 * 1024)
                ),
            ));
        }
        let wasm_bytes = base64::engine::general_purpose::STANDARD
            .decode(raw_b64)
            .map_err(|e| {
                Error::validation("wasm_base64_invalid", format!("Invalid base64 wasm_base64: {e}"))
            })?;
        let interface_doc = asked.package_interface.ok_or_else(|| {
            Error::validation(
                "package_interface_missing",
                "`package_interface` is required when installing from `wasm_base64`.",
            )
        })?;
        return Ok(InstallInput {
            package: asked.package,
            version: asked.version.unwrap_or_else(|| "0.1.0".to_owned()),
            summary: asked.summary.unwrap_or_default(),
            wasm_bytes,
            expected_sha256: asked.sha256,
            interface_doc,
            wit_version: asked.wit_version,
            signature: asked.signature,
            origin: Some("inline".to_owned()),
        });
    }

    // Hub install path: fetch release card from TensorHub and require a `.wasm` artifact.
    let canonical_pkg = crate::packages_store::validate_package_name(&asked.package)?;
    if builtins::is_builtin(&canonical_pkg) {
        return Err(Error::conflict(
            "builtin_package_cannot_overwrite",
            format!(
                "Built-in package {} ships with Cozy and is already installed.",
                shown(&canonical_pkg)
            ),
        ));
    }
    let hub = runs::hub(api, asked.hub.as_deref().unwrap_or_default());
    let reader = api.machines.hubs.reader(&hub)?;
    let release = match asked
        .version
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        Some(v) => v.to_owned(),
        None => cards::releases(&reader, &canonical_pkg)
            .await?
            .newest(&canonical_pkg)?,
    };
    let root = api.machines.hubs.home().root();
    let card = cards::card(
        || api.machines.hubs.reader(&hub),
        root,
        &hub,
        &canonical_pkg,
        &release,
    )
    .await?;

    let wasm_meta = card
        .wasm_artifact()
        .ok_or_else(|| wasm_artifact_required_error(&canonical_pkg, &card.release))?;

    let (url, expected_sha256, wit_version, signature) = resolve_hub_wasm_metadata(
        &canonical_pkg,
        &card.release,
        wasm_meta,
        asked.sha256.as_deref(),
        asked.wit_version.as_deref(),
        asked.signature,
    )?;

    let wasm_bytes = download_wasm_bounded(&url).await?;
    Ok(InstallInput {
        package: canonical_pkg,
        version: card.release.clone(),
        summary: asked
            .summary
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| card.summary().to_owned()),
        wasm_bytes,
        expected_sha256,
        interface_doc: card.interface_document().clone(),
        wit_version,
        signature,
        origin: Some(hub),
    })
}

fn wasm_artifact_required_error(canonical_pkg: &str, release: &str) -> Error {
    let mut err = Error::validation(
        "wasm_artifact_required",
        format!(
            "Package {}@{} is a legacy Python package with no .wasm artifact and cannot be installed.",
            shown(canonical_pkg),
            release
        ),
    )
    .remedy("Install a package that publishes a .wasm module, or install a local .wasm package.");
    err.status = Some(422);
    err
}

fn resolve_hub_wasm_metadata(
    canonical_pkg: &str,
    release: &str,
    wasm_meta: &Value,
    asked_sha256: Option<&str>,
    asked_wit_version: Option<&str>,
    asked_signature: Option<Value>,
) -> Result<(String, Option<String>, Option<String>, Option<Value>), Error> {
    let url = wasm_meta
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|u| !u.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| {
            Error::unavailable(
                "wasm_artifact_url_missing",
                format!(
                    "Hub release card for {}@{} is missing its .wasm download URL.",
                    shown(canonical_pkg),
                    release
                ),
            )
        })?;

    let caller_sha = asked_sha256.map(str::trim).filter(|s| !s.is_empty());
    let hub_sha = wasm_meta
        .get("sha256")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let expected_sha256 = match (caller_sha, hub_sha) {
        (Some(caller), Some(hub)) => {
            if !crate::packages_store::is_valid_sha256(caller) {
                return Err(Error::validation(
                    "wasm_sha256_invalid",
                    format!(
                        "Expected SHA-256 {caller:?} is not a valid 64-character lowercase hex digest."
                    ),
                ));
            }
            if caller != hub {
                return Err(Error::validation(
                    "wasm_sha256_mismatch",
                    format!(
                        "Requested SHA-256 {caller} does not match Hub release digest {hub}."
                    ),
                ));
            }
            Some(hub.to_owned())
        }
        (None, Some(hub)) => Some(hub.to_owned()),
        (Some(caller), None) => Some(caller.to_owned()),
        (None, None) => None,
    };

    let wit_version = asked_wit_version
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            wasm_meta
                .get("wit_version")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        });
    let signature = asked_signature
        .filter(|v| !v.is_null())
        .or_else(|| wasm_meta.get("signature").cloned().filter(|v| !v.is_null()));

    Ok((url, expected_sha256, wit_version, signature))
}

fn discover_sibling_interface(wasm_path: &Path) -> Result<PathBuf, Error> {
    let parent = wasm_path.parent().unwrap_or_else(|| Path::new("."));
    for candidate in ["interface.json", "package_interface.json"] {
        let path = parent.join(candidate);
        if path.exists() {
            return Ok(path);
        }
    }
    Err(Error::validation(
        "package_interface_missing",
        format!(
            "No interface.json or package_interface.json found next to {}; pass `interface_path` or `package_interface`.",
            wasm_path.display()
        ),
    ))
}

/// Allowlist for `.wasm` download URLs (checked both on the initial URL and on every redirect hop).
fn is_allowed_wasm_url(parsed: &url::Url) -> bool {
    match parsed.scheme() {
        "https" => parsed.host().is_some(),
        "http" => match parsed.host() {
            Some(url::Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
            Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
            Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
            None => false,
        },
        _ => false,
    }
}

const MAX_WASM_REDIRECT_HOPS: usize = 5;

async fn download_wasm_bounded(url: &str) -> Result<Vec<u8>, Error> {
    let parsed = url::Url::parse(url).map_err(|e| {
        Error::validation("wasm_url_invalid", format!("Invalid .wasm artifact URL: {e}"))
    })?;
    if !is_allowed_wasm_url(&parsed) {
        return Err(Error::forbidden(
            "wasm_url_scheme_refused",
            format!("Refusing disallowed .wasm download URL: {url}"),
        ));
    }

    let redirect_policy = reqwest::redirect::Policy::custom(|attempt| {
        if attempt.previous().len() >= MAX_WASM_REDIRECT_HOPS {
            return attempt.error("too many redirects while fetching .wasm artifact");
        }
        if !is_allowed_wasm_url(attempt.url()) {
            let bad_url = attempt.url().to_string();
            return attempt.error(format!(
                "refused redirect to disallowed .wasm download URL: {bad_url}"
            ));
        }
        attempt.follow()
    });

    let client = reqwest::Client::builder()
        .timeout(WASM_DOWNLOAD_TIMEOUT)
        .redirect(redirect_policy)
        .build()
        .map_err(|e| Error::internal("wasm_http_client", e.to_string()))?;
    let response = client
        .get(parsed)
        .send()
        .await
        .map_err(|e| Error::unavailable("wasm_download_failed", format!("Failed to fetch .wasm artifact: {e}")))?;
    if !response.status().is_success() {
        return Err(Error::unavailable(
            "wasm_download_failed",
            format!("Hub returned HTTP {} while fetching .wasm artifact.", response.status()),
        ));
    }
    if let Some(len) = response.content_length()
        && len > MAX_WASM_BYTES as u64
    {
        return Err(Error::validation(
            "wasm_too_large",
            format!(
                "Remote .wasm artifact is {len} bytes, exceeding the {} MiB maximum.",
                MAX_WASM_BYTES / (1024 * 1024)
            ),
        ));
    }

    let mut out = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| {
            Error::unavailable("wasm_download_failed", format!("Interrupted while reading .wasm artifact: {e}"))
        })?;
        if out.len().saturating_add(chunk.len()) > MAX_WASM_BYTES {
            return Err(Error::validation(
                "wasm_too_large",
                format!(
                    "Remote .wasm artifact exceeded the {} MiB maximum while streaming.",
                    MAX_WASM_BYTES / (1024 * 1024)
                ),
            ));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

/// The tools of each local package `named`, by its path as it's written, and saying they're local: what a project's nodes name,
/// read as the list reads it for every machine (`local_code::read_source`). One that can't be read is left out, and a render says why.
async fn read_local(api: &Arc<Api>, hub: &str, named: Vec<(String, PathBuf)>) -> Vec<Tool> {
    let scope = private_io::current();
    let private = scope.is_some();
    let reads: Vec<_> = named
        .into_iter()
        .map(|(written, path)| (written, reading(api, hub, scope.clone(), path)))
        .collect();
    let now = tokio::time::Instant::now() + LOCAL_NOW;
    let mut tools = vec![];
    for (written, read) in reads {
        let Ok(Some(described)) = tokio::time::timeout_at(now, read).await else {
            continue;
        };
        let (package, document) = match described {
            Ok(described) => described,
            Err(why) => {
                if !private {
                    tracing::warn!("{written} isn't listed: {}", why.message);
                }
                continue;
            }
        };
        let Ok(interface) = Interface::parse(&document) else {
            continue;
        };
        tools.extend(
            tool::tools_of(&package, "local", &interface, "")
                .into_iter()
                .map(|tool| Tool {
                    id: format!("{written}/{}", tool.function),
                    package: written.clone(),
                    installs: Some(package.clone()),
                    local: true,
                    ..tool
                }),
        );
    }
    tools
}

/// One reading of local code, shared by every list that asks for it while it goes: none if it ended without an answer.
type Reading = futures_util::future::Shared<
    futures_util::future::BoxFuture<'static, Option<Result<(String, Value), Error>>>,
>;

/// The readings going, by project, Hub and path.
static READING: LazyLock<Mutex<HashMap<(Option<String>, String, PathBuf), Reading>>> =
    LazyLock::new(Mutex::default);

fn reading(
    api: &Arc<Api>,
    hub: &str,
    scope: Option<private_io::Scope>,
    path: PathBuf,
) -> Reading {
    use futures_util::FutureExt as _;
    let key = (
        scope.as_ref().map(|scope| scope.storage.project_id.clone()),
        hub.to_owned(),
        path.clone(),
    );
    let mut going = READING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(read) = going.get(&key) {
        return read.clone();
    }
    let (api, hub, began, held) = (api.clone(), hub.to_owned(), Instant::now(), key.clone());
    let task = tokio::spawn(private_io::context(scope.clone(), async move {
        let root = scope
            .as_ref()
            .map(|scope| vault::logical(&scope.storage.view_root));
        let (_turn, admitted) = loop {
            let turn = LOCAL_READS.acquire().await;
            let Some(root) = &root else {
                break (turn, None);
            };
            match vault::try_admit_root(root)? {
                Some(read) => break (turn, Some(read)),
                None => {
                    drop(turn);
                    drop(vault::admit_root(root).await?);
                }
            }
        };
        let code = staged(&api, &path);
        drop(admitted);
        Box::pin(local_code::read_source(&api, &code?, &hub)).await
    }));
    let read = async move {
        let described = task.await.ok();
        READING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&held);
        if began.elapsed() >= LOCAL_NOW
            && described
                .as_ref()
                .is_some_and(|read| read.as_ref().is_ok_and(|(_, doc)| Interface::parse(doc).is_ok()))
        {
            crate::events::tools_changed();
        }
        described
    }
    .boxed()
    .shared();
    tokio::spawn(read.clone());
    going.insert(key, read.clone());
    read
}

fn staged(api: &Api, path: &Path) -> Result<api::code::LocalCode, Error> {
    local_code::own(api, path)
}

const LOCAL_NOW: Duration = Duration::from_millis(250);
static LOCAL_READS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);

/// Whether every word of `q` is in `tool`'s package name, title, or label.
fn says(tool: &Tool, q: &str) -> bool {
    let text = format!("{} {} {}", tool.package, tool.package_title, tool.label).to_lowercase();
    q.to_lowercase()
        .split_whitespace()
        .all(|word| text.contains(word))
}

/// A Hub's one spelling.
pub(crate) fn canonical(hub: &str) -> String {
    Origin::parse(hub).map_or_else(|_| hub.to_owned(), String::from)
}

/// What a box of `tool` asks for, read as `read` reads it. None: it can't be read.
pub(crate) async fn fields_of(api: &Arc<Api>, tool: &str, dir: &Path) -> Option<Vec<tool::ToolField>> {
    tool_of(api, tool, dir).await.ok().map(|held| held.fields)
}

/// `tool` as Calcifer declares it itself, with no package read: the Edit or Auto. None: its package declares it.
pub(crate) fn declared_here(tool: &str) -> Option<Tool> {
    declared_here_for_kind(tool, None)
}

/// `tool` as Calcifer declares it itself, specializing `cozy/auto` to `kind` (`"image"`, `"video"`, or `"audio"`).
pub(crate) fn declared_here_for_kind(tool: &str, kind: Option<&str>) -> Option<Tool> {
    let plain = api::calcifer::node::plain(tool.trim()).trim_start_matches("_/");
    if plain == tool::EDIT {
        return Some(tool::edit());
    }
    if plain == tool::AUTO {
        return Some(tool::auto_tool(kind.unwrap_or("image")));
    }
    None
}

/// Only declarations already available to Calcifer. A miss never describes a Hub target
/// or stages a checkout. Keep this first part of `tool_of` available to offline project reads.
pub(crate) fn installed_tool(api: &Api, tool: &str) -> Option<Tool> {
    installed_tool_for_kind(api, tool, None)
}

/// Offline declaration lookup specializing `cozy/auto` to `kind` (`"image"`, `"video"`, or `"audio"`).
pub(crate) fn installed_tool_for_kind(api: &Api, tool: &str, kind: Option<&str>) -> Option<Tool> {
    declared_here_for_kind(tool, kind)
        .or_else(|| api.packages.tool_of(tool))
        .or_else(|| {
            if checkout::named(tool).is_none() {
                builtins::tool_of(tool)
            } else {
                None
            }
        })
}

/// `tool` as `GET /v1/tools` lists it, resolved from `cozy/edit`, installed `.wasm` packages,
/// embedded built-in Strassen/LLM packages, or local code / Hub target description.
pub(crate) async fn tool_of(api: &Arc<Api>, tool: &str, dir: &Path) -> Result<Tool, Error> {
    if let Some(installed) = installed_tool(api, tool) {
        return Ok(installed);
    }
    let hub = api.machines.hubs.default_origin();
    let found = target::describe(api, &hub, tool, None, Some(dir), &runs::default_on(api)).await?;
    let interface = Interface::parse(&found.interface).map_err(|why| {
        Error::new(
            Kind::Unavailable,
            "package_interface_invalid",
            format!("{tool}: {why}"),
        )
    })?;
    let Some(function) = found
        .function
        .as_deref()
        .or(target::only_function(&interface))
        .map(str::to_owned)
    else {
        let functions = interface
            .public()
            .iter()
            .map(|name| format!("{}/{name}", shown(&found.package)))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Error::new(
            Kind::Usage,
            "tool_names_no_function",
            format!("{tool} is a package, not a tool. Pick one of its functions: {functions}."),
        ));
    };
    tool::tools_of(&found.package, &found.release, &interface, &found.summary)
        .into_iter()
        .find(|held| held.function == function)
        .ok_or_else(|| {
            Error::new(
                Kind::Usage,
                "tool_not_a_tool",
                format!(
                    "{tool} isn't a tool: its function has no @app.tool, or makes nothing a box can show."
                ),
            )
        })
}

/// A box's model choices, bound as a run binds them, refused where their slot can't take them (`checkpoints::check_choices`).
pub(crate) async fn validate_models(
    api: &Arc<Api>,
    target: &str,
    dir: &Path,
    fields: &Map<String, Value>,
) -> Result<(), Error> {
    if tool::is_auto(target) {
        return Ok(());
    }
    let hub = api.machines.hubs.default_origin();
    let resolved = if let Ok(parsed) = Published::parse(api::calcifer::node::plain(target.trim()))
        && let Some((_, interface)) = api.packages.interface_of(&parsed.package)
    {
        Some((interface, parsed.function))
    } else if checkout::named(target).is_none()
        && let Ok(parsed) = Published::parse(api::calcifer::node::plain(target.trim()))
        && let Some(builtin) = builtins::find(&parsed.package)
    {
        Some((builtin.interface(), parsed.function))
    } else if let Ok(found) =
        runs::target::describe(api, &hub, target, None, Some(dir), &runs::default_on(api)).await
    {
        Interface::parse(&found.interface)
            .ok()
            .map(|interface| (interface, found.function))
    } else {
        None
    };

    let Some((interface, function)) = resolved else {
        return Ok(());
    };
    let Some(function) = function.as_deref().or(target::only_function(&interface)) else {
        return Ok(());
    };
    let Some(callable) = interface.callables.iter().find(|c| c.name == function) else {
        return Ok(());
    };
    let mut document: Map<String, Value> = ["models", "lora"]
        .into_iter()
        .filter_map(|field| {
            fields
                .get(field)
                .filter(|value| !value.is_null())
                .map(|value| (field.to_owned(), value.clone()))
        })
        .collect();
    let mut choices = Choices::new(target, function, &callable.models, interface.call_slots(callable));
    choices.take(&mut document)?;
    let choices = choices.into_choices();
    choices::wire(&choices)?;
    crate::hub::checkpoints::check_choices(
        api,
        &hub,
        &crate::hub::checkpoints::slots_of(&interface, callable),
        &choices,
    )
    .await
}

/// What `tool` makes (`image`, `video`, `audio` or `text`) and what a new box of it is called.
pub(crate) async fn read(api: &Arc<Api>, tool: &str, dir: &Path) -> Result<(String, String), Error> {
    if let Some(own) = declared_here(tool) {
        return Ok((own.makes, own.name));
    }
    if let Some(wasm) = api.packages.tool_of(tool) {
        return Ok((wasm.makes, wasm.name));
    }
    if checkout::named(tool).is_none()
        && let Some(builtin) = builtins::tool_of(tool)
    {
        return Ok((builtin.makes, builtin.name));
    }
    let hub = api.machines.hubs.default_origin();
    let found = target::describe(api, &hub, tool, None, Some(dir), &runs::default_on(api)).await?;
    let interface = Interface::parse(&found.interface).map_err(|why| {
        Error::new(
            Kind::Unavailable,
            "package_interface_invalid",
            format!("{tool}: {why}"),
        )
    })?;
    let package = shown(&found.package);
    let name = found
        .function
        .as_deref()
        .map(str::to_owned)
        .or_else(|| target::only_function(&interface).map(str::to_owned));
    let Some(name) = name else {
        let functions = interface
            .public()
            .iter()
            .map(|name| format!("{package}/{name}"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Error::new(
            Kind::Usage,
            "tool_names_no_function",
            format!("{tool} is a package, not a tool. Pick one of its functions: {functions}."),
        )
        .next(format!("cozy run {package}")));
    };
    let callable = interface
        .callables
        .iter()
        .find(|callable| callable.name == name);
    let made = callable.and_then(|callable| {
        Some((
            tool::makes(callable)?.to_owned(),
            tool::box_name(&package, callable),
        ))
    });
    made.ok_or_else(|| {
        Error::new(
            Kind::Usage,
            "tool_makes_no_media",
            format!("{package}/{name} doesn't make an image, a video, a sound or text."),
        )
        .next("cozy package ls")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::response::IntoResponse;
    use serde_json::json;

    fn test_api() -> (tempfile::TempDir, Arc<Api>) {
        let root = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(root.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let config = api::config::Config::default();
        let machines = crate::machines::Machines::start(calcifer.clone(), home, root.path(), &config);
        machines.close();
        let api = Api::new(calcifer, machines, "toolbox-wasm-test");
        (root, api)
    }

    fn sample_wasm() -> Vec<u8> {
        vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]
    }

    fn sample_interface() -> Value {
        json!({
            "format": "cozy.package.interface/1",
            "application": "acme_filter:app",
            "entrypoints": [{
                "name": "apply",
                "tool": { "label": "Acme Filter", "named": "filter" },
                "description": "Custom Wasm image filter",
                "request": {
                    "fields": [
                        { "name": "prompt", "type": "str", "wire": "required" }
                    ]
                },
                "result": {
                    "fields": [
                        { "name": "image", "type": { "asset": "image" } }
                    ]
                },
                "invocable": {
                    "module": "acme_filter",
                    "export": "apply"
                }
            }]
        })
    }

    #[tokio::test]
    async fn tools_lists_installed_only_and_retires_tools_list_loudly() {
        let (_root, api) = test_api();

        // GET /v1/tools includes cozy/edit + embedded built-in Strassen/LLM tools only.
        let Json(Tools { tools }) = list_tools(&api, Asked::default()).await.unwrap();
        assert!(tools.iter().any(|t| t.id == tool::EDIT));
        assert!(tools.iter().any(|t| t.id == "flux-2/image"));
        assert!(tools.iter().any(|t| t.id == "qwen-image-2/image"));
        assert!(tools.iter().any(|t| t.id == "minimax-h3/generate"));
        assert!(tools.iter().any(|t| t.id == "hidream-o1/generate"));
        assert!(tools.iter().any(|t| t.id == "qwen3/write"));

        // Legacy uninstalled Tier-3 Python packages must NEVER appear in GET /v1/tools.
        for legacy in ["ideogram-4", "qwen-image", "seedvr2"] {
            assert!(
                !tools.iter().any(|t| t.package == legacy),
                "uninstalled legacy package {legacy} leaked into GET /v1/tools"
            );
        }

        // POST /v1/tools/list fails loudly with HTTP 410 Gone (Working Rule #2).
        let refusal = change(State(api.clone()), Ok(Bytes::from_static(b"{}")))
            .await
            .unwrap_err();
        assert_eq!(refusal.0.code, "tool_list_retired");
        assert_eq!(refusal.0.http_status(), 410);
        let response = refusal.into_response();
        assert_eq!(response.status(), axum::http::StatusCode::GONE);
    }

    #[tokio::test]
    async fn install_and_uninstall_wasm_package_updates_tools_and_refuses_builtins() {
        let (root, api) = test_api();

        // Stage a local .wasm + sibling interface.json.
        let src_dir = root.path().join("local-plugin");
        std::fs::create_dir_all(&src_dir).unwrap();
        let wasm_path = src_dir.join("module.wasm");
        std::fs::write(&wasm_path, sample_wasm()).unwrap();
        std::fs::write(
            src_dir.join("interface.json"),
            serde_json::to_vec(&sample_interface()).unwrap(),
        )
        .unwrap();

        let body = serde_json::to_vec(&json!({
            "package": "acme/filter",
            "version": "0.3.0",
            "summary": "Acme Wasm Filter",
            "path": wasm_path.to_string_lossy(),
        }))
        .unwrap();
        let Json(installed) = install_package(State(api.clone()), Ok(Bytes::from(body)))
            .await
            .unwrap();
        assert_eq!(installed.package, "acme/filter");
        assert_eq!(installed.source, tool::PackageSource::Wasm);
        assert_eq!(installed.tools, vec!["acme/filter/apply"]);
        let sha = installed.sha256.clone().expect("wasm sha256");

        // Appears in GET /v1/packages/installed and GET /v1/tools.
        let Json(all_installed) = installed_packages(State(api.clone())).await.unwrap();
        assert!(all_installed.packages.iter().any(|p| p.package == "acme/filter"));
        assert!(all_installed.packages.iter().any(|p| p.package == "_/flux-2" && !p.removable));

        let Json(Tools { tools }) = list_tools(&api, Asked::default()).await.unwrap();
        assert!(tools.iter().any(|t| t.id == "acme/filter/apply"));

        // Offline tool_of / read resolve both built-in and installed .wasm tools.
        let resolved_wasm = tool_of(&api, "acme/filter/apply", root.path()).await.unwrap();
        assert_eq!(resolved_wasm.makes, "image");
        let (makes, name) = read(&api, "flux-2/image", root.path()).await.unwrap();
        assert_eq!(makes, "image");
        assert!(!name.is_empty());

        // Built-in uninstall is loudly refused with HTTP 409 Conflict.
        let err = uninstall_package(
            State(api.clone()),
            AxumPath(("_".to_owned(), "flux-2".to_owned())),
        )
        .await
        .unwrap_err();
        assert_eq!(err.0.code, "builtin_package_cannot_uninstall");
        assert_eq!(err.0.http_status(), 409);

        // Uninstalling the .wasm package GCs its blob dir and removes it from GET /v1/tools.
        let Json(removed) = uninstall_package(
            State(api.clone()),
            AxumPath(("acme".to_owned(), "filter".to_owned())),
        )
        .await
        .unwrap();
        assert_eq!(removed.package, "acme/filter");
        assert_eq!(removed.sha256, sha);
        assert!(removed.removed_blob);

        let Json(Tools { tools: after }) = list_tools(&api, Asked::default()).await.unwrap();
        assert!(!after.iter().any(|t| t.id == "acme/filter/apply"));
    }

    #[test]
    fn wasm_artifact_required_returns_http_422() {
        let err = wasm_artifact_required_error("_/ideogram-4", "0.13.1");
        assert_eq!(err.code, "wasm_artifact_required");
        assert_eq!(err.http_status(), 422);
        let resp = Refusal(err).into_response();
        assert_eq!(resp.status(), axum::http::StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[test]
    fn hub_wasm_metadata_rejects_empty_sha256_bypass_and_mismatch() {
        let hub_sha = "a".repeat(64);
        let other_sha = "b".repeat(64);
        let wasm_meta = json!({
            "url": "https://cdn.tensorhub.com/acme/filter/0.1.0/module.wasm",
            "sha256": hub_sha,
            "wit_version": "strassen:v1@0.1.0"
        });

        // Empty or whitespace caller sha256/wit_version MUST NOT bypass Hub metadata.
        let (url, sha, wit, _) = resolve_hub_wasm_metadata(
            "acme/filter",
            "0.1.0",
            &wasm_meta,
            Some("   "),
            Some(""),
            None,
        )
        .unwrap();
        assert_eq!(url, "https://cdn.tensorhub.com/acme/filter/0.1.0/module.wasm");
        assert_eq!(sha.as_deref(), Some(hub_sha.as_str()));
        assert_eq!(wit.as_deref(), Some("strassen:v1@0.1.0"));

        // Matching caller sha256 succeeds.
        let (_, sha, _, _) = resolve_hub_wasm_metadata(
            "acme/filter",
            "0.1.0",
            &wasm_meta,
            Some(&hub_sha),
            None,
            None,
        )
        .unwrap();
        assert_eq!(sha.as_deref(), Some(hub_sha.as_str()));

        // Disagreeing caller sha256 fails loudly instead of overriding Hub digest.
        let err = resolve_hub_wasm_metadata(
            "acme/filter",
            "0.1.0",
            &wasm_meta,
            Some(&other_sha),
            None,
            None,
        )
        .unwrap_err();
        assert_eq!(err.code, "wasm_sha256_mismatch");
    }

    #[test]
    fn wasm_download_url_allowlist_supports_ipv6_loopback_and_blocks_ssrf() {
        for ok in [
            "https://cdn.tensorhub.com/acme/filter/module.wasm",
            "http://127.0.0.1:8080/module.wasm",
            "http://localhost:8080/module.wasm",
            "http://[::1]:8080/module.wasm",
        ] {
            let parsed = url::Url::parse(ok).unwrap();
            assert!(is_allowed_wasm_url(&parsed), "expected allowed URL: {ok}");
        }
        for bad in [
            "http://169.254.169.254/latest/meta-data",
            "http://example.com/module.wasm",
            "file:///etc/passwd",
            "ftp://cdn.tensorhub.com/module.wasm",
        ] {
            let parsed = url::Url::parse(bad).unwrap();
            assert!(!is_allowed_wasm_url(&parsed), "expected refused URL: {bad}");
        }
    }

    #[tokio::test]
    async fn download_wasm_bounded_blocks_disallowed_redirect_and_allows_loopback_redirect() {
        use axum::{Router, http::StatusCode, response::Redirect, routing::get};

        let wasm = sample_wasm();
        let wasm_body = wasm.clone();
        let app = Router::new()
            .route(
                "/ssrf",
                get(|| async { Redirect::temporary("http://169.254.169.254/latest/meta-data") }),
            )
            .route(
                "/ok-redirect",
                get(|| async { Redirect::temporary("/module.wasm") }),
            )
            .route(
                "/module.wasm",
                get(move || {
                    let body = wasm_body.clone();
                    async move { (StatusCode::OK, body) }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // Allowed loopback redirect succeeds and returns the exact Wasm bytes.
        let downloaded = download_wasm_bounded(&format!("http://{addr}/ok-redirect"))
            .await
            .unwrap();
        assert_eq!(downloaded, wasm);

        // Redirect to link-local metadata IP is blocked by redirect policy.
        let err = download_wasm_bounded(&format!("http://{addr}/ssrf"))
            .await
            .unwrap_err();
        assert_eq!(err.code, "wasm_download_failed");

        server.abort();
    }

    #[test]
    fn build_tool_catalog_filters_by_kind_and_joins_expert_metadata() {
        let mut tools = builtins::tools();
        tools.push(tool::edit());
        let sdxl_default = tools
            .iter()
            .find(|t| t.id == "sdxl/image")
            .and_then(|t| t.model.as_ref())
            .and_then(|m| m.default.clone())
            .expect("sdxl/image has a default model");
        let sdxl_slug = canonical_model_slug(&sdxl_default).expect("valid hub slug");

        let sdxl_expert = api::calcifer::hub::ModelExpert {
            summary: Some("Photorealistic and artistic SDXL base".into()),
            capabilities: vec!["t2i".into()],
            styles: vec!["photoreal".into()],
            prompting: Some(api::calcifer::hub::ModelExpertPrompting {
                dialect: Some("natural".into()),
                rules: Some("Keep prompts crisp for CLIP.".into()),
                supports_negative_prompt: Some(true),
                default_negative_prompt: Some("blurry, low quality".into()),
                avoid: vec!["8k".into()],
            }),
            recommended: Some(api::calcifer::hub::ModelExpertRecommended {
                cfg: Some(7.0),
                steps: Some(30),
                megapixels: Some(1.0),
                aspect_ratios: vec!["1:1".into(), "3:4".into()],
            }),
        };

        let entries = vec![
            crate::hub::models::CatalogModelEntry {
                model: shown(&sdxl_slug),
                role: Some("model".into()),
                family: Some("sdxl".into()),
                tags: vec!["sdxl".into()],
                triggers: vec![],
                strength: None,
                expert: Some(sdxl_expert.clone()),
            },
            crate::hub::models::CatalogModelEntry {
                model: "crody/nova-anime-xl".into(),
                role: Some("model".into()),
                family: Some("sdxl".into()),
                tags: vec!["anime".into(), "dialect-illustrious".into()],
                triggers: vec![],
                strength: None,
                expert: Some(api::calcifer::hub::ModelExpert {
                    summary: Some("Cel-shaded anime SDXL checkpoint".into()),
                    capabilities: vec!["t2i".into()],
                    styles: vec!["anime".into()],
                    ..Default::default()
                }),
            },
            crate::hub::models::CatalogModelEntry {
                model: "studio/cinematic-motion".into(),
                role: Some("model".into()),
                family: Some("minimax-h3".into()),
                tags: vec!["video".into()],
                triggers: vec![],
                strength: None,
                expert: Some(api::calcifer::hub::ModelExpert {
                    summary: Some("Cinematic video model".into()),
                    capabilities: vec!["t2v".into(), "ref2v".into()],
                    ..Default::default()
                }),
            },
            crate::hub::models::CatalogModelEntry {
                model: "studio/ink-lora".into(),
                role: Some("lora".into()),
                family: Some("sdxl".into()),
                tags: vec!["ink".into()],
                triggers: vec!["ink_lines".into()],
                strength: Some(0.8),
                expert: Some(api::calcifer::hub::ModelExpert {
                    summary: Some("Clean ink lineart LoRA".into()),
                    styles: vec!["illustration".into()],
                    ..Default::default()
                }),
            },
        ];

        // Full catalog includes all kinds, checkpoints, and LoRAs.
        let full = build_tool_catalog(&tools, &entries, None);
        assert!(full.tools.iter().any(|t| t.id == "sdxl/image"));
        assert!(full.tools.iter().any(|t| t.id == "minimax-h3/generate"));
        assert_eq!(full.checkpoints.len(), 3);
        assert_eq!(full.loras.len(), 1);

        // Expert metadata is joined onto sdxl/image via its default checkpoint ref.
        let sdxl_tool = full.tools.iter().find(|t| t.id == "sdxl/image").unwrap();
        assert!(sdxl_tool.supports_negative_prompt);
        assert_eq!(sdxl_tool.lineage.as_deref(), Some("sdxl:base"));
        assert_eq!(sdxl_tool.expert.as_ref(), Some(&sdxl_expert));
        assert!(!sdxl_tool.slots.is_empty());
        assert!(!sdxl_tool.fields.is_empty());
        let nova = full
            .checkpoints
            .iter()
            .find(|c| c.model == "crody/nova-anime-xl")
            .unwrap();
        assert_eq!(nova.lineage.as_deref(), Some("sdxl:illustrious"));

        // Filtering by `kind = Some("image")` keeps image tools and SDXL checkpoints/LoRAs,
        // and excludes video tools and video-only checkpoints.
        let images = build_tool_catalog(&tools, &entries, Some("image"));
        assert!(images.tools.iter().all(|t| t.makes == "image"));
        assert!(!images.tools.iter().any(|t| t.id == "minimax-h3/generate"));
        assert!(
            images
                .checkpoints
                .iter()
                .any(|c| c.model == "crody/nova-anime-xl")
        );
        assert!(
            !images
                .checkpoints
                .iter()
                .any(|c| c.model == "studio/cinematic-motion")
        );
        assert_eq!(images.loras.len(), 1);
        assert_eq!(images.loras[0].triggers, vec!["ink_lines".to_owned()]);
        assert_eq!(images.loras[0].strength, Some(0.8));

        // Filtering by `kind = Some("video")` keeps video tools and video checkpoints.
        let videos = build_tool_catalog(&tools, &entries, Some("video"));
        assert!(videos.tools.iter().all(|t| t.makes == "video"));
        assert!(
            videos
                .checkpoints
                .iter()
                .any(|c| c.model == "studio/cinematic-motion")
        );
        assert!(videos.loras.is_empty());
    }
}
