//! `cozy dataset`: browse, push, clone from Hugging Face, pull, publish, unpublish, and delete
//! TensorHub Datasets through Calcifer (`cl-1369`).
//!
//! All dataset operations talk exclusively to Calcifer:
//! - `push` & `clone` upload file blobs and the canonical `DatasetTree` via Calcifer's single
//!   upload protocol (`PUT /v1/files/sha256:<hex>`), then commit via `POST /v1/datasets/{org}/{name}/push`.
//! - `pull` resolves & populates Calcifer's store via `POST /v1/datasets/{org}/{name}/pull` and
//!   writes the destination by ranged `GET /v1/datasets/blobs/{sha256}` with SHA-256 verification.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use api::error::{Error, Kind};
use api::hub::datasets::{
    DEFAULT_CONCURRENCY, DatasetCard, DatasetDeleted, DatasetRef, DatasetRelease, DatasetSearch,
    DatasetSource, DatasetTarget, DatasetTree, DatasetTreeFile, DatasetUnpublished,
    LocalDatasetCas, PullResult, PushResult, guess_media_type, matches_path_filters,
    normalize_sha256, parse_org_name, scan_local_directory, validate_dataset_path,
};
use api::ids::Digest;
use clap::Subcommand;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Mutex, Semaphore};

use crate::Context;
use crate::calcifer_client::path;
use crate::output::{self, Record, Table};
use crate::send::Sender;

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    #[command(subcommand)]
    verb: Verb,
}

#[derive(Subcommand, Debug)]
enum Verb {
    /// List and search datasets on TensorHub.
    #[command(alias = "list")]
    Ls(Ls),
    /// Show a dataset card, releases, and snapshots.
    Show(Show),
    /// Push a local directory as an immutable dataset snapshot (optionally publishing a release).
    Push(Push),
    /// Clone a Hugging Face dataset repository into TensorHub Datasets with pinned provenance.
    Clone(CloneArgs),
    /// Pull and materialize a dataset snapshot into a local directory via local CAS deduplication.
    Pull(Pull),
    /// Publish a dataset release pointing to a committed snapshot.
    Publish(Publish),
    /// Make a dataset's public releases (or a named release) private while retaining snapshots.
    Unpublish(Unpublish),
    /// Delete a dataset, release, or unreleased snapshot from TensorHub.
    Delete(Delete),
}

#[derive(clap::Args, Debug)]
struct Ls {
    /// Filter datasets by search query.
    #[arg(long, short = 'q', value_name = "QUERY")]
    query: Option<String>,
    /// Optional positional search words (combined if `--query` is not set).
    #[arg(value_name = "TERMS")]
    terms: Vec<String>,
    /// Require this tag. Repeat for multiple tags.
    #[arg(long = "tag", value_name = "TAG")]
    tags: Vec<String>,
    /// Exclude this tag. Repeat for multiple tags.
    #[arg(long = "no-tag", value_name = "TAG")]
    no_tags: Vec<String>,
    /// Datasets per page (1-100).
    #[arg(long, default_value_t = 20)]
    limit: u32,
    /// Skip this many matching datasets.
    #[arg(long, default_value_t = 0)]
    offset: u32,
}

#[derive(clap::Args, Debug)]
struct Show {
    /// Dataset identifier (`<org>/<name>`).
    #[arg(value_name = "ORG/NAME")]
    dataset: String,
}

#[derive(clap::Args, Debug)]
struct Push {
    /// Local directory containing dataset files to upload.
    #[arg(value_name = "LOCAL_DIR")]
    local_dir: PathBuf,
    /// Destination dataset (`<org>/<name>`).
    #[arg(value_name = "ORG/NAME")]
    dataset: String,
    /// Immediately publish this version label pointing to the new snapshot (e.g. `1.0.0`).
    #[arg(long, value_name = "VERSION")]
    publish: Option<String>,
    /// Set dataset description metadata.
    #[arg(long, value_name = "TEXT")]
    description: Option<String>,
    /// Set SPDX license identifier (e.g. `MIT`, `CC-BY-4.0`).
    #[arg(long, value_name = "LICENSE")]
    license: Option<String>,
    /// Add a discovery tag. Repeat for multiple tags.
    #[arg(long = "tag", value_name = "TAG")]
    tags: Vec<String>,
    /// Maximum concurrent blob uploads (1-32).
    #[arg(long, default_value_t = DEFAULT_CONCURRENCY)]
    concurrency: usize,
}

#[derive(clap::Args, Debug)]
struct CloneArgs {
    /// Hugging Face dataset source (`hf://datasets/<org>/<repo>[@<rev>][/<path>]` or `https://huggingface.co/datasets/...`).
    #[arg(value_name = "SOURCE")]
    source: String,
    /// Destination TensorHub dataset (`<org>/<name>`).
    #[arg(value_name = "ORG/NAME")]
    dataset: String,
    /// Only include files matching this glob pattern (e.g. `*.parquet`, `train/**/*.png`). Repeat for multiple patterns.
    #[arg(long = "include", value_name = "GLOB")]
    include: Vec<String>,
    /// Immediately publish this version label pointing to the cloned snapshot.
    #[arg(long, value_name = "VERSION")]
    publish: Option<String>,
    /// Set dataset description metadata.
    #[arg(long, value_name = "TEXT")]
    description: Option<String>,
    /// Set SPDX license identifier.
    #[arg(long, value_name = "LICENSE")]
    license: Option<String>,
    /// Add a discovery tag. Repeat for multiple tags.
    #[arg(long = "tag", value_name = "TAG")]
    tags: Vec<String>,
    /// Maximum concurrent file transfers (1-32).
    #[arg(long, default_value_t = DEFAULT_CONCURRENCY)]
    concurrency: usize,
}

#[derive(clap::Args, Debug)]
struct Pull {
    /// Dataset reference (`<org>/<name>`, `<org>/<name>@<release>`, or `<org>/<name>@sha256:<hex>`).
    #[arg(value_name = "ORG/NAME[@REV]")]
    dataset: String,
    /// Destination directory to materialize files into (defaults to the local dataset cache snapshot path).
    #[arg(long, value_name = "DIR")]
    to: Option<PathBuf>,
    /// Only pull files matching this exact path or directory prefix ending in `/` (e.g. `train/`). Repeat for multiple paths.
    #[arg(long = "path", value_name = "PREFIX")]
    paths: Vec<String>,
    /// Maximum concurrent object downloads (1-32).
    #[arg(long, default_value_t = DEFAULT_CONCURRENCY)]
    concurrency: usize,
}

#[derive(clap::Args, Debug)]
struct Publish {
    /// Dataset identifier (`<org>/<name>`).
    #[arg(value_name = "ORG/NAME")]
    dataset: String,
    /// Release version label (e.g. `1.0.0`).
    #[arg(value_name = "VERSION")]
    version: String,
    /// Snapshot digest to release (`sha256:<64 hex>`).
    #[arg(long, value_name = "SHA256")]
    snapshot: String,
}

#[derive(clap::Args, Debug)]
struct Unpublish {
    /// Dataset (`<org>/<name>`) or specific release (`<org>/<name>@<version>`).
    #[arg(value_name = "ORG/NAME[@VERSION]")]
    dataset: String,
}

#[derive(clap::Args, Debug)]
struct Delete {
    /// Dataset (`<org>/<name>`), release (`<org>/<name>@<version>`), or snapshot (`<org>/<name>@sha256:<hex>`).
    #[arg(value_name = "ORG/NAME[@REV]")]
    dataset: String,
}

#[derive(Serialize)]
struct ListParams<'a> {
    hub: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    q: Option<&'a str>,
    #[serde(skip_serializing_if = "String::is_empty")]
    tag: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    no_tag: String,
    limit: u32,
    offset: u32,
}

#[derive(Serialize)]
struct HubParam<'a> {
    hub: &'a str,
}

#[derive(Deserialize)]
struct PullAnswer {
    dataset: String,
    release: Option<String>,
    snapshot: String,
    snapshot_sha256: String,
    tree: DatasetTree,
    total_files: usize,
    total_bytes: u64,
    downloaded_objects: usize,
    downloaded_bytes: u64,
    cached_objects: usize,
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    match args.verb {
        Verb::Ls(args) => ls(ctx, args).await,
        Verb::Show(args) => show(ctx, args).await,
        Verb::Push(args) => push(ctx, args).await,
        Verb::Clone(args) => clone_hf(ctx, args).await,
        Verb::Pull(args) => pull(ctx, args).await,
        Verb::Publish(args) => publish(ctx, args).await,
        Verb::Unpublish(args) => unpublish(ctx, args).await,
        Verb::Delete(args) => delete(ctx, args).await,
    }
}

fn usage(code: &str, message: impl Into<String>) -> Error {
    Error::new(Kind::Usage, code, message)
}

async fn ls(ctx: &Context, args: Ls) -> Result<ExitCode, Error> {
    let calcifer = ctx.calcifer().await?;
    let query = args.query.or_else(|| {
        let joined = args.terms.join(" ");
        (!joined.trim().is_empty()).then_some(joined)
    });
    let limit = output::at_most("--limit", args.limit, 100);
    let result: DatasetSearch = calcifer
        .get_query(
            "/v1/datasets",
            &ListParams {
                hub: ctx.hub().as_str(),
                q: query.as_deref(),
                tag: args.tags.join(","),
                no_tag: args.no_tags.join(","),
                limit,
                offset: args.offset,
            },
        )
        .await?;

    if ctx.json {
        output::json(&result);
        return Ok(ExitCode::SUCCESS);
    }

    if result.datasets.is_empty() {
        output::say(ctx, "No datasets found.");
        return Ok(ExitCode::SUCCESS);
    }

    let mut table = Table::new(
        ctx,
        ["dataset", "releases", "snapshots", "visibility", "license", "description"],
    );
    for ds in &result.datasets {
        let id = format!("{}/{}", ds.org, ds.name);
        let vis = if ds.private { "private" } else { "public" };
        let desc = if ds.description.len() > 60 && !ctx.full {
            format!("{}...", &ds.description[..ds.description.floor_char_boundary(57)])
        } else {
            ds.description.clone()
        };
        table = table.row([
            id,
            ds.releases.to_string(),
            ds.snapshots.to_string(),
            vis.to_owned(),
            ds.license.clone(),
            desc,
        ]);
    }
    table
        .note(format!(
            "Showing {} of {} dataset(s).",
            result.datasets.len(),
            result.search.total
        ))
        .print();
    Ok(ExitCode::SUCCESS)
}

async fn show(ctx: &Context, args: Show) -> Result<ExitCode, Error> {
    let (org, name) = parse_org_name(&args.dataset)
        .map_err(|e| usage("dataset_ref_invalid", e).next("cozy dataset show <org>/<name>"))?;
    let calcifer = ctx.calcifer().await?;
    let card: DatasetCard = calcifer
        .get_query(
            &path(&["v1", "datasets", &org, &name]),
            &HubParam {
                hub: ctx.hub().as_str(),
            },
        )
        .await?;

    if ctx.json {
        output::json(&card);
        return Ok(ExitCode::SUCCESS);
    }

    let ds = &card.dataset;
    let mut rec = Record::new()
        .field("dataset", format!("{}/{}", ds.org, ds.name))
        .field("visibility", if ds.private { "private" } else { "public" });
    if !ds.description.is_empty() {
        rec = rec.field("description", &ds.description);
    }
    if !ds.license.is_empty() {
        rec = rec.field("license", &ds.license);
    }
    if !ds.tags.is_empty() {
        rec = rec.field("tags", ds.tags.join(", "));
    }
    if !ds.created_at.is_empty() {
        rec = rec.field("created", &ds.created_at);
    }
    rec.print(ctx);

    if !card.releases.is_empty() {
        let mut table = Table::new(ctx, ["release", "visibility", "files", "size", "snapshot"]);
        for rel in &card.releases {
            let snap = if ctx.full {
                rel.snapshot.id()
            } else {
                short_digest(&rel.snapshot.id())
            };
            table = table.row([
                rel.version.clone(),
                rel.visibility.clone(),
                rel.file_count.to_string(),
                output::bytes(rel.total_bytes.max(0) as u64),
                snap,
            ]);
        }
        table.note("Releases").print();
    }

    if !card.snapshots.is_empty() {
        let mut table = Table::new(ctx, ["snapshot", "files", "size", "releases", "created"]);
        for snap in &card.snapshots {
            let id = if ctx.full {
                snap.id.clone()
            } else {
                short_digest(&snap.id)
            };
            table = table.row([
                id,
                snap.file_count.to_string(),
                output::bytes(snap.total_bytes.max(0) as u64),
                snap.releases.join(", "),
                snap.created_at.clone(),
            ]);
        }
        table.note("Snapshots").print();
    }
    Ok(ExitCode::SUCCESS)
}

async fn upload_tree_blob(calcifer: &crate::calcifer_client::Client, tree: &DatasetTree) -> Result<String, Error> {
    let (tree_sha, tree_bytes) = tree
        .digest_and_bytes()
        .map_err(|e| Error::new(Kind::Internal, "dataset_tree", e))?;
    let digest: Digest = format!("sha256:{tree_sha}")
        .parse()
        .map_err(|e| Error::new(Kind::Internal, "dataset_tree", e))?;
    if calcifer.held_for(&digest, None).await?.is_some() {
        let len = tree_bytes.len() as u64;
        calcifer
            .put_part(&digest, bytes::Bytes::from(tree_bytes), 0, len)
            .await?;
    }
    Ok(tree_sha)
}

async fn push(ctx: &Context, args: Push) -> Result<ExitCode, Error> {
    let (org, name) = parse_org_name(&args.dataset)
        .map_err(|e| usage("dataset_ref_invalid", e).next("cozy dataset push <local_dir> <org>/<name>"))?;
    if !args.local_dir.is_dir() {
        return Err(usage(
            "dataset_dir_not_found",
            format!("{} is not an existing directory", args.local_dir.display()),
        )
        .next("cozy dataset push <local_dir> <org>/<name>"));
    }
    let scanned = scan_local_directory(&args.local_dir)
        .map_err(|e| usage("dataset_scan_failed", e))?;
    if scanned.is_empty() {
        return Err(usage(
            "dataset_dir_empty",
            format!("directory {} contains no files to push", args.local_dir.display()),
        ));
    }

    let sender = Sender::new(ctx).await?;
    let mut seen_blobs = BTreeSet::new();
    let mut files = BTreeMap::new();
    for item in &scanned {
        if seen_blobs.insert(item.sha256.clone()) {
            let _ = sender.file(&item.abs_path).await?;
        }
        files.insert(
            item.rel_path.clone(),
            DatasetTreeFile {
                sha256: item.sha256.clone(),
                length: item.length as i64,
                media_type: guess_media_type(&item.rel_path).map(str::to_owned),
            },
        );
    }

    let tree = DatasetTree::new(files);
    let calcifer = ctx.calcifer().await?;
    let tree_sha = upload_tree_blob(&calcifer, &tree).await?;

    let result: PushResult = calcifer
        .post(
            &path(&["v1", "datasets", &org, &name, "push"]),
            &json!({
                "hub": ctx.hub().as_str(),
                "tree_sha256": tree_sha,
                "publish": args.publish,
                "description": args.description,
                "license": args.license,
                "tags": args.tags,
                "concurrency": args.concurrency.clamp(1, 32),
            }),
            None,
        )
        .await?;

    if ctx.json {
        output::json(&result);
        return Ok(ExitCode::SUCCESS);
    }

    let mut rec = Record::new()
        .field("dataset", &result.dataset)
        .field("snapshot", &result.snapshot.id)
        .field("files", result.file_count)
        .field("size", output::bytes(result.total_bytes))
        .field("uploaded blobs", result.uploaded_blobs)
        .field("deduplicated blobs", result.deduplicated_blobs);
    if let Some(rel) = &result.release {
        rec = rec.field("release", &rel.version);
    }
    rec.print(ctx);
    output::next(ctx, &[&format!("cozy dataset show {}", result.dataset)]);
    Ok(ExitCode::SUCCESS)
}

async fn clone_hf(ctx: &Context, args: CloneArgs) -> Result<ExitCode, Error> {
    let (org, name) = parse_org_name(&args.dataset).map_err(|e| {
        usage("dataset_ref_invalid", e)
            .next("cozy dataset clone hf://datasets/<org>/<repo> <org>/<name>")
    })?;

    let spec = tensorfs::import::remote::parse(&args.source).map_err(|e| {
        usage(
            "dataset_source_invalid",
            format!("invalid Hugging Face dataset source {:?}: {}", args.source, e.detail),
        )
    })?;
    let (hf_org, hf_repo) = match &spec {
        tensorfs::import::remote::Spec::HfDataset { org, repo, .. } => {
            (org.clone(), repo.clone())
        }
        _ => {
            return Err(usage(
                "dataset_source_invalid",
                format!(
                    "{:?} is not a Hugging Face dataset source (expected hf://datasets/<org>/<repo> or https://huggingface.co/datasets/<org>/<repo>)",
                    args.source
                ),
            ));
        }
    };

    let calcifer = ctx.calcifer().await?;
    let mut access = tensorfs::import::Access::from_env();
    if let Some(token) = &ctx.config.huggingface_token {
        let tok = token.expose().trim();
        if !tok.is_empty() {
            access.huggingface_token = format!("bearer {tok}");
        }
    }

    let list_spec = spec.clone();
    let list_access = access.clone();
    let listing = tokio::task::spawn_blocking(move || {
        tensorfs::import::remote::list(&list_spec, &list_access)
    })
    .await
    .map_err(|e| Error::new(Kind::Internal, "hf_list_join", e.to_string()))?
    .map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "hf_dataset_list_failed",
            format!("failed to list Hugging Face dataset: {}", e.detail),
        )
    })?;

    let commit = extract_pinned_commit(&listing.pinned);
    let root_prefix = if listing.root.is_empty() {
        String::new()
    } else {
        format!("{}/", listing.root.trim_end_matches('/'))
    };

    let mut selected: Vec<(String, tensorfs::import::remote::Member)> = Vec::new();
    for member in listing.members {
        let rel = if listing.exact {
            member
                .path
                .rsplit('/')
                .next()
                .unwrap_or(&member.path)
                .to_owned()
        } else if !root_prefix.is_empty() {
            member
                .path
                .strip_prefix(&root_prefix)
                .unwrap_or(&member.path)
                .to_owned()
        } else {
            member.path.clone()
        };
        if !args.include.is_empty() && !args.include.iter().any(|g| glob_match(g, &rel)) {
            continue;
        }
        validate_dataset_path(&rel).map_err(|e| usage("dataset_path_invalid", e))?;
        selected.push((rel, member));
    }
    if selected.is_empty() {
        return Err(usage(
            "dataset_clone_empty",
            "no files matched the source and --include filters",
        ));
    }

    let staging = tempfile::tempdir().map_err(|e| {
        Error::new(
            Kind::Internal,
            "clone_staging",
            format!("failed to create staging directory: {e}"),
        )
    })?;

    let concurrency = args.concurrency.clamp(1, 32);
    let sem = Arc::new(Semaphore::new(concurrency));
    let seen_blobs = Arc::new(Mutex::new(BTreeSet::<String>::new()));
    let mut set: tokio::task::JoinSet<Result<(String, String, u64, Option<PathBuf>), Error>> =
        tokio::task::JoinSet::new();
    let mut files = BTreeMap::new();
    let mut staged_uploads: Vec<PathBuf> = Vec::new();

    for (idx, (rel_path, member)) in selected.into_iter().enumerate() {
        while let Some(joined) = set.try_join_next() {
            let (rel_path, sha256, length, stage_path) =
                joined.map_err(|e| Error::new(Kind::Internal, "clone_task", e.to_string()))??;
            if let Some(path) = stage_path {
                staged_uploads.push(path);
            }
            files.insert(
                rel_path.clone(),
                DatasetTreeFile {
                    sha256,
                    length: length as i64,
                    media_type: guess_media_type(&rel_path).map(str::to_owned),
                },
            );
        }
        let permit = sem
            .clone()
            .acquire_owned()
            .await
            .map_err(|e| Error::new(Kind::Internal, "semaphore", e.to_string()))?;
        let access = access.clone();
        let seen_blobs = Arc::clone(&seen_blobs);
        let stage_file = staging.path().join(format!("blob-{idx}.part"));

        set.spawn(async move {
            let _permit = permit;
            let stage_dl = stage_file.clone();
            let member_path = member.path.clone();
            let (sha256, length) = tokio::task::spawn_blocking(move || {
                tensorfs::import::remote::download_verified(&member, &stage_dl, &access, &mut |_| {})
            })
            .await
            .map_err(|e| Error::new(Kind::Internal, "hf_download_join", e.to_string()))?
            .map_err(|e| {
                Error::new(
                    Kind::Unavailable,
                    "hf_download_failed",
                    format!("failed to download {member_path} from Hugging Face: {}", e.detail),
                )
            })?;

            let keep = {
                let mut seen = seen_blobs.lock().await;
                seen.insert(sha256.clone())
            };
            if !keep {
                let _ = std::fs::remove_file(&stage_file);
                return Ok::<(String, String, u64, Option<PathBuf>), Error>((rel_path, sha256, length, None));
            }
            Ok((rel_path, sha256, length, Some(stage_file)))
        });
    }

    while let Some(joined) = set.join_next().await {
        let (rel_path, sha256, length, stage_path) =
            joined.map_err(|e| Error::new(Kind::Internal, "clone_task", e.to_string()))??;
        if let Some(path) = stage_path {
            staged_uploads.push(path);
        }
        files.insert(
            rel_path.clone(),
            DatasetTreeFile {
                sha256,
                length: length as i64,
                media_type: guess_media_type(&rel_path).map(str::to_owned),
            },
        );
    }

    // Upload all unique downloaded blobs via Calcifer's single upload protocol (`PUT /v1/files/sha256:<hex>`).
    let sender = Sender::new(ctx).await?;
    for path in &staged_uploads {
        let _ = sender.file(path).await?;
    }

    let mut tree = DatasetTree::new(files);
    tree.source = Some(DatasetSource {
        uri: format!("https://huggingface.co/datasets/{hf_org}/{hf_repo}"),
        commit,
    });
    let tree_sha = upload_tree_blob(&calcifer, &tree).await?;

    let pushed: PushResult = calcifer
        .post(
            &path(&["v1", "datasets", &org, &name, "push"]),
            &json!({
                "hub": ctx.hub().as_str(),
                "tree_sha256": tree_sha,
                "publish": args.publish,
                "description": args.description,
                "license": args.license,
                "tags": args.tags,
                "concurrency": concurrency,
            }),
            None,
        )
        .await?;

    let result = json!({
        "dataset": pushed.dataset,
        "source": tree.source,
        "snapshot": pushed.snapshot,
        "release": pushed.release,
        "file_count": pushed.file_count,
        "total_bytes": pushed.total_bytes,
        "uploaded_blobs": pushed.uploaded_blobs,
        "deduplicated_blobs": pushed.deduplicated_blobs,
    });

    if ctx.json {
        output::json(&result);
        return Ok(ExitCode::SUCCESS);
    }

    let mut rec = Record::new()
        .field("dataset", &pushed.dataset)
        .field("source", &listing.pinned)
        .field("snapshot", &pushed.snapshot.id)
        .field("files", pushed.file_count)
        .field("size", output::bytes(pushed.total_bytes))
        .field("uploaded blobs", pushed.uploaded_blobs)
        .field("deduplicated blobs", pushed.deduplicated_blobs);
    if let Some(rel) = &pushed.release {
        rec = rec.field("release", &rel.version);
    }
    rec.print(ctx);
    output::next(ctx, &[&format!("cozy dataset show {org}/{name}")]);
    Ok(ExitCode::SUCCESS)
}

async fn pull(ctx: &Context, args: Pull) -> Result<ExitCode, Error> {
    let dataset_ref = DatasetRef::parse(&args.dataset).map_err(|e| {
        usage("dataset_ref_invalid", e)
            .next("cozy dataset pull <org>/<name>[@<release|sha256:...>] --to <dir>")
    })?;
    let target = match &dataset_ref.target {
        DatasetTarget::Latest => None,
        DatasetTarget::Release(ver) => Some(ver.clone()),
        DatasetTarget::Snapshot(snap) => Some(snap.clone()),
    };
    let calcifer = ctx.calcifer().await?;
    let answer: PullAnswer = calcifer
        .post(
            &path(&["v1", "datasets", &dataset_ref.org, &dataset_ref.name, "pull"]),
            &json!({
                "hub": ctx.hub().as_str(),
                "target": target,
                "paths": args.paths,
                "concurrency": args.concurrency.clamp(1, 32),
            }),
            None,
        )
        .await?;

    let cas = LocalDatasetCas::default_cache();
    let dest = match args.to {
        Some(dir) => dir,
        None => cas
            .snapshot_dir(&dataset_ref.org, &dataset_ref.name, &answer.snapshot)
            .map_err(|e| Error::new(Kind::Internal, "dataset_snapshot_dir", e))?,
    };
    std::fs::create_dir_all(&dest).map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "dataset_dest_unwritable",
            format!("{}: {e}", dest.display()),
        )
    })?;

    // Stream each matched file by ranged `GET /v1/datasets/blobs/{sha256}` from Calcifer's store,
    // verifying SHA-256 before persisting into `dest`.
    let mut copied = 0usize;
    for (rel_path, entry) in &answer.tree.files {
        if !matches_path_filters(rel_path, &args.paths) {
            continue;
        }
        validate_dataset_path(rel_path).map_err(|e| {
            Error::new(Kind::Unavailable, "dataset_path_invalid", e)
        })?;
        let target_path = dest.join(rel_path);
        if let Some(parent) = target_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                Error::new(
                    Kind::Unavailable,
                    "dataset_dest_unwritable",
                    format!("{}: {e}", parent.display()),
                )
            })?;
        }
        let digest: Digest = format!("sha256:{}", entry.sha256).parse().map_err(|e| {
            Error::new(Kind::Unavailable, "dataset_blob_invalid", e)
        })?;
        let blob_route = path(&["v1", "datasets", "blobs", &entry.sha256]);
        calcifer
            .download_verified(&blob_route, &target_path, &digest, &|_, _| {})
            .await?;
        copied += 1;
    }

    let result = PullResult {
        dataset: answer.dataset,
        release: answer.release,
        snapshot: answer.snapshot,
        snapshot_sha256: answer.snapshot_sha256,
        materialized_dir: dest,
        total_files: answer.total_files,
        total_bytes: answer.total_bytes,
        downloaded_objects: answer.downloaded_objects,
        downloaded_bytes: answer.downloaded_bytes,
        cached_objects: answer.cached_objects,
        copied,
    };

    if ctx.json {
        output::json(&result);
        return Ok(ExitCode::SUCCESS);
    }

    let mut rec = Record::new().field("dataset", &result.dataset);
    if let Some(rel) = &result.release {
        rec = rec.field("release", rel);
    }
    rec = rec
        .field("snapshot", &result.snapshot)
        .field("path", result.materialized_dir.display())
        .field("files", result.total_files)
        .field("size", output::bytes(result.total_bytes))
        .field(
            "downloaded",
            format!(
                "{} object(s) ({})",
                result.downloaded_objects,
                output::bytes(result.downloaded_bytes)
            ),
        )
        .field("cached", format!("{} object(s)", result.cached_objects))
        .field("materialized", format!("{} copied", result.copied));
    rec.print(ctx);
    Ok(ExitCode::SUCCESS)
}

async fn publish(ctx: &Context, args: Publish) -> Result<ExitCode, Error> {
    let (org, name) = parse_org_name(&args.dataset).map_err(|e| {
        usage("dataset_ref_invalid", e)
            .next("cozy dataset publish <org>/<name> <version> --snapshot sha256:<hex>")
    })?;
    let hex = normalize_sha256(&args.snapshot)
        .map_err(|e| usage("dataset_snapshot_invalid", e))?;
    let calcifer = ctx.calcifer().await?;
    let rel: DatasetRelease = calcifer
        .post(
            &path(&["v1", "datasets", &org, &name, "releases"]),
            &json!({
                "hub": ctx.hub().as_str(),
                "version": args.version,
                "snapshot": format!("sha256:{hex}"),
            }),
            None,
        )
        .await?;

    for warning in &rel.warnings {
        output::warn(warning);
    }
    if ctx.json {
        output::json(&rel);
        return Ok(ExitCode::SUCCESS);
    }
    Record::new()
        .field("dataset", format!("{org}/{name}"))
        .field("release", &rel.version)
        .field("visibility", &rel.visibility)
        .field("snapshot", rel.snapshot.id())
        .field("files", rel.file_count)
        .field("size", output::bytes(rel.total_bytes.max(0) as u64))
        .print(ctx);
    Ok(ExitCode::SUCCESS)
}

async fn unpublish(ctx: &Context, args: Unpublish) -> Result<ExitCode, Error> {
    let parsed = DatasetRef::parse(&args.dataset).map_err(|e| {
        usage("dataset_ref_invalid", e).next("cozy dataset unpublish <org>/<name>[@<version>]")
    })?;
    let release = match parsed.target {
        DatasetTarget::Latest => None,
        DatasetTarget::Release(ver) => Some(ver),
        DatasetTarget::Snapshot(_) => {
            return Err(usage(
                "dataset_release_required",
                "Specify a dataset (<org>/<name>) or release (<org>/<name>@<version>) to unpublish",
            ));
        }
    };
    let calcifer = ctx.calcifer().await?;
    let ans: DatasetUnpublished = calcifer
        .post(
            &path(&["v1", "datasets", &parsed.org, &parsed.name, "unpublish"]),
            &json!({
                "hub": ctx.hub().as_str(),
                "release": release,
            }),
            None,
        )
        .await?;

    if ctx.json {
        output::json(&ans);
        return Ok(ExitCode::SUCCESS);
    }
    let label = match &ans.release {
        Some(rel) => format!("{}@{rel}", ans.dataset),
        None => ans.dataset.clone(),
    };
    let status = if ans.unpublished {
        "Unpublished"
    } else {
        "Already private"
    };
    anstream::println!("{status}: {label}");
    Ok(ExitCode::SUCCESS)
}

async fn delete(ctx: &Context, args: Delete) -> Result<ExitCode, Error> {
    let parsed = DatasetRef::parse(&args.dataset).map_err(|e| {
        usage("dataset_ref_invalid", e)
            .next("cozy dataset delete <org>/<name>[@<version|sha256:...>] --yes")
    })?;
    let hub = ctx.hub();
    if !ctx.yes {
        return Err(usage(
            "dataset_delete_unconfirmed",
            format!("deleting {} from {} cannot be undone", args.dataset, hub),
        )
        .next(format!("cozy dataset delete {} --yes", args.dataset)));
    }
    let calcifer = ctx.calcifer().await?;
    let hub_q = HubParam { hub: hub.as_str() };
    match &parsed.target {
        DatasetTarget::Latest => {
            let deleted: DatasetDeleted = calcifer
                .delete_query(&path(&["v1", "datasets", &parsed.org, &parsed.name]), &hub_q)
                .await?;
            if ctx.json {
                output::json(&deleted);
            } else {
                Record::new()
                    .field("deleted", &deleted.dataset)
                    .note("The Hub's GC reclaims dataset_cas objects nothing else references.")
                    .print(ctx);
            }
        }
        DatasetTarget::Release(version) => {
            let view: Value = calcifer
                .delete_query(
                    &path(&["v1", "datasets", &parsed.org, &parsed.name, "releases", version]),
                    &hub_q,
                )
                .await?;
            if ctx.json {
                output::json(&view);
            } else {
                Record::new()
                    .field("dataset", parsed.dataset_id())
                    .field("deleted release", version)
                    .note(format!("{version} is retired and cannot be published again."))
                    .print(ctx);
            }
        }
        DatasetTarget::Snapshot(snapshot) => {
            let view: Value = calcifer
                .delete_query(
                    &path(&["v1", "datasets", &parsed.org, &parsed.name, "snapshots", snapshot]),
                    &hub_q,
                )
                .await?;
            if ctx.json {
                output::json(&view);
            } else {
                Record::new()
                    .field("dataset", parsed.dataset_id())
                    .field("deleted snapshot", snapshot)
                    .print(ctx);
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn short_digest(id: &str) -> String {
    let bare = id.strip_prefix("sha256:").unwrap_or(id);
    if bare.len() > 16 {
        format!("sha256:{}...", &bare[..12])
    } else {
        id.to_owned()
    }
}

fn extract_pinned_commit(pinned: &str) -> Option<String> {
    let (_, after_at) = pinned.split_once('@')?;
    let commit = after_at.split('/').next()?;
    (commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| commit.to_ascii_lowercase())
}

/// Pure-Rust glob matcher supporting `*` (single path segment), `**` (zero or more segments),
/// and `?` (single non-slash Unicode `char`). Collapses consecutive `**` and runs iteratively
/// in linear/polynomial time without exponential backtracking.
fn glob_match(pattern: &str, path: &str) -> bool {
    let mut pat: Vec<&str> = Vec::new();
    for seg in pattern.split('/') {
        if seg == "**" && pat.last() == Some(&"**") {
            continue;
        }
        pat.push(seg);
    }
    let segs: Vec<&str> = path.split('/').collect();
    let (mut pi, mut si) = (0usize, 0usize);
    let (mut star_p, mut star_s) = (None, 0usize);
    while si < segs.len() {
        if pi < pat.len() && pat[pi] == "**" {
            star_p = Some(pi);
            star_s = si;
            pi += 1;
        } else if pi < pat.len() && segment_match(pat[pi], segs[si]) {
            pi += 1;
            si += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_s += 1;
            si = star_s;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == "**" {
        pi += 1;
    }
    pi == pat.len()
}

fn segment_match(pat: &str, text: &str) -> bool {
    let pat: Vec<char> = pat.chars().collect();
    let text: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < text.len() {
        if pi < pat.len() && (pat[pi] == '?' || pat[pi] == text[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == '*' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == '*' {
        pi += 1;
    }
    pi == pat.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_matching_handles_wildcards_and_doublestar() {
        assert!(glob_match("*.parquet", "data.parquet"));
        assert!(!glob_match("*.parquet", "train/data.parquet"));
        assert!(glob_match("**/*.parquet", "data.parquet"));
        assert!(glob_match("**/*.parquet", "train/0001.parquet"));
        assert!(glob_match("train/**/*.png", "train/0001.png"));
        assert!(glob_match("train/**/*.png", "train/a/b/0001.png"));
        assert!(!glob_match("train/**/*.png", "val/0001.png"));
        assert!(glob_match("img_??.png", "img_01.png"));
        assert!(!glob_match("img_??.png", "img_001.png"));
        // Regression (#11): `?` matches a single multi-byte Unicode char, not a raw UTF-8 byte.
        assert!(glob_match("caf?.png", "café.png"));
        assert!(glob_match("?.png", "画.png"));
        assert!(!glob_match("??.png", "画.png"));
        // Regression (#11): consecutive `**` collapse and never cause exponential blowup.
        assert!(glob_match("**/**/**/**/*.png", "a/b/c/d.png"));
        assert!(!glob_match(
            "**/**/**/**/**/**/**/**/**/**/target.png",
            "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/miss.jpg"
        ));
    }

    #[test]
    fn extract_pinned_commit_reads_40_hex() {
        let sha = "a".repeat(40);
        assert_eq!(
            extract_pinned_commit(&format!("hf://datasets/org/repo@{sha}/train")),
            Some(sha.clone())
        );
        assert_eq!(
            extract_pinned_commit(&format!("hf://datasets/org/repo@{sha}")),
            Some(sha)
        );
        assert_eq!(extract_pinned_commit("hf://datasets/org/repo@main"), None);
    }
}
