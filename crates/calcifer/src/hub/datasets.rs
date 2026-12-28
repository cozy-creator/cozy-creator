//! `/v1/datasets`: TensorHub Datasets through Calcifer (`cl-1369`).
//!
//! All CLI dataset subcommands (`ls`, `show`, `push`, `clone`, `pull`, `publish`, `unpublish`,
//! `delete`), `cozy-eval` dataset resolution, and the web Library share these routes so only
//! Calcifer holds and opens the Hub device key.
//! - Uploads (`push`/`clone`) send blobs via Calcifer's single upload protocol (`PUT /v1/files/sha256:<hex>`),
//!   then commit through `POST /v1/datasets/{org}/{name}/push`.
//! - Downloads (`pull`/`cozy-eval`) resolve & cache blobs into Calcifer's local dataset CAS via
//!   `POST /v1/datasets/{org}/{name}/pull`, then stream each blob by ranged `GET /v1/datasets/blobs/{sha256}`.

use std::{
    collections::BTreeSet,
    sync::Arc,
};

use api::{
    calcifer::OperationKind,
    error::{Error, Kind},
    hub::datasets::{
        DEFAULT_CONCURRENCY, DatasetCard, DatasetDeleted, DatasetRef, DatasetRelease,
        DatasetSearch, DatasetTarget, DatasetTree, DatasetUnpublished, DatasetUpdate,
        LocalDatasetCas, PullOptions, PushResult, Stretch, Told, normalize_sha256, pull_dataset,
    },
    ids::Digest,
};
use axum::{
    Json,
    body::Bytes,
    extract::{
        Path, Query, State,
        rejection::{BytesRejection, QueryRejection},
    },
    http::HeaderMap,
    response::Response,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Mutex, Semaphore};

use super::{origin, reader, refusal, signed_in};
use crate::{
    Calcifer,
    api::{Api, Refusal, parse},
    doing::Listed,
};

/// The row of dataset `name` while its files come here or go to the Hub, and what hears of their bytes (cl-1761).
fn in_queue(api: &Api, kind: OperationKind, name: &str) -> (Arc<Listed<Arc<Calcifer>>>, Told) {
    let row = Arc::new(Listed::of(api.calcifer.clone(), "local", None, kind, name, 0));
    let hears = row.clone();
    let told: Told = Arc::new(move |stretch| match stretch {
        Stretch::Due(bytes) => hears.due(bytes as i64),
        Stretch::Moved(bytes) => hears.moved_by(bytes),
    });
    (row, told)
}

fn stopped(what: &str, name: &str) -> Refusal {
    let error = Error::new(Kind::Conflict, "dataset_stopped", format!("The {what} of {name} was stopped."));
    Refusal(error.remedy("Start it again to go on: what's whole already doesn't move twice."))
}

#[derive(Deserialize, Default)]
pub(super) struct ListQuery {
    hub: Option<String>,
    q: Option<String>,
    tag: Option<String>,
    no_tag: Option<String>,
    limit: Option<u32>,
    #[serde(default)]
    offset: u32,
}

#[derive(Deserialize, Default)]
pub(super) struct HubQuery {
    hub: Option<String>,
}

#[derive(Deserialize)]
pub(super) struct PushRequest {
    hub: Option<String>,
    /// Content digest (`sha256:<hex>` or `<hex>`) of the canonical `DatasetTree` JSON blob
    /// already uploaded via `PUT /v1/files/sha256:<hex>`.
    tree_sha256: String,
    publish: Option<String>,
    description: Option<String>,
    license: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    concurrency: Option<usize>,
}

#[derive(Deserialize, Default)]
pub(super) struct PullRequest {
    hub: Option<String>,
    /// Optional release version or `sha256:<hex>` snapshot id; absent resolves latest release.
    target: Option<String>,
    #[serde(default)]
    paths: Vec<String>,
    concurrency: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct PullAnswer {
    pub dataset: String,
    pub release: Option<String>,
    pub snapshot: String,
    pub snapshot_sha256: String,
    pub tree: DatasetTree,
    pub total_files: usize,
    pub total_bytes: u64,
    pub downloaded_objects: usize,
    pub downloaded_bytes: u64,
    pub cached_objects: usize,
}

#[derive(Deserialize)]
pub(super) struct PublishRequest {
    hub: Option<String>,
    version: String,
    snapshot: String,
}

#[derive(Deserialize, Default)]
pub(super) struct UnpublishRequest {
    hub: Option<String>,
    release: Option<String>,
}

fn listed(text: Option<&str>) -> Vec<String> {
    text.unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_owned)
        .collect()
}

fn with_bulk(client: ::api::hub::Client) -> Result<::api::hub::Client, Refusal> {
    let bulk = ::api::hub::bulk_http(None)
        .map_err(|msg| Refusal(Error::new(Kind::Internal, "hub_tls", msg)))?;
    Ok(client.with_bulk_http(bulk))
}

/// `GET /v1/datasets`: lists and searches datasets visible to the current account (or public when signed out).
pub(super) async fn list(
    State(api): State<Arc<Api>>,
    query: Result<Query<ListQuery>, QueryRejection>,
) -> Result<Json<DatasetSearch>, Refusal> {
    let Query(ask) = query?;
    let hub = origin(&api, ask.hub.as_deref())?;
    let client = reader(&api, &hub)?;
    let q = ask.q.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let tags = listed(ask.tag.as_deref());
    let no_tags = listed(ask.no_tag.as_deref());
    let limit = ask.limit.unwrap_or(20).clamp(1, 100);
    let result = client
        .list_datasets(q, &tags, &no_tags, limit, ask.offset)
        .await
        .map_err(|e| refusal(&hub, e))?;
    Ok(Json(result))
}

/// `GET /v1/datasets/{org}/{name}`: shows one dataset card, releases, and snapshots.
pub(super) async fn show(
    State(api): State<Arc<Api>>,
    Path((org, name)): Path<(String, String)>,
    query: Result<Query<HubQuery>, QueryRejection>,
) -> Result<Json<DatasetCard>, Refusal> {
    let Query(ask) = query?;
    let hub = origin(&api, ask.hub.as_deref())?;
    let client = reader(&api, &hub)?;
    let card = client
        .get_dataset(&org, &name)
        .await
        .map_err(|e| refusal(&hub, e))?;
    Ok(Json(card))
}

/// `POST /v1/datasets/{org}/{name}/push`: uploads a `DatasetTree` and all of its file blobs from
/// Calcifer's file store (`PUT /v1/files/sha256:<hex>`) to TensorHub, commits the snapshot,
/// applies optional metadata updates, and optionally publishes a release.
pub(super) async fn push(
    State(api): State<Arc<Api>>,
    Path((org, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<PushResult>, Refusal> {
    let req: PushRequest = parse(&body?)?;
    let hub = origin(&api, req.hub.as_deref())?;
    let client = with_bulk(signed_in(&api, &hub)?)?;

    let tree_hex = normalize_sha256(&req.tree_sha256)
        .map_err(|e| Refusal(Error::new(Kind::Validation, "dataset_tree_invalid", e)))?;
    let tree_digest: Digest = format!("sha256:{tree_hex}")
        .parse()
        .map_err(|e| Refusal(Error::new(Kind::Validation, "dataset_tree_invalid", e)))?;
    let tree_path = crate::runs::files::held(&tree_digest).ok_or_else(|| {
        Refusal(Error::new(
            Kind::Validation,
            "dataset_blob_missing",
            format!("dataset tree blob sha256:{tree_hex} has not been uploaded to /v1/files"),
        ))
    })?;
    let tree_bytes = std::fs::read(&tree_path).map_err(|e| {
        Refusal(Error::new(
            Kind::Unavailable,
            "dataset_blob_unreadable",
            format!("reading uploaded tree blob: {e}"),
        ))
    })?;
    let tree = DatasetTree::parse_and_validate(&tree_bytes)
        .map_err(|e| Refusal(Error::new(Kind::Validation, "dataset_tree_invalid", e)))?;

    // Resolve every referenced file blob from Calcifer's file store before starting uploads.
    let mut unique_blobs: Vec<(String, u64, std::path::PathBuf)> = Vec::new();
    let mut seen_hex = BTreeSet::new();
    let mut total_bytes: u64 = 0;
    for (rel, entry) in &tree.files {
        total_bytes = total_bytes.saturating_add(entry.length.max(0) as u64);
        if !seen_hex.insert(entry.sha256.clone()) {
            continue;
        }
        let digest: Digest = format!("sha256:{}", entry.sha256).parse().map_err(|e| {
            Refusal(Error::new(
                Kind::Validation,
                "dataset_blob_invalid",
                format!("{rel}: {e}"),
            ))
        })?;
        let path = crate::runs::files::held(&digest).ok_or_else(|| {
            Refusal(Error::new(
                Kind::Validation,
                "dataset_blob_missing",
                format!("dataset file {rel} (sha256:{}) has not been uploaded to /v1/files", entry.sha256),
            ))
        })?;
        unique_blobs.push((entry.sha256.clone(), entry.length.max(0) as u64, path));
    }

    let dataset = format!("{org}/{name}");
    let (row, told) = in_queue(&api, OperationKind::DatasetPush, &dataset);
    told(Stretch::Due(unique_blobs.iter().map(|(_, length, _)| length).sum()));
    let concurrency = req.concurrency.unwrap_or(DEFAULT_CONCURRENCY).clamp(1, 32);
    let sem = Arc::new(Semaphore::new(concurrency));
    let mut set = tokio::task::JoinSet::new();
    let uploaded_count = Arc::new(Mutex::new(0usize));
    let dedup_count = Arc::new(Mutex::new(0usize));

    let sends = async {
        for (sha256, length, path) in unique_blobs {
            let permit = sem.clone().acquire_owned().await.map_err(|e| {
                Refusal(Error::new(Kind::Internal, "dataset_push_semaphore", e.to_string()))
            })?;
            let client = client.clone();
            let hub = hub.clone();
            let uploaded_count = Arc::clone(&uploaded_count);
            let dedup_count = Arc::clone(&dedup_count);
            let (row, told) = (row.clone(), told.clone());
            set.spawn(async move {
                let _permit = permit;
                let uploaded = client
                    .upload_dataset_blob_file(&sha256, length, &path, &told)
                    .await
                    .map_err(|e| refusal(&hub, e))?;
                if uploaded {
                    *uploaded_count.lock().await += 1;
                } else {
                    row.due(-(length as i64));
                    *dedup_count.lock().await += 1;
                }
                Ok::<(), Refusal>(())
            });
        }

        while let Some(joined) = set.join_next().await {
            joined.map_err(|e| {
                Refusal(Error::new(Kind::Internal, "dataset_push_task", e.to_string()))
            })??;
        }
        Ok::<(), Refusal>(())
    };
    tokio::select! {
        sent = sends => sent?,
        () = row.stopped() => return Err(stopped("upload", &dataset)),
    }

    let tree_uploaded = client
        .upload_dataset_blob(&tree_hex, &tree_bytes)
        .await
        .map_err(|e| refusal(&hub, e))?;
    let mut uploaded_blobs = *uploaded_count.lock().await;
    let mut deduplicated_blobs = *dedup_count.lock().await;
    if tree_uploaded {
        uploaded_blobs += 1;
    } else {
        deduplicated_blobs += 1;
    }

    let snapshot = client
        .commit_dataset_snapshot(&org, &name, &tree_hex, tree_bytes.len() as i64)
        .await
        .map_err(|e| refusal(&hub, e))?;

    let edit = DatasetUpdate {
        description: req.description,
        license: req.license,
        tags: None,
        add_tags: req.tags,
        remove_tags: Vec::new(),
    };
    if !edit.is_empty() {
        let _ = client
            .update_dataset(&org, &name, &edit)
            .await
            .map_err(|e| refusal(&hub, e))?;
    }

    let release = match req.publish.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(ver) => Some(
            client
                .publish_dataset_release(&org, &name, ver, &format!("sha256:{tree_hex}"))
                .await
                .map_err(|e| refusal(&hub, e))?,
        ),
        None => None,
    };

    Ok(Json(PushResult {
        dataset: format!("{org}/{name}"),
        snapshot,
        release,
        file_count: tree.files.len(),
        total_bytes,
        uploaded_blobs,
        deduplicated_blobs,
    }))
}

/// `POST /v1/datasets/{org}/{name}/pull`: resolves a dataset release/snapshot and populates
/// Calcifer's local dataset CAS with all requested blobs so callers can stream them via ranged
/// `GET /v1/datasets/blobs/{sha256}`.
pub(super) async fn pull(
    State(api): State<Arc<Api>>,
    Path((org, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<PullAnswer>, Refusal> {
    let req: PullRequest = super::body(body)?;
    let hub = origin(&api, req.hub.as_deref())?;
    let client = with_bulk(reader(&api, &hub)?)?;
    let target = match req.target.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        None => DatasetTarget::Latest,
        Some(raw) if raw.starts_with("sha256:") => {
            let hex = normalize_sha256(raw)
                .map_err(|e| Refusal(Error::new(Kind::Validation, "dataset_target_invalid", e)))?;
            DatasetTarget::Snapshot(format!("sha256:{hex}"))
        }
        Some(ver) => DatasetTarget::Release(ver.to_owned()),
    };
    let dataset = format!("{org}/{name}");
    let dataset_ref = DatasetRef { org, name, target };
    let cas = LocalDatasetCas::default_cache();
    let opts = PullOptions {
        paths: req.paths,
        concurrency: req.concurrency.unwrap_or(DEFAULT_CONCURRENCY).clamp(1, 32),
    };
    let (row, told) = in_queue(&api, OperationKind::DatasetPull, &dataset);
    let pulled = tokio::select! {
        pulled = pull_dataset(&client, &cas, &dataset_ref, None, &opts, &told) => pulled.map_err(|e| refusal(&hub, e))?,
        () = row.stopped() => return Err(stopped("download", &dataset)),
    };
    let tree = cas.read_tree(&pulled.snapshot).map_err(|e| {
        Refusal(Error::new(
            Kind::Internal,
            "dataset_tree_unreadable",
            format!("reading cached dataset tree: {e}"),
        ))
    })?;
    Ok(Json(PullAnswer {
        dataset: pulled.dataset,
        release: pulled.release,
        snapshot: pulled.snapshot,
        snapshot_sha256: pulled.snapshot_sha256,
        tree,
        total_files: pulled.total_files,
        total_bytes: pulled.total_bytes,
        downloaded_objects: pulled.downloaded_objects,
        downloaded_bytes: pulled.downloaded_bytes,
        cached_objects: pulled.cached_objects,
    }))
}

/// `GET /v1/datasets/blobs/{sha256}`: serves a cached dataset blob by ranged `GET` from Calcifer's
/// local dataset CAS (`crate::files::send`).
pub(super) async fn blob(
    Path(sha256): Path<String>,
    headers: HeaderMap,
) -> Result<Response, Refusal> {
    let hex = normalize_sha256(&sha256)
        .map_err(|e| Refusal(Error::new(Kind::Validation, "dataset_blob_invalid", e)))?;
    let cas = LocalDatasetCas::default_cache();
    let path = cas
        .blob_path(&hex)
        .map_err(|e| Refusal(Error::new(Kind::Validation, "dataset_blob_invalid", e)))?;
    let file = std::fs::File::open(&path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            Refusal(Error::new(
                Kind::NotFound,
                "dataset_blob_not_found",
                format!("dataset blob sha256:{hex} is not cached on Calcifer"),
            ))
        } else {
            Refusal(Error::new(
                Kind::Unavailable,
                "dataset_blob_unreadable",
                format!("opening cached dataset blob: {e}"),
            ))
        }
    })?;
    let len = file
        .metadata()
        .map_err(|e| Refusal(Error::new(Kind::Unavailable, "dataset_blob_unreadable", e.to_string())))?
        .len();
    let etag = format!("\"sha256:{hex}\"");
    crate::files::send(file, len, "application/octet-stream", &etag, &headers, false)
        .map_err(|e| Refusal(Error::new(Kind::Unavailable, "dataset_blob_unreadable", e.to_string())))
}

/// `POST /v1/datasets/{org}/{name}/releases`: publishes a dataset release pointing to a committed snapshot.
pub(super) async fn publish(
    State(api): State<Arc<Api>>,
    Path((org, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<DatasetRelease>, Refusal> {
    let req: PublishRequest = parse(&body?)?;
    let hub = origin(&api, req.hub.as_deref())?;
    let hex = normalize_sha256(&req.snapshot)
        .map_err(|e| Refusal(Error::new(Kind::Validation, "dataset_snapshot_invalid", e)))?;
    let client = signed_in(&api, &hub)?;
    let rel = client
        .publish_dataset_release(&org, &name, &req.version, &format!("sha256:{hex}"))
        .await
        .map_err(|e| refusal(&hub, e))?;
    Ok(Json(rel))
}

/// `POST /v1/datasets/{org}/{name}/unpublish`: makes a dataset's releases (or one release) private.
pub(super) async fn unpublish(
    State(api): State<Arc<Api>>,
    Path((org, name)): Path<(String, String)>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<DatasetUnpublished>, Refusal> {
    let req: UnpublishRequest = super::body(body)?;
    let hub = origin(&api, req.hub.as_deref())?;
    let client = signed_in(&api, &hub)?;
    let ans = client
        .unpublish_dataset(&org, &name, req.release.as_deref())
        .await
        .map_err(|e| refusal(&hub, e))?;
    Ok(Json(ans))
}

/// `DELETE /v1/datasets/{org}/{name}`: deletes an entire dataset.
pub(super) async fn delete_dataset(
    State(api): State<Arc<Api>>,
    Path((org, name)): Path<(String, String)>,
    query: Result<Query<HubQuery>, QueryRejection>,
) -> Result<Json<DatasetDeleted>, Refusal> {
    let Query(ask) = query?;
    let hub = origin(&api, ask.hub.as_deref())?;
    let client = signed_in(&api, &hub)?;
    let deleted = client
        .delete_dataset(&org, &name)
        .await
        .map_err(|e| refusal(&hub, e))?;
    Ok(Json(deleted))
}

/// `DELETE /v1/datasets/{org}/{name}/releases/{version}`: deletes one dataset release.
pub(super) async fn delete_release(
    State(api): State<Arc<Api>>,
    Path((org, name, version)): Path<(String, String, String)>,
    query: Result<Query<HubQuery>, QueryRejection>,
) -> Result<Json<Value>, Refusal> {
    let Query(ask) = query?;
    let hub = origin(&api, ask.hub.as_deref())?;
    let client = signed_in(&api, &hub)?;
    client
        .delete_dataset_release(&org, &name, &version)
        .await
        .map_err(|e| refusal(&hub, e))?;
    Ok(Json(json!({
        "dataset": format!("{org}/{name}"),
        "release": version,
        "deleted": true,
    })))
}

/// `DELETE /v1/datasets/{org}/{name}/snapshots/{snapshot}`: deletes one unreleased dataset snapshot.
pub(super) async fn delete_snapshot(
    State(api): State<Arc<Api>>,
    Path((org, name, snapshot)): Path<(String, String, String)>,
    query: Result<Query<HubQuery>, QueryRejection>,
) -> Result<Json<Value>, Refusal> {
    let Query(ask) = query?;
    let hub = origin(&api, ask.hub.as_deref())?;
    let client = signed_in(&api, &hub)?;
    client
        .delete_dataset_snapshot(&org, &name, &snapshot)
        .await
        .map_err(|e| refusal(&hub, e))?;
    Ok(Json(json!({
        "dataset": format!("{org}/{name}"),
        "snapshot": snapshot,
        "deleted": true,
    })))
}
