//! `tfs table attach` / `tfs table list`: inspect and attach precomputed side-file tables
//! (`tables/index.json`, `cozy.tables/1`) to any commit `Tree` without touching `model.cozytensors`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde_json::json;
use tensorfs::failure::fail;
use tensorfs::format::{
    check_file, label, ObjectRef, TableEntry, TableIndex, Tree, TABLE_INDEX_FORMAT,
    TABLE_INDEX_PATH,
};
use tensorfs::store::Store;
use tensorfs::{Client, Download, Failure, Kind, Ref, Result, Selection};

use crate::{object, open, Args, Done};

pub(crate) async fn list(client: &Client, args: &Args, reference: &str) -> Done {
    let ck = open(client, args, reference).await?;
    let index = if ck.repo_files().contains_key(TABLE_INDEX_PATH) {
        ck.download(&Download {
            selection: Selection::RepoFiles {
                paths: vec![TABLE_INDEX_PATH.to_owned()],
            },
            ..Download::default()
        })
        .await?;
        ck.table_index()?
    } else {
        None
    };

    let tables_json = match &index {
        Some(idx) => json!(idx.tables),
        None => json!({}),
    };
    let doc = json!({
        "header": object(ck.id()),
        "tree": ck.tree().map(object),
        "lane": ck.lane(),
        "format": index.as_ref().map(|i| i.format.as_str()).unwrap_or(TABLE_INDEX_FORMAT),
        "tables": tables_json,
    });

    let human = match &index {
        Some(idx) if !idx.tables.is_empty() => {
            let mut lines = vec![format!("sha256:{} ({} table(s))", ck.id().sha256, idx.tables.len())];
            for (id, entry) in &idx.tables {
                let meta = entry
                    .meta
                    .as_deref()
                    .map(|m| format!(" meta={m}"))
                    .unwrap_or_default();
                let fp = entry
                    .schedule_fingerprint
                    .as_deref()
                    .map(|f| format!(" fp={f}"))
                    .unwrap_or_default();
                lines.push(format!(
                    "  {id}: component={} kind={} file={}{meta}{fp} replaces={:?}",
                    entry.component, entry.kind, entry.file, entry.replaces
                ));
            }
            lines.join("\n")
        }
        _ => format!("sha256:{}: no side-file tables ({TABLE_INDEX_PATH})", ck.id().sha256),
    };

    Ok(Some((doc, human)))
}

pub(crate) async fn attach(
    client: &Client,
    root: &Path,
    args: &Args,
    src_ref: &str,
    dst_ref: &str,
) -> Done {
    let target: Ref = dst_ref.parse()?;
    if target.model_id.starts_with("sha256:") || target.release.is_some() {
        return fail(
            Kind::Invalid,
            format!(
                "destination {dst_ref:?}: must be local/<name> or <org>/<name> without @release"
            ),
        );
    }

    let Some(table_id) = args.get("id").filter(|s| !s.trim().is_empty()) else {
        return fail(Kind::Invalid, "table attach requires --id <table-id>");
    };
    let Some(component) = args.get("component").filter(|s| !s.trim().is_empty()) else {
        return fail(Kind::Invalid, "table attach requires --component <component>");
    };
    let Some(kind) = args.get("kind").filter(|s| !s.trim().is_empty()) else {
        return fail(Kind::Invalid, "table attach requires --kind <kind>");
    };
    let Some(file_arg) = args.get("file").filter(|s| !s.trim().is_empty()) else {
        return fail(Kind::Invalid, "table attach requires --file <path>");
    };

    let src = open(client, args, src_ref).await?;
    if src.header().component(component).is_none() {
        let has: Vec<&str> = src
            .header()
            .components()
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        return fail(
            Kind::Invalid,
            format!("component {component:?} not found in checkpoint (has {has:?})"),
        );
    }

    let lane = args
        .get("lane")
        .or_else(|| src.lane())
        .unwrap_or("default")
        .to_owned();
    if !label(&lane) {
        return fail(Kind::Invalid, format!("--lane {lane:?}: invalid lane label"));
    }

    let file_path = Path::new(file_arg);
    let table_bytes = fs::read(file_path).map_err(|e| Failure {
        kind: Kind::Io,
        detail: format!("read --file {}: {e}", file_path.display()),
    })?;
    let table_repo_path = match args.get("table-path") {
        Some(p) => p.to_owned(),
        None => default_repo_path(file_path, "table")?,
    };
    check_file(&table_repo_path)?;

    let (meta_repo_path, meta_bytes) = match args.get("meta") {
        Some(meta_arg) => {
            let mp = Path::new(meta_arg);
            let bytes = fs::read(mp).map_err(|e| Failure {
                kind: Kind::Io,
                detail: format!("read --meta {}: {e}", mp.display()),
            })?;
            let repo_path = match args.get("meta-path") {
                Some(p) => p.to_owned(),
                None => default_repo_path(mp, "meta")?,
            };
            check_file(&repo_path)?;
            (Some(repo_path), Some(bytes))
        }
        None => (None, None),
    };

    let mut index = if src.repo_files().contains_key(TABLE_INDEX_PATH) {
        src.download(&Download {
            selection: Selection::RepoFiles {
                paths: vec![TABLE_INDEX_PATH.to_owned()],
            },
            ..Download::default()
        })
        .await?;
        src.table_index()?.unwrap_or_default()
    } else {
        TableIndex::new()
    };

    let replaces: Vec<String> = args
        .all("replaces")
        .into_iter()
        .map(str::to_owned)
        .collect();
    let schedule_fingerprint = args.get("schedule-fingerprint").map(str::to_owned);

    let entry = TableEntry {
        file: table_repo_path.clone(),
        meta: meta_repo_path.clone(),
        component: component.to_owned(),
        replaces,
        kind: kind.to_owned(),
        schedule_fingerprint,
    };
    index.tables.insert(table_id.to_owned(), entry.clone());
    let index_bytes = index.to_bytes()?;

    let store = Store::open(root)?;
    let mut repo_files: BTreeMap<String, ObjectRef> = src.repo_files().clone();
    let table_obj = store.put_bytes(&table_bytes)?;
    repo_files.insert(table_repo_path.clone(), table_obj.clone());
    let meta_obj = match (meta_repo_path.as_ref(), meta_bytes.as_ref()) {
        (Some(path), Some(bytes)) => {
            let obj = store.put_bytes(bytes)?;
            repo_files.insert(path.clone(), obj.clone());
            Some(obj)
        }
        _ => None,
    };
    let index_obj = store.put_bytes(&index_bytes)?;
    repo_files.insert(TABLE_INDEX_PATH.to_owned(), index_obj.clone());

    // Build a new Tree referencing the exact same untouched `model.cozytensors` header.
    let tree_doc = Tree::of(&lane, src.id().clone(), &repo_files)?;
    let tree_ref = store.put_tree(&tree_doc)?;
    let commit = client.publish_tree(&target, &tree_ref).await?;

    let doc = json!({
        "commit": object(&commit),
        "header": object(src.id()),
        "lane": lane,
        "table_id": table_id,
        "entry": entry,
        "table_object": object(&table_obj),
        "meta_object": meta_obj.as_ref().map(object),
        "index_object": object(&index_obj),
    });
    let human = format!(
        "attached table {table_id:?} -> {}@sha256:{} ({lane})\n  header=sha256:{} (unchanged) file={table_repo_path} ({} B)",
        target.model_id,
        commit.sha256,
        src.id().sha256,
        table_obj.length,
    );
    Ok(Some((doc, human)))
}

fn default_repo_path(path: &Path, label_kind: &str) -> Result<String> {
    let Some(name) = path.file_name().and_then(|s| s.to_str()).filter(|s| !s.is_empty()) else {
        return fail(
            Kind::Invalid,
            format!("cannot derive {label_kind} filename from {}", path.display()),
        );
    };
    Ok(format!("tables/{name}"))
}
