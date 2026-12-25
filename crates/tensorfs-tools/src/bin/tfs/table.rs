//! `tfs table list` / `verify` / `inspect-savings` / `extract` / `attach`: inspect, verify,
//! analyze savings, selectively extract, and attach precomputed side-file tables
//! (`tables/index.json`, `cozy.tables/1`) to any commit `Tree` or plain repository directory
//! without touching `model.cozytensors`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde_json::json;
use tensorfs::failure::fail;
use tensorfs::format::{
    check_file, label, tensor_key_matches_pattern, Config as ComponentConfig,
    ObjectRef, TableEntry, TableIndex, Tree, TABLE_INDEX_FORMAT, TABLE_INDEX_PATH,
};
use tensorfs::store::StoreWriter;
use tensorfs::{Client, Download, Failure, Kind, Ref, Result, Selection};
use tensorfs_tools::export_safetensors_selected;
use tensorfs_tools::format::config_json;
use tensorfs_tools::tables::{
    attach_side_file_to_dir, format_bytes_human, inspect_savings_header, inspect_savings_repo_dir,
    inspect_side_file_bytes, repo_files_side_file_bytes, verify_repo_dir,
    verify_session_checkpoint, write_file_atomic,
};

use crate::{object, open, Args, Done};

pub(crate) async fn list(client: &Client, args: &Args, reference: &str) -> Done {
    let dir_path = Path::new(reference);
    if dir_path.is_dir() {
        let index_path = dir_path.join(TABLE_INDEX_PATH);
        let index = match fs::read(&index_path) {
            Ok(bytes) => Some(TableIndex::parse(&bytes)?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => {
                return Err(Failure {
                    kind: Kind::Io,
                    detail: format!("read {}: {e}", index_path.display()),
                });
            }
        };
        let tables_json = match &index {
            Some(idx) => json!(idx.tables),
            None => json!({}),
        };
        let digests_json = match &index {
            Some(idx) => json!(idx.digests),
            None => json!({}),
        };
        let doc = json!({
            "path": reference,
            "format": index.as_ref().map(|i| i.format.as_str()).unwrap_or(TABLE_INDEX_FORMAT),
            "tables": tables_json,
            "digests": digests_json,
        });
        let human = format_table_list_human(reference, index.as_ref());
        return Ok(Some((doc, human)));
    }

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
    let digests_json = match &index {
        Some(idx) => json!(idx.digests),
        None => json!({}),
    };
    let doc = json!({
        "header": object(ck.id()),
        "tree": ck.tree().map(object),
        "lane": ck.lane(),
        "format": index.as_ref().map(|i| i.format.as_str()).unwrap_or(TABLE_INDEX_FORMAT),
        "tables": tables_json,
        "digests": digests_json,
    });
    let label = format!("sha256:{}", ck.id().sha256);
    let human = format_table_list_human(&label, index.as_ref());

    Ok(Some((doc, human)))
}

fn format_table_list_human(subject: &str, index: Option<&TableIndex>) -> String {
    match index {
        Some(idx) if !idx.tables.is_empty() => {
            let mut lines = vec![format!("{subject} ({} table(s))", idx.tables.len())];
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
                let sha = idx
                    .digest_of(&entry.file)
                    .map(|s| format!(" sha256={}", &s[..12.min(s.len())]))
                    .unwrap_or_default();
                lines.push(format!(
                    "  {id}: component={} kind={} file={}{sha}{meta}{fp} replaces={:?}",
                    entry.component, entry.kind, entry.file, entry.replaces
                ));
            }
            lines.join("\n")
        }
        _ => format!("{subject}: no side-file tables ({TABLE_INDEX_PATH})"),
    }
}

pub(crate) async fn verify(client: &Client, args: &Args, target: &str) -> Done {
    let target_path = Path::new(target);
    let report = if target_path.is_dir() {
        verify_repo_dir(target_path)?
    } else {
        let ck = open(client, args, target).await?;
        if !ck.repo_files().contains_key(TABLE_INDEX_PATH) {
            return fail(
                Kind::NotFound,
                format!("checkpoint {target:?} does not attach {TABLE_INDEX_PATH}"),
            );
        }
        ck.download(&Download {
            selection: Selection::RepoFiles {
                paths: vec![TABLE_INDEX_PATH.to_owned()],
            },
            ..Download::default()
        })
        .await?;
        let index = ck.table_index()?.ok_or_else(|| Failure {
            kind: Kind::NotFound,
            detail: format!("checkpoint {target:?} missing {TABLE_INDEX_PATH}"),
        })?;
        let mut to_fetch = Vec::new();
        for entry in index.tables.values() {
            if ck.repo_files().contains_key(&entry.file) {
                to_fetch.push(entry.file.clone());
            }
            if let Some(ref meta) = entry.meta {
                if ck.repo_files().contains_key(meta) {
                    to_fetch.push(meta.clone());
                }
            }
        }
        if !to_fetch.is_empty() {
            ck.download(&Download {
                selection: Selection::RepoFiles { paths: to_fetch },
                ..Download::default()
            })
            .await?;
        }
        verify_session_checkpoint(&ck)?
    };

    let doc = serde_json::to_value(&report).map_err(|e| Failure {
        kind: Kind::Invalid,
        detail: format!("serialize verify report: {e}"),
    })?;
    let mut lines = vec![format!(
        "verified {} ({} table(s), index sha256:{})",
        report.format,
        report.entries.len(),
        report.index_sha256
    )];
    for e in &report.entries {
        lines.push(format!(
            "  {}: component={} kind={} file={} ({} tensors, {}, sha256={}) skips {} chunk(s) / {} ({} tensors, groups={:?})",
            e.table_id,
            e.component,
            e.kind,
            e.file,
            e.tensor_count,
            format_bytes_human(e.file_bytes),
            &e.file_sha256[..12.min(e.file_sha256.len())],
            e.skipped_chunks,
            format_bytes_human(e.skipped_bytes),
            e.matched_replaced_tensors,
            e.excluded_components,
        ));
    }
    lines.push(format!(
        "  total side-files: {} | total skippable chunks: {}",
        format_bytes_human(report.total_side_file_bytes),
        format_bytes_human(report.total_skipped_bytes),
    ));
    Ok(Some((doc, lines.join("\n"))))
}

pub(crate) async fn inspect_savings(client: &Client, args: &Args, target: &str) -> Done {
    let excludes: Vec<String> = args
        .all("exclude")
        .into_iter()
        .map(str::to_owned)
        .collect();
    if excludes.is_empty() {
        return fail(
            Kind::Invalid,
            "table inspect-savings requires --exclude <components|groups|globs>",
        );
    }
    let component = args.get("component");
    let target_path = Path::new(target);
    let report = if target_path.is_dir() {
        inspect_savings_repo_dir(target_path, &excludes, component)?
    } else {
        let ck = open(client, args, target).await?;
        let side_bytes = repo_files_side_file_bytes(ck.repo_files());
        inspect_savings_header(ck.header(), ck.id(), side_bytes, &excludes, component)?
    };

    let doc = serde_json::to_value(&report).map_err(|e| Failure {
        kind: Kind::Invalid,
        detail: format!("serialize inspect-savings report: {e}"),
    })?;
    let mut lines = vec![
        format!(
            "savings for sha256:{} (exclude={:?})",
            report.header_sha256, report.excludes
        ),
        format!(
            "  total repo bytes:        {}",
            format_bytes_human(report.total_repo_bytes)
        ),
        format!(
            "  total checkpoint bytes:  {}",
            format_bytes_human(report.total_checkpoint_bytes)
        ),
        format!(
            "  selective download:      {} ({}/{} chunks kept, {} tensors kept, {} excluded)",
            format_bytes_human(report.selective_download_bytes),
            report.total_chunks.saturating_sub(report.skipped_chunks),
            report.total_chunks,
            report.kept_tensors,
            report.excluded_tensors,
        ),
        format!(
            "  skipped chunk bytes:     {} ({} chunk(s))",
            format_bytes_human(report.skipped_chunk_bytes),
            report.skipped_chunks,
        ),
        format!(
            "  side-file table bytes:   {}",
            format_bytes_human(report.side_file_table_bytes)
        ),
        format!(
            "  net download bytes:      {} (net savings: {} / {:.1}%)",
            format_bytes_human(report.net_download_bytes),
            format_bytes_human(report.net_savings_bytes),
            report.net_savings_percent,
        ),
    ];
    if report.overlap_chunks > 0 {
        lines.push(format!(
            "  WARNING: {} excluded chunk(s) ({}) overlap kept tensors; run `tfs repack` to isolate them",
            report.overlap_chunks,
            format_bytes_human(report.overlap_bytes),
        ));
    }
    Ok(Some((doc, lines.join("\n"))))
}

pub(crate) fn attach_dir(args: &Args, repo_dir: &str) -> Done {
    let dir = Path::new(repo_dir);
    if !dir.is_dir() {
        return fail(
            Kind::Invalid,
            format!(
                "single-argument `table attach` expects an existing repository directory, got {repo_dir:?} (for store/Hub refs pass `<src-ref> <dst-ref>`)"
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

    let replaces: Vec<String> = args
        .all("replaces")
        .into_iter()
        .map(str::to_owned)
        .collect();
    let schedule_fingerprint = args.get("schedule-fingerprint").map(str::to_owned);

    let entry = TableEntry {
        file: table_repo_path.clone(),
        meta: meta_repo_path,
        component: component.to_owned(),
        replaces,
        kind: kind.to_owned(),
        schedule_fingerprint,
    };

    let attached = attach_side_file_to_dir(
        dir,
        table_id,
        entry,
        &table_bytes,
        meta_bytes.as_deref(),
    )?;

    let doc = json!({
        "repo_dir": repo_dir,
        "table_id": attached.table_id,
        "entry": attached.entry,
        "tensor_count": attached.tensor_count,
        "table_object": object(&attached.table_object),
        "meta_object": attached.meta_object.as_ref().map(object),
        "index_object": object(&attached.index_object),
    });
    let human = format!(
        "attached table {table_id:?} -> {}\n  file={table_repo_path} ({} tensors, {}, sha256:{})\n  index={TABLE_INDEX_PATH} (sha256:{})",
        dir.display(),
        attached.tensor_count,
        format_bytes_human(attached.table_object.length),
        attached.table_object.sha256,
        attached.index_object.sha256,
    );
    Ok(Some((doc, human)))
}

pub(crate) async fn attach(
    client: &Client,
    writer: &StoreWriter,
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

    // Validate side-file tensors/dtypes before committing to the store.
    let summary = inspect_side_file_bytes(&table_repo_path, &table_bytes)?;

    let (meta_repo_path, meta_bytes) = match args.get("meta") {
        Some(meta_arg) => {
            let mp = Path::new(meta_arg);
            let bytes = fs::read(mp).map_err(|e| Failure {
                kind: Kind::Io,
                detail: format!("read --meta {}: {e}", mp.display()),
            })?;
            let meta_val: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| Failure {
                kind: Kind::Invalid,
                detail: format!("--meta {} is not valid JSON: {e}", mp.display()),
            })?;
            if let Some(declared_sha) = meta_val.get("tensor_sha256").and_then(serde_json::Value::as_str) {
                if declared_sha != summary.sha256.as_str() {
                    return fail(
                        Kind::Integrity,
                        format!(
                            "--meta tensor_sha256 ({declared_sha}) != --file sha256 ({})",
                            summary.sha256
                        ),
                    );
                }
            }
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

    let handle = writer.handle();
    let mut repo_files: BTreeMap<String, ObjectRef> = src.repo_files().clone();
    let table_obj = handle.put_bytes(&table_bytes)?;
    repo_files.insert(table_repo_path.clone(), table_obj.clone());
    index.set_digest(table_repo_path.as_str(), table_obj.sha256.as_str());
    let meta_obj = match (meta_repo_path.as_ref(), meta_bytes.as_ref()) {
        (Some(path), Some(bytes)) => {
            let obj = handle.put_bytes(bytes)?;
            repo_files.insert(path.clone(), obj.clone());
            index.set_digest(path.as_str(), obj.sha256.as_str());
            Some(obj)
        }
        _ => None,
    };
    index.tables.insert(table_id.to_owned(), entry.clone());
    // Canonical sorted-key JSON with SHA-256 digests recorded.
    let index_bytes = index.to_bytes()?;
    let index_obj = handle.put_bytes(&index_bytes)?;
    repo_files.insert(TABLE_INDEX_PATH.to_owned(), index_obj.clone());

    // Build a new Tree referencing the exact same untouched `model.cozytensors` header.
    let tree_doc = Tree::of(&lane, src.id().clone(), &repo_files)?;
    let tree_ref = handle.publish_tree(&tree_doc)?;
    let commit = client.publish_tree(&target, &tree_ref).await?;
    // The one that was published: a header with paths of the computer that made it goes without them.
    let header = writer.store().tree(&commit)?.header()?.1.clone();

    let doc = json!({
        "commit": object(&commit),
        "header": object(&header),
        "lane": lane,
        "table_id": table_id,
        "entry": entry,
        "tensor_count": summary.tensor_count,
        "table_object": object(&table_obj),
        "meta_object": meta_obj.as_ref().map(object),
        "index_object": object(&index_obj),
    });
    let human = format!(
        "attached table {table_id:?} -> {}@sha256:{} ({lane})\n  header=sha256:{} file={table_repo_path} ({} tensors, {}, sha256:{})",
        target.model_id,
        commit.sha256,
        header.sha256,
        summary.tensor_count,
        format_bytes_human(table_obj.length),
        table_obj.sha256,
    );
    Ok(Some((doc, human)))
}

pub(crate) async fn extract(client: &Client, args: &Args, src_ref: &str) -> Done {
    let Some(component) = args.get("component").filter(|s| !s.trim().is_empty()) else {
        return fail(Kind::Invalid, "table extract requires --component <component>");
    };
    let includes: Vec<String> = args
        .all("include")
        .into_iter()
        .flat_map(|raw| raw.split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if includes.is_empty() {
        return fail(Kind::Invalid, "table extract requires --include <glob>");
    }
    let Some(out_arg) = args.get("out").filter(|s| !s.trim().is_empty()) else {
        return fail(
            Kind::Invalid,
            "table extract requires --out <path.safetensors>",
        );
    };
    if out_arg.ends_with(".cozytensors") {
        return fail(
            Kind::Invalid,
            format!("--out {out_arg:?} must be a .safetensors path, not .cozytensors"),
        );
    }
    let meta_key = match args.get("meta-key") {
        Some(k) if k.trim().is_empty() => {
            return fail(Kind::Invalid, "--meta-key must be non-empty");
        }
        Some(k) => Some(k),
        None => None,
    };
    let meta_out_arg = match args.get("meta-out") {
        Some(p) if p.trim().is_empty() => {
            return fail(Kind::Invalid, "--meta-out must be non-empty");
        }
        Some(p) => Some(p),
        None => None,
    };
    if meta_key.is_some() && meta_out_arg.is_none() {
        return fail(Kind::Invalid, "--meta-key requires --meta-out <path.json>");
    }

    let src = open(client, args, src_ref).await?;
    let Some(comp) = src.header().component(component) else {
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
    };

    let matched_keys: Vec<String> = comp
        .tensors
        .iter()
        .filter(|t| {
            includes
                .iter()
                .any(|pat| tensor_key_matches_pattern(&t.key, pat))
        })
        .map(|t| t.key.clone())
        .collect();
    if matched_keys.is_empty() {
        return fail(
            Kind::NotFound,
            format!(
                "no tensors in component {component:?} matched --include {includes:?} (component has {} tensor(s))",
                comp.tensors.len()
            ),
        );
    }

    // Validate and serialize optional companion metadata before downloading payload bytes.
    let meta_bytes = match meta_out_arg {
        Some(_) => Some(extract_meta_json(component, &comp.config, meta_key)?),
        None => None,
    };

    let fetched = src
        .download(&Download {
            selection: Selection::Tensors {
                component: component.to_owned(),
                keys: matched_keys.clone(),
            },
            ..Download::default()
        })
        .await?;

    let out_path = Path::new(out_arg);
    let summary = export_safetensors_selected(&src, component, &matched_keys, out_path, false)?;

    let meta_object = match (meta_out_arg, meta_bytes.as_ref()) {
        (Some(meta_path_str), Some(bytes)) => {
            write_file_atomic(Path::new(meta_path_str), bytes)?;
            Some(ObjectRef::of(bytes))
        }
        _ => None,
    };

    let doc = json!({
        "header": object(src.id()),
        "tree": src.tree().map(object),
        "lane": src.lane(),
        "component": component,
        "include": includes,
        "out": out_arg,
        "sha256": summary.sha256,
        "tensor_count": summary.tensor_count,
        "payload_bytes": summary.payload_bytes,
        "total_bytes": summary.total_bytes,
        "fetched_bytes": fetched.origin.saturating_add(fetched.volume),
        "local_bytes": fetched.local,
        "meta_out": meta_out_arg,
        "meta_key": meta_key,
        "meta_object": meta_object.as_ref().map(object),
    });
    let meta_line = match (meta_out_arg, meta_object.as_ref()) {
        (Some(path), Some(obj)) => format!(
            "\n  meta={path} ({}, sha256:{})",
            format_bytes_human(obj.length),
            obj.sha256
        ),
        _ => String::new(),
    };
    let human = format!(
        "extracted {} tensor(s) from {component} -> {out_arg}\n  file={out_arg} ({}, payload {}, sha256:{}){meta_line}",
        summary.tensor_count,
        format_bytes_human(summary.total_bytes),
        format_bytes_human(summary.payload_bytes),
        summary.sha256,
    );
    Ok(Some((doc, human)))
}

fn extract_meta_json(
    component: &str,
    config: &ComponentConfig,
    meta_key: Option<&str>,
) -> Result<Vec<u8>> {
    match meta_key {
        Some(key) => {
            let Some(val) = config.get(key) else {
                let has: Vec<&str> = config.keys().map(String::as_str).collect();
                return fail(
                    Kind::NotFound,
                    format!(
                        "component {component:?} config missing --meta-key {key:?} (has {has:?})"
                    ),
                );
            };
            let mut wrapped = ComponentConfig::new();
            wrapped.insert(key.to_owned(), val.clone());
            Ok(config_json(&wrapped))
        }
        None => Ok(config_json(config)),
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_meta_json_wraps_selected_key_or_writes_full_config() {
        let mut cfg = ComponentConfig::new();
        cfg.insert("hidden_size".into(), json!(5376));
        cfg.insert(
            "adaln_tables".into(),
            json!({
                "steps": 8,
                "shift": 3.0,
                "sigmas": [1.0, 0.5],
            }),
        );

        let wrapped_bytes = extract_meta_json("transformer", &cfg, Some("adaln_tables")).unwrap();
        let wrapped: serde_json::Value = serde_json::from_slice(&wrapped_bytes).unwrap();
        assert_eq!(
            wrapped,
            json!({
                "adaln_tables": {
                    "steps": 8,
                    "shift": 3.0,
                    "sigmas": [1.0, 0.5],
                }
            })
        );

        let full_bytes = extract_meta_json("transformer", &cfg, None).unwrap();
        let full: serde_json::Value = serde_json::from_slice(&full_bytes).unwrap();
        assert_eq!(full["hidden_size"], json!(5376));
        assert_eq!(full["adaln_tables"]["steps"], json!(8));

        let err = extract_meta_json("transformer", &cfg, Some("missing_key")).unwrap_err();
        assert_eq!(err.kind, Kind::NotFound);
    }

    #[test]
    fn args_parse_accepts_table_extract_flags() {
        let argv: Vec<String> = [
            "table",
            "extract",
            "minimaxai/minimax-h3@1.0.0-rc.8",
            "--component",
            "transformer",
            "--include",
            "*.table",
            "--include",
            "norm_out.table",
            "--out",
            "/tmp/adaln.safetensors",
            "--meta-key",
            "adaln_tables",
            "--meta-out",
            "/tmp/adaln.json",
            "--lane",
            "bf16",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let parsed = Args::parse(&argv).unwrap();
        assert_eq!(
            parsed.pos,
            vec!["table", "extract", "minimaxai/minimax-h3@1.0.0-rc.8"]
        );
        assert_eq!(parsed.get("component"), Some("transformer"));
        assert_eq!(parsed.all("include"), vec!["*.table", "norm_out.table"]);
        assert_eq!(parsed.get("out"), Some("/tmp/adaln.safetensors"));
        assert_eq!(parsed.get("meta-key"), Some("adaln_tables"));
        assert_eq!(parsed.get("meta-out"), Some("/tmp/adaln.json"));
        assert_eq!(parsed.get("lane"), Some("bf16"));
    }
}
