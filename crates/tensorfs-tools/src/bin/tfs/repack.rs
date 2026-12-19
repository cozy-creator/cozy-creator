//! `tfs repack <src-ref> <dst-ref>`: pure-CPU lossless repack into block-scoped 64 MiB aligned
//! slabs with pre-commit bit-exact per-tensor & per-asset SHA-256 verification.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::json;
use tensorfs::failure::fail;
use tensorfs::format::label;
use tensorfs::{Client, Kind, Ref, Result};
use tensorfs_tools::{materialize_checkpoint, repack_checkpoint_session, Format};

use crate::{object, open, Args, Done};

#[derive(Debug, PartialEq, Eq)]
enum Dst {
    File(PathBuf),
    Named(Ref),
    Folder(PathBuf),
}

impl Dst {
    fn parse(raw: &str) -> Result<Self> {
        if raw.is_empty() {
            return fail(Kind::Invalid, "repack destination cannot be empty");
        }
        if raw.starts_with("sha256:") {
            return fail(
                Kind::Invalid,
                format!("destination {raw:?}: cannot write to an immutable content digest"),
            );
        }
        if raw.ends_with(".cozytensors") {
            return Ok(Self::File(PathBuf::from(raw)));
        }
        if raw.starts_with("local/") {
            let parsed: Ref = raw.parse()?;
            if parsed.release.is_some() {
                return fail(
                    Kind::Invalid,
                    format!("destination {raw:?}: local target cannot name @release"),
                );
            }
            return Ok(Self::Named(parsed));
        }
        let looks_like_path = raw.starts_with('/')
            || raw.starts_with("./")
            || raw.starts_with("../")
            || raw.starts_with('~')
            || Path::new(raw).is_dir();
        if !looks_like_path && raw.matches('/').count() == 1 {
            if let Ok(parsed) = raw.parse::<Ref>() {
                if !parsed.model_id.starts_with("sha256:") {
                    if parsed.release.is_some() {
                        return fail(
                            Kind::Invalid,
                            format!(
                                "destination {raw:?}: repack destination cannot pin an immutable @release (use <org>/<name> with --lane)"
                            ),
                        );
                    }
                    return Ok(Self::Named(parsed));
                }
            }
        }
        Ok(Self::Folder(PathBuf::from(raw)))
    }
}

pub(crate) async fn run(client: &Client, args: &Args, src_ref: &str, dst_ref: &str) -> Done {
    let dst = Dst::parse(dst_ref)?;
    let src = open(client, args, src_ref).await?;
    let lane = args
        .get("lane")
        .or_else(|| src.lane())
        .unwrap_or("repacked")
        .to_owned();
    if matches!(dst, Dst::Named(_)) && !label(&lane) {
        return fail(Kind::Invalid, format!("--lane {lane:?}: invalid lane label"));
    }

    let quiet = args.on("json");
    let last = Mutex::new(Instant::now() - Duration::from_secs(10));
    let progress = move |done: u64, total: u64| {
        if quiet {
            return;
        }
        let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
        if done == total || last.elapsed() >= Duration::from_secs(2) {
            *last = Instant::now();
            eprintln!("repack {done}/{total} bytes");
        }
    };

    let (repacked_ck, report) = repack_checkpoint_session(client, &src, Some(&progress)).await?;

    let (dst_desc, commit_obj) = match dst {
        Dst::File(path) => {
            repacked_ck.write_file(&path)?;
            (path.display().to_string(), None)
        }
        Dst::Folder(dir) => {
            materialize_checkpoint(&repacked_ck, &dir, Format::Cozytensors, false).await?;
            (dir.display().to_string(), None)
        }
        Dst::Named(target) => {
            let commit = client
                .publish_checkpoint(&target, &report.header, &lane)
                .await?;
            (format!("{} (lane {lane})", target.model_id), Some(commit))
        }
    };

    let mut doc = json!({
        "source_header": object(&report.source_header),
        "header": object(&report.header),
        "source_chunks": report.source_chunks,
        "repacked_chunks": report.repacked_chunks,
        "verified_tensors": report.verified_tensors,
        "verified_parts": report.verified_parts,
        "verified_assets": report.verified_assets,
        "tensor_bytes": report.tensor_bytes,
        "chunk_bytes": report.chunk_bytes,
        "destination": dst_desc,
    });
    if let Some(ref commit) = commit_obj {
        doc["commit"] = object(commit);
        doc["lane"] = json!(lane);
    }

    let commit_note = commit_obj
        .as_ref()
        .map(|c| format!(" commit=sha256:{}", c.sha256))
        .unwrap_or_default();
    let human = format!(
        "repacked -> {dst_desc} header=sha256:{}{commit_note}\n  chunks: {} -> {} ({} B) | verified bit-exact: {} tensors ({} parts), {} assets",
        report.header.sha256,
        report.source_chunks,
        report.repacked_chunks,
        report.chunk_bytes,
        report.verified_tensors,
        report.verified_parts,
        report.verified_assets,
    );
    Ok(Some((doc, human)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dst_parse_classifies_files_named_repos_and_folders() {
        assert_eq!(
            Dst::parse("/tmp/out.cozytensors").unwrap(),
            Dst::File(PathBuf::from("/tmp/out.cozytensors"))
        );
        assert_eq!(
            Dst::parse("out.cozytensors").unwrap(),
            Dst::File(PathBuf::from("out.cozytensors"))
        );
        assert!(matches!(Dst::parse("local/my-model").unwrap(), Dst::Named(r) if r.model_id == "local/my-model"));
        assert!(matches!(Dst::parse("cozy/flux2").unwrap(), Dst::Named(r) if r.model_id == "cozy/flux2"));
        assert_eq!(
            Dst::parse("./out_dir").unwrap(),
            Dst::Folder(PathBuf::from("./out_dir"))
        );
        assert_eq!(
            Dst::parse("/tmp/out_dir").unwrap(),
            Dst::Folder(PathBuf::from("/tmp/out_dir"))
        );
        assert!(Dst::parse("local/my-model@0.1.0").is_err());
        let remote_release_err = Dst::parse("cozy/flux2@0.1.0").unwrap_err();
        assert_eq!(remote_release_err.kind, Kind::Invalid);
        assert!(
            remote_release_err.detail.contains("@release"),
            "unexpected error: {}",
            remote_release_err.detail
        );
        let remote_commit_err = Dst::parse(&format!("cozy/flux2@sha256:{}", "a".repeat(64))).unwrap_err();
        assert_eq!(remote_commit_err.kind, Kind::Invalid);
        let digest_err = Dst::parse(&format!("sha256:{}", "b".repeat(64))).unwrap_err();
        assert_eq!(digest_err.kind, Kind::Invalid);
    }
}
