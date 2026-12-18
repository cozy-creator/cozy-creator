//! `cozy.package/1` package publishing (`xs-247`).
//!
//! Legacy Python package authoring (`pyproject.toml`/`uv.lock` and `cozy/package_lock`) is retired.
//! Publishing a `cozy.package/1` directory validates `manifest.json` (plus `needs`/`estimate`/`when`
//! CEL static checks and `.wasm` / kernel bundle digests), uploads missing content-addressed blobs,
//! and finalizes the release synchronously on the Hub.
use std::{
    collections::BTreeMap,
    fs,
    sync::Arc,
};

use api::{
    calcifer::hub::{PackagePublish, Published},
    code::LocalCode,
    config::Origin,
    error::{Error, Kind},
    hub::types::{PackageBenchmark, PackageDeclaredFile},
    ids::Digest,
    package_manifest::{
        MEDIA_TYPE_ATTESTATION, MEDIA_TYPE_KERNEL_BUNDLE, MEDIA_TYPE_MANIFEST, MEDIA_TYPE_WASM,
        PackageKind, PackageManifest, canonical_json,
    },
};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

use crate::{Here, api::Api};

/// A package's optional benchmarks file (`benchmarks.json`).
pub(crate) const BENCHMARKS: &str = "benchmarks.json";

/// Maximum size of a `.wasm` component module (32 MiB).
const MAX_WASM_BYTES: usize = 32 * 1024 * 1024;

fn retired() -> Error {
    Error::new(
        Kind::Validation,
        "legacy_python_local_code_retired",
        "legacy Python package authoring (`pyproject.toml`/`uv.lock`) is retired; run `cozy package build` and publish a `cozy.package/1` manifest instead",
    )
}

pub(super) async fn publish(
    api: &Arc<Api>,
    hub: &Origin,
    code: &LocalCode,
    ask: &PackagePublish,
    _work: &Here,
) -> Result<Published, Error> {
    let tree_path = crate::runs::files::held(&code.tree).ok_or_else(|| {
        Error::new(
            Kind::NotFound,
            "package_tree_missing",
            "staged package tree is not held on Calcifer",
        )
    })?;
    let tree_bytes = fs::read(&tree_path)
        .map_err(|e| Error::internal("package_tree_unreadable", e.to_string()))?;
    let members = api::tree::parse(&tree_bytes)
        .map_err(|e| Error::new(Kind::Validation, "package_tree_invalid", e.to_string()))?;

    let prefix = if code.at.is_empty() {
        String::new()
    } else {
        format!("{}/", code.at.trim_end_matches('/'))
    };
    let mut pkg_files: BTreeMap<String, api::tree::Member> = BTreeMap::new();
    for (path, member) in members {
        if prefix.is_empty() {
            pkg_files.insert(path, member);
        } else if let Some(rel) = path.strip_prefix(&prefix) {
            pkg_files.insert(rel.to_owned(), member);
        }
    }

    let read_member = |rel: &str| -> Result<Vec<u8>, Error> {
        let member = pkg_files.get(rel).ok_or_else(|| {
            Error::new(
                Kind::Validation,
                "package_file_missing",
                format!("package is missing required file `{rel}`"),
            )
        })?;
        let digest: Digest = format!("sha256:{}", member.sha256)
            .parse()
            .map_err(|e| Error::internal("package_digest_invalid", format!("{rel}: {e}")))?;
        let held = crate::runs::files::held(&digest).ok_or_else(|| {
            Error::new(
                Kind::NotFound,
                "package_file_unheld",
                format!("staged file `{rel}` is not held on Calcifer"),
            )
        })?;
        fs::read(&held)
            .map_err(|e| Error::internal("package_file_unreadable", format!("{rel}: {e}")))
    };

    if !pkg_files.contains_key("manifest.json") {
        if pkg_files.contains_key("pyproject.toml") {
            return Err(retired());
        }
        return Err(Error::new(
            Kind::Validation,
            "package_manifest_missing",
            "package directory has no `manifest.json`; run `cozy package build` first",
        ));
    }

    let mut manifest_bytes = read_member("manifest.json")?;
    let mut manifest_doc: Value = serde_json::from_slice(&manifest_bytes).map_err(|e| {
        Error::new(
            Kind::Validation,
            "package_manifest_invalid",
            format!("manifest.json is not valid JSON: {e}"),
        )
    })?;

    let mut static_errors = Vec::new();
    if let Err(errs) = PackageManifest::validate_for_publish(&manifest_doc) {
        static_errors.extend(errs);
    }
    static_errors.extend(needs::faults(&manifest_doc));
    static_errors.extend(needs::estimate_faults(&manifest_doc));
    static_errors.extend(needs::label_when_faults(&manifest_doc));
    if !static_errors.is_empty() {
        return Err(Error::new(
            Kind::Validation,
            "package_manifest_invalid",
            format!(
                "manifest.json failed static checks:\n- {}",
                static_errors.join("\n- ")
            ),
        ));
    }

    let manifest: PackageManifest = serde_json::from_value(manifest_doc.clone()).map_err(|e| {
        Error::new(
            Kind::Validation,
            "package_manifest_invalid",
            format!("manifest.json does not match cozy.package/1: {e}"),
        )
    })?;

    let (mut org, name) = manifest
        .package
        .split_once('/')
        .map(|(o, n)| (o.to_owned(), n.to_owned()))
        .ok_or_else(|| {
            Error::new(
                Kind::Validation,
                "package_name_invalid",
                format!(
                    "manifest.json `package` must be `org/name`, got {:?}",
                    manifest.package
                ),
            )
        })?;
    if ask.root && org != api::names::ROOT {
        org = api::names::ROOT.to_owned();
        if let Some(obj) = manifest_doc.as_object_mut() {
            obj.insert("package".into(), Value::String(format!("{org}/{name}")));
        }
        manifest_bytes = canonical_json(&manifest_doc).into_bytes();
    }
    let release = manifest.release.clone();

    // Collect content-addressed media-typed blobs to publish.
    let mut blobs: Vec<(PackageDeclaredFile, Vec<u8>)> = Vec::new();
    let manifest_sha = format!("sha256:{}", hex::encode(Sha256::digest(&manifest_bytes)));
    blobs.push((
        PackageDeclaredFile {
            digest: manifest_sha,
            length: manifest_bytes.len() as i64,
            path: "manifest.json".into(),
            media_type: Some(MEDIA_TYPE_MANIFEST.into()),
        },
        manifest_bytes,
    ));

    match manifest
        .kind()
        .map_err(|e| Error::new(Kind::Validation, "package_manifest_invalid", e))?
    {
        PackageKind::Builtin { .. } => {}
        PackageKind::Wasm { module, kernels } => {
            let wasm_bytes = read_member("module.wasm")?;
            if wasm_bytes.len() > MAX_WASM_BYTES {
                return Err(Error::new(
                    Kind::Validation,
                    "wasm_too_large",
                    format!(
                        "module.wasm is {} bytes (maximum {} MiB)",
                        wasm_bytes.len(),
                        MAX_WASM_BYTES / (1024 * 1024)
                    ),
                ));
            }
            if !wasm_bytes.starts_with(b"\0asm") {
                return Err(Error::new(
                    Kind::Validation,
                    "wasm_magic_invalid",
                    "module.wasm does not begin with WebAssembly magic bytes `\\0asm`",
                ));
            }
            let actual_sha = hex::encode(Sha256::digest(&wasm_bytes));
            let declared_sha = module
                .sha256
                .trim()
                .trim_start_matches("sha256:")
                .to_ascii_lowercase();
            if actual_sha != declared_sha {
                return Err(Error::new(
                    Kind::Validation,
                    "wasm_digest_mismatch",
                    format!(
                        "module.wasm sha256 is {actual_sha}, but manifest.json declares {declared_sha}"
                    ),
                ));
            }
            if module.length > 0 && wasm_bytes.len() as u64 != module.length {
                return Err(Error::new(
                    Kind::Validation,
                    "wasm_length_mismatch",
                    format!(
                        "module.wasm length is {}, but manifest.json declares {}",
                        wasm_bytes.len(),
                        module.length
                    ),
                ));
            }
            blobs.push((
                PackageDeclaredFile {
                    digest: format!("sha256:{actual_sha}"),
                    length: wasm_bytes.len() as i64,
                    path: "module.wasm".into(),
                    media_type: Some(MEDIA_TYPE_WASM.into()),
                },
                wasm_bytes,
            ));

            if pkg_files.contains_key("module.sigstore.json") {
                let sig_bytes = read_member("module.sigstore.json")?;
                let sig_sha = format!("sha256:{}", hex::encode(Sha256::digest(&sig_bytes)));
                blobs.push((
                    PackageDeclaredFile {
                        digest: sig_sha,
                        length: sig_bytes.len() as i64,
                        path: "module.sigstore.json".into(),
                        media_type: Some(MEDIA_TYPE_ATTESTATION.into()),
                    },
                    sig_bytes,
                ));
            }

            for bundle in &kernels {
                let declared_ksha = bundle
                    .sha256
                    .trim()
                    .trim_start_matches("sha256:")
                    .to_ascii_lowercase();
                let rel_path = pkg_files
                    .iter()
                    .find(|(path, member)| {
                        path.starts_with("kernels/")
                            && member.sha256.eq_ignore_ascii_case(&declared_ksha)
                    })
                    .map(|(path, _)| path.clone())
                    .ok_or_else(|| {
                        Error::new(
                            Kind::Validation,
                            "kernel_bundle_missing",
                            format!(
                                "no staged file under `kernels/` matches manifest kernel sha256 {declared_ksha}"
                            ),
                        )
                    })?;
                let kernel_bytes = read_member(&rel_path)?;
                let actual_ksha = hex::encode(Sha256::digest(&kernel_bytes));
                if actual_ksha != declared_ksha {
                    return Err(Error::new(
                        Kind::Validation,
                        "kernel_digest_mismatch",
                        format!(
                            "{rel_path} sha256 is {actual_ksha}, but manifest.json declares {declared_ksha}"
                        ),
                    ));
                }
                blobs.push((
                    PackageDeclaredFile {
                        digest: format!("sha256:{actual_ksha}"),
                        length: kernel_bytes.len() as i64,
                        path: rel_path,
                        media_type: Some(MEDIA_TYPE_KERNEL_BUNDLE.into()),
                    },
                    kernel_bytes,
                ));
            }
        }
    }

    let benchmarks: Vec<PackageBenchmark> = if pkg_files.contains_key(BENCHMARKS) {
        let raw = read_member(BENCHMARKS)?;
        serde_json::from_slice(&raw).map_err(|e| {
            Error::new(
                Kind::Validation,
                "benchmarks_invalid",
                format!("{BENCHMARKS}: {e}"),
            )
        })?
    } else {
        vec![]
    };

    let client = api.machines.hubs.client(hub)?;
    let declared: Vec<PackageDeclaredFile> = blobs
        .iter()
        .map(|(f, _)| PackageDeclaredFile {
            digest: f.digest.clone(),
            length: f.length,
            path: f.path.clone(),
            media_type: f.media_type.clone(),
        })
        .collect();

    let grants = client
        .begin_package_release(&org, &name, &release, &declared, &benchmarks)
        .await
        .map_err(|e| e.refusal(|| "cozy login <email>".into()))?;

    let mut uploaded_bytes = 0u64;
    let http = reqwest::Client::new();
    for grant in &grants.files {
        if grant.present {
            continue;
        }
        let Some(upload) = &grant.upload else {
            return Err(Error::unavailable(
                "package_upload_grant_missing",
                format!("Hub returned no upload URL for {}", grant.path),
            ));
        };
        let (_, bytes) = blobs
            .iter()
            .find(|(f, _)| f.path == grant.path)
            .ok_or_else(|| {
                Error::internal(
                    "package_upload_unknown_path",
                    format!("Hub requested upload of unknown path {}", grant.path),
                )
            })?;
        let mut req = http.put(&upload.url).body(bytes.clone());
        for (k, v) in &upload.required_headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let resp = req.send().await.map_err(|e| {
            Error::unavailable(
                "package_upload_failed",
                format!("uploading {}: {e}", grant.path),
            )
        })?;
        if !resp.status().is_success() {
            return Err(Error::unavailable(
                "package_upload_failed",
                format!("uploading {} returned HTTP {}", grant.path, resp.status()),
            ));
        }
        uploaded_bytes = uploaded_bytes.saturating_add(bytes.len() as u64);
    }

    let finalization = client
        .finalize_package_release(&org, &name, &release, &grants.publication_id)
        .await
        .map_err(|e| e.refusal(|| "cozy login <email>".into()))?;
    if finalization.state == "failed" {
        let detail = finalization
            .error
            .as_ref()
            .and_then(|v| v.get("message").and_then(Value::as_str))
            .map(str::to_owned)
            .unwrap_or_else(|| "Hub rejected the release during finalization".into());
        return Err(Error::new(
            Kind::Validation,
            "package_publish_rejected",
            detail,
        ));
    }

    let changed = uploaded_bytes > 0 || finalization.state != "already_published";
    Ok(Published {
        package: format!("{org}/{name}"),
        release,
        status: if changed {
            "published".into()
        } else {
            "already published".into()
        },
        changed,
        uploaded_bytes,
        hub: hub.to_string(),
        warnings: finalization.warnings,
        lock: None,
    })
}
