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
    calcifer::{OperationKind, hub::{PackagePublish, Published}},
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

use crate::{Calcifer, Here, api::Api, doing::Listed};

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
    work: &Here,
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

    let mut manifest_doc: Value = serde_json::from_slice(&read_member("manifest.json")?).map_err(|e| {
        Error::new(
            Kind::Validation,
            "package_manifest_invalid",
            format!("manifest.json is not valid JSON: {e}"),
        )
    })?;

    let row = api.calcifer.listed("local", None, OperationKind::Publish, manifest_doc["package"].as_str().unwrap_or_default(), 0);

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
    }
    // As everybody who takes it writes it again from the Hub's answer (`hub::release`).
    let manifest_bytes = canonical_json(&manifest_doc).into_bytes();
    if serde_json::from_slice::<Value>(&manifest_bytes).ok().map(|again| canonical_json(&again).into_bytes()).as_ref() != Some(&manifest_bytes) {
        let said = "manifest.json has a number that changes each time it's written, so nobody could check the package.";
        return Err(Error::new(Kind::Validation, "package_manifest_invalid", said).remedy("Write its numbers with fewer digits."));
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
    let named = [org.as_str(), &name, &release];
    let (already, publication, uploaded_bytes) = work.stopped_at(&row, send(&client, named, &blobs, &benchmarks, Some(&row))).await?;
    commit(&client, named, &publication).await?;
    api.releases.forget(hub, &format!("{org}/{name}"));
    Ok(Published {
        package: format!("{org}/{name}"),
        release,
        status: if already { "already published" } else { "published" }.into(),
        changed: !already,
        uploaded_bytes,
        hub: hub.to_string(),
    })
}

/// Declares a release and uploads the files the Hub lacks, told to `row`: whether it's committed already, what to `commit` it by, and the bytes sent.
async fn send(
    client: &api::hub::Client,
    [org, name, release]: [&str; 3],
    blobs: &[(PackageDeclaredFile, Vec<u8>)],
    benchmarks: &[PackageBenchmark],
    row: Option<&Listed<&Calcifer>>,
) -> Result<(bool, String, u64), Error> {
    let declared: Vec<PackageDeclaredFile> = blobs
        .iter()
        .map(|(f, _)| PackageDeclaredFile {
            digest: f.digest.clone(),
            length: f.length,
            path: f.path.clone(),
            media_type: f.media_type.clone(),
        })
        .collect();

    // The Hub commits a release again without saying that it already was.
    let already = match client.get_package_release(org, name, release).await.map_err(|e| e.refusal(|| "cozy login <email>".into())) {
        Ok(_) => true,
        Err(e) if e.kind == Kind::NotFound => false,
        Err(e) => return Err(e),
    };
    let grants = client
        .begin_package_release(org, name, release, &declared, benchmarks)
        .await
        .map_err(|e| e.refusal(|| "cozy login <email>".into()))?;

    if let Some(row) = row {
        row.sized(blobs.iter().filter(|(f, _)| grants.files.iter().any(|grant| grant.path == f.path && !grant.present)).map(|(_, bytes)| bytes.len() as u64).sum());
    }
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
        if let Some(row) = row { row.moved(uploaded_bytes); }
    }
    Ok((already, grants.publication_id, uploaded_bytes))
}

/// Publishes the release that `send` declared: from here on it can't be taken back.
async fn commit(client: &api::hub::Client, [org, name, release]: [&str; 3], publication: &str) -> Result<(), Error> {
    client.finalize_package_release(org, name, release, publication).await.map_err(|e| e.refusal(|| "cozy login <email>".into()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::State, http::StatusCode, routing::{get, post, put}};
    use serde_json::json;
    use std::sync::Mutex;

    /// The Hub's publish routes as v0.51.0 answers them: what is uploaded, whether the release is committed, and a refusal to
    /// commit it.
    #[derive(Clone, Default)]
    struct Hub(Arc<Mutex<(Vec<u8>, bool, bool)>>);
    async fn hub() -> (Hub, api::hub::Client) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let (hub, upload) = (Hub::default(), format!("{origin}/upload"));
        let no = |status: StatusCode, code: &str, message: &str| (status, Json(json!({"error": {"code": code, "message": message}})));
        let card = || (StatusCode::OK, Json(json!({"release": {"release": "1.0.0", "digest": "sha256:00", "created_at": "2026-12-24T00:00:00Z"}, "manifest": {}, "files": [], "benchmark_rows": []})));
        let routes = Router::new()
            .route("/v1/packages/{org}/{name}/releases/{release}", get(move |State(hub): State<Hub>| async move {
                if hub.0.lock().unwrap().1 { card() } else { no(StatusCode::NOT_FOUND, "release.not_found", "no such release") }
            }))
            .route("/v1/packages/{org}/{name}/publish/{release}", post(move |State(hub): State<Hub>| async move {
                let present = !hub.0.lock().unwrap().0.is_empty();
                Json(json!({"publication_id": "p", "files": [{"path": "manifest.json", "digest": "sha256:00", "length": 2, "present": present, "upload": (!present).then(|| json!({"url": upload}))}]}))
            }))
            .route("/upload", put(|State(hub): State<Hub>, body: axum::body::Bytes| async move { hub.0.lock().unwrap().0 = body.to_vec(); }))
            .route("/v1/packages/{org}/{name}/publish/{release}/finalize", post(move |State(hub): State<Hub>| async move {
                let mut hub = hub.0.lock().unwrap();
                if hub.2 { return no(StatusCode::UNPROCESSABLE_ENTITY, "package_release.manifest_invalid", "the manifest names no function"); }
                hub.1 = true;
                card()
            }))
            .with_state(hub.clone());
        tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
        (hub, api::hub::Client::connect(&origin, reqwest::Client::new(), api::hub::Credential::Anonymous))
    }

    #[tokio::test]
    async fn a_release_is_published_once_and_a_refused_one_is_not() {
        let (hub, client) = hub().await;
        let blobs = [(PackageDeclaredFile { digest: "sha256:00".into(), length: 2, path: "manifest.json".into(), media_type: None }, b"{}".to_vec())];
        let publish = async || {
            let named = ["a", "b", "1.0.0"];
            let (already, publication, sent) = send(&client, named, &blobs, &[], None).await?;
            commit(&client, named, &publication).await.map(|()| (already, sent))
        };
        hub.0.lock().unwrap().2 = true;
        let refused = publish().await.unwrap_err();
        assert!(refused.to_string().contains("names no function"), "{refused:?}");
        hub.0.lock().unwrap().2 = false;
        // Its file is there already, and it still wasn't published before now.
        assert_eq!(publish().await.unwrap(), (false, 0));
        assert_eq!(publish().await.unwrap(), (true, 0));
        assert_eq!(hub.0.lock().unwrap().0, b"{}");
    }
}
