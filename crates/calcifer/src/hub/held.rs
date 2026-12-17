//! Releases this computer holds (`cl-1127`, `xs-247`): if TensorHub is unreachable, Calcifer can
//! serve a held `cozy.package/1` install card (manifest + optional `.wasm` module blob by content)
//! to any machine without reading the Hub.
use std::{
    collections::HashSet,
    fs,
    path::PathBuf,
    sync::{Arc, LazyLock, Mutex},
};

use api::{
    calcifer::StagedInput,
    config::Origin,
    error::{Error, Kind},
    hub::types::{WasmArtifact, release_digest},
    ids::Digest,
};
use base64::Engine as _;
use platform::{durable, paths::Home};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

use crate::api::Api;

/// A machine's install card for a release (matches Engine's `published::Card`, its `release.json`).
#[derive(Serialize, Deserialize)]
struct Card {
    interface: Value,
    #[serde(default)]
    digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wasm: Option<WasmArtifact>,
}

/// The maximum `.wasm` size held locally (32 MiB).
const MAX_WASM_BYTES: u64 = 32 * 1024 * 1024;

/// `<calcifer>/held/<hub>`.
fn hub_dir(home: &Home, hub: &str) -> PathBuf {
    let host: String = hub
        .split_once("://")
        .map_or(hub, |(_, rest)| rest)
        .trim_end_matches('/')
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    home.calcifer().join("held").join(host)
}

/// `<calcifer>/held/<hub>/<org>/<name>`.
fn dir(api: &Api, hub: &str, package: &str) -> PathBuf {
    let mut dir = hub_dir(api.machines.hubs.home(), hub);
    dir.extend(package.split('/'));
    dir
}

/// The software `hub` names for machines (`GET /v1/software`), as this computer last read it:
/// an update's target with the Hub unreachable.
const SOFTWARE: &str = "software.json";

pub(crate) fn keep_software(home: &Home, hub: &str, software: &api::hub::types::Software) {
    let path = hub_dir(home, hub).join(SOFTWARE);
    let bytes = serde_json::to_vec(software).expect("software serializes");
    if fs::read(&path).ok().as_deref() != Some(bytes.as_slice()) {
        let _ = durable::private_dir(path.parent().expect("a Hub's folder"))
            .and_then(|()| durable::replace(&path, &bytes, 0o600));
    }
}

pub(crate) fn software(home: &Home, hub: &str) -> Option<api::hub::types::Software> {
    serde_json::from_slice(&fs::read(hub_dir(home, hub).join(SOFTWARE)).ok()?).ok()
}

fn file(api: &Api, hub: &str, package: &str, release: &str) -> PathBuf {
    dir(api, hub, package).join(format!("{}.json", release.replace(['/', '\\'], "_")))
}

/// The releases of `package` this computer holds.
pub(crate) fn releases(api: &Api, hub: &str, package: &str) -> Vec<String> {
    let kept = fs::read_dir(dir(api, hub, package))
        .into_iter()
        .flatten()
        .flatten();
    kept.filter_map(|entry| {
        Some(
            std::path::Path::new(&entry.file_name())
                .file_stem()?
                .to_str()?
                .to_owned(),
        )
    })
    .collect()
}

/// Keeps `release` of `package` behind whatever asked, once per Calcifer: what a later install of
/// it anywhere takes from here when the Hub is unreachable.
pub(crate) fn keep_behind(api: &Arc<Api>, hub: &str, package: &str, release: &str) {
    static ASKED: LazyLock<Mutex<HashSet<PathBuf>>> = LazyLock::new(Mutex::default);
    if crate::private_io::current().is_some_and(|scope| !scope.storage.ordinary) {
        return;
    }
    let path = file(api, hub, package, release);
    if path.is_file() || !ASKED.lock().expect("asked lock").insert(path) {
        return;
    }
    let (api, hub, package, release) = (
        api.clone(),
        hub.to_owned(),
        package.to_owned(),
        release.to_owned(),
    );
    tokio::spawn(async move {
        if let Err(e) = keep(&api, &hub, &package, &release).await {
            tracing::warn!("{package} {release} isn't held here: {e}");
        }
    });
}

async fn keep(api: &Arc<Api>, hub: &str, package: &str, release: &str) -> Result<(), Error> {
    let (org, name) = package
        .split_once('/')
        .ok_or_else(|| Error::new(Kind::Usage, "package_ref_invalid", package.to_owned()))?;
    let hubs = &api.machines.hubs;
    let reader = hubs.reader(hub)?;
    let signed_in = matches!(reader.credential(), ::api::hub::Credential::User(_));
    let plan = reader
        .get_package_download_plan(org, name, release, Some(std::env::consts::ARCH))
        .await
        .map_err(|e| e.refusal(|| "cozy login <email>".into()))?;
    let unread = |what: &str| {
        Error::new(
            Kind::Unavailable,
            "release_plan_invalid",
            format!("its install plan's {what} doesn't read"),
        )
    };
    if plan.release != release {
        return Err(unread("release"));
    }
    let interface: Value = if let Some(manifest) = plan.manifest.clone().filter(Value::is_object) {
        manifest
    } else {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&plan.package_interface.canonical_bytes)
            .ok()
            .and_then(|bytes| String::from_utf8(bytes).ok())
            .ok_or_else(|| unread("interface"))?;
        serde_json::from_str(&bytes).map_err(|_| unread("interface"))?
    };
    let wasm = plan.resolved_wasm(&interface);
    if let Some(ref wasm_art) = wasm {
        if wasm_art.length <= MAX_WASM_BYTES && !wasm_art.url.trim().is_empty() {
            let sha = wasm_art
                .sha256
                .trim()
                .trim_start_matches("sha256:")
                .to_ascii_lowercase();
            let digest: Digest = format!("sha256:{sha}")
                .parse()
                .map_err(|_| unread("wasm digest"))?;
            if crate::runs::files::held(&digest).is_none() {
                let roots = match signed_in {
                    true => hubs
                        .facts(&Origin::parse(hub)?)
                        .await
                        .ok()
                        .map(|facts| facts.ca().to_vec())
                        .filter(|der| !der.is_empty())
                        .map(|der| pem(&der)),
                    false => None,
                };
                if let Err(e) = fetch_blob(&wasm_art.url, &sha, wasm_art.length, roots.as_deref()).await {
                    tracing::warn!("{package} {release}: module.wasm isn't held here yet: {e}");
                }
            }
        }
    }
    let files = plan.resolved_release_files();
    let digest = if !files.is_empty() {
        release_digest(&files)
    } else {
        plan.release_digest.unwrap_or_default()
    };
    let card = Card {
        interface,
        digest,
        wasm,
    };
    let path = file(api, hub, package, release);
    let bytes = serde_json::to_vec(&card).expect("a kept release card serializes");
    durable::private_dir(path.parent().expect("a release's folder"))
        .and_then(|()| durable::replace(&path, &bytes, 0o600))
        .map_err(|e| Error::internal("release_unheld", e.to_string()))?;
    tracing::info!("{package} {release} is held here for any machine");
    Ok(())
}

/// Fetch a `.wasm` blob into this computer's store, verified against `expected_sha`.
async fn fetch_blob(
    url: &str,
    expected_sha: &str,
    expected_len: u64,
    roots: Option<&str>,
) -> Result<(), Error> {
    let mut bytes = Vec::with_capacity(expected_len.min(MAX_WASM_BYTES) as usize);
    let mut sink = |at: u64, frame: &[u8]| {
        bytes.truncate(at as usize);
        bytes.extend_from_slice(frame);
        Ok(())
    };
    tensorfs::fetch::get_pinned_trusting(url, roots.map(str::as_bytes), &mut sink)
        .await
        .map_err(|e| Error::new(Kind::Unavailable, "release_blob_unfetched", e.to_string()))?;
    if hex::encode(Sha256::digest(&bytes)) != expected_sha {
        return Err(Error::new(
            Kind::Unavailable,
            "release_blob_unfetched",
            "fetched module.wasm digest does not match install plan",
        ));
    }
    tokio::task::spawn_blocking(move || crate::runs::files::hold(&bytes))
        .await
        .map_err(|e| Error::internal("release_blob_unheld", e.to_string()))??;
    Ok(())
}

fn pem(der: &[u8]) -> String {
    let body = base64::engine::general_purpose::STANDARD.encode(der);
    let lines: Vec<&str> = body
        .as_bytes()
        .chunks(64)
        .map(|chunk| std::str::from_utf8(chunk).expect("base64 is ASCII"))
        .collect();
    format!(
        "-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
        lines.join("\n")
    )
}

/// `release` of `package` as a machine takes it from here: its card's digest and the files to
/// stage (the card plus its held `.wasm` module, if any). None when this computer doesn't hold it
/// whole.
pub(crate) fn sent(api: &Api, hub: &str, package: &str, release: &str) -> Option<(String, Vec<StagedInput>)> {
    let bytes = fs::read(file(api, hub, package, release)).ok()?;
    let card: Card = serde_json::from_slice(&bytes).ok()?;
    let mut inputs = vec![];
    if let Some(ref wasm) = card.wasm {
        let sha = wasm
            .sha256
            .trim()
            .trim_start_matches("sha256:")
            .to_ascii_lowercase();
        let digest: Digest = format!("sha256:{sha}").parse().ok()?;
        let path = crate::runs::files::held(&digest)?;
        inputs.push(StagedInput {
            length: fs::metadata(&path).ok()?.len(),
            path,
            digest,
        });
    }
    let card_bytes = serde_json::to_vec(&card).ok()?;
    let digest = crate::runs::files::hold(&card_bytes).ok()?;
    let path = crate::runs::files::held(&digest)?;
    inputs.push(StagedInput {
        path,
        digest,
        length: card_bytes.len() as u64,
    });
    Some((digest.to_string(), inputs))
}
