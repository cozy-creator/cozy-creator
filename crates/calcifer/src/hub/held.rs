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
    hub::{cards, release::{Checked, Release}},
    ids::Digest,
};
use base64::Engine as _;
use platform::{durable, paths::Home};
use sha2::{Digest as _, Sha256};

use crate::api::Api;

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

/// The release kept at `path`, if it's what its digest says.
fn read(path: &std::path::Path) -> Option<(Release, Checked)> {
    let release: Release = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
    let checked = release.check("").ok()?;
    Some((release, checked))
}

/// The releases of `package` this computer holds.
pub(crate) fn releases(api: &Api, hub: &str, package: &str) -> Vec<String> {
    let kept = fs::read_dir(dir(api, hub, package))
        .into_iter()
        .flatten()
        .flatten();
    kept.filter_map(|entry| {
        read(&entry.path())?;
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
    if read(&path).is_some() || !ASKED.lock().expect("asked lock").insert(path) {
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

/// Takes `release` of `package` from its Hub, checked, and holds it here with its module.
pub(crate) async fn keep(api: &Arc<Api>, hub: &str, package: &str, release: &str) -> Result<(Release, Checked), Error> {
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
    let unfit = |why: String| cards::unfit(package, release, &why);
    if plan.release != release {
        return Err(unfit(format!("the Hub sent {}", plan.release)));
    }
    let (taken, url) = plan.taken();
    let checked = taken.check("").map_err(unfit)?;
    api::hub::release::of(&checked.interface, package, release).map_err(unfit)?;
    if let Some(module) = &checked.module {
        if module.length > MAX_WASM_BYTES {
            return Err(unfit(format!("its module has {} bytes, more than a package may", module.length)));
        }
        if crate::runs::files::held(&digest(&module.sha256)?).is_none() {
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
            fetch_blob(&url, &module.sha256, module.length, roots.as_deref()).await?;
        }
    }
    let path = file(api, hub, package, release);
    let bytes = serde_json::to_vec(&taken).expect("a kept release serializes");
    durable::private_dir(path.parent().expect("a release's folder"))
        .and_then(|()| durable::replace(&path, &bytes, 0o600))
        .map_err(|e| Error::internal("release_unheld", e.to_string()))?;
    tracing::info!("{package} {release} is held here for any machine");
    Ok((taken, checked))
}

fn digest(sha256: &str) -> Result<Digest, Error> {
    format!("sha256:{sha256}").parse().map_err(|e: &str| Error::validation("wasm_sha256_invalid", e.to_owned()))
}

/// The module this computer holds under `sha256`.
pub(crate) fn module(sha256: &str) -> Option<PathBuf> {
    crate::runs::files::held(&digest(sha256).ok()?)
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
            "the fetched module.wasm isn't the one in its release's list of files",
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

/// A Hub's release card as it answers it: `card` with a list of files for its manifest, and the digest of that.
#[cfg(test)]
pub(crate) fn answered(mut card: serde_json::Value) -> serde_json::Value {
    let module = api::hub::release::Module { sha256: format!("{:064x}", 1), length: 128 };
    let made = Release::own(&card["manifest"], card["manifest"]["module"].is_object().then_some(&module));
    card["release"]["digest"] = made.check("").unwrap().digest.into();
    card["manifest"] = serde_json::from_str(&made.manifest).unwrap();
    card["files"] = serde_json::to_value(&made.files).unwrap();
    card
}

/// `release` of `package` as a machine takes it from here: its card's digest, the release's own, and the files to
/// stage (the card plus its held `.wasm` module, if any). None when this computer doesn't hold it whole.
pub(crate) fn sent(api: &Api, hub: &str, package: &str, release: &str) -> Option<(String, String, Vec<StagedInput>)> {
    let (kept, checked) = read(&file(api, hub, package, release))?;
    let mut inputs = vec![];
    if let Some(wasm) = &checked.module {
        let path = module(&wasm.sha256)?;
        inputs.push(StagedInput { length: fs::metadata(&path).ok()?.len(), path, digest: digest(&wasm.sha256).ok()? });
    }
    let card = serde_json::to_vec(&kept).ok()?;
    let held = crate::runs::files::hold(&card).ok()?;
    inputs.push(StagedInput { path: crate::runs::files::held(&held)?, digest: held, length: card.len() as u64 });
    Some((held.to_string(), checked.digest, inputs))
}
