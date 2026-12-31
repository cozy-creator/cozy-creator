//! Release cards this computer keeps under its cozy home (`root`). A release never changes, so its
//! card is read from the Hub once and kept forever, by release. Calcifer binds runs with these, and
//! so do the verbs that name a release.
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use platform::durable;
use crate::error::{Error, Kind};
use crate::hub::{release::Release, types::listed};
use crate::interface::Interface;
use crate::package_manifest::ReleaseBlob;
use serde_json::Value;

use crate::hub::Client;

/// What a card kept now holds that one kept before may not (`Card::current`): 2, every field of its benchmarks (cl-1279: a card kept by
/// 0.26 lost `lane`, `budget_bytes`, the CPU and memory fields as its cozy read them). Raised whenever a kept card would lose more.
const KEPT: u64 = 2;

/// A release's card: its release and package interface, read from the Hub's answer.
#[derive(Debug)]
pub struct Card {
    pub release: String,
    pub interface: Interface,
    /// The card as the Hub answered it.
    document: Value,
}

impl Card {
    /// What the package does in a line.
    pub fn summary(&self) -> &str {
        self.document["summary"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or_else(|| self.interface_document().get("summary").and_then(Value::as_str))
            .unwrap_or_default()
    }

    /// It was kept by a cozy that keeps all this one reads of it (`KEPT`).
    fn current(&self) -> bool {
        self.document["kept"].as_u64().is_some_and(|kept| kept >= KEPT)
    }

    /// The release's digest (`types::release_digest`). None: it's a built-in's.
    pub fn digest(&self) -> Option<&str> {
        self.document["release"]["digest"].as_str().filter(|digest| !digest.is_empty())
    }

    /// The package's manifest.
    pub fn interface_document(&self) -> &Value {
        &self.document["manifest"]
    }

    /// Declared first-party runtime family (`"flux2"`, `"llm"`, …), if any.
    pub fn family(&self) -> Option<&str> {
        crate::interface::family(self.interface_document())
    }

    /// Whether this release is a manifest-only first-party package (`family` declared, no `.wasm` module).
    pub fn is_manifest_only_builtin(&self) -> bool {
        self.family().is_some() && !self.has_wasm_artifact()
    }

    /// Its publisher's benchmarks (cl-1024): every row where its Hub serves them all (`benchmark_rows`, th-421), else those a cozy
    /// before them reads. None for a release published before the Hub kept them: a card read from a Hub without them is of such a
    /// release, so it is never read again for them.
    pub fn benchmarks(&self) -> Vec<crate::estimate::Benchmark> {
        let rows = match self.document.get("benchmark_rows") {
            Some(every) if every.is_array() => every,
            _ => &self.document["benchmarks"],
        };
        serde_json::from_value(rows.clone()).unwrap_or_default()
    }

    /// Whether this release ships a `.wasm` module.
    pub fn has_wasm_artifact(&self) -> bool {
        self.interface_document().get("module").is_some_and(Value::is_object)
    }

    /// Whether this release declares custom GPU kernels requiring an isolated child OS worker
    /// (`cozy __cozy_wasm_gpu_worker`, `#4591`). Fails closed on malformed/non-empty custom kernel
    /// fields.
    pub fn uses_custom_gpu_kernels(&self) -> bool {
        self.interface.uses_custom_gpu_kernels || crate::interface::uses_custom_gpu_kernels(self.interface_document())
    }

    /// Execution trust tier for this release card.
    pub fn trust_tier(&self) -> crate::custom_kernels::WasmTrustTier {
        if self.uses_custom_gpu_kernels() {
            crate::custom_kernels::WasmTrustTier::IsolatedCustomGpuKernel
        } else {
            crate::custom_kernels::WasmTrustTier::PureStrassen
        }
    }

    /// The card of a `.wasm` package on this computer, from what its release says once it's checked.
    pub fn from_wasm(release: String, summary: &str, digest: &str, manifest: Value, interface: Interface) -> Self {
        let document = serde_json::json!({ "release": { "release": release, "digest": digest }, "summary": summary, "manifest": manifest });
        Self { release, interface, document }
    }

    /// Build a card for a built-in Strassen / LLM package (`cozy_model_catalog::CATALOG`).
    pub fn from_builtin(builtin: &crate::builtins::BuiltinPackage) -> Self {
        let interface_doc = builtin.interface_value();
        let interface = Interface::parse(&interface_doc)
            .expect("built-in package manifest must parse as cozy.package/1");
        let release = crate::release().to_owned();
        let document = serde_json::json!({
            "release": { "release": release },
            "summary": builtin.summary,
            "manifest": interface_doc,
        });
        Self {
            release,
            interface,
            document,
        }
    }
}

/// Where `hub`'s cards live under `root`, the cozy home (`~/.cozy/cache/hub-cards/<host>/`,
/// kept separate from `~/.cozy/packages/<sha256>/` where installed `.wasm` packages live).
fn hub_dir(root: &Path, hub: &str) -> PathBuf {
    let host = hub.split_once("://").map_or(hub, |(_, rest)| rest);
    let host: String = host
        .trim_end_matches('/')
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' })
        .collect();
    root.join("cache").join("hub-cards").join(host)
}

/// Where `(hub, package)`'s cards live under `root`.
fn dir(root: &Path, hub: &str, package: &str) -> PathBuf {
    let mut dir = hub_dir(root, hub);
    dir.extend(package.split('/'));
    dir
}

/// One page of a Hub's catalog as it answered, by its ETag (cl-1174): what it listed, each package with its newest release if it has
/// one, and the catalog's size. A page the Hub says is unchanged (304) is read from here.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Page {
    pub offset: u32,
    pub etag: String,
    pub rows: Vec<(String, Option<String>)>,
    pub total: i64,
}

/// Keeps what `hub` listed at its last whole read, each package with its newest release, beside their cards: a list asked before
/// the Hub answers again, after a restart too, stands on it (cl-975). With the pages it was read from that carried an ETag.
pub fn keep_listed(root: &Path, hub: &str, listed: &[(String, String)], pages: &[Page]) {
    let dir = hub_dir(root, hub);
    let read_at_ms = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64;
    let document = serde_json::json!({ "read_at_ms": read_at_ms, "packages": listed, "pages": pages });
    // One that cannot be kept is the next restart's to read again.
    drop(durable::private_dir(&dir).and_then(|()| durable::replace(&dir.join(LISTED), document.to_string().as_bytes(), 0o600)));
}

/// What `hub` listed at its last whole read (`keep_listed`), and when.
pub fn kept_listed(root: &Path, hub: &str) -> Option<(SystemTime, Vec<(String, String)>)> {
    let document: Value = serde_json::from_slice(&std::fs::read(hub_dir(root, hub).join(LISTED)).ok()?).ok()?;
    let at = UNIX_EPOCH + Duration::from_millis(document["read_at_ms"].as_u64()?);
    Some((at, serde_json::from_value(document["packages"].clone()).ok()?))
}

/// The pages of `hub`'s catalog kept with its last whole read (`keep_listed`): none from a Hub that sent no ETag, or a Calcifer before.
pub fn kept_pages(root: &Path, hub: &str) -> Vec<Page> {
    let read = || -> Option<Vec<Page>> {
        let document: Value = serde_json::from_slice(&std::fs::read(hub_dir(root, hub).join(LISTED)).ok()?).ok()?;
        serde_json::from_value(document.get("pages")?.clone()).ok()
    };
    read().unwrap_or_default()
}

/// The file `keep_listed` writes: not a card, nor an org's folder.
const LISTED: &str = "listed.json";

/// A failed Hub call as a refusal.
pub fn refusal(error: crate::hub::Error) -> Error {
    error.refusal(|| "cozy login <email>".into())
}

/// The card of `release`: the kept one, else the Hub's, which is then kept.
/// `client` is made only when the Hub is read.
pub async fn card(
    client: impl FnOnce() -> Result<Client, Error>,
    root: &Path,
    hub: &str,
    package: &str,
    release: &str,
) -> Result<Card, Error> {
    match kept(root, hub, package, release) {
        Some(card) if card.current() => Ok(card),
        // Kept by a cozy that kept less of it: read once more, else as it stands.
        Some(card) => Ok(from_hub(client, root, hub, package, release).await.unwrap_or(card)),
        None => from_hub(client, root, hub, package, release).await,
    }
}

async fn from_hub(client: impl FnOnce() -> Result<Client, Error>, root: &Path, hub: &str, package: &str, release: &str) -> Result<Card, Error> {
    let (org, name) = package.split_once('/').expect("a package is org/name");
    let answer = client()?.get_package_release(org, name, release).await;
    let document = answer.map_err(|e| absent(refusal(e), &format!("{package}@{release}")))?;
    let document = serde_json::to_value(&document).expect("a card serializes");
    // Not only of the release that the Hub itself names: that could be another one, whole in itself.
    super::release::of(&document["manifest"], package, release).map_err(|why| unfit(package, release, &why))?;
    keep(root, hub, package, &document)
}

/// A package's releases as its Hub answered.
#[derive(Debug, Default)]
pub struct Releases {
    /// The release a run naming none takes (`release::newest` of those not yanked).
    pub newest: Option<String>,
    /// Every release it has, yanked or not.
    pub released: HashSet<String>,
    pub yanked: HashSet<String>,
}

impl Releases {
    /// Every release that isn't yanked.
    pub fn open(&self) -> impl Iterator<Item = &str> {
        self.released.iter().map(String::as_str).filter(|release| !self.yanked.contains(*release))
    }

    /// The newest release, or why `package` has none to run.
    pub fn newest(&self, package: &str) -> Result<String, Error> {
        self.newest.clone().ok_or_else(|| {
            Error::new(Kind::NotFound, "package_unreleased", format!("{package} has no release you can run yet."))
                .remedy("Its owner needs to publish one first.")
        })
    }
}

/// `package`'s releases at its Hub now.
pub async fn releases(client: &Client, package: &str) -> Result<Releases, Error> {
    let (org, name) = package.split_once('/').expect("a package is org/name");
    let card = client.get_package(org, name).await.map_err(|e| absent(refusal(e), package))?;
    let yanked = |row: &&crate::hub::types::CatalogRelease| row.yanked == Some(true) || row.yanked_at.as_deref().is_some_and(|at| !at.is_empty());
    let mut read = Releases {
        newest: None,
        released: card.releases.iter().map(|row| row.release.clone()).collect(),
        yanked: card.releases.iter().filter(yanked).map(|row| row.release.clone()).collect(),
    };
    read.newest = crate::release::newest(read.open()).map(str::to_owned);
    Ok(read)
}

/// The Hub's 404 names what it lacks, and where to look.
fn absent(error: Error, what: &str) -> Error {
    if error.kind != Kind::NotFound {
        return error;
    }
    let name = what.split('@').next().unwrap_or(what);
    Error::new(
        Kind::NotFound,
        "package_not_found",
        format!("The Hub has no package {what}."),
    )
    .cause(error.into_inner().code)
    .next(format!(
        "cozy package ls {}",
        name.rsplit('/').next().unwrap_or(name)
    ))
}

/// The kept card of `release`.
pub fn kept(root: &Path, hub: &str, package: &str, release: &str) -> Option<Card> {
    let path = file(&dir(root, hub, package), release);
    let document: Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    read(&document).ok()
}

/// The packages (`org/name`) with a card kept from `hub`.
pub fn kept_packages(root: &Path, hub: &str) -> Vec<String> {
    let entries = |dir: &Path| std::fs::read_dir(dir).into_iter().flatten().flatten().filter(|e| e.path().is_dir()).collect::<Vec<_>>();
    (entries(&hub_dir(root, hub)).into_iter())
        .flat_map(|org| entries(&org.path()).into_iter().map(move |name| format!("{}/{}", org.file_name().to_string_lossy(), name.file_name().to_string_lossy())))
        .collect()
}

/// The releases of `package` whose cards are kept.
pub fn kept_releases(root: &Path, hub: &str, package: &str) -> Vec<String> {
    let cards = std::fs::read_dir(dir(root, hub, package)).into_iter().flatten().flatten();
    cards.filter_map(|card| Some(Path::new(&card.file_name()).file_stem()?.to_str()?.to_owned())).collect()
}

/// Keeps a release card as the Hub answered it, marked as kept by this cozy (`KEPT`).
pub(crate) fn keep(root: &Path, hub: &str, package: &str, document: &Value) -> Result<Card, Error> {
    let mut document = document.clone();
    document["kept"] = KEPT.into();
    let card = read(&document)?;
    let dir = dir(root, hub, package);
    let kept = durable::private_dir(&dir).and_then(|()| {
        durable::replace(
            &file(&dir, &card.release),
            document.to_string().as_bytes(),
            0o600,
        )
    });
    // A card that cannot be kept is read again next time; the run goes on.
    drop(kept);
    Ok(card)
}

fn file(dir: &Path, release: &str) -> PathBuf {
    dir.join(format!("{}.json", release.replace(['/', '\\'], "_")))
}

/// A release card, `{release: {release, digest, …}, manifest, files, …}`, its manifest and its digest held to its list of files.
pub(crate) fn read(document: &Value) -> Result<Card, Error> {
    let release = document["release"]["release"].as_str().unwrap_or_default();
    let refused = |code: &'static str, why: String| Error::new(Kind::Unavailable, code, why);
    if release.is_empty() {
        return Err(refused("hub.release_card_invalid", "The Hub sent a release card with no release in it.".into()));
    }
    let files: Vec<ReleaseBlob> = serde_json::from_value(document["files"].clone()).unwrap_or_default();
    let checked = Release::answered(listed(&files), &document["manifest"])
        .check(document["release"]["digest"].as_str().unwrap_or_default())
        .map_err(|why| unfit(document["manifest"]["package"].as_str().unwrap_or("The package"), release, &why))?;
    let interface = Interface::parse(&checked.interface)
        .map_err(|why| refused("hub.package_interface_invalid", format!("Cozy couldn't read the package manifest the Hub sent: {why}")))?;
    let mut document = document.clone();
    document["release"]["digest"] = checked.digest.into();
    Ok(Card { release: release.to_owned(), interface, document })
}

/// A release that isn't what its digest says, which nothing is loaded from.
pub fn unfit(package: &str, release: &str, why: &str) -> Error {
    let said = format!("{package} {release} doesn't fit its own list of files, so Cozy doesn't use it: {why}.");
    Error::new(Kind::Conflict, "release_changed", said).remedy("Use another release of it, and let its publisher know.")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::types::PackageRelease;
    use serde_json::json;

    fn sample_interface_doc() -> Value {
        json!({
            "format": "cozy.package/1",
            "package": "acme/demo",
            "release": "1.0.0",
            "functions": [{
                "name": "apply",
                "tool": { "label": "Demo" },
                "module": "demo",
                "export": "apply",
                "request": { "fields": [] },
                "result": { "fields": [{ "name": "image", "type": { "asset": "image" } }] }
            }]
        })
    }

    #[test]
    fn a_card_is_held_to_its_list_of_files_from_the_hub_and_when_its_kept() {
        let dir = tempfile::tempdir().unwrap();
        let hub = "https://tensorhub.com";
        let module = crate::hub::release::Module { sha256: "a".repeat(64), length: 9 };
        let release = Release::own(&sample_interface_doc(), Some(&module));
        let digest = release.check("").unwrap().digest;
        let answer = |release: &Release, digest: &str| {
            let manifest: Value = serde_json::from_str(&release.manifest).unwrap();
            let answer = json!({ "release": { "release": "1.0.0", "digest": digest }, "manifest": manifest, "files": release.files, "summary": "A demo" });
            serde_json::to_value(serde_json::from_value::<PackageRelease>(answer).unwrap()).unwrap()
        };
        let card = keep(dir.path(), hub, "acme/demo", &answer(&release, &digest)).unwrap();
        assert_eq!((card.digest(), card.has_wasm_artifact()), (Some(digest.as_str()), true));
        assert_eq!(kept(dir.path(), hub, "acme/demo", "1.0.0").unwrap().digest(), Some(digest.as_str()));
        // Under cache/hub-cards/, not packages/.
        assert!(dir.path().join("cache/hub-cards/tensorhub.com").is_dir() && !dir.path().join("packages").exists());

        // Another manifest or another list under the same digest, and a kept card that was changed.
        let mut other = sample_interface_doc();
        other["functions"][0]["export"] = "other".into();
        let other = Release::own(&other, Some(&module));
        let mixed = Release { files: release.files.clone(), manifest: other.manifest.clone() };
        for release in [&other, &mixed] {
            assert_eq!(read(&answer(release, &digest)).unwrap_err().code, "release_changed");
        }
        let at = file(&super::dir(dir.path(), hub, "acme/demo"), "1.0.0");
        let changed = std::fs::read_to_string(&at).unwrap().replace("\"export\":\"apply\"", "\"export\":\"other\"");
        std::fs::write(&at, changed).unwrap();
        assert!(kept(dir.path(), hub, "acme/demo", "1.0.0").is_none());

        // One of Cozy's own functions alone: no module.
        let card = read(&answer(&Release::own(&sample_interface_doc(), None), "")).unwrap();
        assert!(!card.has_wasm_artifact() && card.digest().is_some());
    }
}
