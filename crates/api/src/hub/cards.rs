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
use crate::interface::Interface;
use serde_json::Value;

use crate::hub::Client;

/// What a card kept now holds that one kept before may not (`Card::current`): 2, every field of its benchmarks (cl-1279: a card kept by
/// 0.26 lost `lane`, `budget_bytes`, the CPU and memory fields as its cozy read them); 3, release card revision and timestamp metadata
/// (`revision`, `created_at`, `committed_at`, `updated_at`) used for offline-first built-in card ordering. Raised whenever a kept card would lose more.
const KEPT: u64 = 3;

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

    /// The release's digest (`types::release_digest`), as its Hub served it: none from a Hub before it, or a card kept before.
    pub fn digest(&self) -> Option<&str> {
        self.document["release"]["digest"].as_str().filter(|digest| !digest.is_empty())
    }

    /// Monotonic card revision, when declared on `release.revision` or top-level `revision`.
    pub fn revision(&self) -> Option<u64> {
        self.document
            .get("release")
            .and_then(|r| r.get("revision"))
            .and_then(Value::as_u64)
            .or_else(|| self.document.get("revision").and_then(Value::as_u64))
    }

    /// Best-available RFC 3339 timestamp for this card (`release.updated_at`, top-level `updated_at`,
    /// `release.committed_at`, or `release.created_at`).
    pub fn updated_at(&self) -> Option<jiff::Timestamp> {
        let candidates = [
            self.document
                .get("release")
                .and_then(|r| r.get("updated_at"))
                .and_then(Value::as_str),
            self.document.get("updated_at").and_then(Value::as_str),
            self.document
                .get("release")
                .and_then(|r| r.get("committed_at"))
                .and_then(Value::as_str),
            self.document
                .get("release")
                .and_then(|r| r.get("created_at"))
                .and_then(Value::as_str),
        ];
        candidates
            .into_iter()
            .flatten()
            .find_map(|raw| raw.trim().parse::<jiff::Timestamp>().ok())
    }

    /// The package manifest/interface document, as the Hub answered it.
    pub fn interface_document(&self) -> &Value {
        self.document
            .get("manifest")
            .filter(|v| v.is_object())
            .unwrap_or(&self.document["package_interface"])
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

    /// The Wasm artifact descriptor on this release card (`manifest.module`, `wasm`, `release.wasm`,
    /// or `artifacts.wasm`), if this release ships a `.wasm` package module.
    pub fn wasm_artifact(&self) -> Option<&Value> {
        self.document
            .get("wasm")
            .filter(|v| v.is_object())
            .or_else(|| self.interface_document().get("module").filter(|v| v.is_object()))
            .or_else(|| self.document.get("release").and_then(|r| r.get("wasm")).filter(|v| v.is_object()))
            .or_else(|| self.document.get("artifacts").and_then(|a| a.get("wasm")).filter(|v| v.is_object()))
    }

    /// Whether this release ships a `.wasm` package artifact (as opposed to a legacy Python release).
    pub fn has_wasm_artifact(&self) -> bool {
        self.wasm_artifact().is_some()
    }

    /// Whether this release declares custom GPU kernels requiring an isolated child OS worker
    /// (`cozy __cozy_wasm_gpu_worker`, `#4591`). Fails closed on malformed/non-empty custom kernel
    /// fields.
    pub fn uses_custom_gpu_kernels(&self) -> bool {
        let artifact_flag = self
            .wasm_artifact()
            .is_some_and(crate::interface::uses_custom_gpu_kernels);
        artifact_flag
            || self.interface.uses_custom_gpu_kernels
            || crate::interface::uses_custom_gpu_kernels(self.interface_document())
    }

    /// Execution trust tier for this release card.
    pub fn trust_tier(&self) -> crate::custom_kernels::WasmTrustTier {
        if self.uses_custom_gpu_kernels() {
            crate::custom_kernels::WasmTrustTier::IsolatedCustomGpuKernel
        } else {
            crate::custom_kernels::WasmTrustTier::PureStrassen
        }
    }

    /// Construct a synthetic release card for a locally installed or direct-file `.wasm` package.
    pub fn from_wasm(
        release: String,
        summary: &str,
        sha256: &str,
        wit_version: &str,
        size_bytes: u64,
        interface_doc: Value,
        interface: Interface,
    ) -> Self {
        let uses_custom_gpu_kernels = interface.uses_custom_gpu_kernels
            || crate::interface::uses_custom_gpu_kernels(&interface_doc);
        let mut wasm_obj = serde_json::json!({
            "sha256": sha256,
            "length": size_bytes,
            "wit_version": wit_version,
        });
        if uses_custom_gpu_kernels {
            wasm_obj["uses_custom_gpu_kernels"] = serde_json::json!(true);
        }
        if !interface.custom_kernel_bundles.is_empty() {
            wasm_obj["custom_kernel_bundles"] =
                serde_json::to_value(&interface.custom_kernel_bundles).unwrap_or(Value::Null);
        }
        let document = serde_json::json!({
            "release": {
                "release": release,
                "digest": format!("sha256:{sha256}"),
            },
            "summary": summary,
            "package_interface": interface_doc,
            "wasm": wasm_obj,
        });
        Self {
            release,
            interface,
            document,
        }
    }

    /// Build a card for a built-in Strassen / LLM package (`crates/api/builtins/*.json`).
    pub fn from_builtin(builtin: &crate::builtins::BuiltinPackage) -> Self {
        let interface_doc = builtin.interface_value();
        let interface = Interface::parse(&interface_doc)
            .expect("built-in package manifest must parse as cozy.package.interface/1");
        let release = builtin.release.to_owned();
        let document = serde_json::json!({
            "release": {
                "release": release,
                "revision": builtin.revision,
                "updated_at": builtin.updated_at,
            },
            "summary": builtin.summary,
            "package_interface": interface_doc,
        });
        Self {
            release,
            interface,
            document,
        }
    }
}

/// Which card won offline-first built-in card resolution (`pick_newest_builtin_card`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltinCardSource {
    /// The embedded manifest compiled into this binary (`crates/api/builtins/*.json`).
    Embedded,
    /// A newer locally cached TensorHub release card (`~/.cozy/cache/hub-cards/`).
    CachedHub,
}

/// Parse a release string (stripping an optional leading `'v'` / `'V'`) as a PEP 440 / semver version.
fn parse_release_version(raw: &str) -> Option<pep440_rs::Version> {
    let trimmed = raw.trim();
    let bare = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    bare.parse::<pep440_rs::Version>().ok()
}

/// Compare two release strings using PEP 440 / semver ordering (stripping optional leading `'v'`).
/// Returns `None` if either string fails to parse.
pub fn compare_release_versions(left: &str, right: &str) -> Option<std::cmp::Ordering> {
    let left = parse_release_version(left)?;
    let right = parse_release_version(right)?;
    Some(left.cmp(&right))
}

/// Returns `true` iff `candidate` is strictly newer than `embedded` under version-ordered built-in
/// resolution:
/// 1. Schema guard (`P1-2`, `xs-247`/`xs-251`/`xs-253`): a legacy `cozy.package.interface/1`
///    candidate (e.g. from a `v0.49.x` Hub or pre-`xs-247` local cache) NEVER overrides an
///    embedded `cozy.package/1` builtin, because legacy cards lack `PromptSpec` label rules,
///    `promote_edit_to_front`, `prompting` profiles, and `retired_fields`.
/// 2. Release version (`pep440_rs::Version`, optional leading `'v'` stripped): strictly newer wins;
///    malformed/missing versions fail safe (`false`, preferring `embedded`).
/// 3. A prerelease `candidate` never overrides a final `embedded` release on an unpinned run.
/// 4. Equal release version: strictly higher `revision` (when both declare one) wins; otherwise
///    strictly newer `updated_at` / `committed_at` / `created_at` timestamp (when both declare one)
///    wins.
/// 5. Ties or missing tie-breaker metadata return `false` so `embedded` wins deterministically.
fn candidate_is_newer_than_embedded(embedded: &Card, candidate: &Card) -> bool {
    let embedded_is_v1 = crate::interface::format(embedded.interface_document())
        == crate::package_manifest::FORMAT;
    let candidate_is_v1 = crate::interface::format(candidate.interface_document())
        == crate::package_manifest::FORMAT;
    if embedded_is_v1 && !candidate_is_v1 {
        return false;
    }
    let (Some(emb_ver), Some(cand_ver)) = (
        parse_release_version(&embedded.release),
        parse_release_version(&candidate.release),
    ) else {
        return false;
    };
    if !emb_ver.any_prerelease() && cand_ver.any_prerelease() {
        return false;
    }
    match cand_ver.cmp(&emb_ver) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => {
            if let (Some(emb_rev), Some(cand_rev)) = (embedded.revision(), candidate.revision()) {
                match cand_rev.cmp(&emb_rev) {
                    std::cmp::Ordering::Greater => return true,
                    std::cmp::Ordering::Less => return false,
                    std::cmp::Ordering::Equal => {}
                }
            }
            if let (Some(emb_ts), Some(cand_ts)) = (embedded.updated_at(), candidate.updated_at()) {
                return cand_ts > emb_ts;
            }
            false
        }
    }
}

/// Returns `true` iff `card` is strictly newer than `builtin`'s embedded manifest.
pub fn card_is_newer_than_builtin(
    card: &Card,
    builtin: &crate::builtins::BuiltinPackage,
) -> bool {
    let embedded = Card::from_builtin(builtin);
    candidate_is_newer_than_embedded(&embedded, card)
}

/// Choose between an embedded built-in card and an optional locally cached TensorHub card
/// completely offline (zero network I/O).
pub fn pick_newest_builtin_card(
    embedded: Card,
    cached: Option<Card>,
) -> (Card, BuiltinCardSource) {
    match cached {
        Some(candidate) if candidate_is_newer_than_embedded(&embedded, &candidate) => {
            (candidate, BuiltinCardSource::CachedHub)
        }
        _ => (embedded, BuiltinCardSource::Embedded),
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
        Some(card) if card.digest().is_some() && card.current() => Ok(card),
        // Kept before its Hub served digests (xs-196), or by a cozy that kept less of it: read once more, else as it stands.
        Some(card) => Ok(from_hub(client, root, hub, package, release).await.ok().filter(|read| read.digest().is_some()).unwrap_or(card)),
        None => from_hub(client, root, hub, package, release).await,
    }
}

async fn from_hub(client: impl FnOnce() -> Result<Client, Error>, root: &Path, hub: &str, package: &str, release: &str) -> Result<Card, Error> {
    let (org, name) = package.split_once('/').expect("a package is org/name");
    let answer = client()?.get_package_release(org, name, release).await;
    let document = answer.map_err(|e| absent(refusal(e), &format!("{package}@{release}")))?;
    let document = serde_json::to_value(&document).expect("a card serializes");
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

/// The newest locally cached Hub release card for `package` on disk (zero network I/O).
/// Prefers final releases over prereleases (`crate::release::candidates`) and skips corrupt files.
pub fn newest_kept_card(root: &Path, hub: &str, package: &str) -> Option<Card> {
    let releases = kept_releases(root, hub, package);
    crate::release::candidates(releases.iter().map(String::as_str))
        .into_iter()
        .find_map(|release| kept(root, hub, package, release))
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

/// A release card: `{release: {release, …}, manifest | package_interface, …}`.
pub(crate) fn read(document: &Value) -> Result<Card, Error> {
    let iface_doc = document
        .get("manifest")
        .filter(|v| v.is_object())
        .unwrap_or(&document["package_interface"]);
    let release = document["release"]["release"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| iface_doc.get("release").and_then(Value::as_str).filter(|s| !s.is_empty()))
        .unwrap_or_default();
    if release.is_empty() {
        return Err(Error::new(
            Kind::Unavailable,
            "hub.release_card_invalid",
            "The Hub sent a release card with no release in it.",
        ));
    }
    let interface = Interface::parse(iface_doc).map_err(|why| {
        Error::new(
            Kind::Unavailable,
            "hub.package_interface_invalid",
            format!("Cozy couldn't read the package manifest the Hub sent: {why}"),
        )
    })?;
    Ok(Card {
        release: release.to_owned(),
        interface,
        document: document.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::types::PackageRelease;
    use serde_json::json;

    fn sample_interface_doc() -> Value {
        json!({
            "format": "cozy.package.interface/1",
            "application": "demo:app",
            "entrypoints": [{
                "name": "apply",
                "tool": { "label": "Demo" },
                "request": { "fields": [] },
                "result": { "fields": [{ "name": "image", "type": { "asset": "image" } }] },
                "invocable": { "module": "demo", "export": "apply" }
            }]
        })
    }

    #[test]
    fn package_release_preserves_wasm_and_artifacts_through_card_cache() {
        let dir = tempfile::tempdir().unwrap();
        let hub = "https://tensorhub.com";
        let sha = "a".repeat(64);

        // 1. Top-level `wasm` field survives PackageRelease serde + keep/kept.
        let raw_top = json!({
            "release": { "release": "1.0.0", "digest": "sha256:abc" },
            "package_interface": sample_interface_doc(),
            "summary": "Wasm top-level",
            "wasm": {
                "url": "https://cdn.tensorhub.com/acme/demo/1.0.0/module.wasm",
                "sha256": sha,
                "wit_version": "strassen:v1@0.1.0"
            }
        });
        let parsed: PackageRelease = serde_json::from_value(raw_top).unwrap();
        let value = serde_json::to_value(&parsed).unwrap();
        let kept_card = keep(dir.path(), hub, "acme/demo-top", &value).unwrap();
        assert!(kept_card.has_wasm_artifact());
        assert_eq!(
            kept_card.wasm_artifact().unwrap()["url"],
            "https://cdn.tensorhub.com/acme/demo/1.0.0/module.wasm"
        );
        let reloaded = kept(dir.path(), hub, "acme/demo-top", "1.0.0").unwrap();
        assert!(reloaded.has_wasm_artifact());
        assert_eq!(reloaded.wasm_artifact().unwrap()["sha256"], sha);
        // Verify cache lives under cache/hub-cards/, NOT packages/.
        assert!(dir.path().join("cache").join("hub-cards").join("tensorhub.com").is_dir());
        assert!(!dir.path().join("packages").exists());

        // 2. Nested `artifacts.wasm` survives PackageRelease serde + keep/kept.
        let raw_artifacts = json!({
            "release": { "release": "1.1.0", "digest": "sha256:def" },
            "package_interface": sample_interface_doc(),
            "summary": "Wasm artifacts",
            "artifacts": {
                "wasm": {
                    "url": "https://cdn.tensorhub.com/acme/demo/1.1.0/module.wasm",
                    "sha256": sha
                }
            }
        });
        let parsed: PackageRelease = serde_json::from_value(raw_artifacts).unwrap();
        let card = keep(dir.path(), hub, "acme/demo-art", &serde_json::to_value(&parsed).unwrap()).unwrap();
        assert!(card.has_wasm_artifact());
        assert_eq!(
            card.wasm_artifact().unwrap()["url"],
            "https://cdn.tensorhub.com/acme/demo/1.1.0/module.wasm"
        );

        // 3. Nested `release.wasm` survives PackageRelease serde + keep/kept.
        let raw_nested = json!({
            "release": {
                "release": "1.2.0",
                "digest": "sha256:ghi",
                "wasm": { "url": "https://cdn.tensorhub.com/acme/demo/1.2.0/module.wasm", "sha256": sha }
            },
            "package_interface": sample_interface_doc(),
            "summary": "Wasm nested"
        });
        let parsed: PackageRelease = serde_json::from_value(raw_nested).unwrap();
        let card = keep(dir.path(), hub, "acme/demo-nested", &serde_json::to_value(&parsed).unwrap()).unwrap();
        assert!(card.has_wasm_artifact());

        // 4. Legacy release with no wasm metadata reports false / None.
        let raw_legacy = json!({
            "release": { "release": "0.1.0", "digest": "sha256:old" },
            "package_interface": sample_interface_doc(),
            "summary": "Legacy Python"
        });
        let parsed: PackageRelease = serde_json::from_value(raw_legacy).unwrap();
        let card = keep(dir.path(), hub, "acme/legacy", &serde_json::to_value(&parsed).unwrap()).unwrap();
        assert!(!card.has_wasm_artifact());
        assert!(card.wasm_artifact().is_none());
    }

    fn test_card(
        release: &str,
        revision: Option<u64>,
        updated_at: Option<&str>,
        committed_at: Option<&str>,
    ) -> Card {
        let mut rel = json!({ "release": release });
        if let Some(rev) = revision {
            rel["revision"] = json!(rev);
        }
        if let Some(ts) = updated_at {
            rel["updated_at"] = json!(ts);
        }
        if let Some(ts) = committed_at {
            rel["committed_at"] = json!(ts);
        }
        let doc = json!({
            "release": rel,
            "summary": format!("card-{release}"),
            "package_interface": sample_interface_doc(),
        });
        let interface = Interface::parse(&doc["package_interface"]).unwrap();
        Card {
            release: release.to_owned(),
            interface,
            document: doc,
        }
    }

    #[test]
    fn pick_newest_builtin_card_orders_semver_revision_timestamp_and_fails_safe() {
        // 1. No cached card -> embedded wins.
        let (chosen, source) = pick_newest_builtin_card(
            test_card("0.17.0", Some(1), Some("2026-12-17T00:00:00Z"), None),
            None,
        );
        assert_eq!(source, BuiltinCardSource::Embedded);
        assert_eq!(chosen.release, "0.17.0");

        // 2. Embedded newer than stale cached Hub card -> embedded wins (even if cached has newer ts/rev).
        let (chosen, source) = pick_newest_builtin_card(
            test_card("0.17.0", Some(1), Some("2026-12-16T00:00:00Z"), None),
            Some(test_card("0.16.9", Some(9), Some("2026-12-18T00:00:00Z"), None)),
        );
        assert_eq!(source, BuiltinCardSource::Embedded);
        assert_eq!(chosen.release, "0.17.0");

        // 3. Cached Hub card newer semver (with or without leading 'v') -> cached wins.
        let (chosen, source) = pick_newest_builtin_card(
            test_card("0.17.0", Some(1), Some("2026-12-17T00:00:00Z"), None),
            Some(test_card("0.17.1", None, None, None)),
        );
        assert_eq!(source, BuiltinCardSource::CachedHub);
        assert_eq!(chosen.release, "0.17.1");

        let (chosen, source) = pick_newest_builtin_card(
            test_card("0.17.0", Some(1), Some("2026-12-17T00:00:00Z"), None),
            Some(test_card("v0.18.0", None, None, None)),
        );
        assert_eq!(source, BuiltinCardSource::CachedHub);
        assert_eq!(chosen.release, "v0.18.0");

        // 4. Equal semver: higher revision wins; lower revision loses to embedded.
        let (chosen, source) = pick_newest_builtin_card(
            test_card("0.17.0", Some(1), Some("2026-12-17T00:00:00Z"), None),
            Some(test_card("0.17.0", Some(2), Some("2026-12-17T00:00:00Z"), None)),
        );
        assert_eq!(source, BuiltinCardSource::CachedHub);
        assert_eq!(chosen.revision(), Some(2));

        let (chosen, source) = pick_newest_builtin_card(
            test_card("0.17.0", Some(2), Some("2026-12-17T00:00:00Z"), None),
            Some(test_card("0.17.0", Some(1), Some("2026-12-18T00:00:00Z"), None)),
        );
        assert_eq!(source, BuiltinCardSource::Embedded);
        assert_eq!(chosen.revision(), Some(2));

        // 5. Equal semver & missing/equal revision: newer committed_at / updated_at wins; older loses.
        let (_, source) = pick_newest_builtin_card(
            test_card("0.17.0", Some(1), Some("2026-12-17T00:00:00Z"), None),
            Some(test_card("0.17.0", None, None, Some("2026-12-18T00:00:00Z"))),
        );
        assert_eq!(source, BuiltinCardSource::CachedHub);

        let (_, source) = pick_newest_builtin_card(
            test_card("0.17.0", Some(1), Some("2026-12-17T00:00:00Z"), None),
            Some(test_card("0.17.0", None, None, Some("2026-12-16T00:00:00Z"))),
        );
        assert_eq!(source, BuiltinCardSource::Embedded);

        // 6. Exact tie or legacy cached card with equal semver and no tie-breaker -> embedded wins.
        let (_, source) = pick_newest_builtin_card(
            test_card("0.17.0", Some(1), Some("2026-12-17T00:00:00Z"), None),
            Some(test_card("0.17.0", Some(1), Some("2026-12-17T00:00:00Z"), None)),
        );
        assert_eq!(source, BuiltinCardSource::Embedded);

        let (_, source) = pick_newest_builtin_card(
            test_card("0.17.0", Some(1), Some("2026-12-17T00:00:00Z"), None),
            Some(test_card("0.17.0", None, None, None)),
        );
        assert_eq!(source, BuiltinCardSource::Embedded);

        // 7. Malformed or empty cached release version fails safe to embedded.
        for bad in ["", "not-a-version", "???", "latest"] {
            let (chosen, source) = pick_newest_builtin_card(
                test_card("0.17.0", Some(1), Some("2026-12-17T00:00:00Z"), None),
                Some(test_card(bad, Some(99), Some("2099-01-01T00:00:00Z"), None)),
            );
            assert_eq!(source, BuiltinCardSource::Embedded, "bad version {bad:?} must fail safe");
            assert_eq!(chosen.release, "0.17.0");
        }

        // 8. Prerelease cached card never overrides a final embedded release unpinned.
        let (chosen, source) = pick_newest_builtin_card(
            test_card("0.17.0", Some(1), Some("2026-12-17T00:00:00Z"), None),
            Some(test_card("0.18.0rc1", Some(1), Some("2026-12-18T00:00:00Z"), None)),
        );
        assert_eq!(source, BuiltinCardSource::Embedded);
        assert_eq!(chosen.release, "0.17.0");
    }

    #[test]
    fn newest_kept_card_and_release_metadata_round_trip_offline() {
        let dir = tempfile::tempdir().unwrap();
        let hub = "https://tensorhub.com";
        let pkg = "_/qwen-image-2";

        let old_raw = json!({
            "release": {
                "release": "0.16.0",
                "digest": "sha256:old",
                "committed_at": "2026-12-10T00:00:00Z"
            },
            "manifest": {
                "format": "cozy.package/1",
                "package": "_/qwen-image-2",
                "release": "0.16.0",
                "functions": [{
                    "name": "generate",
                    "request": { "fields": [] },
                    "result": { "fields": [{ "name": "image", "type": { "asset": "image" } }] }
                }]
            },
            "summary": "Old release"
        });
        let new_raw = json!({
            "release": {
                "release": "0.17.1",
                "digest": "sha256:new",
                "revision": 3,
                "committed_at": "2026-12-18T12:00:00Z"
            },
            "manifest": {
                "format": "cozy.package/1",
                "package": "_/qwen-image-2",
                "release": "0.17.1",
                "functions": [{
                    "name": "generate",
                    "request": { "fields": [] },
                    "result": { "fields": [{ "name": "image", "type": { "asset": "image" } }] }
                }]
            },
            "summary": "New release"
        });

        let old_parsed: PackageRelease = serde_json::from_value(old_raw).unwrap();
        let new_parsed: PackageRelease = serde_json::from_value(new_raw).unwrap();
        keep(dir.path(), hub, pkg, &serde_json::to_value(&old_parsed).unwrap()).unwrap();
        keep(dir.path(), hub, pkg, &serde_json::to_value(&new_parsed).unwrap()).unwrap();

        // Write a corrupt higher-version file to confirm offline reader skips it cleanly.
        let corrupt_path = super::file(&super::dir(dir.path(), hub, pkg), "9.9.9");
        std::fs::write(corrupt_path, b"{not valid json").unwrap();

        let newest = newest_kept_card(dir.path(), hub, pkg).expect("valid cached card found");
        assert_eq!(newest.release, "0.17.1");
        assert_eq!(newest.revision(), Some(3));
        assert_eq!(
            newest.updated_at(),
            Some("2026-12-18T12:00:00Z".parse::<jiff::Timestamp>().unwrap())
        );

        let builtin = crate::builtins::find("qwen-image-2").expect("qwen-image-2 builtin");
        assert!(card_is_newer_than_builtin(&newest, builtin));
        let (chosen, source) = pick_newest_builtin_card(Card::from_builtin(builtin), Some(newest));
        assert_eq!(source, BuiltinCardSource::CachedHub);
        assert_eq!(chosen.release, "0.17.1");
    }

    #[test]
    fn legacy_interface_card_never_clobbers_embedded_package_v1_builtin() {
        let builtin = crate::builtins::find("_/flux-2").expect("flux-2 builtin");
        let embedded = Card::from_builtin(builtin);
        let embedded_prompt_spec = embedded
            .interface
            .callables
            .iter()
            .find(|c| c.name == "generate")
            .and_then(|c| c.field("prompt"))
            .and_then(|f| match f.ty.plain() {
                crate::interface::Type::Prompt(spec) => Some(spec.clone()),
                _ => None,
            })
            .expect("embedded flux-2 must declare PromptSpec");
        assert!(
            !embedded_prompt_spec.labels.is_empty(),
            "embedded flux-2 PromptSpec must have label rules"
        );
        assert!(
            !embedded.interface.prompting.is_empty(),
            "embedded flux-2 must declare prompting profiles"
        );

        // Even a much higher version legacy v0.49.2 card (`cozy.package.interface/1`) must NOT
        // override the embedded `cozy.package/1` builtin.
        let legacy_higher = test_card("9.9.9", Some(99), Some("2099-01-01T00:00:00Z"), None);
        assert_eq!(
            crate::interface::format(legacy_higher.interface_document()),
            crate::package_manifest::LEGACY_INTERFACE_FORMAT
        );
        assert!(
            !card_is_newer_than_builtin(&legacy_higher, builtin),
            "legacy cozy.package.interface/1 card must not override cozy.package/1 builtin"
        );
        let (chosen, source) = pick_newest_builtin_card(embedded, Some(legacy_higher));
        assert_eq!(source, BuiltinCardSource::Embedded);
        assert_eq!(chosen.release, builtin.release);
        assert!(!chosen.interface.prompting.is_empty());
    }
}
