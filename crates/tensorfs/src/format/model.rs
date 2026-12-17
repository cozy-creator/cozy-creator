//! Model documents: `cozytensors.tree/1`, a checkpoint (one lane, one cozytensors file and the model
//! files beside it), and `cozytensors.model/1`, a model's releases and checkpoints. TensorFS writes
//! `cozytensors.model/1` only (xs-250); [`Model::convert_legacy_repo`] is the sole one-way
//! converter used when opening a store that still holds `cozytensors.repo/1` refs.

use std::collections::BTreeMap;
use std::str::FromStr;

use pep440_rs::Version;
use serde::{Deserialize, Serialize};

use super::doc::{path, segment};
use super::{check_format, invalid, is_header, json, Error, ObjectRef, Result};
use super::{HEADER_PATH, LEGACY_MODEL_FORMAT, MODEL_FORMAT, TREE_FORMAT};

/// The folder that holds a plain folder's chunks and assets: no model file lives under it.
pub const CHUNKS_DIR: &str = "chunks";

/// `cozytensors.tree/1`: a checkpoint, one immutable state of a model. Its `lane` is the label its
/// author gave it (`bf16`, `fp8`, `int8-convrot`, …), read only by a consumer asking for that
/// label. Its one `.cozytensors` entry is the CAS header. Required model data belongs to that
/// header's closure; other entries are ancillary files such as README and attribution.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(try_from = "TreeWire", into = "TreeWire")]
pub struct Tree {
    pub lane: String,
    pub files: BTreeMap<String, ObjectRef>,
}

#[derive(Serialize, Deserialize)]
struct TreeWire {
    format: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    lane: String,
    files: BTreeMap<String, ObjectRef>,
}

impl TryFrom<TreeWire> for Tree {
    type Error = Error;
    fn try_from(w: TreeWire) -> Result<Self> {
        check_format(&w.format, TREE_FORMAT)?;
        for p in w.files.keys() {
            check_file(p)?;
        }
        Ok(Tree {
            lane: w.lane,
            files: w.files,
        })
    }
}

impl From<Tree> for TreeWire {
    fn from(t: Tree) -> Self {
        TreeWire {
            format: TREE_FORMAT.into(),
            lane: t.lane,
            files: t.files,
        }
    }
}

/// A model file path: plain segments, not under [`CHUNKS_DIR`].
pub fn check_file(p: &str) -> Result<()> {
    if !path(p) || p.split('/').next() == Some(CHUNKS_DIR) {
        return invalid(format!("file path {p:?} is not a model file path"));
    }
    Ok(())
}

/// A lane or release label: alphanumeric first, then at most 63 of `A-Za-z0-9._+!-`.
pub fn label(text: &str) -> bool {
    let b = text.as_bytes();
    (1..=64).contains(&b.len())
        && b[0].is_ascii_alphanumeric()
        && b.iter()
            .all(|c| c.is_ascii_alphanumeric() || b"._+!-".contains(c))
}

impl Tree {
    /// A checkpoint of `header` at [`HEADER_PATH`] in lane `lane` (empty: unlabelled, a machine's
    /// own), beside `files` (their own `.cozytensors` files dropped: a checkpoint holds one).
    pub fn of(lane: &str, header: ObjectRef, files: &BTreeMap<String, ObjectRef>) -> Result<Tree> {
        if !lane.is_empty() && !label(lane) {
            return invalid(format!(
                "lane {lane:?}: start alphanumeric, then at most 63 of letters, digits, . _ + ! -"
            ));
        }
        let mut files: BTreeMap<String, ObjectRef> = files
            .iter()
            .filter(|(p, _)| !is_header(p))
            .map(|(p, r)| (p.clone(), r.clone()))
            .collect();
        files.insert(HEADER_PATH.into(), header);
        Ok(Tree {
            lane: lane.into(),
            files,
        })
    }

    pub fn from_json(bytes: &[u8]) -> Result<Tree> {
        json::read(bytes, TREE_FORMAT)
    }
    pub fn to_json(&self) -> Result<Vec<u8>> {
        json::write(self)
    }

    /// The checkpoint's one cozytensors file: its path and header.
    pub fn header(&self) -> Result<(&str, &ObjectRef)> {
        let mut headers = self.files.iter().filter(|(p, _)| is_header(p));
        match (headers.next(), headers.next()) {
            (Some((path, header)), None) => Ok((path, header)),
            (None, _) => invalid("the checkpoint holds no .cozytensors file"),
            (Some(_), Some(_)) => {
                invalid("the checkpoint holds several .cozytensors files; a checkpoint holds one")
            }
        }
    }

    /// The model files: everything but the header.
    pub fn repo_files(&self) -> impl Iterator<Item = (&str, &ObjectRef)> {
        (self.files.iter())
            .filter(|(p, _)| !is_header(p))
            .map(|(p, r)| (p.as_str(), r))
    }
}

/// A model's releases and checkpoints (`cozytensors.model/1`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(try_from = "ModelWire", into = "ModelWire")]
pub struct Model {
    pub name: String,
    pub releases: Vec<Release>,
    pub checkpoints: Vec<ObjectRef>,
    pub deleted: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReleaseVisibility {
    #[default]
    Public,
    Private,
}

/// A release selecting one checkpoint per lane, and its catalog visibility.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Release {
    pub version: String,
    pub lanes: BTreeMap<String, ObjectRef>,
    pub visibility: ReleaseVisibility,
}

#[derive(Serialize, Deserialize)]
struct ModelWire {
    format: String,
    name: String,
    #[serde(default)]
    releases: Vec<ReleaseWire>,
    #[serde(default)]
    checkpoints: Vec<ObjectRef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    deleted: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct ReleaseWire {
    version: String,
    lanes: BTreeMap<String, ObjectRef>,
    #[serde(default)]
    visibility: Option<ReleaseVisibility>,
}

impl TryFrom<ModelWire> for Model {
    type Error = Error;
    fn try_from(w: ModelWire) -> Result<Self> {
        check_format(&w.format, MODEL_FORMAT)?;
        let mut releases = Vec::new();
        for release in w.releases {
            let Some(visibility) = release.visibility else {
                return invalid(format!(
                    "{}@{}: model/1 release requires visibility public or private",
                    w.name, release.version
                ));
            };
            if !label(&release.version) || !release.lanes.keys().all(|lane| label(lane)) {
                tracing::warn!(
                    "{}: release {:?} or one of its lanes is not a label: skipped",
                    w.name,
                    release.version
                );
                continue;
            }
            releases.push(Release {
                version: release.version,
                lanes: release.lanes,
                visibility,
            });
        }
        let model = Model {
            name: w.name,
            releases,
            checkpoints: w.checkpoints,
            deleted: w.deleted,
        };
        if !model_name(&model.name) {
            return invalid(format!("model name {:?} is not <org>/<name>", model.name));
        }
        Ok(model)
    }
}

impl From<Model> for ModelWire {
    fn from(model: Model) -> Self {
        ModelWire {
            format: MODEL_FORMAT.into(),
            name: model.name,
            releases: model
                .releases
                .into_iter()
                .map(|r| ReleaseWire {
                    version: r.version,
                    lanes: r.lanes,
                    visibility: Some(r.visibility),
                })
                .collect(),
            checkpoints: model.checkpoints,
            deleted: model.deleted,
        }
    }
}

#[derive(Deserialize)]
struct LegacyRepoWire {
    format: String,
    name: String,
    #[serde(default)]
    releases: Vec<ReleaseWire>,
    #[serde(default)]
    commits: Vec<ObjectRef>,
    #[serde(default)]
    deleted: Vec<String>,
}

/// The root namespace's org (Tensorhub's first-party models): a name with no org, `sdxl`, is
/// `_/sdxl` in a reference, a model key and a URL.
pub const ROOT_ORG: &str = "_";

/// A model name: `<org>/<name>`, two segments.
pub fn model_name(name: &str) -> bool {
    name.split_once('/')
        .is_some_and(|(org, name)| segment(org) && segment(name))
}

impl Model {
    pub fn new(name: &str) -> Model {
        Model {
            name: name.into(),
            ..Model::default()
        }
    }
    pub(crate) fn from_json(bytes: &[u8]) -> Result<Model> {
        json::read(bytes, MODEL_FORMAT)
    }
    /// Sole one-way converter for legacy `cozytensors.repo/1` documents when a store opens (xs-250).
    /// Returns `Ok(None)` when `bytes` is already `cozytensors.model/1`.
    pub(crate) fn convert_legacy_repo(bytes: &[u8]) -> Result<Option<Model>> {
        match json::read::<Model>(bytes, MODEL_FORMAT) {
            Ok(_) => Ok(None),
            Err(Error::Format { .. }) => {
                let wire: LegacyRepoWire = json::read(bytes, LEGACY_MODEL_FORMAT)?;
                check_format(&wire.format, LEGACY_MODEL_FORMAT)?;
                let mut releases = Vec::new();
                for release in wire.releases {
                    if !label(&release.version) || !release.lanes.keys().all(|lane| label(lane)) {
                        continue;
                    }
                    releases.push(Release {
                        version: release.version,
                        lanes: release.lanes,
                        visibility: release.visibility.unwrap_or_default(),
                    });
                }
                let model = Model {
                    name: wire.name,
                    releases,
                    checkpoints: wire.commits,
                    deleted: wire.deleted,
                };
                if !model_name(&model.name) {
                    return invalid(format!("model name {:?} is not <org>/<name>", model.name));
                }
                Ok(Some(model))
            }
            Err(error) => Err(error),
        }
    }
    /// The canonical bytes; refuses a document a reader would refuse.
    pub(crate) fn to_json(&self) -> Result<Vec<u8>> {
        self.check()?;
        json::write(self)
    }
    fn check(&self) -> Result<()> {
        if !model_name(&self.name) {
            return invalid(format!("model name {:?} is not <org>/<name>", self.name));
        }
        for release in &self.releases {
            if !label(&release.version) || release.lanes.keys().any(|lane| !label(lane)) {
                return invalid(format!(
                    "release {:?} or one of its lanes is not a label",
                    release.version
                ));
            }
        }
        Ok(())
    }

    /// Release `version`.
    pub(crate) fn release(&self, version: &str) -> Option<&Release> {
        self.releases.iter().find(|r| r.version == version)
    }

    /// Records `checkpoint` as `version`'s lane `lane`, the release kept in version order.
    pub fn set_lane(&mut self, version: &str, lane: &str, checkpoint: ObjectRef) {
        match self.releases.iter_mut().find(|r| r.version == version) {
            Some(release) => drop(release.lanes.insert(lane.into(), checkpoint)),
            None => {
                let release = Release {
                    version: version.into(),
                    lanes: BTreeMap::from([(lane.into(), checkpoint)]),
                    visibility: ReleaseVisibility::Public,
                };
                let after = |r: &Release| order(&r.version) > order(version);
                let at = self
                    .releases
                    .iter()
                    .position(after)
                    .unwrap_or(self.releases.len());
                self.releases.insert(at, release);
            }
        }
    }

    /// Records `checkpoint` as one of the model's, the newest.
    pub fn add_checkpoint(&mut self, checkpoint: ObjectRef) {
        self.checkpoints.retain(|c| *c != checkpoint);
        self.checkpoints.push(checkpoint);
    }

    /// The checkpoint `release` (none: its newest public by `newest_by`, else the last when no
    /// label parses) names in `lane` (none: its only lane), as (release, lane, checkpoint). A model
    /// without releases (a machine's own model) answers its newest checkpoint, in no release.
    /// Refused naming what the model has.
    pub fn resolve(
        &self,
        release: Option<&str>,
        lane: Option<&str>,
    ) -> Result<(String, Option<String>, ObjectRef)> {
        if self.releases.is_empty() && release.is_none() {
            return match self.checkpoints.last() {
                Some(checkpoint) => {
                    Ok((String::new(), lane.map(str::to_owned), checkpoint.clone()))
                }
                None => invalid(format!("{} has no checkpoint", self.name)),
            };
        }
        let found = match release {
            Some(version) => self.release(version),
            None => {
                let public = || {
                    self.releases
                        .iter()
                        .filter(|r| r.visibility == ReleaseVisibility::Public)
                };
                newest_by(public(), |r| r.version.as_str()).or_else(|| public().next_back())
            }
        };
        let Some(found) = found else {
            let has: Vec<&str> = self.releases.iter().map(|r| r.version.as_str()).collect();
            return invalid(format!(
                "{} has no release {} (has {has:?})",
                self.name,
                release.unwrap_or("at all")
            ));
        };
        let picked = match lane {
            Some(lane) => found.lanes.get_key_value(lane),
            None if found.lanes.len() == 1 => found.lanes.iter().next(),
            None => None,
        };
        match picked {
            Some((lane, checkpoint)) => Ok((
                found.version.clone(),
                Some(lane.clone()),
                checkpoint.clone(),
            )),
            None => {
                let has: Vec<&str> = found.lanes.keys().map(String::as_str).collect();
                let wanted = lane.map_or_else(
                    || "name a lane".to_owned(),
                    |lane| format!("has no lane {lane:?}"),
                );
                invalid(format!(
                    "{}@{}: {wanted} (lanes {has:?})",
                    self.name, found.version
                ))
            }
        }
    }

    /// Every checkpoint the model keeps alive, each once.
    pub(crate) fn roots(&self) -> Vec<&ObjectRef> {
        let mut roots: Vec<&ObjectRef> = self
            .releases
            .iter()
            .flat_map(|r| r.lanes.values())
            .chain(&self.checkpoints)
            .collect();
        roots.sort();
        roots.dedup();
        roots
    }
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod compatibility_tests {
    #[test]
    fn fresh_model_writes_model_v1_only_and_store_converts_legacy_repo_on_open() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::store::Store::open(dir.path()).unwrap();
        let (header, weights, tokenizer) = crate::store::file::tests::fixture();
        store.put_bytes(&weights).unwrap();
        store.put_bytes(&tokenizer).unwrap();
        let header_id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let tree = store
            .put_tree(&super::Tree::of("fp16", header_id, &Default::default()).unwrap())
            .unwrap();

        // Fresh store writes cozytensors.model/1 ONLY (never cozytensors.repo/1 or `commits`).
        let mut fresh = super::Model::new("acme/fresh");
        fresh.set_lane("1.0", "fp16", tree.clone());
        fresh.add_checkpoint(tree.clone());
        store.update_ref("acme/fresh", |_| Some(fresh)).unwrap();
        let raw = std::fs::read(dir.path().join("refs/acme/fresh.json")).unwrap();
        let wire: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(wire["format"], "cozytensors.model/1");
        assert!(wire.get("commits").is_none());
        assert_eq!(wire["releases"][0]["visibility"], "public");
        assert_eq!(wire["checkpoints"].as_array().unwrap().len(), 1);
        drop(store);

        // Plant a legacy cozytensors.repo/1 ref file directly on disk; opening the store converts
        // it in place to cozytensors.model/1 under the refs lock.
        let legacy_path = dir.path().join("refs/fixture/legacy.json");
        std::fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
        let legacy = serde_json::json!({
            "format": "cozytensors.repo/1",
            "name": "fixture/legacy",
            "commits": [&tree],
            "releases": [{"version": "1.0", "lanes": {"fp16": &tree}}],
            "deleted": ["0.9"]
        });
        let legacy_bytes = serde_json::to_vec(&legacy).unwrap();
        assert!(
            super::Model::from_json(&legacy_bytes).is_err(),
            "Model::from_json must parse model/1 only; convert_legacy_repo is the sole repo/1 reader"
        );
        std::fs::write(&legacy_path, &legacy_bytes).unwrap();

        let reopened = crate::store::Store::open(dir.path()).unwrap();
        let converted_raw = std::fs::read(&legacy_path).unwrap();
        let converted: serde_json::Value = serde_json::from_slice(&converted_raw).unwrap();
        assert_eq!(converted["format"], "cozytensors.model/1");
        assert!(converted.get("commits").is_none());
        assert_eq!(converted["releases"][0]["visibility"], "public");
        assert_eq!(converted["deleted"], serde_json::json!(["0.9"]));

        let loaded = reopened.get_ref("fixture/legacy").unwrap().unwrap();
        assert_eq!(loaded.checkpoints, [tree.clone()]);
        assert_eq!(loaded.resolve(Some("1.0"), Some("fp16")).unwrap().2, tree);
    }

    #[test]
    fn modern_model_rewrites_preserve_private_history_and_deleted_versions() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::store::Store::open(dir.path()).unwrap();
        let (mut header, weights, tokenizer) = crate::store::file::tests::fixture();
        store.put_bytes(&weights).unwrap();
        store.put_bytes(&tokenizer).unwrap();
        let header_id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let public = store.put_tree(&super::Tree::of("fp16", header_id, &Default::default()).unwrap()).unwrap();
        header.metadata.insert("fixture_state".into(), crate::format::Value::Str("private".into()));
        let header_id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let private = store.put_tree(&super::Tree::of("fp16", header_id, &Default::default()).unwrap()).unwrap();
        // Same fields and visibility semantics as the Hub's ModelDoc model/1 fixture.
        let wire = serde_json::json!({"format":"cozytensors.model/1", "name":"fixture/model",
            "checkpoints":[], "deleted":["burnedVersion"], "releases":[
                {"version":"1.0", "visibility":"public", "lanes":{"fp16":public}},
                {"version":"2.0", "visibility":"private", "lanes":{"fp16":private}}]});
        let mut model = super::Model::from_json(&serde_json::to_vec(&wire).unwrap()).unwrap();
        assert_eq!(model.resolve(None, None).unwrap().2, public);
        assert_eq!(model.resolve(Some("2.0"), None).unwrap().2, private);
        assert!(model.roots().contains(&&private));
        model.add_checkpoint(public.clone());
        let saved: serde_json::Value = serde_json::from_slice(&model.to_json().unwrap()).unwrap();
        assert_eq!(saved["format"], "cozytensors.model/1");
        assert_eq!(saved["releases"], wire["releases"]);
        assert_eq!(saved["deleted"], wire["deleted"]);
        assert!(saved.get("commits").is_none());

        store.update_ref("fixture/model", |_| Some(model)).unwrap();
        let mut model = store.get_ref("fixture/model").unwrap().unwrap();
        model.set_lane("3.0", "fp16", public);
        store.update_ref("fixture/model", |_| Some(model)).unwrap();
        let restored = store.get_ref("fixture/model").unwrap().unwrap();
        assert_eq!(
            restored.releases[1].visibility,
            super::ReleaseVisibility::Private
        );
        assert_eq!(restored.deleted, ["burnedVersion"]);
    }

    #[test]
    fn modern_model_visibility_is_required_and_unknown_formats_refuse() {
        let object = crate::format::ObjectRef::of(b"fixture");
        let mut wire = serde_json::json!({"format":"cozytensors.model/1", "name":"fixture/model", "checkpoints":[],
            "releases":[{"version":"1.0", "lanes":{"fp16":object}}]});
        assert!(super::Model::from_json(&serde_json::to_vec(&wire).unwrap()).is_err());
        wire["releases"][0]["visibility"] = "unknown".into();
        assert!(super::Model::from_json(&serde_json::to_vec(&wire).unwrap()).is_err());
        wire["releases"][0]["visibility"] = "private".into();
        let model = super::Model::from_json(&serde_json::to_vec(&wire).unwrap()).unwrap();
        assert!(model.resolve(None, None).is_err());
        wire["format"] = "cozytensors.model/2".into();
        assert!(super::Model::from_json(&serde_json::to_vec(&wire).unwrap()).is_err());
    }
}

/// What a package or model asked with no release takes (cl-1109), as pip reads PEP 440: of
/// `items`, the one whose `version` is the highest final (a post-release is final), else the
/// highest pre- or dev release; a prerelease is otherwise taken only when named. Of equal versions
/// (`1.0`, `1.0.0`), the last given. Items whose version does not parse are skipped.
pub fn newest_by<T>(items: impl IntoIterator<Item = T>, version: impl Fn(&T) -> &str) -> Option<T> {
    let versioned = items
        .into_iter()
        .filter_map(|item| Some((Version::from_str(version(&item)).ok()?, item)));
    versioned.max_by(|(a, _), (b, _)| taken(a, b)).map(|(_, item)| item)
}

/// `items` in `newest_by`'s order, newest first; of equal versions, the last given first. Those
/// whose version does not parse come last, as given.
pub fn newest_first<T>(items: impl IntoIterator<Item = T>, version: impl Fn(&T) -> &str) -> Vec<T> {
    let (mut read, unread): (Vec<_>, Vec<_>) = (items.into_iter().enumerate())
        .map(|(at, item)| (Version::from_str(version(&item)).ok(), at, item))
        .partition(|(version, ..)| version.is_some());
    read.sort_by(|(a, at_a, _), (b, at_b, _)| match (a, b) {
        (Some(a), Some(b)) => taken(b, a).then_with(|| at_b.cmp(at_a)),
        _ => std::cmp::Ordering::Equal,
    });
    read.into_iter().chain(unread).map(|(.., item)| item).collect()
}

/// `newest_by`'s order, oldest first: every pre- or dev release below every final, each by
/// PEP 440.
fn taken(a: &Version, b: &Version) -> std::cmp::Ordering {
    a.is_stable().cmp(&b.is_stable()).then_with(|| a.cmp(b))
}

/// A version's order (spec §7): PEP 440, an unparsable one first.
fn order(version: &str) -> Option<Version> {
    Version::from_str(version).ok()
}
