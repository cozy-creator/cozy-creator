//! Refs record models: each model's releases and checkpoints this store holds. Each is one JSON file, changed under its directory's lock and replaced by a
//! temp and a rename: a reader sees the old record or the new.
//!
//! The lock is `flock` on an `O_CLOEXEC` descriptor: held by its open file description, waited
//! for, never inspected. A child forked meanwhile holds it only until it execs. A short shared
//! acquisition fence also spans root publication so GC cannot delete bytes between reading
//! metadata and naming them.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use platform::lock;

use super::{fail, invalid, platform, Error, Result, Store};
use crate::format::{Model, ObjectRef};

pub(crate) use cozytensors::store::records::is_name;

impl Store {
    pub(super) fn lock(&self, dir: &str) -> Result<lock::DirLock> {
        let path = self.root.join(dir);
        lock::dir(&path).map_err(platform("lock", path))
    }

    /// Makes every object the new `roots` reach young, so a record never names what GC could take: each root and what it
    /// reaches. A root must be here; what it reaches need not be (a pull may take some components only). A durable store flushed
    /// each as it landed; an ephemeral one flushes nothing (`Durability`).
    fn retain<'a>(&self, roots: impl IntoIterator<Item = &'a ObjectRef>) -> Result<Vec<(String, Vec<ObjectRef>)>> {
        let mut reached = Vec::new();
        for root in roots {
            if !self.reuse(root)? {
                return Err(Error::Absent(root.sha256.clone()));
            }
            let closure = self.closure(root)?;
            for object in &closure {
                self.reuse(object)?;
            }
            reached.push((root.sha256.clone(), closure));
        }
        Ok(reached)
    }

    /// Case-folded local filenames; a nonportable segment is its hash, prefixed `%`.
    pub(super) fn ref_path(&self, name: &str) -> Result<PathBuf> {
        Self::ref_path_under(&self.root, name)
    }

    pub(crate) fn ref_path_under(root: &Path, name: &str) -> Result<PathBuf> {
        Ok(cozytensors::store::records::ref_path_under(root, name)?)
    }

    /// Read a model ref directly under `root/refs/...` without opening or writing `root`.
    pub(crate) fn read_ref_in(root: &Path, name: &str) -> Result<Option<Model>> {
        Ok(cozytensors::store::records::read_ref_in(root, name)?)
    }

    fn canonical_ref(path: &Path, name: &str) -> Result<Option<Model>> {
        let model = Self::parse_ref(path)?;
        if model
            .as_ref()
            .is_some_and(|model| !model.name.eq_ignore_ascii_case(name))
        {
            return Err(invalid(path, format!("ref does not name {name:?}")));
        }
        Ok(model)
    }

    fn parse_ref(path: &Path) -> Result<Option<Model>> {
        match fs::read(path) {
            Ok(bytes) => Model::from_json(&bytes)
                .map(Some)
                .map_err(|error| invalid(path, error)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(fail("read", path)(error)),
        }
    }

    pub fn get_ref(&self, name: &str) -> Result<Option<Model>> {
        Self::read_ref_in(&self.root, name)
    }

    /// Changes ref `name` to what `change` makes of it; `None` removes it. Naming a commit is a
    /// use of it, and a `local/` ref roots it.
    pub fn update_ref(
        &self,
        name: &str,
        change: impl FnOnce(Option<Model>) -> Option<Model>,
    ) -> Result<Option<Model>> {
        let path = self.ref_path(name)?;
        let _acquisition = super::retention::acquire(self)?;
        let _lock = self.lock("refs")?;
        let old = Self::canonical_ref(&path, name)?;
        let checkpoints = |model: &Option<Model>| -> Vec<ObjectRef> {
            model.iter().flat_map(Model::roots).cloned().collect()
        };
        let before = checkpoints(&old);
        let Some(new) = change(old) else {
            self.remove_record(&path)?;
            return Ok(None);
        };
        if !new.name.eq_ignore_ascii_case(name) {
            return Err(invalid(
                &path,
                format!("model {:?} cannot be ref {name}", new.name),
            ));
        }
        let bytes = new.to_json().map_err(|error| invalid(&path, error))?;
        let after = checkpoints(&Some(new.clone()));
        let reached = self.retain(after.iter().filter(|commit| !before.contains(commit)))?;
        self.commit(&path, &bytes, true)?;
        for (root, closure) in &reached {
            self.used(root, closure)?;
        }
        Ok(Some(new))
    }

    /// Upgrades any legacy `cozytensors.repo/1` ref files in this store to `cozytensors.model/1`
    /// under the `refs` record lock when the store opens (xs-250). Only files that actually carry
    /// the legacy format take the lock and rewrite.
    pub(super) fn convert_legacy_refs(&self) -> Result<()> {
        let dir = self.root.join("refs");
        let mut legacy = Vec::new();
        for org in fs::read_dir(&dir).map_err(fail("list", &dir))? {
            let org = org.map_err(fail("list", &dir))?.path();
            if !org.is_dir() {
                continue;
            }
            for entry in fs::read_dir(&org).map_err(fail("list", &org))? {
                let path = entry.map_err(fail("list", &org))?.path();
                if path.extension().is_some_and(|ext| ext == "json") {
                    if let Ok(bytes) = fs::read(&path) {
                        if matches!(Model::convert_legacy_repo(&bytes), Ok(Some(_))) {
                            legacy.push(path);
                        }
                    }
                }
            }
        }
        if legacy.is_empty() {
            return Ok(());
        }
        let _lock = self.lock("refs")?;
        for path in legacy {
            let bytes = match fs::read(&path) {
                Ok(bytes) => bytes,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(fail("read", &path)(error)),
            };
            if let Some(model) = Model::convert_legacy_repo(&bytes).map_err(|e| invalid(&path, e))? {
                let encoded = model.to_json().map_err(|e| invalid(&path, e))?;
                self.commit(&path, &encoded, true)?;
            }
        }
        Ok(())
    }

    /// Every model record, by name. Strict: fails on any unreadable or corrupt ref file so GC and
    /// retention never drop objects referenced by a ref they could not read.
    pub fn refs(&self) -> Result<Vec<Model>> {
        let dir = self.root.join("refs");
        let mut repos = Vec::new();
        for org in fs::read_dir(&dir).map_err(fail("list", &dir))? {
            let org = org.map_err(fail("list", &dir))?.path();
            if !org.is_dir() {
                continue;
            }
            for entry in fs::read_dir(&org).map_err(fail("list", &org))? {
                let path = entry.map_err(fail("list", &org))?.path();
                if path.extension().is_some_and(|ext| ext == "json") {
                    repos.extend(Self::parse_ref(&path)?);
                }
            }
        }
        repos.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(repos)
    }

    /// Every readable model record, by name. Best-effort for UI/CLI listing: logs a warning and
    /// skips individual ref files or org directories that cannot be read or decoded instead of
    /// failing the entire listing. Never use for GC root protection; use [`Store::refs`] there.
    pub fn refs_best_effort(&self) -> Result<Vec<Model>> {
        let dir = self.root.join("refs");
        let mut repos = Vec::new();
        for org in fs::read_dir(&dir).map_err(fail("list", &dir))? {
            let org = match org {
                Ok(entry) => entry.path(),
                Err(error) => {
                    tracing::warn!(
                        dir = %dir.display(),
                        %error,
                        "skipping unreadable entry while listing model refs"
                    );
                    continue;
                }
            };
            if !org.is_dir() {
                continue;
            }
            let entries = match fs::read_dir(&org) {
                Ok(entries) => entries,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => {
                    tracing::warn!(
                        dir = %org.display(),
                        %error,
                        "skipping unreadable org directory while listing model refs"
                    );
                    continue;
                }
            };
            for entry in entries {
                let path = match entry {
                    Ok(entry) => entry.path(),
                    Err(error) => {
                        tracing::warn!(
                            dir = %org.display(),
                            %error,
                            "skipping unreadable ref entry while listing model refs"
                        );
                        continue;
                    }
                };
                if path.extension().is_some_and(|ext| ext == "json") {
                    match Self::parse_ref(&path) {
                        Ok(model) => repos.extend(model),
                        Err(error) => {
                            tracing::warn!(
                                path = %path.display(),
                                %error,
                                "skipping corrupt or unreadable model ref file"
                            );
                        }
                    }
                }
            }
        }
        repos.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(repos)
    }
}

#[cfg(test)]
mod model_compatibility_tests {
    use crate::format::{Model, ReleaseVisibility, Tree};

    #[test]
    fn fresh_model_writes_model_v1_only_and_store_converts_legacy_repo_on_open() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::store::Store::open(dir.path()).unwrap();
        let (header, weights, tokenizer) = crate::store::file::tests::fixture();
        store.put_bytes(&weights).unwrap();
        store.put_bytes(&tokenizer).unwrap();
        let header_id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let tree = store
            .put_tree(&Tree::of("fp16", header_id, &Default::default()).unwrap())
            .unwrap();

        let mut fresh = Model::new("acme/fresh");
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
        assert!(Model::from_json(&legacy_bytes).is_err());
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
        let public = store
            .put_tree(&Tree::of("fp16", header_id, &Default::default()).unwrap())
            .unwrap();
        header
            .metadata
            .insert("fixture_state".into(), crate::format::Value::Str("private".into()));
        let header_id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let private = store
            .put_tree(&Tree::of("fp16", header_id, &Default::default()).unwrap())
            .unwrap();
        let wire = serde_json::json!({"format":"cozytensors.model/1", "name":"fixture/model",
            "checkpoints":[], "deleted":["burnedVersion"], "releases":[
                {"version":"1.0", "visibility":"public", "lanes":{"fp16":public}},
                {"version":"2.0", "visibility":"private", "lanes":{"fp16":private}}]});
        let mut model = Model::from_json(&serde_json::to_vec(&wire).unwrap()).unwrap();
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
        assert_eq!(restored.releases[1].visibility, ReleaseVisibility::Private);
        assert_eq!(restored.deleted, ["burnedVersion"]);
    }
}
