//! What a release of a package is: a list of files held to one digest (`types::release_digest`), its manifest and its module among them.
//! Whatever takes a package, from a Hub, another computer or its own disk, takes it as a [`Release`] and uses what [`Release::check`] gives.
use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

use super::types::{PackageReleaseFile, release_digest};
use crate::package_manifest::{MEDIA_TYPE_WASM, WIT_HOST_WORLD, canonical_json};

const MANIFEST: &str = "manifest.json";
pub(crate) const MODULE: &str = "module.wasm";

/// A release as it's sent and kept (Engine's `release.json`).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Release {
    pub files: Vec<PackageReleaseFile>,
    /// `manifest.json`, to the byte.
    pub manifest: String,
}

/// Its `module.wasm`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Module {
    /// 64 lowercase hex.
    pub sha256: String,
    pub length: u64,
}

/// What a release says, once it's all held to its digest.
#[derive(Clone, Debug)]
pub struct Checked {
    pub digest: String,
    pub interface: Value,
    pub module: Option<Module>,
}

/// Whether the checked `manifest` is `package`'s at `release`: a Hub can also give another one's, whole in itself.
pub fn of(manifest: &Value, package: &str, release: &str) -> Result<(), String> {
    let said = |key: &str| manifest[key].as_str().unwrap_or_default();
    match said("package").eq_ignore_ascii_case(package) && said("release") == release {
        true => Ok(()),
        false => Err(format!("its manifest is that of {:?} {:?}", said("package"), said("release"))),
    }
}

fn sha256(bytes: &[u8]) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
}

impl Release {
    /// A Hub's answer: the list and the manifest's content. The file is that content as Cozy publishes it (`canonical_json`), as an answer
    /// doesn't keep a file's own spacing.
    pub fn answered(files: Vec<PackageReleaseFile>, manifest: &Value) -> Self {
        Self { files, manifest: canonical_json(manifest) }
    }

    /// One's own: `manifest` and its module, which the manifest names from now on.
    pub fn own(manifest: &Value, module: Option<&Module>) -> Self {
        let mut manifest = manifest.clone();
        let mut files = vec![];
        if let Some(module) = module {
            files.push(PackageReleaseFile { path: MODULE.into(), digest: format!("sha256:{}", module.sha256), length: module.length as i64 });
            if let Some(manifest) = manifest.as_object_mut() {
                let named = manifest.entry("module").or_insert(Value::Null);
                if !named.is_object() {
                    *named = serde_json::json!({ "world": WIT_HOST_WORLD, "media_type": MEDIA_TYPE_WASM });
                }
                named["sha256"] = module.sha256.clone().into();
                named["length"] = module.length.into();
            }
        }
        let manifest = canonical_json(&manifest);
        files.push(PackageReleaseFile { path: MANIFEST.into(), digest: sha256(manifest.as_bytes()), length: manifest.len() as i64 });
        Self { files, manifest }
    }

    /// Holds the list to `pinned` (empty: to nothing), and the manifest and the module it names to the list. Err: what doesn't fit.
    pub fn check(&self, pinned: &str) -> Result<Checked, String> {
        let mut paths = HashSet::new();
        for file in &self.files {
            let digest = file.digest.strip_prefix("sha256:").unwrap_or_default();
            let hex = digest.len() == 64 && digest.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
            if !hex || file.length < 0 || !paths.insert(file.path.as_str()) {
                return Err(format!("its list of files is faulty at {:?}", file.path));
            }
        }
        let listed = |path: &str| self.files.iter().find(|file| file.path == path);
        let manifest = listed(MANIFEST).ok_or("its list of files has no manifest.json")?;
        let digest = release_digest(&self.files);
        if !pinned.is_empty() && digest != pinned {
            return Err(format!("its files' digest is {digest}, not {pinned}"));
        }
        if manifest.digest != sha256(self.manifest.as_bytes()) || manifest.length != self.manifest.len() as i64 {
            return Err("its manifest isn't the one in its list of files".into());
        }
        let interface: Value = serde_json::from_str(&self.manifest).map_err(|e| format!("its manifest doesn't read: {e}"))?;
        let named = interface.get("module").filter(|module| !module.is_null()).map(|module| {
            let sha256 = module["sha256"].as_str().unwrap_or_default().trim();
            sha256.strip_prefix("sha256:").unwrap_or(sha256).to_ascii_lowercase()
        });
        let module = match (named, listed(MODULE)) {
            (None, None) => None,
            (Some(sha256), Some(file)) if file.digest.strip_prefix("sha256:") == Some(&sha256) => Some(Module { sha256, length: file.length as u64 }),
            _ => return Err("its manifest and its list of files don't name the same module.wasm".into()),
        };
        Ok(Checked { digest, interface, module })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn module(of: &str) -> Module {
        Module { sha256: hex::encode(Sha256::digest(of)), length: of.len() as u64 }
    }

    /// A release is what its digest says, whichever part of it is another.
    #[test]
    fn a_release_is_held_to_its_digest_in_every_part() {
        let manifest = json!({"format": "cozy.package/1", "package": "acme/tool", "release": "1.0.0", "about": "<a> & b", "scale": 0.35, "functions": []});
        let release = Release::own(&manifest, Some(&module("one")));
        let checked = release.check("").unwrap();
        assert_eq!((checked.module.as_ref(), &checked.interface["scale"]), (Some(&module("one")), &json!(0.35)));
        let held = |release: &Release| release.check(&checked.digest).map(|checked| checked.digest);
        assert_eq!(held(&release).as_ref(), Ok(&checked.digest));
        // As a Hub answers it: the manifest's content, in whatever order.
        let answer: Value = serde_json::from_str(&checked.interface.to_string()).unwrap();
        assert_eq!(Release::answered(release.files.clone(), &answer), release);

        let other = Release::own(&manifest, Some(&module("two")));
        let changed = |change: &dyn Fn(&mut Release)| {
            let mut release = release.clone();
            change(&mut release);
            held(&release).unwrap_err()
        };
        for (what, why) in [
            (changed(&|r| r.files = other.files.clone()), "its files' digest is"),
            (changed(&|r| r.manifest = other.manifest.clone()), "its manifest isn't the one"),
            (changed(&|r| r.manifest = r.manifest.replace("acme/tool", "acme/else")), "its manifest isn't the one"),
            (changed(&|r| r.files.clear()), "has no manifest.json"),
            (changed(&|r| r.files.push(r.files[0].clone())), "is faulty at"),
            (changed(&|r| r.files[0].length = -1), "is faulty at"),
            (changed(&|r| r.files[0].digest = "sha256:AB".into()), "is faulty at"),
        ] {
            assert!(what.contains(why), "{what}");
        }

        assert!(of(&checked.interface, "acme/tool", "1.0.0").is_ok());
        assert!(of(&checked.interface, "acme/tool", "1.0.1").is_err() && of(&checked.interface, "acme/else", "1.0.0").is_err());

        // A list with another module than its manifest names, whatever digest it has.
        let mut mixed = Release::own(&manifest, None);
        mixed.files.push(PackageReleaseFile { path: MODULE.into(), ..release.files[0].clone() });
        assert!(mixed.check("").unwrap_err().contains("the same module.wasm"));
        let mut without = release.clone();
        without.files.retain(|file| file.path != MODULE);
        assert!(without.check("").unwrap_err().contains("the same module.wasm"));
    }
}
