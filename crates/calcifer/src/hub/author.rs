//! `cozy/package_lock` and `cozy/package_publish`: authoring a package a client sent by content
//! (cl-819), with uv, in Calcifer's copy of it. Package code never runs here: the interface comes from
//! Runtime's static describer.
//!
//! The project names no account: each `{ index = "tensorhub" }` source resolves to the Hub index that
//! serves its package (`bindings`), written into a private copy. Torch is the machine's (cl-715): the
//! copy excludes its layer, so no lock holds it. Nothing is written into the client's folder: a lock
//! answers its `uv.lock`, which the client writes.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use futures_util::{StreamExt as _, TryStreamExt as _};
use platform::paths::Home;
use ::api::hub::types::{PackageBenchmark, PackageDeclaredFile, PackageFileGrant, PresignedUpload};
use api::{
    config::Origin,
    error::{Error, Kind},
    calcifer::hub::{Locked, PackageLock, PackagePublish, Published},
    code::LocalCode,
    interface::Interface,
};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};

use super::{refusal, signed_in};
use crate::{
    Here,
    api::Api,
    local_code::{INDEX, Project, account, describe_with, distribution, index_url, python, refuse, run, run_said, source_files, uv},
    rentals::Hubs,
    tools::Say,
};

/// What a machine provides every package (cl-715): its PyTorch layer. A lock leaves these, and
/// what only they bring (the CUDA wheels), to the machine.
const TORCH_LAYER: [&str; 4] = ["torch", "torchvision", "torchaudio", "triton"];

/// `f`, which waits on uv or the disk, off the runtime's async workers.
fn blocking<T>(f: impl FnOnce() -> T) -> T {
    tokio::task::block_in_place(f)
}

/// The tools locking and publishing `project` need: git when it depends on a git source (refused
/// with its install named, before uv runs and fails on it), and uv (fetched, pinned).
async fn tools(home: &Home, project: &Project, say: Say<'_>) -> Result<PathBuf, Error> {
    if project.git && platform::tools::on_path("git", &crate::tools::path()).is_none() {
        return Err(git_missing());
    }
    crate::tools::uv(home, say).await
}

fn git_missing() -> Error {
    let tool = platform::tools::tool("git");
    Error::new(Kind::Unavailable, "git_unavailable", format!("git not found: {}", tool.cost))
        .next(platform::tools::install_hint(tool, &crate::tools::path()))
        .next("cozy doctor")
}

/// The platform every rental runs (cl-1011): a lock requires its wheels unless the author declares environments.
const RENTAL_ENVIRONMENT: &str = "sys_platform == 'linux' and platform_machine == 'x86_64'";

/// A private copy of the project to lock and build in.
struct Stage {
    _dir: tempfile::TempDir,
    root: PathBuf,
    src: PathBuf,
    /// The uv it is locked and built with.
    uv: PathBuf,
    /// Locked from what this computer holds, its Hub unreachable (cl-1127): uv's cache, read with `--offline`.
    offline: bool,
}

impl Stage {
    /// The copy to lock and publish: Calcifer's copy `within` of the tree the client sent, so the path
    /// dependencies its sources name (`{ path = "../x" }`) are where they say (cl-878), with Torch left
    /// to the machine (`TORCH_LAYER`): its lock holds no Torch, and an author's cap or exact pin on
    /// Torch is said once.
    fn new(project: &Project, within: &Path, uv: PathBuf, say: Say<'_>) -> Result<Self, Error> {
        let dir = match crate::private_io::current() {
            Some(scope)=>{
                let root=crate::private_io::cache(Some(&scope),PathBuf::new(),"author")?;
                tempfile::tempdir_in(root)
            },
            None=>tempfile::tempdir(),
        }.map_err(|e| refuse("stage_unavailable", e))?;
        let root = dir.path().to_path_buf();
        let at = project.root.strip_prefix(within).map_err(|_| {
            refuse("stage_unavailable", format!("{} is outside its copy {}", project.root.display(), within.display()))
        })?;
        let src = root.join("copy").join(at);
        let mut left = vec![];
        source_files(&project.root, &mut left)?;
        if !left.is_empty() {
            say(&format!("left out of the package: {}", left.join(", ")));
        }
        crate::local_code::copy_tree(within, &root.join("copy"))?;
        let path = src.join("pyproject.toml");
        let authored = fs::read_to_string(&path).map_err(|e| refuse("stage_unavailable", e))?;
        let mut doc: toml_edit::DocumentMut = authored.parse().map_err(|e| refuse("project_invalid", e))?;
        let on_layer = |spec: &str| {
            TORCH_LAYER.iter().any(|name| {
                (spec.trim_start().strip_prefix(name))
                    .is_some_and(|rest| rest.is_empty() || rest.trim_start().starts_with(['<', '>', '=', '!', '~', ';', '[']))
            })
        };
        let capped: Vec<String> = doc
            .get("project")
            .and_then(|project| project.get("dependencies"))
            .and_then(toml_edit::Item::as_array)
            .into_iter()
            .flatten()
            .filter_map(|spec| spec.as_str())
            .filter(|spec| on_layer(spec) && (spec.contains('<') || spec.contains("==") || spec.contains("~=")))
            .map(str::to_owned)
            .collect();
        if !capped.is_empty() {
            say(&format!(
                "{} caps or pins Torch: most machines run a newer one, so it installs its own there",
                capped.join(", ")
            ));
        }
        uv_tables(&mut doc)?;
        let excluded = (doc["tool"]["uv"]["exclude-dependencies"].or_insert(toml_edit::value(toml_edit::Array::new())))
            .as_array_mut()
            .ok_or_else(|| refuse("project_invalid", "tool.uv.exclude-dependencies is not a list"))?;
        for name in TORCH_LAYER {
            if !excluded.iter().any(|held| held.as_str() == Some(name)) {
                excluded.push(name);
            }
        }
        // A lock takes only versions every rental can install (cl-1011): one still uploading, its Linux wheels not up yet, is passed
        // over, never shipped. An author's own environments stand.
        let declared = doc.get("tool").and_then(|tool| tool.get("uv"))
            .is_some_and(|uv| uv.get("environments").is_some() || uv.get("required-environments").is_some());
        if !declared {
            doc["tool"]["uv"]["required-environments"] = toml_edit::value(toml_edit::Array::from_iter([RENTAL_ENVIRONMENT]));
        }
        fs::write(&path, doc.to_string()).map_err(|e| refuse("stage_unavailable", e))?;
        Ok(Self { _dir: dir, root, src, uv, offline: false })
    }

    /// A floor only the open RC meets (`cozy-runtime>=0.47.0.dev0`) takes an RC build, its wheel by URL in this copy alone
    /// (`floor::rc_runtime`, xs-194): the one its own lock takes while it stands, unless `upgrade` names cozy-runtime (cl-1199). Beside
    /// it, the RC's TensorFS build that Runtime admits, by URL for a rental's platform, the only one the RC builds it for
    /// (`floor::rc_tensorfs_wheel`, xs-216): every other platform's row is the index's. An explicitly selected SDK source stays
    /// authoritative.
    async fn rc_runtime(&self, upgrade: &[String], say: Say<'_>) -> Result<(), Error> {
        let path = self.src.join("pyproject.toml");
        let authored = fs::read_to_string(&path).map_err(|e| refuse("stage_unavailable", e))?;
        let mut doc: toml_edit::DocumentMut = authored.parse().map_err(|e| refuse("project_invalid", e))?;
        let selected = doc.get("tool").and_then(|tool| tool.get("uv")).and_then(|uv| uv.get("sources"))
            .and_then(toml_edit::Item::as_table_like).is_some_and(|sources| sources.contains_key("cozy-runtime"));
        if selected {
            return Ok(());
        }
        let own = fs::read_to_string(self.src.join("uv.lock")).ok().filter(|_| !upgrade.iter().any(|name| distribution(name) == "cozy-runtime"));
        let Some(rc) = crate::floor::rc_runtime(&self.src, own.as_deref().as_slice()).await? else { return Ok(()) };
        let tensorfs = crate::floor::rc_tensorfs_wheel(&self.src, &rc, own.as_deref().as_slice()).await;
        let sources = (doc["tool"]["uv"]["sources"].or_insert(toml_edit::table()))
            .as_table_like_mut()
            .ok_or_else(|| refuse("project_invalid", "tool.uv.sources is not a table"))?;
        let mut source = toml_edit::InlineTable::new();
        source.insert("url", rc.url.as_str().into());
        sources.insert("cozy-runtime", toml_edit::value(source));
        if let Some(tensorfs) = &tensorfs {
            let mut source = toml_edit::InlineTable::new();
            source.insert("url", tensorfs.url.as_str().into());
            source.insert("marker", RENTAL_ENVIRONMENT.into());
            sources.insert("tensorfs", toml_edit::value(source));
            // uv reads a source only for a dependency the project names itself.
            let named = |spec: &str| spec.trim_start().strip_prefix("tensorfs").is_some_and(|rest| !rest.starts_with(|c: char| c.is_ascii_alphanumeric() || "-_.".contains(c)));
            let project = doc.as_table_mut().entry("project").or_insert(toml_edit::table());
            *project = std::mem::take(project).into_table().map_or_else(|item| item, toml_edit::Item::Table);
            let project = project
                .as_table_mut()
                .ok_or_else(|| refuse("project_invalid", "project in pyproject.toml is not a table"))?;
            let dependencies = project
                .entry("dependencies")
                .or_insert(toml_edit::value(toml_edit::Array::new()))
                .as_array_mut()
                .ok_or_else(|| refuse("project_invalid", "project.dependencies is not a list"))?;
            if !dependencies.iter().any(|spec| spec.as_str().is_some_and(named)) {
                dependencies.push("tensorfs");
            }
        }
        fs::write(&path, doc.to_string()).map_err(|e| refuse("stage_unavailable", e))?;
        let beside = tensorfs.map_or_else(String::new, |tensorfs| format!(" and TensorFS {}", api::prerelease::shown(&tensorfs.version)));
        say(&format!("cozy-runtime {}{beside}: the open RC's build (no release meets its floor)", api::prerelease::shown(&rc.version)));
        Ok(())
    }

    /// Takes each first-party sibling the copy's tree holds by path (`local_code::sibling_sources`): their distributions.
    fn siblings(&self) -> Result<BTreeSet<String>, Error> {
        for (path, text) in crate::local_code::sibling_sources(&self.src)? {
            fs::write(&path, text).map_err(|e| refuse("stage_unavailable", e))?;
        }
        Ok(::api::code::siblings(&self.src).into_keys().collect())
    }

    /// Points each of the copy's `tensorhub` sources at the index `bound` names for its distribution: one uv index per
    /// namespace, named `tensorhub` itself when every source takes the same one.
    fn bind(&self, bound: &Bound) -> Result<(), Error> {
        let mut namespaces: Vec<(&str, &str)> = bound.values().map(|(namespace, url)| (namespace.as_str(), url.as_str())).collect();
        namespaces.sort_unstable();
        namespaces.dedup();
        if namespaces.is_empty() {
            return Ok(());
        }
        let single = namespaces.len() == 1;
        let name = |namespace: &str| if single { INDEX.to_owned() } else { format!("{INDEX}-{namespace}") };
        let path = self.src.join("pyproject.toml");
        let authored = fs::read_to_string(&path).map_err(|e| refuse("stage_unavailable", e))?;
        let mut doc: toml_edit::DocumentMut = authored.parse().map_err(|e| refuse("project_invalid", e))?;
        let sources = (doc.get_mut("tool").and_then(|tool| tool.get_mut("uv")))
            .and_then(|uv| uv.get_mut("sources"))
            .and_then(toml_edit::Item::as_table_like_mut);
        if let Some(sources) = sources.filter(|_| !single) {
            for (key, source) in sources.iter_mut() {
                let Some((namespace, _)) = bound.get(&distribution(key.get())) else { continue };
                let to = name(namespace.as_str());
                if source.is_array() {
                    for alternative in source.as_array_mut().into_iter().flat_map(|alternatives| alternatives.iter_mut()) {
                        if let Some(table) = alternative.as_inline_table_mut() {
                            named(table, &to);
                        }
                    }
                } else if let Some(table) = source.as_table_like_mut() {
                    named(table, &to);
                }
            }
        }
        // Each index set in the copy's own `tool.uv.index`, as it is written (tables or an inline list), one of the same name
        // replaced: appended as text, it was a second `index` key beside an inline list (`duplicate key`).
        let uv = (doc["tool"]["uv"].or_insert(toml_edit::table()))
            .as_table_like_mut()
            .ok_or_else(|| refuse("project_invalid", "tool.uv is not a table"))?;
        for &(namespace, url) in &namespaces {
            let to = name(namespace);
            let mut index = toml_edit::Table::new();
            index.insert("name", toml_edit::value(to.as_str()));
            index.insert("url", toml_edit::value(url));
            index.insert("explicit", toml_edit::value(true));
            let other = |held: Option<&toml_edit::Value>| held.and_then(toml_edit::Value::as_str) != Some(to.as_str());
            match uv.get_mut("index") {
                None => {
                    let mut tables = toml_edit::ArrayOfTables::new();
                    tables.push(index);
                    uv.insert("index", toml_edit::Item::ArrayOfTables(tables));
                }
                Some(toml_edit::Item::ArrayOfTables(tables)) => {
                    tables.retain(|table| other(table.get("name").and_then(toml_edit::Item::as_value)));
                    tables.push(index);
                }
                Some(toml_edit::Item::Value(toml_edit::Value::Array(list))) => {
                    list.retain(|held| other(held.as_inline_table().and_then(|table| table.get("name"))));
                    list.push(index.into_inline_table());
                }
                Some(_) => return Err(refuse("project_invalid", "tool.uv.index is not a list of indexes")),
            }
        }
        fs::write(&path, doc.to_string()).map_err(|e| refuse("stage_unavailable", e))
    }

    /// Relocks the copy against its bound index with `pins` as constraints, then without them:
    /// a lock made for another index moves to this one keeping each exact version (or fails
    /// naming the pin), and the copy publishes with no constraint it did not author.
    fn relock_pinned(&self, python: &str, pins: &BTreeMap<String, String>) -> Result<(), Error> {
        let path = self.src.join("pyproject.toml");
        let authored = fs::read_to_string(&path).map_err(|e| refuse("stage_unavailable", e))?;
        let mut doc: toml_edit::DocumentMut = authored.parse().map_err(|e| refuse("project_invalid", e))?;
        let constraints = (doc["tool"]["uv"]["constraint-dependencies"].or_insert(toml_edit::value(toml_edit::Array::new())))
            .as_array_mut()
            .ok_or_else(|| refuse("project_invalid", "tool.uv.constraint-dependencies is not a list"))?;
        for (name, version) in pins {
            constraints.push(format!("{name}=={version}"));
        }
        fs::write(&path, doc.to_string()).map_err(|e| refuse("stage_unavailable", e))?;
        let locked = self.lock(python, &[]);
        fs::write(&path, authored).map_err(|e| refuse("stage_unavailable", e))?;
        locked
    }

    /// `uv lock` of the copy, each of `upgrade` free to move to its newest release, by uv's index rule
    /// (`platform::tools::uv_upgrade`, `uv_listed`): a person waits on it, so a requirement no page lists is asked once
    /// more, refreshed, and not waited for.
    fn lock(&self, python: &str, upgrade: &[String]) -> Result<(), Error> {
        let lock = |refresh: bool| {
            let mut command = uv(&self.uv, &self.src);
            command.args(["lock", "--no-progress", "--python", python]).args(platform::tools::uv_upgrade(upgrade.iter().map(String::as_str)));
            if self.offline {
                command.arg("--offline");
            }
            // Offline, what uv holds is all there is: nothing to refresh.
            if refresh && !self.offline {
                command.arg("--refresh");
            }
            run_said(&mut command, "lock_failed", "uv lock").map(drop)
        };
        platform::tools::uv_listed(lock, |(_, said)| Some(said.as_str()), || false).map_err(|(error, _)| error)
    }
}

/// `[tool]` and `[tool.uv]` as tables, made if missing. toml_edit makes a missing one inline when indexed through, and never writes a
/// table set inside an inline one: a script's copy (no `[tool.uv]`) lost the RC Runtime's URL source and locked PyPI's (cl-1281).
fn uv_tables(doc: &mut toml_edit::DocumentMut) -> Result<(), Error> {
    fn table<'a>(parent: &'a mut toml_edit::Table, key: &str) -> Result<&'a mut toml_edit::Table, Error> {
        let item = parent.entry(key).or_insert(toml_edit::table());
        *item = std::mem::take(item).into_table().map_or_else(|item| item, toml_edit::Item::Table);
        item.as_table_mut().ok_or_else(|| refuse("project_invalid", format!("{key} in pyproject.toml is not a table")))
    }
    table(table(doc.as_table_mut(), "tool")?, "uv").map(drop)
}

/// A `tensorhub` source table's index renamed `to`: one of several the copy binds.
fn named(source: &mut dyn toml_edit::TableLike, to: &str) {
    if let Some(index) = source.get_mut("index").filter(|index| index.as_str() == Some(INDEX)) {
        *index = toml_edit::value(to);
    }
}

/// Each `tensorhub` source's namespace and that namespace's index on the Hub, by distribution.
type Bound = BTreeMap<String, (String, String)>;

/// Where each of `project`'s `tensorhub` sources resolves on `hub` (cl-871): with `root` (a first-party publication) the root
/// namespace; else the namespace `lock` already takes it from; else the signed-in account's, when its index serves that
/// distribution; else the root's, whose packages are everyone's. Each at the index that namespace has at the origin `hub`
/// advertises. A package of the account's own wins over a root one of the same name, so nothing published later at the root
/// moves an account's dependency.
async fn bindings(hubs: &Hubs, hub: &Origin, sources: &BTreeSet<String>, root: bool, lock: Option<&str>) -> Result<Bound, Error> {
    let locked = lock.map(lock_namespaces).unwrap_or_default();
    let reader = hubs.reader(hub.as_str())?;
    let account = match !root && matches!(reader.credential(), ::api::hub::Credential::User(_)) {
        true => Some(account(&reader).await?),
        false => None,
    };
    let (mut urls, mut bound) = (BTreeMap::new(), Bound::new());
    for name in sources {
        let namespace = match (root, locked.get(name), &account) {
            (true, _, _) | (false, None, None) => api::names::ROOT.to_owned(),
            (false, Some(namespace), _) => namespace.clone(),
            (false, None, Some(account)) => match hubs.serves(hub, account, name).await? {
                true => account.clone(),
                false => api::names::ROOT.to_owned(),
            },
        };
        let url = index(&mut urls, &reader, hub, &namespace).await?;
        bound.insert(name.clone(), (namespace, url));
    }
    Ok(bound)
}

/// `namespace`'s index on `hub`, from `urls` once asked.
async fn index(urls: &mut BTreeMap<String, String>, reader: &::api::hub::Client, hub: &Origin, namespace: &str) -> Result<String, Error> {
    if let Some(url) = urls.get(namespace) {
        return Ok(url.clone());
    }
    let url = index_url(reader, hub, namespace).await?;
    urls.insert(namespace.to_owned(), url.clone());
    Ok(url)
}

/// The namespace each package `lock` takes from a Hub index (`…/v1/index/<namespace>/simple/`), by distribution.
fn lock_namespaces(lock: &str) -> BTreeMap<String, String> {
    let Ok(lock) = toml::from_str::<Lock>(lock) else {
        return BTreeMap::new();
    };
    let namespace = |package: &LockedPackage| {
        let registry = package.source.get("registry")?.as_str()?;
        let namespace = registry.split_once("/v1/index/")?.1.trim_end_matches('/').strip_suffix("/simple")?;
        Some((distribution(&package.name), namespace.to_owned()))
    };
    lock.package.iter().filter_map(namespace).collect()
}

/// A uv.lock, as far as cozy reads it.
#[derive(Deserialize)]
struct Lock {
    #[serde(default)]
    package: Vec<LockedPackage>,
}

#[derive(Deserialize)]
struct LockedPackage {
    name: String,
    #[serde(default)]
    version: String,
    #[serde(default)]
    source: toml::Table,
}

/// The packages a lock takes from a Tensorhub account index, by exact version.
fn index_pins(lock: &str) -> Result<BTreeMap<String, String>, Error> {
    let lock: Lock = toml::from_str(lock).map_err(|e| refuse("lock_invalid", e))?;
    Ok((lock.package.into_iter())
        .filter(|p| p.source.get("registry").and_then(|r| r.as_str()).is_some_and(|r| r.contains("/v1/index/")))
        .map(|p| (p.name, p.version))
        .collect())
}

/// Each locked package's version.
fn versions(lock: &str) -> Result<BTreeMap<String, String>, Error> {
    let lock: Lock = toml::from_str(lock).map_err(|e| refuse("lock_invalid", e))?;
    let mut out = BTreeMap::new();
    for package in lock.package {
        let local = ["directory", "path", "virtual", "editable"].iter().find(|k| package.source.contains_key(**k));
        if let Some(kind) = local
            && package.source.get(*kind).and_then(|v| v.as_str()) != Some(".")
        {
            return Err(refuse(
                "package_local_dependency",
                format!("{} is a local {kind} dependency, which a release cannot carry", package.name),
            )
            .remedy(format!(
                "publish {} to your account and name it with `{{ index = \"{INDEX}\" }}` in [tool.uv.sources]",
                package.name
            )));
        }
        out.insert(package.name, package.version);
    }
    Ok(out)
}

/// Whose name a publication takes: the signed-in account's, or with `root` the root namespace's
/// (first-party; the Hub admits only its admins there).
async fn publisher(client: &::api::hub::Client, root: bool) -> Result<String, Error> {
    match root {
        true => Ok(api::names::ROOT.to_owned()),
        false => account(client).await,
    }
}

/// The package `code` names, in Calcifer's copy, and that copy.
fn sent(api: &Api, code: &api::code::LocalCode) -> Result<(Project, PathBuf), Error> {
    let home = api.machines.hubs.home();
    blocking(|| Ok((Project::read(crate::local_code::copied(home, code)?)?, crate::local_code::copy_of(home, code)?)))
}

/// Locks the package `code` is for the Hub and account it publishes to, and answers its lock: one a release can carry.
pub(super) async fn lock(api: &Arc<Api>, hub: &Origin, code: &LocalCode, ask: &PackageLock, work: &Here) -> Result<Locked, Error> {
    let say = &|message: &str| work.say(message);
    let (project, within) = sent(api, code)?;
    let locked = locked(&api.machines.hubs, hub, &project, &within, ask.root, &ask.upgrade, false, say).await?;
    versions(&locked.lock)?;
    Ok(locked)
}

/// `project` locked for `hub` by uv in a private copy, its `tensorhub` sources bound where their packages are (`bindings`), each
/// of `upgrade` free to move to its newest release, and the rest kept at what its own uv.lock pins. A run of local code locks
/// with this too (`local_code::locked`), its path dependencies included, and with `siblings` the first-party siblings its tree
/// holds by path (`local_code::sibling_sources`, cl-1211), which no Hub is asked for. `within`: Calcifer's copy of the tree it is
/// in. `account_index`: the index its own account's packages came from, else the root's.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn locked(hubs: &Hubs, hub: &Origin, project: &Project, within: &Path, root: bool, upgrade: &[String], siblings: bool,
    say: Say<'_>) -> Result<Locked, Error> {
    let uv_path = tools(hubs.home(), project, say).await?;
    let mut stage = blocking(|| Stage::new(project, within, uv_path, say))?;
    stage.rc_runtime(upgrade, say).await?;
    let taken = match siblings {
        true => blocking(|| stage.siblings())?,
        false => BTreeSet::new(),
    };
    let sources: BTreeSet<String> = project.hub_sources.difference(&taken).cloned().collect();
    let own = blocking(|| fs::read_to_string(project.root.join("uv.lock")).ok());
    let bound = match sources.is_empty() {
        true => Bound::new(),
        false => match bindings(hubs, hub, &sources, root, own.as_deref()).await {
            Ok(bound) => {
                super::held::keep_indexes(hubs.home(), hub.as_str(), &bound);
                bound
            }
            // The Hub unreachable: each source at the index it was last bound to here, else the root's, and locked from what uv
            // holds of them (cl-1127; Paul, 11-17: "not too reliant on tensorhub").
            Err(e) if e.code == "hub_unreachable" || e.code == "hub_slow" => {
                let locked = own.as_deref().map(lock_namespaces).unwrap_or_default();
                stage.offline = true;
                say(&format!("{hub} can't be reached: locked from what this computer holds"));
                (sources.iter())
                    .map(|name| {
                        let namespace = locked.get(name).cloned().unwrap_or_else(|| api::names::ROOT.to_owned());
                        let url = super::held::offline_index(hubs.home(), hub.as_str(), &namespace)
                            .unwrap_or_else(|| super::held::index(hubs.home(), hub.as_str(), &namespace));
                        (name.clone(), (namespace, url))
                    })
                    .collect()
            }
            Err(e) => return Err(e),
        },
    };
    stage.bind(&bound)?;
    let account_index = (bound.values().find(|(namespace, _)| namespace != api::names::ROOT))
        .or_else(|| bound.values().next())
        .map(|(_, url)| url.clone());
    blocking(|| {
        let python = python(project, &stage.uv)?;
        stage.lock(python.request.as_str(), upgrade)?;
        if stage.offline {
            super::held::online_lock(hubs.home(), hub.as_str(), &stage.src.join("uv.lock"))?;
        }
        let locked = fs::read_to_string(stage.src.join("uv.lock")).map_err(|e| refuse("lock_failed", e))?;
        let changed = own.as_deref() != Some(locked.as_str());
        Ok(Locked { lock: locked, account_index, changed })
    })
}

/// One file of a release: where it goes and where it is here.
struct File {
    path: String,
    local: PathBuf,
    digest: String,
    length: i64,
}

impl File {
    fn new(path: String, local: PathBuf) -> Result<Self, Error> {
        let bytes = fs::read(&local).map_err(|e| refuse("release_file_unreadable", e))?;
        Ok(Self {
            path,
            local,
            digest: format!("sha256:{}", hex::encode(Sha256::digest(&bytes))),
            length: bytes.len() as i64,
        })
    }
}

/// Publishes the package `code` is: staged, relocked for this Hub and account, built,
/// described, uploaded and finalized. A version already published is answered as it is.
pub(super) async fn publish(api: &Arc<Api>, hub: &Origin, code: &LocalCode, ask: &PackagePublish, work: &Here) -> Result<Published, Error> {
    let say = &|message: &str| work.say(message);
    let hub_error = |e| refusal(hub, e).0;
    let (project, within) = sent(api, code)?;
    if !project.identified {
        return Err(refuse("project_identity_missing", "a release needs a literal version in pyproject.toml's [project]"));
    }
    let client = signed_in(api, hub).map_err(|r| r.0)?;
    let account = publisher(&client, ask.root).await?;
    let mut result = Published {
        package: format!("{account}/{}", project.name),
        release: project.version.clone(),
        status: "already published".into(),
        changed: false,
        uploaded_bytes: 0,
        hub: hub.to_string(),
        warnings: vec![],
        lock: None,
    };
    match client.get_package_release(&account, &project.name, &project.version).await {
        Ok(_) => return Ok(result),
        Err(e) => match hub_error(e) {
            e if e.kind == Kind::NotFound => {}
            e => return Err(e),
        },
    }
    // Refresh the root version and authored constraints without upgrading unchanged dependency pins.
    // The client receives the new lock only when publishing succeeds.
    let locked = lock(api, hub, code, &PackageLock { root: ask.root, upgrade: vec![] }, work).await?;
    let committed = locked.lock;
    if locked.changed {
        result.lock = Some(committed.clone());
    }
    let uv_path = tools(api.machines.hubs.home(), &project, say).await?;
    let stage = blocking(|| Stage::new(&project, &within, uv_path, say))?;
    fs::write(stage.src.join("uv.lock"), &committed).map_err(|e| refuse("stage_unavailable", e))?;
    stage.rc_runtime(&[], say).await?;
    // Locking the copy is a no-op for a lock made for this Hub. For another, it moves each Hub
    // package to this Hub's index for its namespace, pinned to the versions the lock holds: a pin
    // this Hub cannot meet is refused by name, never re-resolved to a newer release.
    let python = blocking(|| python(&project, &stage.uv))?;
    if !project.hub_sources.is_empty() {
        let bound = bindings(&api.machines.hubs, hub, &project.hub_sources, ask.root, Some(committed.as_str())).await?;
        stage.bind(&bound)?;
        let pins = index_pins(&committed)?;
        if !pins.is_empty() && bound.values().any(|(_, url)| !committed.contains(url.as_str())) {
            blocking(|| stage.relock_pinned(python.request.as_str(), &pins)).map_err(|e| unmet(e, &pins, &account, hub))?;
        }
    }
    let files = blocking(|| built(&stage, &python.request, &committed, &result.package, hub))?;
    // What it imports from the Runtime, its floor has (cl-952).
    let wheel = single(&stage.root.join("dist"), ".whl")?;
    crate::floor::check(api, &stage.uv, &python.request, &stage.src, &wheel, &result.package).await?;
    let declared: Vec<PackageDeclaredFile> = (files.iter())
        .map(|f| PackageDeclaredFile { digest: f.digest.clone(), length: f.length, path: f.path.clone() })
        .collect();
    let interface = files.iter().find(|f| f.path == INTERFACE).ok_or_else(|| refuse("package_interface_missing", "the build described nothing"))?;
    let benchmarks = blocking(|| benchmarks(&project.root, &interface.local, say))?;
    if !benchmarks.is_empty() {
        say(&format!("with {} benchmarks from {BENCHMARKS}", benchmarks.len()));
    }
    let (org, name, release) = (&account, &project.name, &project.version);
    let grants = client.begin_package_release(org, name, release, &declared, &benchmarks).await.map_err(hub_error)?;
    let declaration = Declaration { hub, client: &client, org, name, release, files: &declared, benchmarks: &benchmarks };
    result.uploaded_bytes = upload(&files, &grants.files, &declaration, say).await?;
    let mut state = (client.finalize_package_release(org, name, release, &grants.publication_id, &python.full).await)
        .map_err(hub_error)?;
    // Finalization re-hashes every file on the Hub; its state ends the wait.
    while state.state != "committed" && state.state != "failed" {
        tokio::time::sleep(Duration::from_secs(2)).await;
        state = client.get_package_finalization(org, name, release).await.map_err(hub_error)?;
    }
    if state.state == "failed" {
        let said = |key: &str| state.error.as_ref().and_then(|e| e.get(key)).and_then(|v| v.as_str()).map(str::to_owned);
        let mut error =
            refuse("package_release_failed", said("message").unwrap_or_else(|| "the Hub refused the release".into()));
        if let Some(code) = said("code") {
            error = error.cause(code);
        }
        if let Some(remedy) = said("remedy") {
            error = error.remedy(remedy);
        }
        return Err(error);
    }
    result.status = "published".into();
    result.changed = true;
    result.warnings = state.warnings;
    api.releases.forget(hub, &result.package);
    Ok(result)
}

/// The staged project locked for this Hub, held to the committed lock, built, its git
/// dependencies' wheels built, and described by that lock's Runtime: the release's files.
fn built(
    stage: &Stage,
    python: &str,
    committed: &str,
    package: &str,
    hub: &Origin,
) -> Result<Vec<File>, Error> {
    run(uv(&stage.uv, &stage.src).args(["lock", "--no-progress", "--python", python]), "lock_failed", "uv lock")?;
    let bound = fs::read_to_string(stage.src.join("uv.lock")).map_err(|e| refuse("lock_failed", e))?;
    let (before, after) = (versions(committed)?, versions(&bound)?);
    if before != after {
        let detail = (before.iter())
            .find(|(name, version)| after.get(*name) != Some(*version))
            .map(|(name, version)| match after.get(name) {
                Some(now) => format!("uv re-resolved {name} from {version} to {now}"),
                None => format!("uv dropped {name} {version}"),
            })
            .unwrap_or_else(|| "uv added a package the lock does not hold".into());
        return Err(refuse(
            "account_index_lock_drift",
            format!("uv.lock does not hold for {package} on {}: {detail}", hub.as_str()),
        )
        .remedy("publish the locked versions of your own dependencies to this Hub first, or relock")
        .next("uv lock"));
    }
    let dist = stage.root.join("dist");
    run(
        uv(&stage.uv, &stage.src).args(["build", "--no-progress", "--python", python, "--out-dir"]).arg(&dist),
        "build_failed",
        "uv build",
    )?;
    let git_wheels = git_wheels(stage, python)?;
    let runtime = crate::local_code::locked_runtime(&stage.src);
    let (said, document) = describe_with(&stage.uv, &stage.src, python, runtime.as_deref())?;
    // A model default with no org stays as written: it names a first-party model (a machine reads
    // `sdxl@1.0.0` as `_/sdxl@1.0.0`), and the Runtime's interface parser refuses an org of `_`.
    let interface = Interface::parse(&document)
        .map_err(|why| refuse("package_interface_invalid", format!("installs would refuse it: {why}")))?;
    if let Some((callable, why)) = interface.unavailable.first() {
        return Err(refuse("package_interface_invalid", format!("installs could not call {callable}: {why}")));
    }
    let interface_path = stage.root.join("package-interface.json");
    fs::write(&interface_path, said.trim_end()).map_err(|e| refuse("stage_unavailable", e))?;
    let wheel = single(&dist, ".whl")?;
    let sdist = single(&dist, ".tar.gz")?;
    // Where each file is declared: the Hub's PackageReleasePath.
    let named = |dir: &str, local: &Path| format!("{dir}{}", local.file_name().unwrap_or_default().to_string_lossy());
    let mut files = vec![
        File::new(named("artifacts/project/", &wheel), wheel.clone())?,
        File::new(named("artifacts/source/", &sdist), sdist.clone())?,
        File::new(INTERFACE.into(), interface_path)?,
    ];
    for document in ["pyproject.toml", "uv.lock"] {
        files.push(File::new(document.into(), stage.src.join(document))?);
    }
    for local in git_wheels {
        files.push(File::new(named("artifacts/dependencies/", &local), local)?);
    }
    Ok(files)
}

/// A relock that could not keep the lock's account-index pins on `hub`: the pin uv names, by
/// package, version and Hub, when it names one; otherwise uv's own words.
fn unmet(error: Error, pins: &BTreeMap<String, String>, account: &str, hub: &Origin) -> Error {
    let named = pins.iter().find(|(name, version)| error.message.contains(&format!("{name}=={version}")));
    match named {
        Some((name, version)) => refuse(
            "account_index_pin_unpublished",
            format!("uv.lock pins {account}/{name} {version}, which {} does not publish", hub.as_str()),
        )
        .remedy(format!("publish {name} {version} to this Hub as {account} first, or relock against it"))
        .next("uv lock"),
        None => error,
    }
}

/// Where a release's package interface goes.
const INTERFACE: &str = "metadata/package-interface.json";
/// The package's benchmarks, beside its pyproject.toml (cl-1024): optional, written by `cozy package benchmarks` or a release's gate.
pub(crate) const BENCHMARKS: &str = "benchmarks.json";
/// The most of a row's `note` the Hub keeps, in bytes (its `validateBenchmark`).
const NOTE_BYTES: usize = 200;

/// The benchmarks a release of the package at `root` declares (cl-1024): its `benchmarks.json`, every row whole and naming a function
/// of its interface (`interface`, as the build described it), refused by row before anything uploads. None without the file. A field
/// this cozy doesn't read is left out of its rows and said once, with them (cl-1279, Paul: "warning, not error"): a newer cozy's
/// rows publish. So is a note longer than the Hub keeps, cut at a character to fit (fix, don't refuse).
fn benchmarks(root: &Path, interface: &Path, say: Say<'_>) -> Result<Vec<PackageBenchmark>, Error> {
    let path = root.join(BENCHMARKS);
    let Ok(text) = fs::read(&path) else { return Ok(vec![]) };
    let wrong = |why: String| refuse("benchmarks_invalid", format!("{BENCHMARKS}: {why}"));
    let mut unread: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut rows: Vec<PackageBenchmark> = serde_ignored::deserialize(&mut serde_json::Deserializer::from_slice(&text), |at| {
        let mut steps = vec![];
        walk(&at, &mut steps);
        if let Some((row, field)) = steps.split_first().and_then(|(row, field)| Some((row.parse().ok()?, field.join(".")))) {
            unread.entry(field).or_default().insert(row);
        }
    })
    .map_err(|e| wrong(format!("not a list of benchmarks: {e}")))?;
    let document: serde_json::Value = serde_json::from_slice(&fs::read(interface).map_err(|e| refuse("package_interface_unreadable", e))?)
        .map_err(|e| refuse("package_interface_unreadable", e))?;
    let callables = ::api::interface::Interface::parse(&document).map_err(|e| refuse("package_interface_unreadable", e.to_string()))?.callables;
    if rows.len() > 512 {
        return Err(wrong(format!("{} rows, at most 512", rows.len())));
    }
    for (at, row) in rows.iter().enumerate() {
        let why = match row {
            row if !callables.iter().any(|callable| callable.name == row.function) => Some(format!("{:?} is no function of this package", row.function)),
            // A CPU row (cl-1279): no GPU, and the processor it ran on.
            row if row.gpus == 0 && (!row.gpu.is_empty() || row.cpu.is_empty() || row.cpu.len() > 128) => Some("a CPU row (gpus 0) names its cpu in at most 128 bytes, and no gpu".into()),
            row if row.gpus > 0 && (row.gpu.is_empty() || row.gpu.len() > 128) => Some("its gpu is empty or longer than 128 bytes".into()),
            row if row.gpus > 8 => Some(format!("gpus {} is not 0 to 8", row.gpus)),
            row if row.warm_ms == 0 || row.warm_ms > 86_400_000 => Some(format!("warm_ms {} is not 1 ms to a day", row.warm_ms)),
            _ => None,
        };
        if let Some(why) = why {
            return Err(wrong(format!("row {at}: {why}")));
        }
    }
    for (field, at) in unread {
        say(&format!("{BENCHMARKS}: `{field}` in {} is no field this cozy reads: left out of the release", runs(&at)));
    }
    let mut long = BTreeSet::new();
    for (at, row) in rows.iter_mut().enumerate().filter(|(_, row)| row.note.len() > NOTE_BYTES) {
        let end = (0..=NOTE_BYTES).rev().find(|end| row.note.is_char_boundary(*end)).unwrap_or(0);
        row.note.truncate(end);
        long.insert(at);
    }
    if !long.is_empty() {
        say(&format!("{BENCHMARKS}: `note` in {} is longer than the {NOTE_BYTES} bytes the Hub keeps: cut to fit", runs(&long)));
    }
    Ok(rows)
}

/// `at`'s steps from the document's root, an option's left out: `3`, `ran_on`, `os`.
fn walk(at: &serde_ignored::Path<'_>, steps: &mut Vec<String>) {
    use serde_ignored::Path;
    match at {
        Path::Root => {}
        Path::Seq { parent, index } => {
            walk(parent, steps);
            steps.push(index.to_string());
        }
        Path::Map { parent, key } => {
            walk(parent, steps);
            steps.push(key.clone());
        }
        Path::Some { parent } | Path::NewtypeStruct { parent } | Path::NewtypeVariant { parent } => walk(parent, steps),
    }
}

/// Rows by their numbers, in runs: `row 4`, `rows 0-2, 5`.
fn runs(rows: &BTreeSet<usize>) -> String {
    let mut runs: Vec<(usize, usize)> = vec![];
    for &row in rows {
        match runs.last_mut() {
            Some((_, last)) if *last + 1 == row => *last = row,
            _ => runs.push((row, row)),
        }
    }
    let said: Vec<String> = runs.iter().map(|&(first, last)| if first == last { first.to_string() } else { format!("{first}-{last}") }).collect();
    format!("{} {}", if rows.len() == 1 { "row" } else { "rows" }, said.join(", "))
}

/// A release's file declaration, which the Hub answers with a grant for each file it lacks: declared
/// again (the same declaration is the same publication), it grants anew.
struct Declaration<'a> {
    hub: &'a Origin,
    client: &'a ::api::hub::Client,
    org: &'a str,
    name: &'a str,
    release: &'a str,
    files: &'a [PackageDeclaredFile],
    benchmarks: &'a [PackageBenchmark],
}

impl Declaration<'_> {
    /// A new grant for the file at `path`; none once the Hub holds its bytes.
    async fn regrant(&self, path: &str) -> Result<Option<PresignedUpload>, Error> {
        let grants = (self.client.begin_package_release(self.org, self.name, self.release, self.files, self.benchmarks).await)
            .map_err(|e| refusal(self.hub, e).0)?;
        let grant = grants.files.into_iter().find(|g| g.path == path)
            .ok_or_else(|| refuse("release_grant_invalid", format!("the Hub granted nothing for {path}")))?;
        Ok(grant.upload.filter(|_| !grant.present))
    }
}

/// Sends each file the Hub does not hold to its grant, once per digest, sixteen at once; the bytes
/// sent.
async fn upload(files: &[File], grants: &[PackageFileGrant], declaration: &Declaration<'_>, say: Say<'_>) -> Result<u64, Error> {
    let http = tensorfs::fetch::http(&[]).expect("the webpki roots alone").build().map_err(|e| refuse("release_upload_failed", e))?;
    let mut digests = std::collections::BTreeSet::new();
    let mut owed = vec![];
    for grant in grants.iter().filter(|g| !g.present) {
        if !digests.insert(grant.digest.as_str()) {
            continue;
        }
        let (Some(file), Some(target)) = (files.iter().find(|f| f.path == grant.path), &grant.upload) else {
            return Err(refuse("release_grant_invalid", format!("the Hub granted {} without an upload", grant.path)));
        };
        owed.push((file.path.clone(), file.local.clone(), target.clone()));
    }
    let sends = owed.into_iter().map(|(path, local, target)| {
        let http = http.clone();
        async move { put(&http, &path, &local, target, declaration, say).await }
    });
    futures_util::stream::iter(sends)
        .buffer_unordered(16)
        .try_fold(0, |sum, sent| async move { Ok::<u64, Error>(sum + sent) })
        .await
}

/// PUTs the file at `local` to a content-addressed `target`, whose signed `If-None-Match: *`
/// makes a re-send safe. A send that ends with no answer, or with the store's 5xx (transient by
/// design, as S3's SlowDown), goes again by the one retry rule (`tensorfs::fetch::Backoff`): the
/// count starts over whenever a send carries the body further than any before, and it gives up
/// only when a whole run of attempts got no further: the store took nothing more. A grant has a
/// lifetime and waits its turn behind other files: the store refusing it (R2's `403 ExpiredRequest`)
/// asks the Hub for a new one, and the send goes again.
/// Another 4xx is final, and 412 is the object already there (0 bytes sent).
async fn put(
    http: &reqwest::Client,
    path: &str,
    local: &Path,
    mut target: PresignedUpload,
    declaration: &Declaration<'_>,
    say: Say<'_>,
) -> Result<u64, Error> {
    let failed = |message: String| Error::new(Kind::Unavailable, "release_upload_failed", message);
    let (mut furthest, mut backoff) = (0, tensorfs::fetch::Backoff::transfer());
    loop {
        let file = tokio::fs::File::open(local).await.map_err(|e| refuse("release_file_unreadable", e))?;
        let length = file.metadata().await.map_err(|e| refuse("release_file_unreadable", e))?.len();
        let carried = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let mut request =
            http.put(&target.url).header(reqwest::header::CONTENT_LENGTH, length).body(counted(file, carried.clone()));
        for (name, value) in &target.required_headers {
            request = request.header(name, value);
        }
        let (why, regrant) = match request.send().await {
            Ok(answer) => match answer.status().as_u16() {
                200..=299 => return Ok(length),
                412 => return Ok(0),
                status @ (401 | 403) => (format!("the store refused its grant: HTTP {status} {}", said(answer).await), true),
                status @ (408 | 429 | 500 | 502..=504) => (format!("the store answered HTTP {status}"), false),
                status => return Err(failed(format!("{path}: the store answered HTTP {status}"))),
            },
            Err(e) => (chain(&e), false),
        };
        let reached = carried.load(std::sync::atomic::Ordering::Relaxed).min(length);
        let further = reached > furthest;
        furthest = furthest.max(reached);
        let why = format!("{path}: {why}, after {reached} of {length} bytes");
        let Some((pause, said)) = backoff.again(&why, further, None) else {
            return Err(failed(format!("{}, none carrying more than {furthest} bytes", backoff.spent(&why))));
        };
        say(&said);
        tokio::time::sleep(pause).await;
        if regrant {
            match declaration.regrant(path).await? {
                Some(granted) => target = granted,
                None => return Ok(0),
            }
        }
    }
}

/// What a refusing store said: its error code, as S3's `<Code>ExpiredRequest</Code>`.
async fn said(answer: reqwest::Response) -> String {
    let body = answer.text().await.unwrap_or_default();
    match body.split_once("<Code>").and_then(|(_, rest)| rest.split_once("</Code>")) {
        Some((code, _)) => code.to_owned(),
        None => body.split_whitespace().take(12).collect::<Vec<_>>().join(" "),
    }
}

/// The file as a body, adding each part's length to `carried` as the transport takes it.
fn counted(file: tokio::fs::File, carried: Arc<std::sync::atomic::AtomicU64>) -> reqwest::Body {
    let parts = tokio_util::io::ReaderStream::with_capacity(file, 1 << 20);
    reqwest::Body::wrap_stream(parts.inspect(move |part| {
        if let Ok(part) = part {
            carried.fetch_add(part.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }))
}

/// An error and each of its sources, as `error sending request: …: connection reset by peer`.
fn chain(error: &dyn std::error::Error) -> String {
    let mut said = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        let text = cause.to_string();
        if !said.contains(&text) {
            said.push_str(": ");
            said.push_str(&text);
        }
        source = cause.source();
    }
    said
}

/// A git source as the lock spells it: `https://host/repo?rev=<rev>#<commit>`.
struct Vcs {
    url: String,
    requested: Option<String>,
    commit: String,
}

impl Vcs {
    fn parse(locked: &str) -> Self {
        let (head, commit) = locked.split_once('#').unwrap_or((locked, ""));
        let (url, query) = head.split_once('?').unwrap_or((head, ""));
        let requested = query.split('&').find_map(|pair| pair.strip_prefix("rev=")).map(str::to_owned);
        Self { url: url.to_owned(), requested, commit: commit.to_owned() }
    }
}

/// The wheels a release carries for its git dependencies. Machines install everything else straight
/// from the release's `uv.lock`, by the URLs and hashes locked there; a git source has no wheel to
/// lock, so publish builds it at its pinned commit and the machine installs it by its Hub digest.
fn git_wheels(stage: &Stage, python: &str) -> Result<Vec<PathBuf>, Error> {
    let text = fs::read_to_string(stage.src.join("uv.lock")).map_err(|e| refuse("lock_failed", e))?;
    let lock: Lock = toml::from_str(&text).map_err(|e| refuse("lock_invalid", e))?;
    (lock.package.iter())
        .filter_map(|p| Some((p, Vcs::parse(p.source.get("git")?.as_str()?))))
        .map(|(p, vcs)| git_wheel(stage, python, &p.name.to_ascii_lowercase(), &vcs))
        .collect()
}

/// A git dependency pinned to a full commit, built to a wheel whose build tag names its bytes:
/// `<name>-<version>-0<12 hex>-<tags>.whl`. A branch or tag could move, so it is refused.
fn git_wheel(stage: &Stage, python: &str, name: &str, vcs: &Vcs) -> Result<PathBuf, Error> {
    let commit = vcs.commit.as_str();
    let pinned = commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit());
    if !pinned || vcs.requested.as_deref() != Some(commit) {
        return Err(Error::new(
            Kind::Validation,
            "git_dependency_unpinned",
            format!("{name} is locked to git {} at a revision that can move", vcs.url),
        )
        .remedy(format!("depend on `{name} @ git+{}@<40-hex commit>`", vcs.url)));
    }
    let checkout = stage.root.join("git").join(name);
    fs::create_dir_all(&checkout).map_err(|e| refuse("git_dependency_checkout", e))?;
    let git = |args: &[&str]| -> Result<String, Error> {
        let mut command=std::process::Command::new("git");
        command.current_dir(&checkout).arg("-C").arg(&checkout).args(args);
        let out = crate::local_code::project_tool_output(&mut command).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => git_missing(),
            _ => refuse("git_dependency_checkout", e),
        })?;
        match out.status.success() {
            true => Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned()),
            false => Err(refuse("git_dependency_fetch", String::from_utf8_lossy(&out.stderr))),
        }
    };
    git(&["init", "-q"])?;
    git(&["fetch", "-q", "--depth", "1", vcs.url.as_str(), commit])?;
    git(&["checkout", "-q", "FETCH_HEAD"])?;
    let epoch = git(&["log", "-1", "--format=%ct"])?;
    let out = stage.root.join("git-wheels").join(name);
    run(
        uv(&stage.uv, &checkout)
            .args(["build", "--wheel", "--no-progress", "--python", python, "--out-dir"])
            .arg(&out)
            .env("SOURCE_DATE_EPOCH", &epoch),
        "git_dependency_build",
        &format!("uv build of {name}"),
    )?;
    let built = single(&out, ".whl")?;
    let bytes = fs::read(&built).map_err(|e| refuse("git_dependency_wheel", e))?;
    let tag = &hex::encode(Sha256::digest(&bytes))[..12];
    let file = built.file_name().and_then(|f| f.to_str()).unwrap_or_default();
    let mut parts: Vec<&str> = file.splitn(3, '-').collect();
    let renamed = match parts.len() {
        3 => {
            let build = format!("0{tag}");
            parts.insert(2, &build);
            parts.join("-")
        }
        _ => return Err(refuse("git_dependency_wheel", format!("{file} is not a wheel name"))),
    };
    let target = out.join(renamed);
    fs::rename(&built, &target).map_err(|e| refuse("git_dependency_wheel", e))?;
    Ok(target)
}

/// The one file with `suffix` in `dir`.
fn single(dir: &Path, suffix: &str) -> Result<PathBuf, Error> {
    let found: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| refuse("build_output_unreadable", e))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.to_string_lossy().ends_with(suffix))
        .collect();
    match <[PathBuf; 1]>::try_from(found) {
        Ok([path]) => Ok(path),
        Err(found) => Err(refuse(
            "build_output_unexpected",
            format!("uv build left {} {suffix} files in {}", found.len(), dir.display()),
        )),
    }
}
