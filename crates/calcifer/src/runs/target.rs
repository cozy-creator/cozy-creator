//! What a run's target names: a published release (`[org/]pkg[/fn][@release]`, `api::target`'s
//! grammar), resolved against what its machine holds and the cards this computer keeps, or local
//! code on this computer.
use std::{
    collections::HashMap,
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use ::api::hub::cards::{self, Card};
use api::{
    calcifer::{Note, NoteLevel, On, ReleaseFrom, Target, TargetFunction},
    code::LocalCode,
    config::Origin,
    error::{Error, Kind},
    interface::Interface,
    target::{PackageTarget, Published, display_package},
};

use tokio::sync::watch;

use crate::api::Api;

/// A target resolved.
pub(crate) enum Resolved {
    Release {
        /// `org/pkg`.
        package: String,
        function: Option<String>,
        card: Card,
        /// The release the target named, if it named one.
        release: Option<String>,
        from: ReleaseFrom,
        /// What the run moved to and from, in a line: off a yanked release (a warning), or onto one newer than its machine's.
        moved: Option<Note>,
        /// Locally installed (`~/.cozy/packages/<sha256>/`) or direct-file `.wasm` package metadata,
        /// when resolved locally rather than from Hub wheels.
        wasm: Option<crate::packages_store::InstalledWasm>,
    },
}

impl Resolved {
    /// It as placement and a quote read it: this release, not asked for again.
    pub(crate) fn package(&self) -> crate::project::Package {
        let Self::Release { package, function, card, wasm, .. } = self;
        crate::project::Package::of_card(package.clone(), function.clone(), card, wasm.is_some())
    }

    /// What a run `on` its machine says it moved to and from.
    pub(crate) fn moved(&self, api: &Api, on: &On) -> Option<Note> {
        let Self::Release { package, release, moved, wasm, .. } = self;
        match api::builtins::find(package).filter(|_| wasm.is_none()) {
            Some(builtin) => moved_to_own(api, builtin, release.as_deref(), on),
            None => moved.clone(),
        }
    }

    /// A built-in package, part of Cozy: whatever release is asked, its machine's own runs, and the run says so (`moved`).
    pub(crate) fn builtin(builtin: &'static api::builtins::BuiltinPackage, function: Option<String>, release: Option<String>) -> Self {
        Self::Release {
            package: builtin.package.to_owned(),
            function,
            card: Card::from_builtin(builtin),
            moved: None,
            release,
            from: ReleaseFrom::Installed,
            wasm: None,
        }
    }
}

/// Said of a built-in `asked` at another release than the cozy of the machine it runs `on`, which a machine still to come has none of.
fn moved_to_own(api: &Api, builtin: &api::builtins::BuiltinPackage, asked: Option<&str>, on: &On) -> Option<Note> {
    let asked = asked?.trim_start_matches('v');
    let version = match on {
        On::Machine(name) => api.machines.frame(name).map(|frame| frame.node.version),
        On::Any | On::New(_) => None,
    }
    .or_else(|| on.is_local().then(|| api::release().to_owned()));
    let runs = version.as_deref().map(|version| version.split('+').next().unwrap_or(version));
    if asked == runs.unwrap_or(api::release()) {
        return None;
    }
    let own = runs.map_or("its machine's cozy".to_owned(), |runs| format!("cozy {runs}"));
    let message = format!("{} is part of Cozy, so this uses the one in {own}, not {asked}.", builtin.shown());
    Some(Note { level: NoteLevel::Info, message })
}

/// Loud refusal for retired Python `pyproject.toml`/`uv.lock` local-code execution.
pub(crate) fn retired_python_local_code() -> Error {
    Error::new(
        Kind::Validation,
        "legacy_python_local_code_retired",
        "legacy Python local-code execution (`pyproject.toml`/`uv.lock`) is retired; use published Strassen packages or installed `.wasm` packages instead",
    )
}

/// Validate a tree-relative path strictly (non-empty, portable segments, no leading `/`,
/// no `.` or `..`, no `\`, `:`, or `\0`).
fn is_portable_tree_path(path: &str) -> bool {
    !path.is_empty()
        && path
            .split('/')
            .all(|part| !matches!(part, "" | "." | "..") && !part.contains(['\\', ':', '\0']))
}

/// If `code` names a `.wasm` file uploaded in the content tree (`cozy run ./my-pkg.wasm[/fn]`),
/// parse the uploaded tree manifest from Calcifer's content-addressed file store (`runs::files::held`)
/// and resolve ONLY exact, verified tree members (never joining user-supplied `code.at` onto the host
/// filesystem). Returns `Ok(None)` when `code` is a folder with no built module.
fn resolve_local_wasm(
    code: &LocalCode,
    function: Option<String>,
) -> Result<Option<Resolved>, Error> {
    resolve_local_wasm_with(code, function, |digest| match crate::private_io::current() {
        Some(scope) => crate::runs::files::held_for(&scope.storage.view_root, digest),
        None => crate::runs::files::held(digest),
    })
}

fn resolve_local_wasm_with(
    code: &LocalCode,
    function: Option<String>,
    held: impl Fn(&api::ids::Digest) -> Option<std::path::PathBuf>,
) -> Result<Option<Resolved>, Error> {
    // A folder runs the module `cozy package build` left in it, by its manifest.
    let (at, folder) = match code.at.as_str() {
        at if at.ends_with(".wasm") => (at.to_owned(), false),
        "" => ("module.wasm".to_owned(), true),
        at => (format!("{at}/module.wasm"), true),
    };
    if !is_portable_tree_path(&at) {
        return Err(Error::validation(
            "wasm_path_invalid",
            format!(
                "Invalid .wasm tree path {:?}: must be a portable relative path inside the uploaded tree.",
                at
            ),
        ));
    }
    let tree_path = held(&code.tree).ok_or_else(|| {
        Error::not_found(
            "wasm_tree_not_found",
            format!("Uploaded local code tree {} is not held on this computer.", code.tree),
        )
    })?;
    const MAX_TREE_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
    let tree_bytes =
        crate::packages_store::PackagesStore::read_local_bytes_bounded(&tree_path, MAX_TREE_MANIFEST_BYTES)?;
    let members = api::tree::parse(&tree_bytes).map_err(|e| {
        Error::validation(
            "wasm_tree_invalid",
            format!("Uploaded local code tree {} is invalid: {e}", code.tree),
        )
    })?;
    let (dir_prefix, filename) = match at.rsplit_once('/') {
        Some((dir, file)) => (format!("{dir}/"), file),
        None => (String::new(), at.as_str()),
    };
    let manifest = format!("{dir_prefix}manifest.json");
    if folder && !(members.contains_key(&at) && members.contains_key(&manifest)) {
        return Ok(None);
    }
    let wasm_member = members.get(&at).ok_or_else(|| {
        Error::not_found(
            "wasm_file_not_found",
            format!("Uploaded .wasm file {at:?} was not found in local code tree."),
        )
    })?;
    let wasm_digest: api::ids::Digest = format!("sha256:{}", wasm_member.sha256)
        .parse()
        .map_err(|e: &str| Error::validation("wasm_sha256_invalid", e.to_owned()))?;
    let wasm_path = held(&wasm_digest).ok_or_else(|| {
        Error::not_found(
            "wasm_file_not_found",
            format!(
                "Uploaded .wasm blob {} for {:?} is not held on this computer.",
                wasm_digest, at
            ),
        )
    })?;

    let stem = filename.strip_suffix(".wasm").unwrap_or("plugin");
    let beside = |key: &str| {
        let digest: api::ids::Digest = format!("sha256:{}", members.get(key)?.sha256).parse().ok()?;
        held(&digest)
    };
    // A `manifest.json` beside a module is often something else's: a web app's, or another module's.
    let manifest = beside(&manifest).filter(|path| {
        crate::packages_store::PackagesStore::read_local_interface(path)
            .is_ok_and(|doc| doc["module"]["sha256"].as_str().map(|sha| sha.trim_start_matches("sha256:")) == Some(wasm_member.sha256.as_str()))
    });
    if folder && manifest.is_none() {
        return Err(Error::validation(
            "package_manifest_mismatch",
            "This folder's `manifest.json` wasn't built with its `module.wasm`.",
        )
        .remedy("Run `cozy package build` in it again."));
    }
    let sibling_iface = manifest
        .or_else(|| beside(&format!("{dir_prefix}{stem}.interface.json")))
        .or_else(|| beside(&format!("{dir_prefix}interface.json")));

    let installed = crate::packages_store::InstalledWasm::from_local_wasm_blob(
        &wasm_path,
        stem,
        Some(&wasm_member.sha256),
        sibling_iface.as_deref(),
        function.as_deref(),
    )?;
    let card = installed.card();
    let chosen_fn = chosen(&card.interface, function);
    Ok(Some(Resolved::Release {
        package: installed.package.clone(),
        function: chosen_fn,
        card,
        release: Some("local".to_owned()),
        from: ReleaseFrom::Local,
        moved: None,
        wasm: Some(installed),
    }))
}

/// The local `.wasm` code and function a target names: a client's uploaded `.wasm` content tree
/// (`code`, `text` its function). Non-`.wasm` local paths and legacy Python local code are refused.
fn local(text: &str, code: Option<&LocalCode>, cwd: Option<&Path>) -> Option<Result<(LocalCode, Option<String>), Error>> {
    if let Some(code) = code {
        let function = Some(text.trim()).filter(|text| !text.is_empty()).map(str::to_owned);
        return Some(Ok((code.clone(), function)));
    }
    if api::target::written_as_path(text) {
        return Some(Err(match cwd {
            Some(_) => retired_python_local_code(),
            None => by_path(text),
        }));
    }
    None
}

/// A client's local code named by its path, which Calcifer can't read. API clients upload
/// the tree's files with `PUT /v1/files` and send its `code` reference (see `api::code`).
pub(crate) fn by_path(text: &str) -> Error {
    Error::new(Kind::Usage, "target_by_path", format!("Your local code wasn't uploaded: {}.", text.trim()))
        .remedy("Run it by its folder path, and Cozy uploads it for you.")
        .next("cozy run ./path")
}

/// `text` resolved for a run `on` its machine: uploaded `.wasm` local code, else a published release.
pub(crate) async fn resolve(
    api: &Arc<Api>,
    hub: &str,
    text: &str,
    code: Option<&LocalCode>,
    on: &On,
    given: bool,
) -> Result<Resolved, Error> {
    if let Some(found) = local(text, code, None) {
        let (code, function) = found?;
        return resolve_local_wasm(&code, function)?.ok_or_else(retired_python_local_code);
    }
    // A package named without a function, given nothing, is only listed: its machine isn't started to say what it holds.
    let runs = given || Published::parse(text.trim()).is_ok_and(|named| named.function.is_some());
    published(api, hub, text, Some(on), runs).await
}

/// `text` as a quote or an estimate of a run `on` its machine reads it (cl-1115: a quote never acts):
/// uploaded `.wasm` local code, or a published release as that machine last said. Nothing is installed,
/// started, moved or updated.
pub(crate) async fn foreseen(api: &Arc<Api>, hub: &str, text: &str, code: Option<&LocalCode>, on: &On) -> Result<Resolved, Error> {
    if let Some(found) = local(text, code, None) {
        let (code, function) = found?;
        return resolve_local_wasm(&code, function)?.ok_or_else(retired_python_local_code);
    }
    published(api, hub, text, Some(on), false).await
}

/// `GET /v1/targets`: the package, its release and why for a run `on` its machine, and the function,
/// checked as a run checks it; uploaded `.wasm` local code or a published release, installing and
/// starting nothing.
pub(crate) async fn describe(api: &Arc<Api>, hub: &str, text: &str, code: Option<&LocalCode>, cwd: Option<&Path>, on: &On) -> Result<Target, Error> {
    let scope = match cwd { Some(path) => crate::private_io::of_path(path)?, None => crate::private_io::current() };
    // Boxed: it's large, and every caller's future would hold it, once for each place it asks.
    crate::private_io::context(scope, Box::pin(describe_scoped(api, hub, text, code, cwd, on))).await
}

async fn describe_scoped(api: &Arc<Api>, hub: &str, text: &str, code: Option<&LocalCode>, cwd: Option<&Path>, on: &On) -> Result<Target, Error> {
    if let Some(found) = local(text, code, cwd) {
        let (code, function) = found?;
        let Resolved::Release { package, function, card, from, .. } =
            resolve_local_wasm(&code, function)?.ok_or_else(retired_python_local_code)?;
        let function = match function {
            Some(function) => Some(super::callable(&package, &card.interface, &function)?.name.clone()),
            None => None,
        };
        let (summary, document) = (card.summary().to_owned(), card.interface_document().clone());
        return Ok(answer(package, function, card.release.clone(), from, summary, document, &card.interface));
    }
    let Resolved::Release { package, function, card, from, .. } = published(api, hub, text, Some(on), false).await?;
    let function = match function {
        Some(function) => {
            let callable = super::callable(&package, &card.interface, &function)?;
            if card.interface.runs_recipes(callable) {
                return Err(super::recipes(&package, &card.interface));
            }
            Some(callable.name.clone())
        }
        None => None,
    };
    let (summary, document) = (card.summary().to_owned(), card.interface_document().clone());
    Ok(answer(package, function, card.release.clone(), from, summary, document, &card.interface))
}

/// What `GET /v1/targets` says of a package's `function`, or of the package: what a person runs of it, and a function's contract.
fn answer(
    package: String,
    function: Option<String>,
    release: String,
    release_from: ReleaseFrom,
    summary: String,
    document: serde_json::Value,
    interface: &Interface,
) -> Target {
    let public = interface.public();
    let described = |name: &str| interface.callables.iter().find(|c| c.name == name).map_or("", |c| c.description.as_str());
    let functions = public.iter().map(|name| TargetFunction { function: (*name).to_owned(), description: described(name).to_owned() }).collect();
    let published = !release_from.local();
    let callable = function.as_deref().and_then(|name| interface.callables.iter().find(|c| c.name == name));
    let contract = callable.map(|callable| {
        let display_target = PackageTarget::from_package_and_function(&package, &callable.name)
            .map(|target| target.to_string())
            .unwrap_or_else(|_| format!("{package}/{}", callable.name));
        let text = api::contract::contract(&display_target, interface, callable);
        let said = match release_from {
            ReleaseFrom::Local => None,
            ReleaseFrom::Source => Some(format!("from source: {release}")),
            _ => Some(format!("release: {release} ({release_from})")),
        };
        let text = match said {
            Some(said) => text.replacen('\n', &format!("\n  {said}\n"), 1),
            None => text,
        };
        api::names::shown(&text)
    });
    let request = callable.map(|callable| {
        let mut request = api::interface::request(&document, &callable.name);
        if published {
            request["release"] = release.clone().into();
            request["release_from"] = release_from.to_string().into();
        }
        request
    });
    let rewrites = callable.is_some_and(|callable| crate::enhance::rewrites(&package, interface, callable));
    let next = match function {
        Some(_) => vec![],
        None => public
            .iter()
            .take(2)
            .map(|name| {
                let display_target = PackageTarget::from_package_and_function(&package, name)
                    .map(|target| target.to_string())
                    .unwrap_or_else(|_| format!("{package}/{name}"));
                format!("cozy run {display_target} --describe")
            })
            .collect(),
    };
    Target { package, function, release, release_from, summary, interface: document, functions, contract, request, rewrites, next }
}

/// The function local code's run calls: the one named, else its only public one.
fn chosen(interface: &Interface, function: Option<String>) -> Option<String> {
    function.or_else(|| only_function(interface).map(str::to_owned))
}

/// A package's one public function, when it has just one.
pub(crate) fn only_function(interface: &Interface) -> Option<&str> {
    let mut public = interface.public().into_iter();
    public.next().filter(|_| public.next().is_none())
}

/// A published target for a run `on` its machine (none: what this computer knows, for a read that
/// runs nothing): for `x/y`, root package x's function y when the Hub holds root package x, else
/// account x's package y (one read when it is the root's; an older Hub answers the root's absent). If
/// x is a package of Cozy's own, only that one. A
/// machine holding account x's package y and not root package x asks the Hub nothing.
pub(crate) async fn published(api: &Arc<Api>, hub: &str, text: &str, on: Option<&On>, wake: bool) -> Result<Resolved, Error> {
    let Published { package, function, release, owned } = Published::parse(text.trim())?;
    if function.as_deref() != Some(api::interface::RECIPES)
        && let Some(refused) = super::removed_model(display_package(text.trim()))
    {
        return Err(refused);
    }
    if let Some(refused) = [Some(&package), owned.as_ref()].into_iter().flatten().find_map(|named| api.packages.refused(named)) {
        return Err(refused);
    }
    // Prefer locally installed `.wasm` packages under `~/.cozy/packages/<sha256>/` (works 100% offline).
    let local_wasm = api
        .packages
        .resolve_installed(&package)
        .map(|w| (w, function.clone()))
        .or_else(|| {
            owned
                .as_deref()
                .and_then(|o| api.packages.resolve_installed(o))
                .map(|w| (w, None))
        });
    if let Some((installed, fn_name)) = local_wasm {
        if release.as_deref().is_none_or(|r| r == installed.version) {
            let card = installed.card();
            return Ok(Resolved::Release {
                package: installed.package.clone(),
                function: fn_name,
                card,
                release,
                from: ReleaseFrom::Installed,
                moved: None,
                wasm: Some(installed),
            });
        }
        // Of a person's own there's no other version anywhere.
        if let (Some(asked), Some(has)) = (&release, api.packages.own_version(&installed.package)) {
            let own = &installed.package;
            return Err(Error::not_found("release_not_found", format!("{own} is here in version {has}, which you installed from a file, not in {asked}."))
                .remedy(format!("Use {own}@{has}, or install that version's file.")));
        }
    }
    if let Some(builtin) = api::builtins::find(&package) {
        return Ok(Resolved::builtin(builtin, function, release));
    }
    let held = match on {
        Some(on) => Some(crate::stages::stage("machine", Held::read(api, hub, on, wake)).await),
        None => None,
    };
    let holds = |package: &str| held.as_ref().is_some_and(|held| !held.releases(package).is_empty());
    if let Some(owned) = owned.as_ref().filter(|owned| release.is_none() && holds(owned) && !holds(&package)) {
        let Found { card, from, moved } = release_of(api, hub, owned, None, held.as_ref()).await?;
        return Ok(Resolved::Release { package: owned.clone(), function: None, card, release, from, moved, wasm: None });
    }
    let root = crate::stages::stage("release card", release_of(api, hub, &package, release.as_deref(), held.as_ref())).await;
    let (package, function, Found { card, from, moved }) = match (root, owned) {
        (Ok(found), _) => (package, function, found),
        (Err(e), Some(owned)) if matches!(e.kind, Kind::NotFound | Kind::Usage) => {
            match release_of(api, hub, &owned, release.as_deref(), held.as_ref()).await {
                Ok(found) => (owned, None, found),
                Err(e) if e.kind == Kind::NotFound => {
                    let first = display_package(&package);
                    return Err(Error::new(Kind::NotFound, "package_not_found", format!("The Hub has no package {first} or {owned}."))
                        .next(format!("cozy package ls {first}")));
                }
                Err(e) => return Err(e),
            }
        }
        (Err(e), _) => return Err(e),
    };
    // What a machine runs, this computer holds for any other (cl-1127).
    if on.is_some() {
        crate::hub::held::keep_behind(api, hub, &package, &card.release);
    }
    Ok(Resolved::Release { package, function, card, release, from, moved, wasm: None })
}

/// What the machine a run goes to holds and runs.
struct Held {
    machine: String,
    environments: Vec<api::machine::Environment>,
    hub: String,
    /// It's asked for an install, which takes the newest.
    installs: bool,
}

impl Held {
    /// The machine `on` names, or the rental `any` would take now, as it answers now (`wake`: `local` starts for it);
    /// nothing for a machine still to come.
    async fn read(api: &Arc<Api>, hub: &str, on: &On, wake: bool) -> Self {
        let (machine, environments) = crate::stages::stage("machine status", api.machines.holds(on, wake)).await.unwrap_or_default();
        let environments = match crate::private_io::current().filter(|_| machine == "local") {
            Some(scope) => api.machines.project_holds(scope).await,
            None => environments,
        };
        Self { machine, environments, hub: canonical(hub), installs: false }
    }

    /// The releases of `package` from this run's Hub.
    fn releases(&self, package: &str) -> Vec<&str> {
        let here = |env: &&api::machine::Environment| env.package == package && !env.release.is_empty() && (env.hub.is_empty() || canonical(&env.hub) == self.hub);
        self.environments.iter().filter(here).map(|env| env.release.as_str()).collect()
    }
}

/// The release a run binds against and runs, why, and a line when it moved.
struct Found {
    card: Card,
    from: ReleaseFrom,
    moved: Option<Note>,
}

/// Which release a run binds against and runs, once, before binding: the one asked, else the Hub's
/// newest (`unversioned`), which it installs if it holds an older one. With no machine (`held`), as
/// this computer last read it.
async fn release_of(api: &Arc<Api>, hub: &str, package: &str, release: Option<&str>, held: Option<&Held>) -> Result<Found, Error> {
    let (asked, from, moved) = match (release, held) {
        (Some(release), _) => {
            return Ok(Found { card: card_of(api, hub, package, release).await?, from: ReleaseFrom::Asked, moved: None });
        }
        (None, Some(held)) => match unversioned(api, hub, package, held).await? {
            Ok(installed) => {
                return Ok(Found { card: card_of(api, hub, package, &installed).await?, from: ReleaseFrom::Installed, moved: None });
            }
            Err(Unversioned { candidates, said }) => (candidates, ReleaseFrom::Latest, said),
        },
        (None, None) => {
            let read = api.releases.kept(api, hub, package).await?;
            let newest = read.newest(package)?;
            let candidates: Vec<String> = api::release::candidates(read.open()).into_iter().map(str::to_owned).collect();
            // It's only read: with none that fits, the newest says what it needs.
            let card = match fitting(api, hub, package, &candidates, &[]).await {
                Ok((card, _)) => card,
                Err(_) => card_of(api, hub, package, &newest).await?,
            };
            return Ok(Found { card, from: ReleaseFrom::Latest, moved: None });
        }
    };
    let held = held.expect("a machine's run");
    let (card, why) = fitting(api, hub, package, &asked, &held.releases(package)).await?;
    let moved = match why {
        Some(why) => Some(Note { level: NoteLevel::Info, message: format!("Using {} {}: {why}.", display_package(package), card.release) }),
        None => moved,
    };
    let from = if from == ReleaseFrom::Latest && held.releases(package).contains(&card.release.as_str()) {
        ReleaseFrom::Installed
    } else {
        from
    };
    Ok(Found { card, from, moved })
}

/// The first of `candidates`, newest first, that this cozy meets or that is in `held` already, which runs whatever it asks for; and why not a
/// newer one. One whose card this cozy can't read is none of them. Err: none, and what the newest needs.
pub(crate) async fn fitting(api: &Arc<Api>, hub: &str, package: &str, candidates: &[String], held: &[&str]) -> Result<(Card, Option<String>), Error> {
    let (mut newest, mut unread) = (None::<Card>, None);
    for release in candidates {
        let card = match card_of(api, hub, package, release).await {
            Err(e) if e.code == "hub.package_interface_invalid" => {
                unread.get_or_insert(e);
                continue;
            }
            card => card?,
        };
        if !held.contains(&release.as_str()) && api::interface::lacked_cozy(card.interface_document()).is_some() {
            newest.get_or_insert(card);
            continue;
        }
        let why = newest.and_then(|newest| {
            let cozy = api::interface::lacked_cozy(newest.interface_document())?;
            Some(format!("{} needs {cozy}, and this is Cozy {}", newest.release, api::release()))
        });
        return Ok((card, why));
    }
    let newest = newest.ok_or_else(|| unread.unwrap_or_else(|| Error::new(Kind::NotFound, "release_absent", format!("{} has no published release.", display_package(package)))))?;
    crate::packages_store::fits_this_cozy(package, &newest.release, newest.interface_document())?;
    Ok((newest, None))
}

/// What an install of `package` `on` its machine takes, as a run's release is chosen (`release_of`).
pub(crate) async fn installed_release(api: &Arc<Api>, hub: &str, package: &str, release: Option<&str>, on: &On) -> Result<(String, Option<Note>), Error> {
    if let Some(builtin) = api::builtins::find(package) {
        return Ok((api::release().to_owned(), moved_to_own(api, builtin, release, on)));
    }
    let held = Held { installs: true, ..Held::read(api, hub, on, true).await };
    let Found { card, moved, .. } = release_of(api, hub, package, release, Some(&held)).await?;
    crate::packages_store::fits_this_cozy(package, &card.release, card.interface_document())?;
    Ok((card.release, moved))
}

/// The card of `release`: `v0.2.0` for the release named `0.2.0` too.
async fn card_of(api: &Arc<Api>, hub: &str, package: &str, release: &str) -> Result<Card, Error> {
    let hubs = &api.machines.hubs;
    let root = hubs.home().root();
    let client = || hubs.reader(hub);
    match (cards::card(client, root, hub, package, release).await, release.strip_prefix('v')) {
        (Err(e), Some(bare)) if e.kind == Kind::NotFound => cards::card(client, root, hub, package, bare).await,
        (card, _) => card,
    }
}

/// An unversioned run's releases to choose from, newest first, and the line it says when it moves off what its machine holds.
struct Unversioned {
    candidates: Vec<String>,
    said: Option<Note>,
}

/// An unversioned run's releases on the machine that holds `held`: the Hub's finals, or with none its prereleases, never a
/// yanked one (`api::release::candidates`, cl-1109), read at most a minute ago unless the Hub is slow or away (`Releases::fresh`), for
/// `choose` to pick from; installed there if it holds another, and the run says so ("minimax-h3 0.12.0, newer than the 0.11.1 on rabou"). Unversioned means newest, so a fix
/// reaches machines that already hold a release (se-128, cl-952). On this computer what's installed runs, and nobody is asked for a newer one: an install takes that (cr-798). With the Hub unanswering, what the machine holds runs (`Ok`), else the
/// newest this computer holds (`hub::held`).
async fn unversioned(api: &Arc<Api>, hub: &str, package: &str, held: &Held) -> Result<Result<String, Unversioned>, Error> {
    let holds = held.releases(package);
    if let Some(top) = api::release::newest(holds.iter().copied()).filter(|_| held.machine == "local" && !held.installs) {
        return Ok(Ok(top.to_owned()));
    }
    let read = match api.releases.fresh(api, hub, package).await {
        Ok(read) => read,
        Err(why) => {
            if let Some(top) = api::release::newest(holds.iter().copied()) {
                return Ok(Ok(top.to_owned()));
            }
            // The newest this computer holds, to install there from here (cl-1127).
            let here = crate::hub::held::releases(api, hub, package);
            return match api::release::newest(here.iter().map(String::as_str)) {
                Some(top) if why.transient() => Ok(Err(Unversioned { candidates: vec![top.to_owned()], said: None })),
                _ => Err(why),
            };
        }
    };
    read.newest(package)?;
    let candidates: Vec<String> = api::release::candidates(read.open()).into_iter().map(str::to_owned).collect();
    let newest = candidates.first().cloned().unwrap_or_default();
    let shown = display_package(package);
    let machine = &held.machine;
    // What it holds that the Hub still has: an older one is said; a yanked one is said as moved off.
    let had = api::release::newest(holds.iter().copied().filter(|release| read.released.contains(*release) && *release != newest));
    let said = had.filter(|_| !holds.contains(&newest.as_str())).map(|had| {
        let message = match (read.yanked.contains(had), api::release::prerelease(had) && !api::release::prerelease(&newest)) {
            (true, _) => format!("{shown}@{had} on {machine} was yanked, so this run moves it to {newest}, the newest release."),
            (false, true) => format!("Using {shown} {newest}, the newest release: the {had} on {machine} is a prerelease, which runs only when named."),
            (false, false) => format!("Using {shown} {newest}, newer than the {had} on {machine}."),
        };
        Note { level: NoteLevel::Info, message }
    });
    Ok(Err(Unversioned { candidates, said }))
}

/// A Hub's one spelling.
fn canonical(hub: &str) -> String {
    Origin::parse(hub).map_or_else(|_| hub.to_owned(), String::from)
}

/// What this computer last read of each package's releases at its Hub, in memory. A run holding a
/// release asks only whether it was yanked: read at most every [`RECENT`] and only for a package in
/// use, behind the run, so a run makes no Hub read for it, a computer at rest makes none at all, and
/// a yank made elsewhere reaches the next run after that read.
#[derive(Default)]
pub(crate) struct Releases {
    entries: Mutex<HashMap<(String, String), Kept>>,
}

/// A package's releases as last read.
#[derive(Clone)]
struct Kept {
    read: Arc<cards::Releases>,
    /// When its Hub was last asked, whatever came of it.
    at: Instant,
    /// Closed once that read is over.
    going: watch::Receiver<()>,
}

/// A read this old is read again, behind the run that found it.
const RECENT: Duration = Duration::from_secs(600);
/// How old a read an unversioned run takes without asking again.
const FRESH: Duration = Duration::from_secs(60);
/// How long a run waits for a newer read than the one kept. A cold read has no such limit (cl-1375).
const CACHED_REFRESH_PREFERENCE: Duration = Duration::from_secs(1);

/// `package`'s releases at its Hub.
async fn asked(api: &Api, hub: &str, package: &str) -> Result<Arc<cards::Releases>, Error> {
    let reader = api.machines.hubs.reader(hub)?;
    // A Hub that takes the request and never answers is the client's to end (`hub_slow`, after 30 s of nothing).
    Ok(Arc::new(cards::releases(&reader, package).await.inspect_err(|_| tracing::warn!("a package's releases at {hub} are unread"))?))
}

impl Releases {
    /// `package`'s releases at its Hub now, and kept.
    pub(crate) async fn now(&self, api: &Api, hub: &str, package: &str) -> Result<Arc<cards::Releases>, Error> {
        let read = asked(api, hub, package).await?;
        let kept = Kept { read: read.clone(), at: Instant::now(), going: watch::channel(()).1 };
        self.entries.lock().expect("releases lock").insert((canonical(hub), package.to_owned()), kept);
        Ok(read)
    }

    /// What's kept, its Hub asked again behind the caller if that was `age` ago and no read is under way. None if never read.
    fn held(&self, api: &Arc<Api>, hub: &str, package: &str, age: Duration) -> Option<Kept> {
        let key = (canonical(hub), package.to_owned());
        let mut entries = self.entries.lock().expect("releases lock");
        let kept = entries.get_mut(&key)?;
        if kept.at.elapsed() >= age && kept.going.has_changed().is_err() {
            let (done, going) = watch::channel(());
            (kept.at, kept.going) = (Instant::now(), going.clone());
            let (api, hub) = (api.clone(), hub.to_owned());
            tokio::spawn(async move {
                let read = asked(&api, &hub, &key.1).await;
                // One forgotten meanwhile isn't put back.
                if let Some(kept) = api.releases.entries.lock().expect("releases lock").get_mut(&key).filter(|kept| kept.going.same_channel(&going)) {
                    kept.at = Instant::now();
                    if let Ok(read) = read {
                        kept.read = read;
                    }
                }
                drop(done);
            });
        }
        Some(kept.clone())
    }

    /// As last read, then read again behind the caller if that was long ago; never read, read now.
    async fn kept(&self, api: &Arc<Api>, hub: &str, package: &str) -> Result<Arc<cards::Releases>, Error> {
        match self.held(api, hub, package, RECENT) {
            Some(kept) => Ok(kept.read),
            // Cl-1375: when no cached releases exist, wait for the Hub's answer (bounded by the Hub
            // client's 30 s per-read silence bound) instead of refusing `hub_slow` at 5 s.
            None => self.now(api, hub, package).await,
        }
    }

    /// As asked for at most [`FRESH`] ago; else asked for again. Every run waits for a read under way until [`CACHED_REFRESH_PREFERENCE`]
    /// after it began, then takes what's kept, and the answer is there for the next. Never read, the Hub's answer is waited for (cl-1375).
    async fn fresh(&self, api: &Arc<Api>, hub: &str, package: &str) -> Result<Arc<cards::Releases>, Error> {
        if let Some(mut kept) = self.held(api, hub, package, FRESH) {
            let left = CACHED_REFRESH_PREFERENCE.saturating_sub(kept.at.elapsed());
            if tokio::time::timeout(left, kept.going.changed()).await.is_err() {
                return Ok(kept.read);
            }
        }
        // What came of it, if it's still wanted.
        let read = self.entries.lock().expect("releases lock").get(&(canonical(hub), package.to_owned())).map(|kept| kept.read.clone());
        match read {
            Some(read) => Ok(read),
            None => self.now(api, hub, package).await,
        }
    }

    /// Yanked, un-yanked, published or deleted here: the next run reads it, not one read later.
    pub(crate) fn forget(&self, hub: &str, package: &str) {
        // As runs and the Hub spell it: a manifest may have it in capitals.
        let key = (canonical(hub), package.to_ascii_lowercase());
        self.entries.lock().expect("releases lock").remove(&key);
    }
}

#[cfg(test)]
mod wasm_target_tests {
    use super::*;
    use std::collections::BTreeMap;
    use api::ids::Digest;
    use api::tree::Member;

    #[test]
    fn resolve_local_wasm_rejects_traversal_and_resolves_verified_tree_blobs() {
        let dir = tempfile::tempdir().unwrap();
        let wasm_bytes = b"\0asm\x01\x00\x00\x00\x01\x04\x01\x60\x00\x00".to_vec();
        let wasm_digest = Digest::of(&wasm_bytes);
        let wasm_sha = wasm_digest.to_string().trim_start_matches("sha256:").to_owned();
        let wasm_blob_path = dir.path().join("blob-wasm");
        std::fs::write(&wasm_blob_path, &wasm_bytes).unwrap();

        let mut members = BTreeMap::new();
        members.insert(
            "my-pkg.wasm".to_owned(),
            Member {
                length: wasm_bytes.len() as u64,
                sha256: wasm_sha.clone(),
                executable: false,
            },
        );
        let tree_doc = api::tree::document(&members);
        let tree_digest = Digest::of(&tree_doc);
        let tree_blob_path = dir.path().join("blob-tree");
        std::fs::write(&tree_blob_path, &tree_doc).unwrap();

        let lookup = |d: &Digest| -> Option<std::path::PathBuf> {
            if *d == tree_digest {
                Some(tree_blob_path.clone())
            } else if *d == wasm_digest {
                Some(wasm_blob_path.clone())
            } else {
                None
            }
        };

        // Path traversal, absolute paths, backslash, and NUL must all be rejected.
        for evil in [
            "../escape.wasm",
            "/etc/passwd.wasm",
            "sub/../../escape.wasm",
            "sub\\escape.wasm",
            "evil\0.wasm",
            "C:/evil.wasm",
        ] {
            let err = resolve_local_wasm_with(
                &LocalCode { tree: tree_digest, at: evil.to_owned() },
                None,
                lookup,
            )
            .err()
            .unwrap_or_else(|| panic!("expected traversal rejection for {evil:?}"));
            assert_eq!(err.code, "wasm_path_invalid", "bad code for {evil:?}");
        }

        // Unlisted member in valid tree is rejected with wasm_file_not_found.
        let err = resolve_local_wasm_with(
            &LocalCode { tree: tree_digest, at: "missing.wasm".to_owned() },
            None,
            lookup,
        )
        .err()
        .expect("missing member must fail");
        assert_eq!(err.code, "wasm_file_not_found");

        // Exact member inside the uploaded tree resolves cleanly from verified blobs.
        let resolved = resolve_local_wasm_with(
            &LocalCode { tree: tree_digest, at: "my-pkg.wasm".to_owned() },
            Some("invert".to_owned()),
            lookup,
        )
        .unwrap()
        .expect("valid tree member resolves");
        match resolved {
            Resolved::Release { package, function, from, wasm: Some(w), .. } => {
                assert_eq!(package, "local/my-pkg");
                assert_eq!(function.as_deref(), Some("invert"));
                assert_eq!(from, ReleaseFrom::Local);
                assert_eq!(w.sha256, wasm_sha);
                assert_eq!(w.wasm_path, wasm_blob_path);
            }
            _ => panic!("expected Resolved::Release with wasm"),
        }
    }

    /// cl-1585: a project's own package and what it says of itself are with the project's files, not with what's held for anyone.
    #[tokio::test]
    async fn a_projects_own_package_is_held_in_the_project() {
        let dir = tempfile::tempdir().unwrap();
        let scope = crate::private_io::descriptor_for_mounted(dir.path(), "own-package", 1).unwrap();
        let root = scope.storage.view_root.clone();
        let keep = |bytes: &[u8]| crate::runs::files::hold_for("own-package", &root, bytes).unwrap();
        let module = b"\0asm\x01\x00\x00\x00\x01\x04\x01\x60\x00\x00";
        let sha256 = keep(module).to_string().trim_start_matches("sha256:").to_owned();
        let member = Member { length: module.len() as u64, sha256, executable: false };
        let tree = keep(&api::tree::document(&BTreeMap::from([("own.wasm".to_owned(), member)])));
        // A name of its own each time: what a run before this one left with all others isn't taken for this one's.
        let function = format!("f{}", dir.path().file_name().unwrap().to_string_lossy().trim_start_matches(".tmp").to_lowercase());
        let sent = crate::private_io::context(Some(scope), async {
            match resolve_local_wasm(&LocalCode { tree, at: "own.wasm".into() }, Some(function)).unwrap() {
                Some(Resolved::Release { wasm: Some(own), .. }) => own.stage_card().unwrap().1,
                _ => panic!("the project's own package"),
            }
        })
        .await;
        assert_eq!(sent.len(), 2);
        for file in sent {
            assert!(file.path.starts_with(&root) && crate::runs::files::held(&file.digest).is_none(), "{}", file.path.display());
        }
        crate::runs::files::release_private(&root).unwrap();
    }

    /// `at` resolved in an uploaded tree of `files`, called for `invert`.
    fn resolved_in(files: &[(&str, &[u8])], at: &str) -> Result<Option<Resolved>, Error> {
        let dir = tempfile::tempdir().unwrap();
        let keep = |bytes: &[u8]| {
            let digest = Digest::of(bytes);
            std::fs::write(dir.path().join(digest.to_string().replace(':', "-")), bytes).unwrap();
            digest
        };
        let members: BTreeMap<_, _> = files.iter().map(|(name, bytes)| {
            let sha256 = keep(bytes).to_string().trim_start_matches("sha256:").to_owned();
            ((*name).to_owned(), Member { length: bytes.len() as u64, sha256, executable: false })
        }).collect();
        let tree = keep(&api::tree::document(&members));
        resolve_local_wasm_with(&LocalCode { tree, at: at.to_owned() }, Some("invert".to_owned()), |digest| {
            Some(dir.path().join(digest.to_string().replace(':', "-"))).filter(|path| path.exists())
        })
    }

    const MODULE: &[u8] = b"\0asm\x01\x00\x00\x00\x01\x04\x01\x60\x00\x00";

    /// A manifest of a module that isn't `MODULE`, with one function, `blur`.
    fn manifest_of_another() -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "format": "cozy.package/1", "package": "alice/blur", "release": "0.1.0",
            "module": { "sha256": "a".repeat(64), "length": 8, "world": "cozy:package@0.3.0" },
            "functions": [{ "name": "blur", "request": { "fields": [] }, "result": { "fields": [] } }],
        })).unwrap()
    }

    #[test]
    fn a_bare_module_ignores_a_manifest_that_is_not_its_own() {
        for manifest in [br#"{"name":"My web app","start_url":"/"}"#.to_vec(), manifest_of_another()] {
            let found = resolved_in(&[("app/x.wasm", MODULE), ("app/manifest.json", &manifest)], "app/x.wasm").unwrap().unwrap();
            let Resolved::Release { card, .. } = found;
            assert_eq!(card.interface.callables.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["invert"]);
        }
    }

    #[test]
    fn a_folder_is_refused_when_its_module_changed_since_its_manifest() {
        let err = resolved_in(&[("pkg/module.wasm", MODULE), ("pkg/manifest.json", &manifest_of_another())], "pkg").err().unwrap();
        assert_eq!(err.code, "package_manifest_mismatch");
    }

    #[test]
    fn answer_formats_canonical_first_party_and_third_party_targets() {
        let qwen4 = api::builtins::find("qwen4").expect("qwen4 builtin");
        let document = qwen4.interface_value();
        let interface = Interface::parse(&document).expect("qwen4 interface parses");

        // First-party package silently drops `_/` in `next` hints and `contract`.
        let pkg_only = answer(
            "_/qwen4".to_owned(),
            None,
            "0.1.0".to_owned(),
            ReleaseFrom::Installed,
            "Qwen4".to_owned(),
            document.clone(),
            &interface,
        );
        assert!(
            pkg_only.next.iter().all(|hint| !hint.contains("_/")),
            "first-party next hints must drop `_/` prefix: {:?}",
            pkg_only.next
        );
        assert!(
            pkg_only.next.iter().any(|hint| hint == "cozy run qwen4/ask --describe"),
            "expected canonical first-party hint, got {:?}",
            pkg_only.next
        );

        let fn_target = answer(
            "_/qwen4".to_owned(),
            Some("ask".to_owned()),
            "0.1.0".to_owned(),
            ReleaseFrom::Installed,
            "Qwen4".to_owned(),
            document.clone(),
            &interface,
        );
        assert!(
            fn_target
                .contract
                .as_deref()
                .is_some_and(|c| c.starts_with("qwen4/ask")),
            "first-party contract header must use canonical silent org: {:?}",
            fn_target.contract
        );

        // Third-party package preserves full `org/package/function` in `next` and `contract`.
        let third_party = answer(
            "alice/anime-detailer".to_owned(),
            None,
            "1.0.0".to_owned(),
            ReleaseFrom::Latest,
            "Anime detailer".to_owned(),
            document.clone(),
            &interface,
        );
        assert!(
            third_party
                .next
                .iter()
                .any(|hint| hint == "cozy run alice/anime-detailer/ask --describe"),
            "expected full org/package/function hint, got {:?}",
            third_party.next
        );

        let third_party_fn = answer(
            "alice/anime-detailer".to_owned(),
            Some("ask".to_owned()),
            "1.0.0".to_owned(),
            ReleaseFrom::Latest,
            "Anime detailer".to_owned(),
            document,
            &interface,
        );
        assert!(
            third_party_fn
                .contract
                .as_deref()
                .is_some_and(|c| c.starts_with("alice/anime-detailer/ask")),
            "third-party contract header must keep org/package/function: {:?}",
            third_party_fn.contract
        );
    }
}

#[cfg(test)]
mod releases_tests {
    use super::*;

    /// A release for a newer cozy never takes the place of one that runs (cl-978).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_newest_release_that_this_cozy_meets_is_taken() {
        let package = || async { Json(serde_json::json!({"package": {"org": "acme", "name": "tool"}, "releases": [{"release": "1.2.0"}, {"release": "1.1.0"}, {"release": "1.0.0"}]})) };
        let release = |Path((_, name, release)): Path<(String, String, String)>| async move {
            let cozy = if release == "1.0.0" && name == "tool" { ">=0.1.0" } else { ">=99.0.0" };
            Json(crate::hub::held::answered(serde_json::json!({
                "release": {"release": release}, "summary": "A tool", "benchmark_rows": [],
                "manifest": {"format": "cozy.package/1", "package": format!("acme/{name}"), "release": release, "cozy": cozy, "functions": [{
                    "name": "run", "request": {"fields": []}, "result": {"fields": [{"name": "image", "type": {"asset": "image"}}]}
                }]},
            })))
        };
        let routes = Router::new().route("/v1/packages/{org}/{name}", get(package)).route("/v1/packages/{org}/{name}/releases/{release}", get(release));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let machines = crate::machines::Machines::start_with_resume(calcifer.clone(), home, dir.path(), &api::config::Config::default(), false);
        let api = crate::api::Api::new(calcifer, machines, "newer-release-test");
        let holds = |release: &str| Held {
            machine: "away".into(), hub: canonical(&hub), installs: false,
            environments: vec![api::machine::Environment { package: "acme/tool".into(), release: release.into(), hub: hub.clone(), ..Default::default() }],
        };
        let taken = async |name: &str, held: &str| release_of(&api, &hub, name, None, Some(&holds(held))).await.map(|found| (found.card.release, found.moved.map(|note| note.message)));

        let said = format!("Using acme/tool 1.0.0: 1.2.0 needs Cozy 99.0.0 or newer, and this is Cozy {}.", api::release());
        for held in ["", "1.0.0"] { assert_eq!(taken("acme/tool", held).await.unwrap(), ("1.0.0".into(), Some(said.clone())), "held: {held}"); }
        // One that's here already runs, whatever it asks for.
        assert_eq!(taken("acme/tool", "1.2.0").await.unwrap(), ("1.2.0".into(), None));
        assert_eq!(taken("acme/tool", "1.1.0").await.unwrap().0, "1.1.0");
        // None that fits.
        let refused = taken("acme/other", "").await.unwrap_err();
        assert!(refused.code == "cozy_version_incompatible" && refused.message.contains("acme/other 1.2.0 needs Cozy 99.0.0 or newer"), "{refused:?}");
        assert_eq!(release_of(&api, &hub, "acme/tool", None, None).await.unwrap().card.release, "1.0.0");
        assert_eq!(release_of(&api, &hub, "acme/other", None, None).await.unwrap().card.release, "1.2.0");
        api.machines.close();
        api.calcifer.close();
    }
    use axum::{Json, Router, extract::Path, routing::get};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    /// With a Hub that always takes 1.5 s, the first run of a package waits for it, a later one at most a second and those after it not at
    /// all; each answer still arrives. With a fast one, runs side by side all get its answer. A release asked for by its version is the
    /// Hub's, whatever the kept list says.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_slow_hub_holds_up_one_run() {
        let (reads, takes) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicU64::new(1500)));
        let (counted, taken) = (reads.clone(), takes.clone());
        let package = move || async move {
            let release = format!("{}.0.0", counted.fetch_add(1, Ordering::Relaxed) + 1);
            tokio::time::sleep(Duration::from_millis(taken.load(Ordering::Relaxed))).await;
            Json(serde_json::json!({"package": {"org": "acme", "name": "tool"}, "releases": [{"release": release}]}))
        };
        let release = |Path((_, _, release)): Path<(String, String, String)>| async move {
            Json(crate::hub::held::answered(serde_json::json!({
                "release": {"release": release, "created_at": "2026-12-24T00:00:00Z"},
                "summary": "A tool",
                "manifest": {"format": "cozy.package/1", "package": "acme/tool", "release": release, "functions": [{
                    "name": "run",
                    "request": {"fields": [{"name": "prompt", "type": "str"}]},
                    "result": {"fields": [{"name": "image", "type": {"asset": "image"}}]}
                }]},
                "benchmark_rows": []
            })))
        };
        let routes = Router::new().route("/v1/packages/{org}/{name}", get(package)).route("/v1/packages/{org}/{name}/releases/{release}", get(release));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let machines = crate::machines::Machines::start_with_resume(calcifer.clone(), home, dir.path(), &api::config::Config::default(), false);
        let api = crate::api::Api::new(calcifer, machines, "slow-hub-test");
        let newest = async || {
            let asked = Instant::now();
            let read = api.releases.fresh(&api, &hub, "acme/tool").await.unwrap();
            (read.newest.clone().unwrap(), asked.elapsed())
        };

        let (first, waited) = newest().await;
        assert!(first == "1.0.0" && waited >= Duration::from_millis(1500), "{first} after {waited:?}");
        let aged = |by| api.releases.entries.lock().unwrap().values_mut().for_each(|kept| kept.at -= by);
        for (kept, next) in [("1.0.0", "2.0.0"), ("2.0.0", "3.0.0")] {
            aged(FRESH);
            let asked = [newest().await, newest().await, newest().await];
            println!("{asked:?}");
            assert!(asked.iter().all(|(release, _)| release == kept), "{asked:?}");
            assert!(asked[0].1 < Duration::from_millis(1300) && asked[1].1 + asked[2].1 < Duration::from_millis(200), "{asked:?}");
            tokio::time::sleep(Duration::from_millis(1000)).await;
            assert_eq!(newest().await.0, next);
        }

        takes.store(100, Ordering::Relaxed);
        aged(FRESH);
        let ((one, _), (other, _)) = tokio::join!(newest(), newest());
        assert_eq!((one.as_str(), other.as_str()), ("4.0.0", "4.0.0"));
        // Also when a read that waits for nothing began it.
        aged(RECENT);
        assert_eq!(api.releases.kept(&api, &hub, "acme/tool").await.unwrap().newest.as_deref(), Some("4.0.0"));
        assert_eq!(newest().await.0, "5.0.0");
        // What was forgotten while it was read isn't put back.
        aged(RECENT);
        api.releases.kept(&api, &hub, "acme/tool").await.unwrap();
        api.releases.forget(&hub, "Acme/Tool");
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(api.releases.entries.lock().unwrap().is_empty());
        assert_eq!(release_of(&api, &hub, "acme/tool", Some("9.9.9"), None).await.unwrap().card.release, "9.9.9");
        assert_eq!(reads.load(Ordering::Relaxed), 6);
    }
}
