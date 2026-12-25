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
        /// cozy updates itself first, to a release whose line runs it (cl-978): started by whatever sends the run.
        cozy: Option<crate::cozy::Wanted>,
        /// Locally installed (`~/.cozy/packages/<sha256>/`) or direct-file `.wasm` package metadata,
        /// when resolved locally rather than from Hub wheels.
        wasm: Option<crate::packages_store::InstalledWasm>,
        /// Set strictly when resolved via built-in Strassen fallback because the Hub has no
        /// package for it yet (e.g. `_/ideogram-4-6`). Drives local install-card staging without
        /// heuristics and suppresses `keep_behind` Hub cache writes.
        builtin_card: Option<&'static api::builtins::BuiltinPackage>,
    },
}

impl Resolved {
    /// It as placement and a quote read it: this release, not asked for again.
    pub(crate) fn package(&self) -> crate::project::Package {
        let Self::Release { package, function, card, release, wasm, builtin_card, .. } = self;
        crate::project::Package::of_card(package.clone(), function.clone(), card, release.as_deref(), wasm.is_some(), *builtin_card)
    }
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
        cozy: None,
        wasm: Some(installed),
        builtin_card: None,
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
    Target { package, function, release, release_from, summary, interface: document, functions, contract, request, next }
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
/// account x's package y (one read when it is the root's; an older Hub answers the root's absent). A
/// machine holding account x's package y and not root package x asks the Hub nothing.
pub(crate) async fn published(api: &Arc<Api>, hub: &str, text: &str, on: Option<&On>, wake: bool) -> Result<Resolved, Error> {
    let Published { package, function, release, mut owned } = Published::parse(text.trim())?;
    // A removed model's name stays its own: `sdxl/image` is refused, also when account sdxl's package `image` is meant.
    if let Some(refused) = super::removed_model(display_package(text.trim())) {
        if function.as_deref() != Some(api::interface::RECIPES) {
            return Err(refused);
        }
        owned = None;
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
                cozy: None,
                wasm: Some(installed),
                builtin_card: None,
            });
        }
    }
    // Offline-first, version-ordered resolution for unpinned built-in Strassen/LLM packages:
    // compare the embedded manifest against the newest locally cached TensorHub card with zero
    // blocking network I/O, then kick off a rate-limited asynchronous background refresh so newer
    // remote Hub cards populate the local cache for future runs without ever delaying or failing
    // offline inference. If `owned` is also plausible (two-segment `a/b` where `b` is not a
    // callable of the resolved built-in `_/a`), fall through so third-party `a/b` can resolve.
    if release.is_none()
        && let Some(builtin) = api::builtins::find(&package)
        && let Some((card, source, fn_name)) = resolve_builtin_offline(
            api.machines.hubs.home().root(),
            hub,
            builtin,
            function.clone(),
            owned.as_deref(),
        )
    {
        api.releases
            .refresh_builtin_in_background(api, hub, builtin.package);
        let (from, builtin_card) = match source {
            cards::BuiltinCardSource::Embedded => (ReleaseFrom::Installed, Some(builtin)),
            cards::BuiltinCardSource::CachedHub => (ReleaseFrom::Latest, None),
        };
        return Ok(Resolved::Release {
            package: builtin.package.to_owned(),
            function: fn_name,
            card,
            release,
            from,
            moved: None,
            cozy: None,
            wasm: None,
            builtin_card,
        });
    }
    let held = match on {
        Some(on) => Some(crate::stages::stage("machine", Held::read(api, hub, on, wake)).await),
        None => None,
    };
    let holds = |package: &str| held.as_ref().is_some_and(|held| !held.releases(package).is_empty());
    if let Some(owned) = owned.as_ref().filter(|owned| release.is_none() && holds(owned) && !holds(&package)) {
        let Found { card, from, moved, cozy } = release_of(api, hub, owned, None, held.as_ref()).await?;
        return Ok(Resolved::Release { package: owned.clone(), function: None, card, release, from, moved, cozy, wasm: None, builtin_card: None });
    }
    let root = crate::stages::stage("release card", release_of(api, hub, &package, release.as_deref(), held.as_ref())).await;
    let (package, function, Found { card, from, moved, cozy }, builtin_card) = match (root, owned) {
        (Ok(found), _) => (package, function, found, None),
        (Err(root_err), Some(owned)) if matches!(root_err.kind, Kind::NotFound | Kind::Usage) => {
            match release_of(api, hub, &owned, release.as_deref(), held.as_ref()).await {
                Ok(found) => (owned, None, found, None),
                Err(owned_err)
                    if matches!(owned_err.kind, Kind::NotFound | Kind::Usage | Kind::Validation)
                        && root_err.code == "package_not_found" =>
                {
                    if let Some((pkg, fn_name, found, builtin)) =
                        builtin_fallback_for(&package, function, release.as_deref())
                    {
                        (pkg, fn_name, found, Some(builtin))
                    } else if owned_err.kind == Kind::NotFound {
                        let first = display_package(&package);
                        return Err(Error::new(
                            Kind::NotFound,
                            "package_not_found",
                            format!("The Hub has no package {first} or {owned}."),
                        )
                        .next(format!("cozy package ls {first}")));
                    } else {
                        return Err(owned_err);
                    }
                }
                Err(e) if e.kind == Kind::NotFound => {
                    let first = display_package(&package);
                    return Err(Error::new(
                        Kind::NotFound,
                        "package_not_found",
                        format!("The Hub has no package {first} or {owned}."),
                    )
                    .next(format!("cozy package ls {first}")));
                }
                Err(e) => return Err(e),
            }
        }
        (Err(e), owned)
            if (e.kind == Kind::NotFound && e.code == "package_not_found") || e.transient() =>
        {
            if let Some((pkg, fn_name, found, builtin)) =
                builtin_fallback_for(&package, function, release.as_deref())
                && (owned.is_none()
                    || fn_name
                        .as_deref()
                        .is_none_or(|f| found.card.interface.callables.iter().any(|c| c.name == f)))
            {
                (pkg, fn_name, found, Some(builtin))
            } else {
                return Err(e);
            }
        }
        (Err(e), _) => return Err(e),
    };
    // What a machine runs, this computer holds for any other (cl-1127).
    if on.is_some() && builtin_card.is_none() {
        crate::hub::held::keep_behind(api, hub, &package, &card.release);
    }
    Ok(Resolved::Release { package, function, card, release, from, moved, cozy, wasm: None, builtin_card })
}

/// Resolve an unpinned built-in package offline by comparing its embedded manifest against the
/// newest locally cached TensorHub card on disk (`cards::pick_newest_builtin_card`).
/// Returns `None` if `owned` is also plausible (`a/b` where `b` is not a callable of the resolved
/// built-in card) so third-party `a/b` packages can fall through to Hub resolution.
fn resolve_builtin_offline(
    root: &Path,
    hub: &str,
    builtin: &'static api::builtins::BuiltinPackage,
    function: Option<String>,
    owned: Option<&str>,
) -> Option<(Card, cards::BuiltinCardSource, Option<String>)> {
    let cached = cards::newest_kept_card(root, hub, builtin.package);
    let (card, source) = cards::pick_newest_builtin_card(Card::from_builtin(builtin), cached);
    if owned.is_some()
        && !function
            .as_deref()
            .is_none_or(|f| card.interface.callables.iter().any(|c| c.name == f))
    {
        return None;
    }
    Some((card, source, function))
}

fn builtin_fallback_for(
    package: &str,
    function: Option<String>,
    wanted_release: Option<&str>,
) -> Option<(String, Option<String>, Found, &'static api::builtins::BuiltinPackage)> {
    let builtin = api::builtins::find(package)?;
    if let Some(wanted) = wanted_release {
        if wanted.trim_start_matches('v') != builtin.release.trim_start_matches('v') {
            return None;
        }
    }
    Some((
        builtin.package.to_owned(),
        function,
        Found {
            card: Card::from_builtin(builtin),
            from: ReleaseFrom::Installed,
            moved: None,
            cozy: None,
        },
        builtin,
    ))
}

/// Hold Engine's install card JSON for a native built-in package (embedded or locally cached from
/// TensorHub), returning `(card_digest, staged_input)` so local and remote machines can install
/// its interface offline without consulting the Hub.
pub(crate) fn stage_release_card(
    card: &Card,
) -> Result<(String, crate::runs::StagedInput), Error> {
    stage_interface_card(card.interface_document(), card.digest().unwrap_or_default())
}

/// Hold Engine's install card JSON for an embedded built-in Strassen/LLM package, returning
/// `(card_digest, staged_input)` so local and remote machines can install its interface without
/// consulting the Hub.
pub(crate) fn stage_builtin_card(
    builtin: &api::builtins::BuiltinPackage,
) -> Result<(String, crate::runs::StagedInput), Error> {
    stage_interface_card(&builtin.interface_value(), "")
}

fn stage_interface_card(
    interface: &serde_json::Value,
    digest: &str,
) -> Result<(String, crate::runs::StagedInput), Error> {
    let card_doc = serde_json::json!({
        "interface": interface,
        "digest": digest,
    });
    let card_bytes = serde_json::to_vec(&card_doc)
        .map_err(|e| Error::internal("builtin_card_encode", e.to_string()))?;
    let card_digest = crate::runs::files::hold(&card_bytes)?;
    let card_path = crate::runs::files::held(&card_digest).ok_or_else(|| {
        Error::internal("builtin_card_unheld", "held builtin install card disappeared".to_owned())
    })?;
    Ok((
        card_digest.to_string(),
        crate::runs::StagedInput {
            path: card_path,
            digest: card_digest,
            length: card_bytes.len() as u64,
        },
    ))
}

/// What the machine a run goes to holds and runs.
struct Held {
    machine: String,
    environments: Vec<api::machine::Environment>,
    hub: String,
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
        Self { machine, environments, hub: canonical(hub) }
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
    cozy: Option<crate::cozy::Wanted>,
}

/// Which release a run binds against and runs, once, before binding: the one asked, else the Hub's
/// newest (`unversioned`), which it installs if it holds an older one. With no machine (`held`), as
/// this computer last read it.
async fn release_of(api: &Arc<Api>, hub: &str, package: &str, release: Option<&str>, held: Option<&Held>) -> Result<Found, Error> {
    let (asked, from, moved) = match (release, held) {
        (Some(release), _) => {
            return Ok(Found { card: card_of(api, hub, package, release).await?, from: ReleaseFrom::Asked, moved: None, cozy: None });
        }
        (None, Some(held)) => match unversioned(api, hub, package, held).await? {
            Ok(installed) => {
                return Ok(Found { card: card_of(api, hub, package, &installed).await?, from: ReleaseFrom::Installed, moved: None, cozy: None });
            }
            Err(Unversioned { candidates, said }) => (candidates, ReleaseFrom::Latest, said),
        },
        (None, None) => {
            let newest = api.releases.kept(api, hub, package).await?.newest(package)?;
            return Ok(Found { card: card_of(api, hub, package, &newest).await?, from: ReleaseFrom::Latest, moved: None, cozy: None });
        }
    };
    let held = held.expect("a machine's run");
    let chosen = asked.into_iter().next().ok_or_else(|| {
        Error::new(Kind::NotFound, "release_absent", format!("{} has no published release.", display_package(package)))
    })?;
    let card = card_of(api, hub, package, &chosen).await?;
    let from = if from == ReleaseFrom::Latest && held.releases(package).contains(&chosen.as_str()) {
        ReleaseFrom::Installed
    } else {
        from
    };
    Ok(Found { card, from, moved, cozy: None })
}

/// What an install of `package` `on` its machine takes, as a run's release is chosen (`release_of`).
pub(crate) async fn installed_release(api: &Arc<Api>, hub: &str, package: &str, release: Option<&str>, on: &On) -> Result<(String, Option<Note>, Option<crate::cozy::Wanted>), Error> {
    let held = Held::read(api, hub, on, true).await;
    let Found { card, moved, cozy, .. } = release_of(api, hub, package, release, Some(&held)).await?;
    Ok((card.release, moved, cozy))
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
/// yanked one (`api::release::candidates`, cl-1109), read at most a minute ago, for `choose` to pick from; installed there if it
/// holds another, and the run says so ("minimax-h3 0.12.0, newer than the 0.11.1 on rabou"). Unversioned means newest, so a fix
/// reaches machines that already hold a release (se-128, cl-952). With the Hub unanswering, what the machine holds runs (`Ok`), else the
/// newest this computer holds (`hub::held`).
async fn unversioned(api: &Arc<Api>, hub: &str, package: &str, held: &Held) -> Result<Result<String, Unversioned>, Error> {
    let holds = held.releases(package);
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
    entries: Mutex<HashMap<(String, String), (Instant, Arc<cards::Releases>)>>,
    /// Last time a background TensorHub card refresh was started for `(canonical_hub, package)`.
    builtin_refreshed: Mutex<HashMap<(String, String), Instant>>,
}

/// A read this old is read again, behind the run that found it.
const RECENT: Duration = Duration::from_secs(600);
/// How old a read of a package's releases an unversioned run takes: newer releases reach it within this.
const FRESH: Duration = Duration::from_secs(60);
/// Soft refresh preference when cached releases already exist (never refuses a cold read; cl-1375).
const CACHED_REFRESH_PREFERENCE: Duration = Duration::from_secs(5);
/// Minimum interval between background TensorHub card refreshes for the same `(hub, builtin_package)`.
const BUILTIN_REFRESH_TTL: Duration = Duration::from_secs(15 * 60);
/// Per-request timeout for background built-in card refresh calls so unreachable Hubs fail fast.
const BUILTIN_REFRESH_TIMEOUT: Duration = Duration::from_secs(10);

impl Releases {
    /// `package`'s releases at its Hub now, and kept.
    pub(crate) async fn now(&self, api: &Api, hub: &str, package: &str) -> Result<Arc<cards::Releases>, Error> {
        let reader = api.machines.hubs.reader(hub)?;
        // A Hub that takes the request and never answers is the client's to end (`hub_slow`, after 30 s of nothing).
        let read = Arc::new(cards::releases(&reader, package).await.inspect_err(|e| tracing::warn!("{package}'s releases at {hub}: {e}"))?);
        let mut kept = self.entries.lock().expect("releases lock");
        kept.insert((canonical(hub), package.to_owned()), (Instant::now(), read.clone()));
        Ok(read)
    }

    /// As last read, then read again behind the caller if that was long ago; never read, read now.
    async fn kept(&self, api: &Arc<Api>, hub: &str, package: &str) -> Result<Arc<cards::Releases>, Error> {
        let key = (canonical(hub), package.to_owned());
        let held = {
            let mut kept = self.entries.lock().expect("releases lock");
            kept.get_mut(&key).map(|(at, read)| {
                let stale = at.elapsed() >= RECENT;
                if stale {
                    // One run reads it again; the rest go on.
                    *at = Instant::now();
                }
                (stale, read.clone())
            })
        };
        match held {
            Some((stale, read)) => {
                if stale {
                    let api = api.clone();
                    let (hub, package) = (hub.to_owned(), package.to_owned());
                    tokio::spawn(async move {
                        if let Err(e) = api.releases.now(&api, &hub, &package).await {
                            tracing::debug!("{package}'s releases: {e}");
                        }
                    });
                }
                Ok(read)
            }
            // Cl-1375: when no cached releases exist, wait for the Hub's answer (bounded by the Hub
            // client's 30 s per-read silence bound) instead of refusing `hub_slow` at 5 s.
            None => self.now(api, hub, package).await,
        }
    }

    /// As read at most [`FRESH`] ago; else read now (falling back to cached releases if slow;
    /// when nothing is cached, wait for the Hub's answer without a 5 s refusal, cl-1375).
    async fn fresh(&self, api: &Arc<Api>, hub: &str, package: &str) -> Result<Arc<cards::Releases>, Error> {
        let key = (canonical(hub), package.to_owned());
        let kept = self.entries.lock().expect("releases lock").get(&key).map(|(at, read)| (at.elapsed() < FRESH, read.clone()));
        if let Some((true, read)) = &kept {
            return Ok(read.clone());
        }
        match kept {
            Some((_, cached)) => match tokio::time::timeout(CACHED_REFRESH_PREFERENCE, self.now(api, hub, package)).await {
                Ok(Ok(read)) => Ok(read),
                _ => Ok(cached),
            },
            None => self.now(api, hub, package).await,
        }
    }

    /// Claim a rate-limited background refresh slot for `(hub, package)` at `now`, returning
    /// `true` at most once per [`BUILTIN_REFRESH_TTL`].
    fn claim_builtin_refresh(&self, hub: &str, package: &str, now: Instant) -> bool {
        let key = (canonical(hub), package.to_owned());
        let mut refreshed = self.builtin_refreshed.lock().expect("builtin refresh lock");
        if refreshed
            .get(&key)
            .is_some_and(|last| now.saturating_duration_since(*last) < BUILTIN_REFRESH_TTL)
        {
            return false;
        }
        refreshed.insert(key, now);
        true
    }

    /// Kick off an asynchronous, non-blocking TensorHub card refresh for built-in `package`
    /// (at most once per [`BUILTIN_REFRESH_TTL`] per `(hub, package)`), populating the local
    /// card cache for future runs while failing silently when offline or unreachable.
    pub(crate) fn refresh_builtin_in_background(&self, api: &Arc<Api>, hub: &str, package: &str) {
        if crate::private_io::current().is_some_and(|scope| !scope.storage.ordinary) {
            return;
        }
        if !self.claim_builtin_refresh(hub, package, Instant::now()) {
            return;
        }
        let api = api.clone();
        let hub = hub.to_owned();
        let package = package.to_owned();
        tokio::spawn(async move {
            let Ok(reader) = api.machines.hubs.reader(&hub) else {
                tracing::debug!(package = %package, hub = %hub, "builtin card background refresh skipped: no Hub client");
                return;
            };
            let read = match tokio::time::timeout(
                BUILTIN_REFRESH_TIMEOUT,
                cards::releases(&reader, &package),
            )
            .await
            {
                Ok(Ok(read)) => read,
                Ok(Err(err)) => {
                    tracing::debug!(package = %package, hub = %hub, error = %err, "builtin card background refresh offline/unavailable");
                    return;
                }
                Err(_) => {
                    tracing::debug!(package = %package, hub = %hub, "builtin card background refresh timed out");
                    return;
                }
            };
            let Some(newest) = read.newest.as_deref() else {
                return;
            };
            let root = api.machines.hubs.home().root().to_path_buf();
            let fetch = cards::card(|| Ok(reader), &root, &hub, &package, newest);
            match tokio::time::timeout(BUILTIN_REFRESH_TIMEOUT, fetch).await {
                Ok(Ok(card)) => {
                    tracing::debug!(
                        package = %package,
                        release = %card.release,
                        hub = %hub,
                        "builtin card cached in background for future runs"
                    );
                }
                Ok(Err(err)) => {
                    tracing::debug!(
                        package = %package,
                        release = %newest,
                        hub = %hub,
                        error = %err,
                        "builtin card background fetch skipped"
                    );
                }
                Err(_) => {
                    tracing::debug!(
                        package = %package,
                        release = %newest,
                        hub = %hub,
                        "builtin card background fetch timed out"
                    );
                }
            }
        });
    }

    /// Yanked, un-yanked or published here: the next run reads it, not one read later.
    pub(crate) fn forget(&self, hub: &str, package: &str) {
        let key = (canonical(hub), package.to_owned());
        self.entries.lock().expect("releases lock").remove(&key);
        self.builtin_refreshed.lock().expect("builtin refresh lock").remove(&key);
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
    fn builtin_fallback_for_matches_version_aliases_and_rejects_mismatch() {
        // Unpinned and alias resolution succeed and carry explicit builtin reference.
        let (pkg, fn_name, found, builtin) =
            builtin_fallback_for("_/ph3-image", Some("generate".into()), None)
                .expect("alias _/ph3-image resolves");
        assert_eq!(pkg, "_/p-h3-image");
        assert_eq!(fn_name.as_deref(), Some("generate"));
        assert_eq!(found.card.release, "0.6.1");
        assert_eq!(found.card.digest(), None);
        assert_eq!(builtin.package, "_/p-h3-image");
        assert!(
            found.card.interface.callables.iter().any(|c| c.name == "quantize"),
            "p-h3-image builtin card must expose quantize entrypoint"
        );

        // Exact release and `v`-prefixed release both succeed.
        assert!(builtin_fallback_for("_/p-h3-image", None, Some("0.6.1")).is_some());
        assert!(builtin_fallback_for("_/p-h3-image", None, Some("v0.6.1")).is_some());

        // Mismatched release and non-builtin packages must return None.
        assert!(builtin_fallback_for("_/p-h3-image", None, Some("9.9.9")).is_none());
        assert!(builtin_fallback_for("alice/custom-pkg", None, None).is_none());
    }

    #[test]
    fn resolve_builtin_offline_prefers_newer_cached_hub_card_and_falls_back_to_embedded() {
        let dir = tempfile::tempdir().unwrap();
        let hub = "https://tensorhub.com";
        let qwen = api::builtins::find("qwen-image-2").expect("qwen-image-2 builtin");

        // 1. Empty cache -> embedded wins immediately offline.
        let (card, source, fn_name) =
            resolve_builtin_offline(dir.path(), hub, qwen, Some("image".into()), Some("qwen-image-2/image"))
                .expect("unpinned builtin resolves offline");
        assert_eq!(source, cards::BuiltinCardSource::Embedded);
        assert_eq!(card.release, qwen.release);
        assert_eq!(fn_name.as_deref(), Some("image"));

        // 2. Non-callable `owned` two-segment target falls through (returns None).
        assert!(
            resolve_builtin_offline(
                dir.path(),
                hub,
                qwen,
                Some("not_a_callable".into()),
                Some("qwen-image-2/not_a_callable"),
            )
            .is_none()
        );

        // 3. Stale cached Hub card -> embedded still wins.
        let cache_dir = dir
            .path()
            .join("cache")
            .join("hub-cards")
            .join("tensorhub.com")
            .join("_")
            .join("qwen-image-2");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let stale_doc = serde_json::json!({
            "kept": 3,
            "release": { "release": "0.16.0", "digest": "sha256:stale" },
            "summary": "Stale Hub card",
            "package_interface": qwen.interface_value(),
        });
        std::fs::write(cache_dir.join("0.16.0.json"), stale_doc.to_string()).unwrap();

        let (card, source, _) =
            resolve_builtin_offline(dir.path(), hub, qwen, Some("image".into()), None).unwrap();
        assert_eq!(source, cards::BuiltinCardSource::Embedded);
        assert_eq!(card.release, qwen.release);

        // 4. Newer cached Hub card -> cached Hub card wins offline without any network check.
        let newer_doc = serde_json::json!({
            "kept": 3,
            "release": {
                "release": "0.99.0",
                "digest": "sha256:newer",
                "committed_at": "2026-12-18T00:00:00Z"
            },
            "summary": "Newer Hub card",
            "package_interface": qwen.interface_value(),
        });
        std::fs::write(cache_dir.join("0.99.0.json"), newer_doc.to_string()).unwrap();

        let (card, source, _) =
            resolve_builtin_offline(dir.path(), hub, qwen, Some("image".into()), None).unwrap();
        assert_eq!(source, cards::BuiltinCardSource::CachedHub);
        assert_eq!(card.release, "0.99.0");
    }

    #[test]
    fn builtin_background_refresh_debounces_per_ttl_and_clears_on_forget() {
        let releases = Releases::default();
        let hub = "https://tensorhub.com";
        let pkg = "_/qwen-image-2";
        let t0 = Instant::now();

        // First call claims the refresh slot; immediate repeat is debounced.
        assert!(releases.claim_builtin_refresh(hub, pkg, t0));
        assert!(!releases.claim_builtin_refresh(hub, pkg, t0 + Duration::from_secs(60)));
        assert!(!releases.claim_builtin_refresh(
            hub,
            pkg,
            t0 + BUILTIN_REFRESH_TTL - Duration::from_secs(1),
        ));

        // Distinct package on same hub is independent.
        assert!(releases.claim_builtin_refresh(hub, "_/flux-2", t0 + Duration::from_secs(1)));

        // Once TTL elapses, another refresh may proceed.
        assert!(releases.claim_builtin_refresh(hub, pkg, t0 + BUILTIN_REFRESH_TTL));
        assert!(!releases.claim_builtin_refresh(
            hub,
            pkg,
            t0 + BUILTIN_REFRESH_TTL + Duration::from_secs(5),
        ));

        // `forget` resets the debounce window immediately (e.g. after publish/yank).
        releases.forget(hub, pkg);
        assert!(releases.claim_builtin_refresh(
            hub,
            pkg,
            t0 + BUILTIN_REFRESH_TTL + Duration::from_secs(6),
        ));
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
