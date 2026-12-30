//! What a project's walk asks of the Calcifer it runs in, and nothing else: the Hub's packages,
//! sending and following runs, the machines' load, and ffmpeg. A walk hosted elsewhere (the Hub)
//! answers these same calls.
use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

use api::{
    calcifer::{MachineState, On, OutputItem, Run, StagedInput, Status as RunStatus, SubmitRun},
    error::{Error, Kind},
    ids::{Digest, RunId},
    interface::{Call, Interface, Slot},
    machine as v1,
    names::shown,
    calcifer::tool,
};
use serde_json::Value;

use crate::{
    api::{Api, Refusal},
    runs::target::{self, Resolved},
    store::RunJournal,
};

/// A package as the Hub has it (the release its machine holds, else its newest, or the one `@release` names).
#[derive(Clone)]
pub(crate) struct Package {
    pub name: String,
    pub release: String,
    /// What this walk moved to and from, said once: off a yanked release (a warning), onto a newer one than its machine's.
    pub moved: Option<api::calcifer::Note>,
    /// The function its tool names; none: the package alone.
    pub named: Option<String>,
    /// A published release's digest, as its card says (xs-196).
    pub digest: String,
    /// What it does in a line, its pyproject's description as its card says: what spells its name (`title`).
    pub summary: String,
    /// Whether this package was resolved from a locally installed `.wasm` artifact.
    /// True when resolved from a locally installed `.wasm` package under `~/.cozy/packages/`.
    pub is_wasm: bool,
    /// True when the published Hub release card ships a `.wasm` module artifact.
    pub has_wasm_artifact: bool,
    document: Value,
    admitted: Arc<::needs::Admitted>,
}

fn admit_document(package: &str, release: &str, document: &Value) -> Arc<::needs::Admitted> {
    let admitted = ::needs::Admitted::of(document);
    for fault in admitted.faults() {
        tracing::warn!(
            package,
            release,
            function = %fault.function,
            slot = %fault.slot,
            reason = %fault.reason,
            "package rule fault at admission; treating slot as unruled"
        );
    }
    Arc::new(admitted)
}

impl Package {
    /// Published `package`'s release as `card` says it, its tool naming `function`.
    pub(crate) fn of_card(
        package: String,
        function: Option<String>,
        card: &::api::hub::cards::Card,
        is_wasm: bool,
    ) -> Self {
        let document = card.interface_document().clone();
        let admitted = admit_document(&package, &card.release, &document);
        let (digest, summary) = (card.digest().unwrap_or_default().to_owned(), card.summary().to_owned());
        let has_wasm_artifact = card.has_wasm_artifact();
        Self { name: package, release: card.release.clone(), moved: None, named: function, digest, summary, is_wasm, has_wasm_artifact, document, admitted }
    }

    /// Its interface, as its card or its source says.
    pub(crate) fn document(&self) -> &Value {
        &self.document
    }

    /// Its admitted, pre-compiled `needs` and `estimate` rules (cl-1364).
    pub(crate) fn admitted(&self) -> &Arc<::needs::Admitted> {
        &self.admitted
    }

    /// It in words, as what's said of it names it: MiniMax H3 (`tool::title`).
    pub(crate) fn title(&self) -> String {
        tool::title(&self.name, &self.summary)
    }

    /// `function` of it as a machine's estimate names it: `org/pkg/fn[@release]`.
    pub(crate) fn estimated(&self, function: &str) -> String {
        v1::Release::of(&self.name, &self.release, "").function(function)
    }

    /// The function its tool names, as a run of it is sent. None: it names none.
    pub(crate) fn maker(&self) -> Result<Option<Renderer>, Error> {
        self.named.as_deref().map(|function| self.function(function)).transpose()
    }

    /// The function a job of `kind` will most likely call: the one named, else the first public one that makes it.
    pub(crate) fn first_making(&self, kind: &str) -> Option<Renderer> {
        if let Some(function) = &self.named {
            return self.function(function).ok();
        }
        let interface = self.interface();
        let makes = |name: &&str| interface.callables.iter().find(|callable| callable.name == **name).and_then(tool::makes) == Some(kind);
        let first = interface.public().into_iter().find(makes)?;
        self.function(first).ok()
    }

    /// What its named function makes: `image`, `video`, `audio` or `text`. None: it names none, or its output says none of those.
    pub(crate) fn named_kind(&self) -> Option<String> {
        let interface = self.interface();
        let callable = interface.callables.iter().find(|callable| Some(&callable.name) == self.named.as_ref())?;
        tool::makes(callable).map(str::to_owned)
    }

    /// The typed inputs of `function`.
    pub(crate) fn callable(&self, function: &str) -> Option<api::interface::Callable> {
        self.interface().callables.into_iter().find(|callable| callable.name == function)
    }

    pub(crate) fn interface(&self) -> Interface {
        Interface::parse(&self.document).unwrap_or_default()
    }

    /// The tags of the function its tool names (`@app.tool(reserved=…)`): in a text they are text.
    pub(crate) fn reserved(&self) -> Vec<String> {
        let mut tags = self
            .named
            .as_deref()
            .and_then(|function| self.callable(function)?.tool)
            .map(|tool| tool.reserved)
            .unwrap_or_default();
        if tags.is_empty()
            && let Some(builtin) = api::builtins::find(&self.name)
        {
            tags = builtin
                .interface()
                .callables
                .into_iter()
                .find_map(|c| {
                    c.tool
                        .filter(|t| !t.reserved.is_empty())
                        .map(|t| t.reserved)
                })
                .unwrap_or_default();
        }
        tags.sort_unstable();
        tags
    }

    /// `function` of it.
    pub(crate) fn function(&self, function: &str) -> Result<Renderer, Error> {
        let renderer = Renderer::read(&self.name, function, self.release.clone(), &self.document)?;
        Ok(Renderer { digest: self.digest.clone(), ..renderer })
    }
}

/// One function of a package, as a run of it is sent.
#[derive(Clone)]
pub(crate) struct Renderer {
    pub package: String,
    pub function: String,
    pub release: String,
    /// What its request takes, read from its schema.
    pub accepts: BTreeSet<String>,
    /// Its model slots, for a request's `models:` and `lora:`.
    pub slots: Vec<Slot>,
    /// The functions it calls, each its own unit of placement, with their model slots.
    pub calls: Vec<Call>,
    /// Its release's digest, as its card says; empty: none.
    pub digest: String,
}

impl Renderer {
    /// `function` of the package interface `document`.
    fn read(
        package: &str,
        function: &str,
        release: String,
        document: &Value,
    ) -> Result<Self, Error> {
        let unknown = || format!("{package}@{release} has no function called {function}.");
        let invalid = |why: String| Error::validation("package_interface_invalid", why);
        let interface = Interface::parse(document).map_err(invalid)?;
        if let Some((_, why)) = interface.unavailable.into_iter().find(|(name, _)| name == function) {
            return Err(invalid(why));
        }
        let entry = interface.callables.into_iter().find(|entry| entry.name == function)
            .ok_or_else(|| Error::new(Kind::NotFound, "callable_unknown", unknown()).next(format!("cozy package install {}", shown(package))))?;
        // A list with no room for anything is not taken.
        let accepts = entry.request.fields.into_iter()
            .filter(|field| field.constraints.max_length != Some(0))
            .map(|field| field.name)
            .collect();
        Ok(Self {
            package: package.into(),
            function: function.into(),
            release,
            accepts,
            slots: entry.models,
            calls: entry.calls,
            digest: String::new(),
        })
    }

    /// The model slots of the calls it makes.
    pub(crate) fn call_slots(&self) -> Vec<&Slot> {
        self.calls.iter().flat_map(|call| &call.models).collect()
    }

    /// Its run's name for people: `org/package/function[@release]`.
    pub(crate) fn target(&self) -> String {
        v1::Release::of(&self.package, &self.release, "").function(&self.function)
    }
}

/// What a run took, in seconds, by what its executors recorded: none when they recorded no stage. Its run's own time, as the stages of
/// an orchestrator and of its calls are the same time, counted twice.
fn took_s(run: &Run) -> Option<f64> {
    let calls = run.calls.iter().filter_map(|call| call.measurements.as_ref());
    let stages = run.measurements.iter().chain(calls).flat_map(|measured| measured.pointer("/attribution/stages").and_then(Value::as_object).into_iter().flatten());
    let busy: f64 = stages.filter(|(name, _)| !name.starts_with("host · ")).map(|(_, stage)| stage["total_ms"].as_f64().unwrap_or(0.0)).sum();
    let wall = run.execution_ms.map(|ms| ms as f64).filter(|ms| *ms > 0.0).unwrap_or(busy);
    (busy > 0.0).then_some(wall / 1000.0)
}

pub(crate) struct Host {
    api: Arc<Api>,
    /// Read once a walk, by Hub, `with` and machine.
    packages: Mutex<HashMap<(String, String, String), Package>>,
    project: Option<String>,
}

impl Host {
    /// Whether `package` is installed on this computer.
    pub(crate) fn installed(&self, package: &str) -> bool {
        self.api.packages.installed_manifests().contains_key(package)
    }

    pub(crate) fn new(api: &Arc<Api>) -> Self {
        Self { api: api.clone(), packages: Mutex::default(), project: crate::private_io::current().map(|scope| scope.storage.project_id) }
    }

    /// Project `project`'s walk.
    pub(crate) fn for_project(api: &Arc<Api>, project: &str) -> Self {
        Self { project: Some(project.into()), ..Self::new(api) }
    }
    fn journal(&self) -> crate::store::Result<crate::store::RunStore<'_>> {
        match &self.project {
            Some(project) => self.api.calcifer.project_store(project).map(crate::store::RunStore::Project),
            None => Ok(crate::store::RunStore::Maintenance(self.api.calcifer.maintenance_store())),
        }
    }

    /// What it runs in, for what outlives one of its calls.
    pub(crate) fn api(&self) -> Arc<Api> {
        self.api.clone()
    }

    /// The package `with` names for a call: `[org/]package[@release]` as `hub` (empty: the default one) has it for that
    /// machine, which moves to a Runtime that runs it first. `on` is where the call goes: a quote reads it with `foreseen`.
    pub(crate) async fn package(&self, hub: &str, with: &str, folder: &Path, on: &[On], _job: &str, _member: Option<&Member>) -> Result<Package, Error> {
        let scope = crate::private_io::of_path(folder)?;
        crate::private_io::context(scope, self.package_scoped(hub, with, on)).await
    }

    async fn package_scoped(&self, hub: &str, with: &str, on: &[On]) -> Result<Package, Error> {
        if api::target::written_as_path(with) {
            return Err(target::retired_python_local_code());
        }
        let local = [On::Machine("local".into())];
        self.published(hub, with, if on.is_empty() { &local } else { on }).await
    }

    /// The package `with` names as a quote, an estimate, a guess or a read of a box's call reads it: nothing done on any machine for it
    /// (Paul: a quote never acts; cl-1115).
    pub(crate) async fn foreseen(&self, hub: &str, with: &str, folder: &Path, on: &[On]) -> Result<Package, Error> {
        let scope = crate::private_io::of_path(folder)?;
        crate::private_io::context(scope, async {
            if api::target::written_as_path(with) {
                return Err(target::retired_python_local_code());
            }
            let first = on.first().cloned().unwrap_or_else(|| On::Machine("local".into()));
            self.read_published(hub, with, &first).await
        }).await
    }

    /// Whether a job of `with` goes to a machine (cl-1066), its package as this computer knows it, nothing installed or moved for it:
    /// one that names no function goes nowhere. Refused when this build can't run it.
    pub(crate) async fn needs_machine(&self, hub: &str, with: &str, folder: &Path) -> Result<bool, Error> {
        let scope = crate::private_io::of_path(folder)?;
        crate::private_io::context(scope, async {
            if api::target::written_as_path(with) {
                return Err(target::retired_python_local_code());
            }
            let package = self.published(hub, with, &[]).await?;
            let Some(renderer) = package.maker()? else { return Ok(false) };
            let named = format!("{}/{}", renderer.package, renderer.function);
            crate::runs::check_native_servable(
                &package.name,
                &named,
                package.document(),
                package.is_wasm || package.has_wasm_artifact,
                false,
            )?;
            Ok(true)
        }).await
    }

    /// Package `with`, from `folder`, as described for a read that runs nothing: never made ready on a machine.
    pub(crate) async fn described(&self, with: &str, folder: &Path) -> Result<Package, Error> {
        let hub = self.api.machines.hubs.default_origin();
        let found = crate::runs::target::describe(&self.api, &hub, with, None, Some(folder), &crate::runs::default_on(&self.api)).await?;
        let admitted = admit_document(&found.package, &found.release, &found.interface);
        let has_wasm_artifact = found.interface.get("module").is_some_and(Value::is_object);
        Ok(Package { name: found.package, release: found.release, moved: None, named: found.function, digest: String::new(), summary: found.summary, is_wasm: false, has_wasm_artifact, document: found.interface, admitted })
    }

    /// A published package, by `[org/]package[@release]`, for a call on one of `machines`, which moves to a Runtime that runs it
    /// first; none: as this computer knows it, for a read that runs nothing.
    pub(crate) async fn published(&self, hub: &str, with: &str, machines: &[On]) -> Result<Package, Error> {
        let on = machines.first();
        let at = (hub.to_owned(), with.to_owned(), on.map(On::to_string).unwrap_or_default());
        if let Some(found) = self.packages.lock().expect("packages lock").get(&at) {
            return Ok(found.clone());
        }
        // As `cozy run` resolves it.
        let hub = crate::runs::hub(&self.api, hub);
        let resolved = crate::stages::stage("release", target::published(&self.api, &hub, with, on, true)).await?;
        // Which of several it runs on isn't known yet.
        let moved = resolved.moved(&self.api, if let [one] = machines { one } else { &On::Any });
        let Resolved::Release { package, function, card, wasm, .. } = resolved;
        let found = Package::of_card(package, function, &card, wasm.is_some());
        self.packages.lock().expect("packages lock").insert(at, found.clone());
        Ok(Package { moved, ..found })
    }

    /// A published package by `[org/]package[@release]` as a run `on` its machine would bind it, read only: that machine as it last
    /// said, none started for it, no Runtime moved (`published` does that, for a call). Read once a walk.
    pub(crate) async fn read_published(&self, hub: &str, with: &str, on: &On) -> Result<Package, Error> {
        let at = (hub.to_owned(), with.to_owned(), format!("read {on}"));
        if let Some(found) = self.packages.lock().expect("packages lock").get(&at) {
            return Ok(found.clone());
        }
        let hub = crate::runs::hub(&self.api, hub);
        let Resolved::Release { package, function, card, wasm, .. } = crate::stages::stage("release", target::published(&self.api, &hub, with, Some(on), false)).await?;
        let found = Package::of_card(package, function, &card, wasm.is_some());
        self.packages.lock().expect("packages lock").insert(at, found.clone());
        Ok(found)
    }

    /// The releases that a run of `renderer` may come to call (`RunSpec::calls`), theirs too: each as `source` has it, with its card and files
    /// where this computer holds them, so its machine asks no Hub for them. One that can't be read here isn't among them, nor one that's
    /// listed by another digest than it has here: the machine goes by the manifest that lists it.
    pub(crate) async fn releases_called(&self, hub: &str, renderer: &Renderer, on: &On, staged: &mut Vec<StagedInput>,
        source: impl Fn(&Renderer, &mut Vec<StagedInput>) -> Result<v1::Release, Error>) -> Result<Vec<v1::Release>, Error> {
        // Each with whether some call names its package alone.
        let mut found: Vec<(bool, v1::Release)> = vec![];
        let mut seen = BTreeSet::new();
        let mut callers = vec![renderer.clone()];
        while let Some(caller) = callers.pop() {
            for call in &caller.calls {
                let package = call.package.trim();
                if api::builtins::is_builtin(package) {
                    continue;
                }
                let own = package == caller.package;
                let listed = call.release.as_deref().filter(|_| !own).map(str::trim).filter(|release| !release.is_empty());
                let release = listed.unwrap_or(if own { &caller.release } else { "" });
                let digest = call.release_digest.as_deref().filter(|_| !own).map(str::trim).unwrap_or_default();
                if !seen.insert((package.to_owned(), release.to_owned(), digest.to_owned(), call.function.clone())) {
                    continue;
                }
                let with = v1::Release { package: package.to_owned(), release: release.to_owned(), ..Default::default() }.name();
                let Ok(callee) = self.read_published(hub, &with, on).await.and_then(|read| read.function(&call.function)) else { continue };
                if !digest.is_empty() && digest != callee.digest {
                    continue;
                }
                match found.iter_mut().find(|(_, known)| known.package == callee.package && known.release == callee.release) {
                    _ if own => {}
                    Some((alone, _)) => *alone |= listed.is_none(),
                    None => {
                        let mut release = source(&callee, staged)?;
                        if release.card.is_empty() {
                            let origin = crate::runs::hub(&self.api, hub);
                            match crate::hub::held::sent(&self.api, &origin, &release.package, &release.release).filter(|(_, held, _)| *held == release.digest) {
                                Some((card, _, files)) => {
                                    release.card = card;
                                    staged.extend(files);
                                }
                                None => crate::hub::held::keep_behind(&self.api, &origin, &release.package, &release.release),
                            }
                        }
                        found.push((listed.is_none(), release));
                    }
                }
                callers.push(callee);
            }
        }
        found.sort_by_key(|(alone, _)| !alone);
        Ok(found.into_iter().map(|(_, release)| release).collect())
    }

    /// How long the newest finished run of `target` on `machine` took, in seconds.
    pub(crate) fn last_took(&self, target: &str, machine: &str) -> Option<f64> {
        let store = self.journal().ok()?;
        let filter = crate::store::RunFilter { status: Some(RunStatus::Completed), target: Some(target.to_owned()), machine: Some(machine.to_owned()), out_dir: None, before: None, limit: 20 };
        let (rows, ..) = store.runs(&filter).ok()?;
        rows.iter().find_map(|row| took_s(&store.detail(row).ok()?))
    }

    /// Sends `run` under `key`: one key is one run, however often it is sent.
    pub(crate) async fn submit(&self, key: &str, run: SubmitRun) -> Result<Run, Error> {
        Ok(self.api.calcifer.submit(key, run, crate::store::Task::None).await.map_err(refused)?.run)
    }

    /// As `submit`, of a run its key says all of: another sent under it meanwhile, to whichever machine, is the same one.
    pub(crate) async fn submit_same(&self, key: &str, run: SubmitRun) -> Result<Run, Error> {
        Ok(self.api.calcifer.submit_under(key, key, run, crate::store::Task::None, None).await.map_err(refused)?.run)
    }

    /// Runs a turn of `project`'s walk sends `on` one machine: they go together (`Together`).
    pub(crate) fn together(&self, project: &Arc<super::Project>, on: On) -> Arc<Together> {
        Together::new(self.api.clone(), project.clone(), on)
    }

    /// The run sent under `key`, if one was.
    pub(crate) fn sent(&self, key: &str) -> Result<Option<Run>, Error> {
        let calcifer = &self.api.calcifer;
        let row = self.journal().map_err(|e| refused(e.into()))?.keyed(key).map_err(|e| refused(e.into()))?;
        row.map(|row| calcifer.record(&row).map_err(refused)).transpose()
    }

    /// Run `number`, as its record says now.
    pub(crate) fn numbered(&self, number: u64) -> Option<Run> {
        let calcifer = &self.api.calcifer;
        calcifer.record(&self.journal().ok()?.run_by_number(number).ok()??).ok()
    }

    /// Run `id` of any project, as its record says now.
    pub(crate) fn any(&self, id: &RunId) -> Option<Run> {
        self.api.calcifer.run_now(id)
    }

    /// That one once it ended, or is gone.
    pub(crate) async fn any_ended(&self, id: &RunId) {
        let mut tail = self.api.calcifer.subscribe();
        while self.any(id).is_some_and(|run| !matches!(run.status, RunStatus::Completed | RunStatus::Failed | RunStatus::Canceled)) {
            crate::Calcifer::moved(&mut tail, id).await;
        }
    }

    /// What run `id` of any project was sent as.
    pub(crate) fn priority(&self, id: &RunId) -> Option<v1::Priority> {
        Some(self.api.calcifer.run_store(id.as_str()).and_then(|store| store.run(id.as_str())).ok()??.spec.priority)
    }

    /// The run once it ended and each output landed here or failed to.
    pub(crate) async fn wait(&self, id: &RunId) -> Result<Run, Error> {
        self.until(id, |run| !run.output.iter().any(OutputItem::owed)).await
    }

    /// The run once it ended on its machine, whatever of its outputs is still on its way here.
    pub(crate) async fn ended(&self, id: &RunId) -> Result<Run, Error> {
        self.until(id, |_| true).await
    }

    async fn until(&self, id: &RunId, and: impl Fn(&Run) -> bool) -> Result<Run, Error> {
        let calcifer = &self.api.calcifer;
        let mut tail = calcifer.subscribe();
        loop {
            let row = self.journal().and_then(|store|store.run(id.as_str())).map_err(|e| refused(e.into()))?;
            let row =
                row.ok_or_else(|| Error::new(Kind::NotFound, "run_not_found", format!("Cozy has no run {id}.")))?;
            let run = calcifer.record(&row).map_err(refused)?;
            if matches!(run.status, RunStatus::Completed | RunStatus::Failed | RunStatus::Canceled) && and(&run) {
                return Ok(run);
            }
            crate::Calcifer::moved(&mut tail, id).await;
        }
    }

    /// Whether this computer reaches the Hub at all: a connect, no call, so the Hub learns nothing. With no network here, what didn't
    /// answer says nothing of itself.
    pub(crate) async fn online(&self) -> bool {
        // A connect gives no other word of a path that swallows it: the one signal-less wait here, and it only delays the next look.
        const CONNECT: Duration = Duration::from_secs(10);
        let Ok(hub) = reqwest::Url::parse(self.api.machines.hubs.hub.as_str()) else { return true };
        let (Some(host), Some(port)) = (hub.host_str(), hub.port_or_known_default()) else { return true };
        matches!(tokio::time::timeout(CONNECT, tokio::net::TcpStream::connect((host, port))).await, Ok(Ok(_)))
    }

    /// The machine among `on` that already holds these bytes for this project.
    pub(crate) async fn holding(&self, project: &super::Located, sha256: &str, length: u64, on: &[On]) -> Option<On> {
        let digest: Digest = sha256.parse().ok()?;
        for machine in on {
            let On::Machine(text) = machine else { continue };
            let machines = &self.api.machines;
            if text == "local" && machines.local_up().await.is_err() {
                continue;
            }
            let Ok((_, link)) = machines.linked(text) else { continue };
            let Ok(link) = crate::private_io::existing_run_link(project, text, &link).await else { continue };
            if length > 0 && link.held(&digest, length).await.is_ok_and(|held| held >= length) {
                return Some(machine.clone());
            }
        }
        None
    }

    /// Whether `machine` is there to fetch `sha256` of the project in `folder` from: it hasn't ended, its Hub isn't ending it, and it
    /// hasn't evicted them.
    pub(crate) async fn fetchable(&self, folder: &Path, sha256: &str, machine: &str) -> bool {
        let machines = &self.api.machines;
        // A project that's closing says nothing of what the machine has.
        let Ok(scope) = crate::private_io::of_path(folder) else { return true };
        machines.named(machine).is_ok_and(|row| row.is_some_and(|row| row.state != MachineState::Ended))
            && machines.closing(machine).is_none()
            && crate::private_io::context(scope, self.api.calcifer.still_holds(sha256, machine)).await
    }

    /// `sha256`, which `machine` keeps for the project in `folder`, brought here now as an export brings an output: into its `files/`.
    /// Err: why not.
    pub(crate) async fn fetch(&self, folder: &Path, sha256: &str, machine: &str) -> Result<(), String> {
        let scope = crate::private_io::of_path(folder).map_err(|e| e.into_message())?;
        crate::private_io::context(scope, self.api.calcifer.bring(sha256, machine)).await
    }

    /// How much of `sha256`, which `machine` keeps for the project in `folder`, has come here in this try. 0 while nothing fetches it.
    pub(super) async fn come(&self, folder: &Path, sha256: &str, machine: &str) -> u64 {
        let Ok(scope) = crate::private_io::of_path(folder) else { return 0 };
        crate::private_io::context(scope, async { self.api.calcifer.come(sha256, machine) }).await
    }

    /// Someone waits to send work to `machine`: if it's a rental, its idle clock starts over.
    pub(super) async fn keeps(&self, machine: &str) {
        let machines = &self.api.machines;
        if machines.named(machine).is_ok_and(|row| row.is_some_and(|row| row.kind == api::calcifer::MachineKind::Rental))
            && let Err(e) = machines.keepalive(machine).await
        {
            tracing::warn!(machine, "the keepalive for a box whose files are still coming: {}", e.message);
        }
    }

    /// One file of `project`, a take of box `name`, from `hub`, when it holds it. Err: why not.
    pub(super) async fn pull_one(&self, project: &super::Project, hub: &str, file: super::folder::File, name: &str) -> Result<(), String> {
        super::remote::pull_one(&self.api, project, hub, file, name).await
    }

    /// Cancels run `number` on `machine` if it has not begun.
    pub(crate) fn cancel_unstarted(&self, number: u64, machine: &str) {
        let calcifer = &self.api.calcifer;
        let Ok(Some(row)) = self.journal().and_then(|store| store.run_by_number(number)) else { return };
        if row.machine.as_deref() == Some(machine) && row.started_at_ms.is_none() && row.state != crate::store::State::Settled {
            let _ = calcifer.cancel(&row.id);
        }
    }

    /// What run `id`'s machine quoted as it was sent: its time left waits at least until then.
    /// Where the plan sent project `project`'s run `id`, and its offer there, on its record (cl-967).
    pub(crate) fn placed(&self, project: &str, id: &RunId, placed: &api::calcifer::Placed) {
        self.api.calcifer.placed(project, id, placed);
    }

    pub(crate) fn quoted(&self, id: &RunId, quoted: crate::eta::Quoted) {
        self.api.calcifer.quoted(id, quoted);
    }

    /// cozy's home.
    pub(crate) fn home(&self) -> &platform::paths::Home {
        self.api.machines.hubs.home()
    }

    /// cozy's cache folder for this home (`Home::cache_dir`).
    pub(crate) fn cache(&self) -> std::path::PathBuf {
        self.api.machines.hubs.home().cache_dir()
    }

    /// cozy's ffmpeg and ffprobe: the pinned build its install (or Calcifer's start) fetched, else PATH's; never fetched here.
    pub(crate) async fn ffmpeg(&self) -> Result<(PathBuf, PathBuf), Error> {
        let found = crate::tools::ready_ffmpeg(self.api.machines.hubs.home()).await?;
        Ok((found.ffmpeg, found.ffprobe))
    }
}

fn refused(error: crate::Error) -> Error {
    Refusal::from(error).0
}

/// The runs one turn of a walk sends to one machine, which go there in one admission (cl-816): it packs them together, as it
/// quoted them. Each member submits its run or leaves, as it drops; once each has, they go. No clock: every member's send ends.
pub(crate) struct Together {
    api: Arc<Api>,
    project: Arc<super::Project>,
    /// The machine they go to, as their quotes chose it.
    pub on: On,
    members: Mutex<Members>,
    /// Those of them that wait for their prompts' rewrites, which go together too.
    rewritten: OnceLock<Arc<Together>>,
}

#[derive(Default)]
struct Members {
    left: usize,
    runs: Vec<Submitted>,
}

/// A run submitted under its key, and where its answer goes.
type Submitted = (String, SubmitRun, tokio::sync::oneshot::Sender<Result<Run, Error>>);

/// What a member's submit answers when the runs it went with were dropped unsent.
pub(crate) const UNSENT: &str = "run_unsent";

/// One run's place among those that go together, until it submits or leaves.
pub(crate) struct Member {
    held: Mutex<Option<Arc<Together>>>,
    /// The machine it goes to, also once it left them.
    pub(crate) goes: On,
}

impl Together {
    fn new(api: Arc<Api>, project: Arc<super::Project>, on: On) -> Arc<Self> {
        Arc::new(Self { api, project, on, members: Mutex::default(), rewritten: OnceLock::new() })
    }

    pub(crate) fn member(self: &Arc<Self>) -> Member {
        self.members.lock().expect("members lock").left += 1;
        Member { held: Mutex::new(Some(self.clone())), goes: self.on.clone() }
    }

    /// One member submitted `run`, or left: the last sends what was submitted.
    fn left(&self, run: Option<Submitted>) {
        let runs = {
            let mut members = self.members.lock().expect("members lock");
            members.runs.extend(run);
            members.left -= 1;
            match members.left == 0 && !members.runs.is_empty() {
                true => std::mem::take(&mut members.runs),
                false => return,
            }
        };
        let (Ok(_), calcifer) = (tokio::runtime::Handle::try_current(), self.api.calcifer.clone()) else { return };
        // The project's own: stopped with its walk, or a run would be recorded here once the project is open elsewhere and has sent it anew.
        self.project.spawn(async move {
            let (asks, answers): (Vec<_>, Vec<_>) = runs.into_iter().map(|(key, run, answer)| ((key, run), answer)).unzip();
            for (answer, submitted) in answers.into_iter().zip(calcifer.submit_batch(asks).await) {
                let _ = answer.send(submitted.map(|submitted| submitted.run).map_err(refused));
            }
        });
    }
}

impl Member {
    fn take(&self) -> Option<Arc<Together>> {
        self.held.lock().expect("member lock").take()
    }

    /// The machine its run goes to with the others; none once it left them.
    pub(crate) fn on(&self) -> Option<On> {
        self.held.lock().expect("member lock").as_ref().map(|together| together.on.clone())
    }

    /// Leaves the others, which go without it: it waits for an install, and is sent alone once that's done (owner, cl-973).
    pub(crate) fn leave(&self) {
        if let Some(together) = self.take() {
            together.left(None);
        }
    }

    /// Its prompt's rewrite is in line: it goes with those that wait for theirs, and what's ready goes without them (cl-1714).
    pub(crate) fn awaits_rewrite(&self) {
        let mut held = self.held.lock().expect("member lock");
        if let Some(together) = held.take() {
            *held = together.rewritten.get_or_init(|| Together::new(together.api.clone(), together.project.clone(), together.on.clone())).member().take();
            together.left(None);
        }
    }

    /// Submits `run` under `key` with the others: its run, once they all have.
    pub(crate) async fn submit(self, key: &str, run: SubmitRun) -> Result<Run, Error> {
        let unsent = || Error::new(Kind::Unavailable, UNSENT, "The runs it was grouped with were dropped before they were sent.");
        let Some(together) = self.take() else { return Err(unsent()) };
        let (answer, answered) = tokio::sync::oneshot::channel();
        together.left(Some((key.to_owned(), run, answer)));
        answered.await.unwrap_or_else(|_| Err(unsent()))
    }
}

impl Drop for Member {
    fn drop(&mut self) {
        self.leave();
    }
}
