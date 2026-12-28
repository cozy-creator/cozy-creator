//! Anonymous performance data (cl-1006, Paul 11-15): each run of one of Cozy's own functions on any machine, local, added or rented, goes
//! to the Hub for troubleshooting and usage: its function, versions, models, GPU, host, size, times, memory pressure, kernels, outcome
//! and how it failed, as codes. Never its inputs, outputs, paths, keys or messages, nor a name that a person gave: every word in a report
//! is one that this program knows (`LANES` and those after it), a model that isn't known here as public goes as `private`, and a run of a person's own
//! package or in an encrypted project isn't reported at all. It goes with no credential, over connections of its own, under a random install ID this computer made (`calcifer/report-id`), never the account's or machine's.
//! Off (`calcifer.send_performance_data = false`, the page's Settings, `cozy config set`): nothing is queued or sent and the ID is
//! deleted, so turning it on again makes a new one. Sending is off every run's path: reports wait in memory and go together, 64 at
//! once or 10 minutes after the first, and a batch the Hub doesn't take is dropped.
use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use api::{
    calcifer::{ConfigSetRequest, ConfigSetResponse, Kind, Settings},
    canonical_prompt::EnhancerMode,
    config,
    error::{Error, Kind as ErrorKind},
    machine::{self as v1, JobSize},
};
use ::api::hub::{
    Client, Credential,
    types::{
        ReportedFailure, ReportedGpu, ReportedModel, ReportedSize, ReportedSoftware, ReportedTiming, RunReport,
        RunReports,
    },
};
use platform::paths::Home;
use serde_json::Value;

use crate::{
    eta::Took,
    machines::{Machines, lock},
    slow::SLOW_RUN,
    store::RunRow,
};

/// The most reports one request carries, as the Hub takes them.
const BATCH: usize = 64;
/// The most waiting: past it, the oldest is dropped.
const HELD: usize = 256;
/// From a batch's first report to its sending.
const WAIT: Duration = Duration::from_secs(600);

/// Whether reports are sent, the install ID they go under, and those waiting.
pub(crate) struct Reports {
    send: AtomicBool,
    prompt_enhancer: Mutex<EnhancerMode>,
    hub: config::Origin,
    /// Its own connections: none a signed-in call used.
    http: reqwest::Client,
    wait: Duration,
    /// `calcifer/report-id`: 32 random hex digits, made with the first report sent.
    id_path: PathBuf,
    id: Mutex<Option<String>>,
    waiting: Mutex<Waiting>,
}

#[derive(Default)]
struct Waiting {
    runs: Vec<RunReport>,
    /// A sending is due.
    timed: bool,
}

impl Reports {
    pub(crate) fn new(config: &config::Config, home: &Home) -> Self {
        let send = config.calcifer.send_performance_data.unwrap_or(true);
        let prompt_enhancer = config.calcifer.prompt_enhancer.clone().unwrap_or_default();
        let id_path = home.calcifer().join("report-id");
        if !send {
            let _ = std::fs::remove_file(&id_path);
        }
        Self {
            send: AtomicBool::new(send),
            prompt_enhancer: Mutex::new(prompt_enhancer),
            hub: config.hub_url.clone(),
            http: ::api::hub::http(None).expect("the webpki roots alone"),
            wait: config.calcifer.report_seconds.map_or(WAIT, |s| Duration::from_secs(s.into())),
            id_path,
            id: Mutex::default(),
            waiting: Mutex::default(),
        }
    }

    /// The install ID, made and kept the first time; None when it can't be kept (the report goes without one).
    fn install(&self) -> Option<String> {
        let mut id = lock(&self.id);
        if id.is_none() {
            let kept = std::fs::read_to_string(&self.id_path).ok().map(|text| text.trim().to_owned()).filter(|text| install_id(text));
            *id = kept.or_else(|| {
                let mut bytes = [0u8; 16];
                getrandom::fill(&mut bytes).ok()?;
                let made = hex::encode(bytes);
                platform::durable::replace(&self.id_path, made.as_bytes(), 0o600).ok()?;
                Some(made)
            });
        }
        id.clone()
    }

    /// Forgets the install ID: the next report, once it's on again, goes under a new one.
    fn forget(&self) {
        *lock(&self.id) = None;
        let _ = std::fs::remove_file(&self.id_path);
    }
}

impl Machines {
    /// Current global prompt enhancement mode (`calcifer.prompt_enhancer`).
    pub(crate) fn prompt_enhancer(&self) -> EnhancerMode {
        lock(&self.reports.prompt_enhancer).clone()
    }

    /// Prompts are rewritten with `mode` from now on. A render that waits for room for another rewriter goes on (cl-1762).
    fn rewrites_with(&self, mode: EnhancerMode) {
        *lock(&self.reports.prompt_enhancer) = mode;
        self.calcifer.machine_changed();
    }

    pub(crate) fn settings(&self) -> Settings {
        let (dev, use_ssh) = *lock(&self.dev_ssh);
        let send_performance_data = self.reports.send.load(Ordering::Relaxed);
        let prompt_enhancer = self.prompt_enhancer();
        let mut cfg = std::fs::read_to_string(self.home.config())
            .ok()
            .and_then(|text| config::Config::parse(&text, &self.home.config().display().to_string()).ok())
            .map(|(cfg, _)| cfg)
            .unwrap_or_default();
        cfg.dev = dev;
        cfg.calcifer.use_ssh = use_ssh;
        cfg.calcifer.send_performance_data = Some(send_performance_data);
        cfg.calcifer.prompt_enhancer = Some(prompt_enhancer.clone());
        let entries = config::list_entries(&self.home, &cfg, false);
        Settings {
            send_performance_data,
            dev,
            use_ssh,
            prompt_enhancer: prompt_enhancer.as_str().to_owned(),
            entries,
        }
    }

    /// Changes this computer's settings: written to config.toml first, so a Calcifer started next keeps them. Turned off, what
    /// waits is dropped and the install ID deleted.
    pub(crate) fn change_settings(&self, settings: &Settings) -> Result<Settings, Error> {
        config::validate_dev_ssh(settings.dev, settings.use_ssh)?;
        let next_enhancer = if settings.prompt_enhancer.trim().is_empty() {
            None
        } else {
            let parsed = EnhancerMode::parse_strict(&settings.prompt_enhancer).ok_or_else(|| {
                Error::new(
                    ErrorKind::Usage,
                    "config_invalid",
                    format!(
                        "`prompt_enhancer`: expected \"qwen4\", \"official\", \"off\", or \"<org>/<pkg>/<fn>\" (got {:?})",
                        settings.prompt_enhancer
                    ),
                )
            })?;
            Some(parsed)
        };
        config::set_calcifer_settings(
            &self.home,
            settings.send_performance_data,
            settings.dev,
            settings.use_ssh,
        )?;
        if let Some(mode) = next_enhancer {
            config::set_prompt_enhancer(&self.home, &mode)?;
            self.rewrites_with(mode);
        }
        self.reports.send.store(settings.send_performance_data, Ordering::Relaxed);
        *lock(&self.dev_ssh) = (settings.dev, settings.use_ssh);
        if !settings.send_performance_data {
            *lock(&self.reports.waiting) = Waiting::default();
            self.reports.forget();
        }
        Ok(self.settings())
    }

    /// Atomically sets or unsets one key in `config.toml`, applying live settings immediately (`cl-1380`).
    pub(crate) fn patch_setting(&self, ask: &ConfigSetRequest) -> Result<ConfigSetResponse, Error> {
        let (parsed, entry) = config::set_key(&self.home, &ask.key, ask.value.as_deref())?;
        let mut applied_live = entry.applies_live;
        match entry.key.as_str() {
            "calcifer.send_performance_data" => {
                let send = parsed.calcifer.send_performance_data.unwrap_or(true);
                self.reports.send.store(send, Ordering::Relaxed);
                if !send {
                    *lock(&self.reports.waiting) = Waiting::default();
                    self.reports.forget();
                }
                applied_live = true;
            }
            "calcifer.prompt_enhancer" => {
                self.rewrites_with(parsed.calcifer.prompt_enhancer.unwrap_or_default());
                applied_live = true;
            }
            "dev" | "calcifer.use_ssh" => {
                *lock(&self.dev_ssh) = (parsed.dev, parsed.calcifer.use_ssh);
                applied_live = true;
            }
            _ => {}
        }
        Ok(ConfigSetResponse { entry, applied_live })
    }

    /// Queues a settled run's report, unless performance data is off or the run is not one to report.
    pub(crate) fn report_run(self: &Arc<Self>, row: &RunRow, outcome: &v1::Outcome) {
        if !self.reports.send.load(Ordering::Relaxed) {
            return;
        }
        if row.project_root.as_deref().is_some_and(crate::project::vault::encrypted) || crate::project::vault::encrypted(&row.out_dir) {
            return;
        }
        let frame = row.machine.as_deref().and_then(|machine| self.frame(machine));
        let public = |model: &str, release: &str| row.hub.as_ref().is_some_and(|hub| crate::access::said_public(hub, model, release));
        let Some(run) = report(row, outcome, frame.as_ref(), &public) else { return };
        let due = {
            let mut waiting = lock(&self.reports.waiting);
            if waiting.runs.len() >= HELD {
                waiting.runs.remove(0);
            }
            waiting.runs.push(run);
            let due = match (waiting.runs.len() >= BATCH, waiting.timed) {
                (true, _) => Some(Duration::ZERO),
                (false, false) => Some(self.reports.wait),
                (false, true) => None,
            };
            waiting.timed |= due.is_some();
            due
        };
        if let Some(wait) = due {
            let me = self.clone();
            self.spawn(async move {
                tokio::time::sleep(wait).await;
                me.send_reports().await;
            });
        }
    }

    async fn send_reports(self: Arc<Self>) {
        let runs = {
            let mut waiting = lock(&self.reports.waiting);
            waiting.timed = false;
            std::mem::take(&mut waiting.runs)
        };
        if runs.is_empty() || !self.reports.send.load(Ordering::Relaxed) {
            return;
        }
        let me = self.clone();
        let install = tokio::task::spawn_blocking(move || me.reports.install()).await.ok().flatten().unwrap_or_default();
        let client = Client::connect(&self.reports.hub, self.reports.http.clone(), Credential::Anonymous);
        for batch in runs.chunks(BATCH) {
            if let Err(e) = client.report_runs(&RunReports { install: install.clone(), runs: batch.to_vec() }).await {
                tracing::debug!(runs = runs.len(), "run reports dropped: {e}");
                return;
            }
        }
    }
}

/// What a model or LoRA goes as that isn't known here as public.
const PRIVATE: &str = "private";
/// What a failure goes as that isn't one of `ERRORS`.
const OTHER: &str = "other";

/// The words a report may hold: whatever else a run says of itself isn't sent.
const LANES: &[&str] = &[
    "bf16", "bf16-full", "f16", "f32", "fp16", "fp32", "fp8", "int8", "nvfp4", "q3_k", "q4_0", "q4_1", "q4_k", "q5_0", "q5_1", "q5_k", "q6_k",
    "q8_0", "w4a8",
];
const KERNELS: &[&str] = &[
    "attention.exact_layer", "attention.fallback", "attention.prefix_exact", "attention.selected", "gemm.fallback", "gemm.selected",
    "kernel.cudnn_cache", "kernel.planned", "kernel.step_graph", "kernel.varena", "kernel.vram",
];
const STAGES: &[&str] = &[
    "SeedVR2 VAE decode", "SeedVR2 VAE encode", "SeedVR2 denoise", "answering", "compositing", "decoding", "decoding video", "denoising",
    "encoding prompt", "encoding reference images", "encoding_draft", "matching colors", "muxing", "reading picture", "reading the prompt",
    "saving picture", "segmenting", "upscaling", "upscaling_latents",
];
const WARNINGS: &[&str] = &["gpu_throttled", "input_limit", "output_unlisted", "runtime_without_kernels", SLOW_RUN];
const ERRORS: &[&str] = &[
    "binary_incompatible", "binary_unrecoverable", "canceled", "capacity_exhausted", "cuda_context_poisoned", "cuda_kernels_unavailable",
    "device_out_of_memory", "execution_failed", "executor_crashed", "executor_invalidated", "file_missing", "gpu_driver_wedged",
    "gpu_handover_failed", "gpu_reacquire_failed", "gpus_unusable", "host_out_of_memory", "invalid_input", "invalid_request", "load_failed",
    "load_refused", "machine_disk_failed", "machine_disk_full", "machine_lost", "media_failed", "missing_weights", "native_executor_missing",
    "no_progress", "object_length_exceeded", "output_write_failed", "prepare_refused", "ram_taken", "request_refused", "result_custody_failed",
    "runtime_error", "sidecar_abi_mismatch", "text_encoder_failed", "unsupported",
];
const SYSTEMS: &[&str] = &[
    "AlmaLinux", "Amazon Linux", "Arch Linux", "CentOS Stream", "Debian GNU/Linux", "EndeavourOS", "Fedora Linux", "Linux Mint", "Manjaro Linux",
    "NixOS", "Pop!_OS", "Red Hat Enterprise Linux", "Rocky Linux", "SteamOS", "Ubuntu", "Zorin OS", "linux", "macos", "openSUSE Leap",
    "openSUSE Tumbleweed", "windows",
];
const PLATFORMS: &[&str] = &["linux/aarch64", "linux/x86_64", "macos/aarch64", "macos/x86_64", "windows/aarch64", "windows/x86_64"];

/// `text` if it's one of `known`, else nothing.
fn one_of(known: &[&str], text: &str) -> String {
    known.iter().find(|word| **word == text).map(|word| (*word).to_owned()).unwrap_or_default()
}

/// Each of `said` that's one of `known`, once.
fn those_of<'a>(known: &[&str], said: impl Iterator<Item = &'a str>) -> Vec<String> {
    said.filter(|word| known.contains(word)).map(str::to_owned).collect::<std::collections::BTreeSet<_>>().into_iter().collect()
}

/// A system and its version (`Ubuntu 24.04 (7.0)`): a name of `SYSTEMS` with nothing behind it but numbers.
fn system(text: &str) -> String {
    let named = |name: &&&str| text.strip_prefix(**name).is_some_and(|rest| rest.chars().all(|c| c.is_ascii_digit() || " .()".contains(c)));
    SYSTEMS.iter().find(named).map(|_| text.to_owned()).unwrap_or_default()
}

/// A version of Cozy or a part of it (`0.30.0-rc.768+g61fd24f7`, `cozy-runtime/0.30.0`) by its number alone: what's behind the `+` is
/// whatever its builder wrote.
fn version(text: &str) -> String {
    let text = text.strip_prefix("cozy-runtime/").unwrap_or(text);
    let number = text.split('+').next().unwrap_or_default();
    let (release, pre) = number.split_once('-').unwrap_or((number, ""));
    let digits = |text: &str| !text.is_empty() && text.chars().all(|c| c.is_ascii_digit() || c == '.');
    let known = pre.is_empty() || pre == "dev" || pre.strip_prefix("rc.").is_some_and(digits);
    (digits(release) && known).then(|| number.to_owned()).unwrap_or_default()
}

/// A settled run as its report says it: a call of one of Cozy's own functions that ran on its machine. None for any other. `public`: whether
/// the Hub said here that a model's release is public.
fn report(row: &RunRow, outcome: &v1::Outcome, frame: Option<&v1::StatusFrame>, public: &dyn Fn(&str, &str) -> bool) -> Option<RunReport> {
    let Some(v1::Source::Release(release)) = &row.spec.source else { return None };
    if row.kind != Kind::Call || outcome.memoized || outcome.execution_ms == 0 {
        return None;
    }
    let own = ::api::builtins::find(&release.package)?;
    let function = own.spec.entrypoints.iter().find(|entrypoint| entrypoint.name == row.spec.entrypoint)?;
    let outcome_name = one_of(&["succeeded", "failed", "canceled"], &outcome.status);
    if outcome_name.is_empty() {
        return None;
    }
    // Of a machine's own, its target says which release that is, or nothing does.
    let ran = match release.release.as_str() {
        "" => version(row.target.rsplit_once('@').map_or("", |(_, at)| at)),
        named => version(named),
    };
    if ran.is_empty() {
        return None;
    }
    let measured: Value = outcome.measurements.as_ref().and_then(|m| serde_json::from_str(m.get()).ok()).unwrap_or_default();
    let payload: Value = row.spec.payload.as_ref().and_then(|p| serde_json::from_str(p.get()).ok()).unwrap_or_default();
    let job = JobSize::of(&payload);
    let pixels = |key: &str| payload.get(key).and_then(Value::as_u64).filter(|n| *n > 0);
    let said = |value: &Value| version(value.as_str().unwrap_or_default());
    let gib = |bytes: u64| (bytes > 0).then(|| (bytes as f64 / GIB).round() as u32);
    let software = &measured["software"];
    let construction = &measured["execution"]["construction"];
    let warm = warm(row, &measured);
    let took = row.started_at_ms.and_then(|started| Took::of("", started, outcome, None));
    let steps = took.as_ref().and_then(|took| {
        let main = took.stages.iter().filter_map(|stage| stage.steps.map(|steps| (stage.ms, steps))).max_by(|a, b| a.0.total_cmp(&b.0));
        main.map(|(_, steps)| steps)
    });
    let peak = measured["memory"]["driver"].as_array().into_iter().flatten().filter_map(|gpu| gpu["peak_bytes"].as_u64()).max();
    let gpu = frame.and_then(|frame| {
        let first = frame.gpus.first()?;
        // As its driver names the product.
        let name = if outcome.gpu.is_empty() { first.name.clone() } else { outcome.gpu.clone() };
        let plain = |text: &str, more: &str| text.len() <= 64 && text.chars().all(|c| c.is_ascii_alphanumeric() || more.contains(c));
        ((name.starts_with("NVIDIA ") || name.starts_with("Apple ")) && plain(&name, " -()/")).then(|| ReportedGpu {
            name,
            count: u32::try_from(frame.gpus.len()).unwrap_or(u32::MAX),
            memory_gib: gib(first.memory_bytes),
            limit_gib: gib(first.memory_limit_bytes),
            driver: version(&first.driver),
            family: first.family.strip_prefix("sm").filter(|sm| sm.chars().all(|c| c.is_ascii_digit())).map(|_| first.family.clone()).unwrap_or_default(),
        })
    });
    let warnings = those_of(WARNINGS, row.warnings.iter().map(|warning| warning.code.as_str()));
    let error_code = match outcome.reason.as_ref().map(|reason| one_of(ERRORS, &reason.code)) {
        None => String::new(),
        Some(code) if code.is_empty() => OTHER.to_owned(),
        Some(code) => code,
    };
    let failure = match outcome_name.as_str() {
        "succeeded" => ReportedFailure::default(),
        _ => ReportedFailure {
            oom: match error_code.as_str() {
                "device_out_of_memory" => "device",
                "host_out_of_memory" => "host",
                _ => "",
            }
            .to_owned(),
            stage: took.as_ref().and_then(|took| took.stages.last()).map(|stage| one_of(STAGES, &stage.name)).unwrap_or_default(),
        },
    };
    let slots = function.slots.unwrap_or(own.spec.slots);
    let model = |ran: &Value| {
        let text = |key: &str| ran[key].as_str().unwrap_or_default();
        let known = |model: &str, release: &str| ::api::builtins::reads_by_default(model) || public(model, release);
        let adapters = ran["adapters"].as_array().into_iter().flatten().filter_map(|adapter| adapter["model"].as_str()).take(16);
        let (named, release) = (text("repository"), text("release"));
        let slot = slots.iter().find(|slot| slot.name == text("slot")).map(|slot| slot.name.to_owned()).unwrap_or_default();
        let adapters = adapters.map(|adapter| {
            let (model, release) = adapter.split_once('@').unwrap_or((adapter, ""));
            if known(model, release) { adapter.to_owned() } else { PRIVATE.to_owned() }
        });
        ReportedModel {
            slot,
            adapters: adapters.collect(),
            ..match known(named, release) {
                true => ReportedModel {
                    model: named.to_owned(), release: version(release), lane: one_of(LANES, text("lane")), precision: one_of(LANES, text("precision")),
                    ..Default::default()
                },
                false => ReportedModel { model: PRIVATE.to_owned(), ..Default::default() },
            }
        }
    };
    let ran_on = |node: &dyn Fn(&v1::NodeStatus) -> String| frame.map(|frame| node(&frame.node)).unwrap_or_default();
    Some(RunReport {
        function: format!("{}/{}", own.package, function.name),
        release: ran,
        lane: one_of(LANES, &row.spec.lane),
        models: measured["models"].as_array().into_iter().flatten().map(model).take(16).collect(),
        software: ReportedSoftware {
            cozy: version(::api::VERSION),
            engine: Some(ran_on(&|node| version(&node.version))).filter(|v| !v.is_empty()).unwrap_or_else(|| said(&software["engine"])),
            runtime: said(&software["runtime"]),
            tensorfs: said(&software["tensorfs"]),
        },
        os: ran_on(&|node| one_of(PLATFORMS, &node.platform)),
        os_release: ran_on(&|node| system(&node.os_release)),
        host_memory_gib: frame.and_then(|frame| gib(frame.node.memory_bytes)),
        width: measured["execution"]["degree"].as_u64().and_then(|d| u32::try_from(d).ok()).unwrap_or(1).max(1),
        gpu,
        size: ReportedSize {
            megapixels: job.get("megapixels"),
            width: pixels("width"),
            height: pixels("height"),
            frames: job.get("frames").map(|n| n as u64),
            steps: job.get("steps").map(|n| n as u64),
            tokens: job.get("tokens").map(|n| n as u64),
            seconds: job.get("seconds"),
            refs: job.refs.map(u64::from),
        },
        timing: ReportedTiming {
            total_ms: outcome.execution_ms,
            lead_ms: took.as_ref().map(|took| took.lead_ms.round() as u64),
            load_ms: construction["prepare_ms"].as_f64().filter(|_| warm == Some(false)).map(|ms| ms.round() as u64),
            steps: steps.map(|s| s.count),
            step1_ms: steps.map(|s| s.first_ms),
            steady_ms: steps.map(|s| s.steady_ms),
            warm,
            peak_vram_gib: peak.map(|bytes| (bytes as f64 / GIB * 10.0).round() / 10.0),
        },
        kernels: those_of(KERNELS, measured["observations"].as_array().into_iter().flatten().filter_map(|row| row["name"].as_str())),
        slow: warnings.iter().any(|code| code == SLOW_RUN),
        warnings,
        outcome: outcome_name,
        error_code,
        failure,
    })
}

const GIB: f64 = (1u64 << 30) as f64;

fn install_id(text: &str) -> bool {
    text.len() == 32 && text.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

/// `GET /v1/settings`.
pub(crate) async fn show(axum::extract::State(api): axum::extract::State<Arc<crate::api::Api>>) -> axum::Json<Settings> {
    axum::Json(api.machines.settings())
}

/// `PUT /v1/settings`: the whole of them.
pub(crate) async fn change(
    axum::extract::State(api): axum::extract::State<Arc<crate::api::Api>>,
    axum::Json(settings): axum::Json<Settings>,
) -> Result<axum::Json<Settings>, crate::api::Refusal> {
    let machines = api.machines.clone();
    let changed = tokio::task::spawn_blocking(move || machines.change_settings(&settings))
        .await
        .map_err(|e| crate::api::Refusal(Error::new(ErrorKind::Internal, "settings_write", e.to_string())))?;
    changed.map(axum::Json).map_err(crate::api::Refusal)
}

/// `PATCH /v1/settings`: set or unset a single configuration key in `config.toml`.
pub(crate) async fn patch(
    axum::extract::State(api): axum::extract::State<Arc<crate::api::Api>>,
    axum::Json(ask): axum::Json<ConfigSetRequest>,
) -> Result<axum::Json<ConfigSetResponse>, crate::api::Refusal> {
    let machines = api.machines.clone();
    let updated = tokio::task::spawn_blocking(move || machines.patch_setting(&ask))
        .await
        .map_err(|e| crate::api::Refusal(Error::new(ErrorKind::Internal, "settings_write", e.to_string())))?;
    updated.map(axum::Json).map_err(crate::api::Refusal)
}

/// Whether a settled run was warm, by its measurements (`measured`): its executor was prepared before it started. None: they don't say.
pub(crate) fn warm(row: &RunRow, measured: &Value) -> Option<bool> {
    let prepared = measured["execution"]["construction"]["prepared_unix_ms"].as_f64().filter(|at| *at > 0.0);
    prepared.zip(row.started_at_ms).map(|(at, started)| at <= started as f64)
}
