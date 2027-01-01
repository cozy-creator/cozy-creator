//! This computer's settings, as the page and `cozy config` read and change them: `~/.cozy/config.toml`, one key at a time.
use std::sync::Arc;

use api::{
    calcifer::{ConfigSetRequest, ConfigSetResponse, Settings},
    canonical_prompt::EnhancerMode,
    config,
    error::{Error, Kind as ErrorKind},
};

use crate::machines::{Machines, lock};

impl Machines {
    /// Current global prompt enhancement mode (`calcifer.prompt_enhancer`).
    pub(crate) fn prompt_enhancer(&self) -> EnhancerMode {
        lock(&self.prompt_enhancer).clone()
    }

    /// Prompts are rewritten with `mode` from now on. A render that waits for room for another rewriter goes on (cl-1762).
    fn rewrites_with(&self, mode: EnhancerMode) {
        *lock(&self.prompt_enhancer) = mode;
        self.calcifer.machine_changed();
    }

    /// The model every project's assistant answers with from its next message on (`calcifer.assistant`).
    pub(crate) fn assistant(&self) -> String {
        lock(&self.assistant).clone().unwrap_or_else(|| config::ASSISTANT.to_owned())
    }

    /// The most that Cozy's models may take of this computer (`machine.models_budget`). None: nobody has said yet.
    pub(crate) fn models_budget(&self) -> Option<u64> {
        *lock(&self.models_budget)
    }

    /// They may take `most` from now on. A render that waits for that goes on (cl-1762).
    fn models_may_take(&self, most: Option<u64>) {
        *lock(&self.models_budget) = most;
        if let Some((_, host)) = self.local.in_process() {
            host.machine().models_budget(most);
        }
        self.calcifer.machine_changed();
    }

    pub(crate) fn settings(&self) -> Settings {
        let (dev, use_ssh) = *lock(&self.dev_ssh);
        let prompt_enhancer = self.prompt_enhancer();
        let mut cfg = std::fs::read_to_string(self.home.config())
            .ok()
            .and_then(|text| config::Config::parse(&text, &self.home.config().display().to_string()).ok())
            .map(|(cfg, _)| cfg)
            .unwrap_or_default();
        cfg.dev = dev;
        cfg.calcifer.use_ssh = use_ssh;
        cfg.calcifer.prompt_enhancer = Some(prompt_enhancer.clone());
        cfg.calcifer.assistant = lock(&self.assistant).clone();
        let entries = config::list_entries(&self.home, &cfg, false);
        Settings {
            dev,
            use_ssh,
            prompt_enhancer: prompt_enhancer.as_str().to_owned(),
            assistant: self.assistant(),
            entries,
        }
    }

    /// Atomically sets or unsets one key in `config.toml`, applying live settings immediately (`cl-1380`).
    pub(crate) fn patch_setting(&self, ask: &ConfigSetRequest) -> Result<ConfigSetResponse, Error> {
        let (parsed, entry) = config::set_key(&self.home, &ask.key, ask.value.as_deref())?;
        let mut applied_live = entry.applies_live;
        match entry.key.as_str() {
            "calcifer.prompt_enhancer" => {
                self.rewrites_with(parsed.calcifer.prompt_enhancer.unwrap_or_default());
                applied_live = true;
            }
            "calcifer.assistant" => {
                *lock(&self.assistant) = parsed.calcifer.assistant;
                applied_live = true;
            }
            "machine.models_budget" => {
                self.models_may_take(parsed.machine.models_budget);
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
}

/// `GET /v1/settings`.
pub(crate) async fn show(axum::extract::State(api): axum::extract::State<Arc<crate::api::Api>>) -> axum::Json<Settings> {
    axum::Json(api.machines.settings())
}

/// `PATCH /v1/settings`: set or unset a single configuration key in `config.toml`.
pub(crate) async fn patch(
    axum::extract::State(api): axum::extract::State<Arc<crate::api::Api>>,
    axum::Json(ask): axum::Json<ConfigSetRequest>,
) -> Result<axum::Json<ConfigSetResponse>, crate::api::Refusal> {
    if let (Some("calcifer.assistant"), Some(model)) = (config::key_spec(&ask.key).map(|spec| spec.key), &ask.value) {
        crate::project::answers_with(&api, model).map_err(crate::api::Refusal)?;
    }
    let machines = api.machines.clone();
    let rewriter = machines.prompt_enhancer();
    let updated = tokio::task::spawn_blocking(move || machines.patch_setting(&ask))
        .await
        .map_err(|e| crate::api::Refusal(Error::new(ErrorKind::Internal, "settings_write", e.to_string())))?;
    if api.machines.prompt_enhancer() != rewriter {
        crate::project::package_came(&api);
    }
    updated.map(axum::Json).map_err(crate::api::Refusal)
}
