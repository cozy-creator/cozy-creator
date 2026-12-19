//! Thin `cozy-runtime` `PluginRegistry` + `PluginHost` dispatch layer (`cr-402` S6, `cr-419` Option (a)).
//!
//! Runs cleanly **beside** legacy [`crate::dispatch::ModelFamily`] and [`crate::model_app::AppRegistry`]
//! throughout Waves 1–4 so `rc/0.29.0` stays 100% buildable and shippable on every commit:
//! - Migrated models resolve through [`PluginRegistry`] FIRST (`DispatchRoute::Plugin`).
//! - Not-yet-migrated models fall back to [`ModelFamily`] (`DispatchRoute::LegacyFamily`) until
//!   final Wave 5 (`cr-410`) deletes `ModelFamily` and `*_app.rs`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_plugin_spec::{ModelOutput, ModelSpec};
use serde_json::Value;
use strassen_model::{ErasedModelPlugin, ModelError, ModelPlugin, RunCtx};
use thiserror::Error;

use crate::dispatch::ModelFamily;

/// Typed errors returned by [`PluginRegistry`] and [`PluginHost`].
#[derive(Debug, Error)]
pub enum PluginHostError {
    #[error("plugin `{id}` is already registered in PluginRegistry")]
    DuplicatePlugin { id: String },
    #[error("plugin `{id}` alias `{alias}` collides with already-registered plugin `{existing}`")]
    AliasCollision {
        id: String,
        alias: String,
        existing: String,
    },
    #[error("no ModelPlugin registered for `{query}`")]
    UnknownPlugin { query: String },
    #[error("plugin `{id}` does not declare entrypoint `{entrypoint}`")]
    UnsupportedEntrypoint { id: String, entrypoint: String },
    #[error(transparent)]
    Model(#[from] ModelError),
}

fn normalize_lookup_key(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed.strip_prefix("_/").unwrap_or(trimmed).to_owned()
}

/// Registry mapping canonical [`ModelSpec::id`], short family slugs, and aliases to
/// [`ErasedModelPlugin`] instances (`cr-402` S6).
#[derive(Default)]
pub struct PluginRegistry {
    by_canonical_id: BTreeMap<&'static str, Arc<dyn ErasedModelPlugin>>,
    lookup: BTreeMap<String, &'static str>,
}

impl std::fmt::Debug for PluginRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginRegistry")
            .field("ids", &self.by_canonical_id.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl PluginRegistry {
    /// Construct an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct the default built-in registry of migrated [`ModelPlugin`]s.
    ///
    /// Wave 0 ships empty beside legacy `AppRegistry` / `ModelFamily`; Waves 1–4 add one
    /// `reg.register(...)` line per migrated model crate while deleting its `*_app.rs` wrapper in
    /// the same PR series (`cr-419` Option (a)).
    pub fn default_builtin() -> Self {
        Self::new()
    }

    /// Register a strongly-typed [`ModelPlugin`].
    pub fn register<P: ModelPlugin + 'static>(
        &mut self,
        plugin: P,
    ) -> std::result::Result<(), PluginHostError> {
        self.register_erased(Arc::new(plugin))
    }

    /// Register an erased plugin, refusing duplicate canonical IDs or alias collisions loudly.
    pub fn register_erased(
        &mut self,
        plugin: Arc<dyn ErasedModelPlugin>,
    ) -> std::result::Result<(), PluginHostError> {
        let spec = plugin.plugin_spec();
        if self.by_canonical_id.contains_key(spec.id) {
            return Err(PluginHostError::DuplicatePlugin {
                id: spec.id.to_owned(),
            });
        }

        // Pre-validate all lookup keys (canonical id, short slug, aliases) atomically.
        let mut keys = Vec::with_capacity(2 + spec.aliases.len() * 2);
        keys.push(spec.id.to_owned());
        keys.push(normalize_lookup_key(spec.id));
        for &alias in spec.aliases {
            keys.push(alias.to_owned());
            keys.push(normalize_lookup_key(alias));
        }
        keys.sort();
        keys.dedup();

        for key in &keys {
            if let Some(&existing) = self.lookup.get(key) {
                return Err(PluginHostError::AliasCollision {
                    id: spec.id.to_owned(),
                    alias: key.clone(),
                    existing: existing.to_owned(),
                });
            }
        }

        for key in keys {
            self.lookup.insert(key, spec.id);
        }
        self.by_canonical_id.insert(spec.id, plugin);
        Ok(())
    }

    /// Resolve a registered plugin by canonical `id`, short family name (without `_/`), or alias.
    pub fn resolve(&self, id_or_alias: &str) -> Option<&Arc<dyn ErasedModelPlugin>> {
        let q = id_or_alias.trim();
        if q.is_empty() {
            return None;
        }
        let canonical = self
            .lookup
            .get(q)
            .or_else(|| self.lookup.get(&normalize_lookup_key(q)))?;
        self.by_canonical_id.get(canonical)
    }

    /// Returns `true` if `id_or_alias` resolves to a migrated [`ModelPlugin`].
    pub fn contains(&self, id_or_alias: &str) -> bool {
        self.resolve(id_or_alias).is_some()
    }

    /// Number of registered plugins.
    pub fn len(&self) -> usize {
        self.by_canonical_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_canonical_id.is_empty()
    }

    /// Static [`ModelSpec`]s for all registered plugins in deterministic canonical-ID order.
    pub fn specs(&self) -> Vec<&'static ModelSpec> {
        self.by_canonical_id
            .values()
            .map(|p| p.plugin_spec())
            .collect()
    }

    /// Validate a `cozy.package/1` interface document against a registered plugin's [`ModelSpec`]
    /// at `Load` time before opening checkpoints.
    pub fn validate_package_interface(
        &self,
        id_or_alias: &str,
        interface_doc: &Value,
    ) -> std::result::Result<(), String> {
        let Some(plugin) = self.resolve(id_or_alias) else {
            return Ok(());
        };
        let spec = plugin.plugin_spec();
        let Some(functions) = interface_doc.get("functions").and_then(Value::as_array) else {
            return Ok(());
        };
        for func in functions {
            let Some(ep_name) = func.get("name").and_then(Value::as_str) else {
                continue;
            };
            if ep_name == "quantize" {
                continue;
            }
            let Some(ep_spec) = spec.entrypoint(ep_name) else {
                return Err(format!(
                    "manifest for plugin `{}` declares unknown entrypoint `{ep_name}`",
                    spec.id
                ));
            };
            let Some(inputs) = func.get("inputs").and_then(Value::as_object) else {
                continue;
            };
            for field_name in inputs.keys() {
                if let Some(retired) = ep_spec
                    .retired_fields
                    .iter()
                    .chain(spec.retired_fields.iter())
                    .find(|r| r.name == field_name)
                {
                    return Err(format!(
                        "manifest for plugin `{}` entrypoint `{ep_name}` declares retired field `{field_name}`: {}",
                        spec.id, retired.reason
                    ));
                }
                let accepted = ep_spec
                    .fields
                    .iter()
                    .any(|f| f.name == field_name || f.aliases.contains(&field_name.as_str()));
                if !accepted {
                    return Err(format!(
                        "manifest for plugin `{}` entrypoint `{ep_name}` declares field `{field_name}` not accepted by its ModelInputs schema",
                        spec.id
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Dispatch route chosen by [`PluginHost::resolve_route`].
pub enum DispatchRoute {
    /// Migrated `ModelPlugin` served by [`PluginRegistry`].
    Plugin(Arc<dyn ErasedModelPlugin>),
    /// Not-yet-migrated model served by legacy [`ModelFamily`] dispatch until `cr-410`.
    LegacyFamily(ModelFamily),
}

impl std::fmt::Debug for DispatchRoute {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Plugin(p) => f.debug_tuple("Plugin").field(&p.plugin_spec().id).finish(),
            Self::LegacyFamily(fam) => f.debug_tuple("LegacyFamily").field(fam).finish(),
        }
    }
}

/// Thin runtime plugin host sitting beside legacy [`ModelFamily`] dispatch (`cr-402` S6, `cr-419`).
#[derive(Debug, Default)]
pub struct PluginHost {
    registry: PluginRegistry,
}

impl PluginHost {
    pub fn new(registry: PluginRegistry) -> Self {
        Self { registry }
    }

    pub fn default_builtin() -> Self {
        Self::new(PluginRegistry::default_builtin())
    }

    #[inline]
    pub fn registry(&self) -> &PluginRegistry {
        &self.registry
    }

    #[inline]
    pub fn registry_mut(&mut self) -> &mut PluginRegistry {
        &mut self.registry
    }

    /// Resolve a target model identifier: checks [`PluginRegistry`] FIRST, falling back cleanly
    /// to [`ModelFamily::from_slug`] for not-yet-migrated models.
    pub fn resolve_route(&self, id_or_family: &str) -> Option<DispatchRoute> {
        if let Some(plugin) = self.registry.resolve(id_or_family) {
            return Some(DispatchRoute::Plugin(Arc::clone(plugin)));
        }
        let short = normalize_lookup_key(id_or_family);
        ModelFamily::from_slug(&short).map(DispatchRoute::LegacyFamily)
    }

    /// Execute a registered [`ModelPlugin`] with wire JSON payload validation and staged input
    /// resolution.
    pub fn invoke(
        &self,
        id_or_alias: &str,
        entrypoint: &str,
        payload: Value,
        ctx: &mut RunCtx<'_>,
    ) -> std::result::Result<ModelOutput, PluginHostError> {
        let plugin = self
            .registry
            .resolve(id_or_alias)
            .ok_or_else(|| PluginHostError::UnknownPlugin {
                query: id_or_alias.to_owned(),
            })?;
        let spec = plugin.plugin_spec();
        if !entrypoint.is_empty() && spec.entrypoint(entrypoint).is_none() {
            return Err(PluginHostError::UnsupportedEntrypoint {
                id: spec.id.to_owned(),
                entrypoint: entrypoint.to_owned(),
            });
        }
        Ok(plugin.run_wire(ctx, entrypoint, payload)?)
    }
}

#[cfg(test)]
mod tests {
    use cozy_plugin_spec::{
        ImageArtifact, ImageFormat, ModelInputs, OutputKind, PromptingSpec, RuntimeKind,
        entrypoint_spec,
    };
    use serde_json::json;
    use strassen_model::LocalRunHarness;

    use super::*;

    #[derive(ModelInputs)]
    #[cozy(
        entrypoint = "generate",
        summary = "Test migrated plugin",
        retired("legacy_knob" => "Removed in v1")
    )]
    struct MigratedTestInputs {
        prompt: String,
        #[cozy(default = 4, range(1..=16))]
        steps: u32,
    }

    const TEST_ENTRYPOINTS: &[cozy_plugin_spec::EntrypointSpec] =
        &[entrypoint_spec::<MigratedTestInputs>(OutputKind::Image)];

    const TEST_SPEC: ModelSpec = ModelSpec {
        id: "_/flux3-klein",
        aliases: &["flux-3-klein"],
        release: "0.29.0",
        revision: 1,
        updated_at: "2026-12-18",
        title: "Test Migrated Plugin",
        summary: "Verifies PluginRegistry takes precedence over legacy ModelFamily",
        runtime: RuntimeKind::Strassen,
        family: "",
        application: "",
        entrypoints: TEST_ENTRYPOINTS,
        slots: &[],
        parallel_degrees: &[1],
        canvas: None,
        prompting: PromptingSpec {
            dialect: "plain",
            edit_first: false,
            native_rewriter: None,
            supports_negative: false,
        },
        prompting_profiles: &[],
        recipes: &[],
        retired_fields: &[],
    };

    struct TestMigratedPlugin;

    impl ModelPlugin for TestMigratedPlugin {
        type Inputs = MigratedTestInputs;

        fn spec(&self) -> &'static ModelSpec {
            &TEST_SPEC
        }

        fn run(
            &self,
            _ctx: &mut RunCtx<'_>,
            inputs: Self::Inputs,
        ) -> strassen_model::Result<ModelOutput> {
            let MigratedTestInputsFields { prompt, steps } = inputs.into_fields();
            Ok(ModelOutput::Image(ImageArtifact {
                id: format!("img-steps-{steps}"),
                format: ImageFormat::Png,
                width: 64,
                height: 64,
                seed: None,
                prompt: Some(prompt),
                byte_len: 128,
                sha256: None,
            }))
        }
    }

    #[test]
    fn plugin_host_prefers_migrated_plugin_and_falls_back_to_legacy_model_family() {
        let mut reg = PluginRegistry::new();
        reg.register(TestMigratedPlugin).unwrap();
        // Duplicate registration fails loudly.
        assert!(matches!(
            reg.register(TestMigratedPlugin),
            Err(PluginHostError::DuplicatePlugin { .. })
        ));

        let host = PluginHost::new(reg);

        // Migrated slug & alias resolve to `DispatchRoute::Plugin` BEFORE `ModelFamily`.
        assert!(matches!(
            host.resolve_route("flux3-klein"),
            Some(DispatchRoute::Plugin(p)) if p.plugin_spec().id == "_/flux3-klein"
        ));
        assert!(matches!(
            host.resolve_route("flux-3-klein"),
            Some(DispatchRoute::Plugin(p)) if p.plugin_spec().id == "_/flux3-klein"
        ));

        // Unmigrated model slugs fall back cleanly to `ModelFamily`.
        assert!(matches!(
            host.resolve_route("sdxl"),
            Some(DispatchRoute::LegacyFamily(ModelFamily::Sdxl))
        ));
        assert!(matches!(
            host.resolve_route("_/flux2"),
            Some(DispatchRoute::LegacyFamily(ModelFamily::Flux2))
        ));
        assert!(host.resolve_route("nonexistent-model").is_none());

        // Wire invoke succeeds on valid input and rejects retired / unknown keys loudly.
        let mut harness = LocalRunHarness::new();
        {
            let mut ctx = harness.ctx().unwrap();
            let out = host
                .invoke(
                    "flux-3-klein",
                    "generate",
                    json!({ "prompt": "sunrise over ocean", "steps": 6 }),
                    &mut ctx,
                )
                .unwrap();
            assert!(matches!(out, ModelOutput::Image(img) if img.id == "img-steps-6"));

            let retired_err = host
                .invoke(
                    "flux3-klein",
                    "generate",
                    json!({ "prompt": "test", "legacy_knob": 1 }),
                    &mut ctx,
                )
                .unwrap_err();
            assert!(retired_err.to_string().contains("Removed in v1"));
        }

        // Manifest load-time validation accepts valid schema and refuses unknown/retired fields.
        assert!(
            host.registry()
                .validate_package_interface(
                    "flux3-klein",
                    &json!({
                        "functions": [
                            { "name": "generate", "inputs": { "prompt": {}, "steps": {} } },
                            { "name": "quantize", "inputs": { "recipe": {} } }
                        ]
                    })
                )
                .is_ok()
        );
        assert!(
            host.registry()
                .validate_package_interface(
                    "flux3-klein",
                    &json!({
                        "functions": [
                            { "name": "generate", "inputs": { "prompt": {}, "bogus_field": {} } }
                        ]
                    })
                )
                .is_err()
        );
    }
}
