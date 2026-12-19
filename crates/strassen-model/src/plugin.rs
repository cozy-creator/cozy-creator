//! Acyclic `ModelPlugin` & object-safe `ErasedModelPlugin` traits (`cr-402`).
//!
//! Model crates implement [`ModelPlugin`] cleanly with ZERO dependency on `cozy-runtime`.

#![forbid(unsafe_code)]

use cozy_plugin_spec::{ModelInputs, ModelOutput, ModelSpec};
use serde_json::Value;

use crate::ctx::RunCtx;
use crate::error::{ModelError, Result};

/// Strongly-typed model execution contract implemented by every migrated model crate.
pub trait ModelPlugin: Send + Sync {
    /// Single-source-of-truth `#[derive(ModelInputs)]` schema type for this plugin.
    type Inputs: ModelInputs;

    /// Canonical static specification (`slug`, aliases, entrypoints, slots, canvas/prompting).
    fn spec(&self) -> &'static ModelSpec;

    /// Execute one validated invocation against `ctx`.
    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput>;
}

/// Object-safe erased plugin contract hosted inside `cozy-runtime`'s `PluginRegistry`.
pub trait ErasedModelPlugin: Send + Sync {
    /// Static model specification.
    fn plugin_spec(&self) -> &'static ModelSpec;

    /// Validate wire JSON against the plugin's `ModelInputs` schema, resolve staged inputs, and
    /// execute the plugin.
    fn run_wire(
        &self,
        ctx: &mut RunCtx<'_>,
        entrypoint: &str,
        payload: Value,
    ) -> Result<ModelOutput>;
}

impl<P: ModelPlugin> ErasedModelPlugin for P {
    fn plugin_spec(&self) -> &'static ModelSpec {
        ModelPlugin::spec(self)
    }

    fn run_wire(
        &self,
        ctx: &mut RunCtx<'_>,
        entrypoint: &str,
        payload: Value,
    ) -> Result<ModelOutput> {
        let expected = P::Inputs::ENTRYPOINT;
        if !entrypoint.is_empty() && entrypoint != expected {
            return Err(ModelError::InvalidInput(format!(
                "plugin `{}` does not support entrypoint `{entrypoint}` (expected `{expected}`)",
                self.plugin_spec().id
            )));
        }
        let mut inputs = P::Inputs::from_wire_value(payload)?;
        inputs.resolve_staged(ctx.staged_inputs())?;
        inputs.validate()?;
        self.run(ctx, inputs)
    }
}
