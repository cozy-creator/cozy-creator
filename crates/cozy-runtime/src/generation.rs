//! The settings the worker actually used, carried out with the generated media.
//! Count references after role promotion and input resolution. Dedicated media
//! slots are not prompt references. A non-diffusion operation has zero steps.

use serde_json::{Value, json};

#[derive(Clone, Debug, Default)]
pub(crate) struct Generation {
    pub steps: usize,
    turbo: bool,
    roles: Vec<&'static str>,
    /// Dominant DiT weight encoding, independent of per-op compute precision.
    pub precision: Option<strassen::QuantLane>,
}

impl Generation {
    pub(crate) fn new(refs: usize, edit_first: bool, steps: usize, turbo: bool) -> Self {
        let mut roles = vec!["reference"; refs];
        if edit_first && let Some(first) = roles.first_mut() {
            *first = "edit";
        }
        Self {
            steps,
            turbo,
            roles,
            precision: None,
        }
    }

    pub(crate) fn metadata(&self, width: u32, height: u32) -> Value {
        json!({
            "bound_refs": self.roles.len(),
            "ref_roles": self.roles,
            "resolution": (width > 0 && height > 0).then(|| format!("{width}x{height}")),
            "steps": self.steps,
            "turbo": self.turbo,
            "precision": self.precision,
        })
    }
}
