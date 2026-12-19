//! Named weight-slot container exposed on [`crate::RunCtx::weights`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use strassen::WeightLoader;

use crate::error::{ModelError, Result};

/// One bound model weight slot (e.g., `"transformer"`, `"vae"`, `"text_encoder"`).
#[derive(Clone)]
pub struct BoundWeightSlot {
    pub name: String,
    pub loader: Option<Arc<WeightLoader>>,
    pub path: Option<PathBuf>,
}

impl std::fmt::Debug for BoundWeightSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundWeightSlot")
            .field("name", &self.name)
            .field("has_loader", &self.loader.is_some())
            .field("path", &self.path)
            .finish()
    }
}

/// Named collection of bound weight slots available to a [`crate::ModelPlugin`].
#[derive(Debug, Clone, Default)]
pub struct WeightSlots {
    slots: BTreeMap<String, BoundWeightSlot>,
}

impl WeightSlots {
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a live [`WeightLoader`] under `slot_name`.
    pub fn insert_loader(
        &mut self,
        slot_name: impl Into<String>,
        loader: Arc<WeightLoader>,
    ) -> &mut Self {
        let name = slot_name.into();
        self.slots.insert(
            name.clone(),
            BoundWeightSlot {
                name,
                loader: Some(loader),
                path: None,
            },
        );
        self
    }

    /// Attach a checkpoint path placeholder (useful for offline tests or lazy slots).
    pub fn insert_path(&mut self, slot_name: impl Into<String>, path: PathBuf) -> &mut Self {
        let name = slot_name.into();
        self.slots.insert(
            name.clone(),
            BoundWeightSlot {
                name,
                loader: None,
                path: Some(path),
            },
        );
        self
    }

    /// Whether `slot_name` is bound.
    pub fn has_slot(&self, slot_name: &str) -> bool {
        self.slots.contains_key(slot_name)
    }

    /// Look up a slot's live [`WeightLoader`].
    pub fn loader(&self, slot_name: &str) -> Option<&Arc<WeightLoader>> {
        self.slots.get(slot_name).and_then(|s| s.loader.as_ref())
    }

    /// Require a slot's live [`WeightLoader`], failing loudly if absent.
    pub fn require_loader(&self, slot_name: &str) -> Result<&Arc<WeightLoader>> {
        self.loader(slot_name)
            .ok_or_else(|| ModelError::Weights(format!("required weight slot `{slot_name}` is not loaded")))
    }

    /// Look up an attached filesystem path for `slot_name`, if recorded.
    pub fn path(&self, slot_name: &str) -> Option<&Path> {
        self.slots.get(slot_name).and_then(|s| s.path.as_deref())
    }

    /// Sorted list of all bound slot names.
    pub fn slot_names(&self) -> Vec<&str> {
        self.slots.keys().map(String::as_str).collect()
    }
}
