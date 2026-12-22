//! Declared load needs (`Needs`), typed slot facts (`SlotConfig`), adapters (`AdapterRef`,
//! `Loras`, `AdapterUse`, `AdapterSet`), and tokenizer options (`API-REVISION.md` A8 & A9).
//!
//! Strictly `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use cozy_plugin_spec::{InputFieldSchema, SchemaError};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::author::media::{ArtifactRef, Bounded, validate_artifact_id};
use crate::author::net::{AuthorError, AuthorResult};

/// Caller-supplied adapter reference (`API-REVISION.md` A9).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterRef {
    pub artifact: ArtifactRef,
    pub strength: f32,
}

impl AdapterRef {
    pub fn new(artifact: ArtifactRef, strength: f32) -> AuthorResult<Self> {
        if !strength.is_finite() {
            return Err(AuthorError::InvalidOp {
                op: "AdapterRef::new".into(),
                detail: format!("adapter strength must be finite, got {strength}"),
            });
        }
        Ok(Self { artifact, strength })
    }
}

impl InputFieldSchema for AdapterRef {
    fn field_type_json() -> serde_json::Value {
        serde_json::json!({
            "name": "AdapterRef",
            "fields": [
                { "name": "artifact", "type": { "asset": "adapter" } },
                { "name": "strength", "type": "float" }
            ]
        })
    }

    fn parse_wire_field(field: &str, value: serde_json::Value) -> Result<Self, SchemaError> {
        let r: Self = serde_json::from_value(value).map_err(|e| SchemaError::InvalidType {
            field: field.to_owned(),
            message: e.to_string(),
        })?;
        r.validate_field(field)?;
        Ok(r)
    }

    fn validate_field(&self, field: &str) -> Result<(), SchemaError> {
        validate_artifact_id(field, &self.artifact.artifact_id).map_err(|e| {
            SchemaError::Custom {
                field: field.to_owned(),
                message: e.to_string(),
            }
        })?;
        if !self.strength.is_finite() {
            return Err(SchemaError::NonFiniteNumber {
                field: format!("{field}.strength"),
                value: f64::from(self.strength),
            });
        }
        Ok(())
    }
}

/// Public bounded caller LoRA list (`<= 16` adapters) (`API-REVISION.md` A9).
pub type Loras = Bounded<AdapterRef, 16>;

/// Declared adapter binding attached to a role inside `#[entrypoint(needs = ...)]` (`API-REVISION.md` A9).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AdapterUse {
    /// Package-declared adapter slot (e.g. `turbo_lora`, `edit_lora`, `ic_lora`).
    Package { slot: &'static str, strength: f32 },
    /// Caller-supplied runtime LoRAs (`Loras = Bounded<AdapterRef, 16>`).
    Caller(Loras),
}

impl AdapterUse {
    /// Conditionally include this adapter binding when `condition` is true (e.g. `.when(!i.references.is_empty())`).
    #[inline]
    pub fn when(self, condition: bool) -> Option<Self> {
        condition.then_some(self)
    }
}

/// One declared role-to-slot requirement evaluated before Ready (`API-REVISION.md` A8).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RoleNeed {
    pub role: String,
    pub slot: String,
    pub required: bool,
}

/// Pure pre-Load role and adapter declaration returned by `#[entrypoint(needs = f)]` (`API-REVISION.md` A8/A9).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Needs {
    roles: Vec<RoleNeed>,
    adapters: Vec<(String, AdapterUse)>,
}

impl Needs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Require role `role` bound to slot `role`.
    pub fn role(mut self, role: &'static str) -> Self {
        self.roles.push(RoleNeed {
            role: role.to_owned(),
            slot: role.to_owned(),
            required: true,
        });
        self
    }

    /// Require logical `role` bound to physical variant slot `slot` (e.g. `role_as("dit", "full")`).
    pub fn role_as(mut self, role: &'static str, slot: &'static str) -> Self {
        self.roles.push(RoleNeed {
            role: role.to_owned(),
            slot: slot.to_owned(),
            required: true,
        });
        self
    }

    /// Declare an optional role (may be unbound; query via `req.has_role(role)`).
    pub fn optional(mut self, role: &'static str) -> Self {
        self.roles.push(RoleNeed {
            role: role.to_owned(),
            slot: role.to_owned(),
            required: false,
        });
        self
    }

    /// Declare an optional role mapped to an explicit slot name.
    pub fn optional_as(mut self, role: &'static str, slot: &'static str) -> Self {
        self.roles.push(RoleNeed {
            role: role.to_owned(),
            slot: slot.to_owned(),
            required: false,
        });
        self
    }

    /// Attach a package or caller adapter binding to `role` (accepts both `AdapterUse` and
    /// `Option<AdapterUse>` from [`AdapterUse::when`]).
    pub fn adapter(mut self, role: &'static str, adapter: impl Into<Option<AdapterUse>>) -> Self {
        if let Some(use_spec) = adapter.into() {
            self.adapters.push((role.to_owned(), use_spec));
        }
        self
    }

    #[inline]
    pub fn roles(&self) -> &[RoleNeed] {
        &self.roles
    }

    #[inline]
    pub fn adapters(&self) -> &[(String, AdapterUse)] {
        &self.adapters
    }

    pub fn adapters_for_role(&self, role: &str) -> Vec<&AdapterUse> {
        self.adapters
            .iter()
            .filter_map(|(r, a)| (r == role).then_some(a))
            .collect()
    }

    /// Validate that role declarations are unique and every adapter targets a declared role with
    /// finite strengths.
    pub fn validate(&self) -> AuthorResult<()> {
        let mut seen = BTreeSet::new();
        for r in &self.roles {
            if r.role.trim().is_empty() || r.slot.trim().is_empty() {
                return Err(AuthorError::InvalidOp {
                    op: "Needs::validate".into(),
                    detail: "role and slot names must be non-empty".into(),
                });
            }
            if !seen.insert(r.role.as_str()) {
                return Err(AuthorError::InvalidOp {
                    op: "Needs::validate".into(),
                    detail: format!("duplicate role '{}' in Needs", r.role),
                });
            }
        }
        for (role, adapter) in &self.adapters {
            if !seen.contains(role.as_str()) {
                return Err(AuthorError::UnknownSlot { slot: role.clone() });
            }
            match adapter {
                AdapterUse::Package { slot, strength } => {
                    if slot.trim().is_empty() || !strength.is_finite() {
                        return Err(AuthorError::InvalidOp {
                            op: "Needs::validate".into(),
                            detail: format!(
                                "invalid package adapter ({slot:?}, {strength}) on role '{role}'"
                            ),
                        });
                    }
                }
                AdapterUse::Caller(loras) => {
                    for a in loras.as_slice() {
                        if !a.strength.is_finite() {
                            return Err(AuthorError::InvalidOp {
                                op: "Needs::validate".into(),
                                detail: format!(
                                    "non-finite caller LoRA strength {} on role '{role}'",
                                    a.strength
                                ),
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Marker trait for typed slot configuration structs returned by `req.config::<C>(role)?`
/// (`API-REVISION.md` A8). Automatically implemented for all `DeserializeOwned + Send + Sync + 'static`.
pub trait SlotConfig: DeserializeOwned + Send + Sync + 'static {}

impl<T: DeserializeOwned + Send + Sync + 'static> SlotConfig for T {}

/// Verified per-calculation adapter subset constructed by `req.adapter_set(role, names)?` and
/// consumed by `ops.slot_with(role, &set)?` (`API-REVISION.md` A9).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AdapterSet {
    role: String,
    names: Vec<String>,
}

impl AdapterSet {
    pub(crate) fn new(role: String, names: Vec<String>) -> Self {
        Self { role, names }
    }

    #[inline]
    pub fn role(&self) -> &str {
        &self.role
    }

    #[inline]
    pub fn names(&self) -> &[String] {
        &self.names
    }
}

/// Tokenization options passed to `req.tokenize(role, text, opts)` (`API-REVISION.md` A10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TokenizeOpts {
    pub add_special_tokens: bool,
    pub parse_special: bool,
    pub max_tokens: Option<usize>,
    pub pad_to: Option<usize>,
}

impl Default for TokenizeOpts {
    fn default() -> Self {
        Self {
            add_special_tokens: true,
            parse_special: false,
            max_tokens: None,
            pad_to: None,
        }
    }
}
