//! Single authoritative policy for automatic prompt enhancement across Canvas, CLI, API, and
//! agent runs (`cl-1425`, `cl-1426`, `cl-1428`, Owner decision 2026-12-18).
//!
//! Routing rules:
//! 1. `Off` (`--no-enhance`, `--raw`, `rewriter: "off"|"raw"|"none"`) -> disabled; 0 enhancer calls.
//! 2. Ineligible tool (non-prompt / utility / VLM / `cozy/*` / `quantize` / `upscale` / `think` /
//!    `retake`) -> skipped unless user explicitly passed a non-auto override, in which case we
//!    refuse cleanly rather than silently running an enhancer on a utility tool.
//! 3. `Auto` (default when unset / `"auto"` / `"default"`):
//!    - Official native enhancer when the resolved tool declares one (via `ModelSpec` / `cozy.package/1`).
//!    - Generic Qwen-4 (`qwen4/ask`) with the tool's prompt profile when no native enhancer is
//!      declared (e.g., MiniMax H3 **video**, SDXL, FLUX.2, Anima).
//! 4. `Native` -> requires a declared native enhancer; returns `rewriter_unsupported` otherwise.
//! 5. `Qwen4` -> explicit generic Qwen-4 even if the tool also declares a native enhancer.
//! 6. `Explicit(model_ref)` -> explicit user-selected VLM checkpoint.
//!
//! Runtime failures of a configured enhancer are NEVER silently turned into a fallback or raw run.

use ::api::{
    calcifer::tool::{self, Tool, ToolRewriter},
    error::{Error, Kind},
    model_ref::{self, ModelRef},
    registry::Registry,
};

/// Parsed user/node/request preference for prompt enhancement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum EnhancementChoice {
    /// Default policy: official native enhancer when declared, else Qwen-4 on eligible tools.
    Auto,
    /// Explicit opt-out (`"off"`, `"raw"`, `"none"`, or `--no-enhance`). Zero enhancer calls.
    Off,
    /// Explicit request for the tool's official native enhancer.
    Native,
    /// Explicit request for the generic Qwen-4 enhancer.
    Qwen4,
    /// Explicit user-selected VLM checkpoint reference.
    Explicit(String),
}

impl EnhancementChoice {
    /// Parses a rewriter choice string plus optional `no_enhance` shorthand flag.
    pub(crate) fn parse(raw: Option<&str>, no_enhance: bool) -> Result<Self, Error> {
        if no_enhance {
            return Ok(Self::Off);
        }
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::Auto);
        };
        if trimmed.eq_ignore_ascii_case("auto") || trimmed.eq_ignore_ascii_case("default") {
            return Ok(Self::Auto);
        }
        if trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("raw")
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("disabled")
        {
            return Ok(Self::Off);
        }
        if trimmed.eq_ignore_ascii_case("native") {
            return Ok(Self::Native);
        }
        if trimmed.eq_ignore_ascii_case("qwen4") || trimmed.eq_ignore_ascii_case("qwen-4") {
            return Ok(Self::Qwen4);
        }
        let (base, _) = model_ref::components(trimmed);
        ModelRef::parse(base).map_err(|_| {
            Error::new(
                Kind::Validation,
                "rewriter_invalid",
                format!(
                    "Prompt enhancer {trimmed:?} must be \"auto\", \"native\", \"qwen4\", \"off\", or a valid model reference."
                ),
            )
        })?;
        Ok(Self::Explicit(trimmed.to_owned()))
    }

    /// Canonical persisted representation on a project node (`Asset.rewriter`):
    /// `None` means `Auto` (unset/default); explicit overrides persist as `"off"`, `"native"`,
    /// `"qwen4"`, or the model reference.
    pub(crate) fn persisted_value(&self) -> Option<String> {
        match self {
            Self::Auto => None,
            Self::Off => Some("off".to_owned()),
            Self::Native => Some("native".to_owned()),
            Self::Qwen4 => Some("qwen4".to_owned()),
            Self::Explicit(r) => Some(r.clone()),
        }
    }

    /// Stable key fragment included in prompt-enhancement cache / basis digests so switching
    /// enhancer choice (`auto` vs `native` vs `qwen4` vs explicit ref) always invalidates stale drafts.
    pub(crate) fn basis_key(&self) -> &str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Native => "native",
            Self::Qwen4 => "qwen4",
            Self::Explicit(r) => r.as_str(),
        }
    }
}

/// Resolved enhancement plan for a specific `(choice, tool)` pair before execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ResolvedEnhancer {
    /// Explicitly disabled by user (`--no-enhance` / `rewriter: "off"`).
    Disabled,
    /// Tool is not eligible for automatic prompt enhancement (non-prompt / utility / VLM / `cozy/*`).
    Ineligible,
    /// Tool's declared official native prompt enhancer.
    Native(ToolRewriter),
    /// Generic Qwen-4 prompt enhancer with the tool's prompt profile.
    Qwen4,
    /// Explicit user-selected VLM checkpoint.
    Explicit(String),
}

impl ResolvedEnhancer {
    /// Human-readable enhancer label shown in UI/CLI before Render and recorded on takes.
    pub(crate) fn label(&self) -> Option<&str> {
        match self {
            Self::Disabled | Self::Ineligible => None,
            Self::Native(meta) => Some(meta.label.as_str()),
            Self::Qwen4 => Some("Qwen-4"),
            Self::Explicit(r) => Some(r.as_str()),
        }
    }

    /// Stable enhancer id (`"native"`, `"qwen4"`, or explicit ref) for cache keys and provenance.
    pub(crate) fn id(&self) -> Option<&str> {
        match self {
            Self::Disabled | Self::Ineligible => None,
            Self::Native(meta) => Some(meta.id.as_str()),
            Self::Qwen4 => Some("qwen4"),
            Self::Explicit(r) => Some(r.as_str()),
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        !matches!(self, Self::Disabled | Self::Ineligible)
    }
}

/// Splits a tool identifier (`[org/]pkg/fn[@release]`) into `(package, callable_name)`.
pub(crate) fn split_tool_id(tool_id: &str) -> (String, String) {
    let trimmed = tool_id.trim();
    let without_ver = trimmed.split('@').next().unwrap_or(trimmed);
    let without_scope = without_ver
        .strip_prefix("_/")
        .or_else(|| without_ver.strip_prefix("local/"))
        .unwrap_or(without_ver);
    match without_scope.split_once('/') {
        Some((pkg, func)) => (pkg.to_ascii_lowercase(), func.to_ascii_lowercase()),
        None => (without_scope.to_ascii_lowercase(), String::new()),
    }
}

/// Inspects `tool_id` + optional resolved `Tool` + optional `has_prompt_field` override to decide
/// eligibility and native enhancer capability from one shared source of truth.
pub(crate) fn tool_capability(
    tool_id: &str,
    resolved_tool: Option<&Tool>,
    has_prompt_field_override: Option<bool>,
    registry: &Registry,
) -> (bool, Option<ToolRewriter>) {
    let builtin_tool = registry.tool_of(tool_id);
    let effective_tool = resolved_tool.or(builtin_tool.as_ref());
    let (pkg, func) = split_tool_id(tool_id);
    let native = resolved_tool
        .and_then(|t| t.native_rewriter.clone())
        .or_else(|| builtin_tool.as_ref().and_then(|t| t.native_rewriter.clone()))
        .or_else(|| {
            // Also check non-UI built-in callables (e.g. `ideogram-4-6/generate` when only
            // `ideogram-4-6/image` carries a `tool` card) so headless `cozy run` uses the exact
            // same official native enhancer as the Canvas tool.
            let iface = ::api::interface::Interface::parse(&registry.find(&pkg)?.interface).ok()?;
            let callable = iface
                .callables
                .iter()
                .find(|c| func.is_empty() || c.name.eq_ignore_ascii_case(&func))?;
            let models: Vec<::api::calcifer::tool::ToolModel> = callable
                .models
                .iter()
                .map(|slot| ::api::calcifer::tool::ToolModel {
                    slot: slot.param.clone(),
                    default: slot.default.clone(),
                    family: None,
                    kind: None,
                    class: (!slot.class.is_empty()).then(|| slot.class.clone()),
                    weights: slot.weights,
                })
                .collect();
            tool::native_rewriter_for_callable(&pkg, "", &iface, callable, &models)
        });
    let eligible = if let Some(has_prompt) = has_prompt_field_override {
        tool::callable_enhancement_eligible(&pkg, &func, has_prompt)
    } else if let Some(t) = effective_tool {
        tool::enhancement_eligible(t)
    } else {
        tool::callable_enhancement_eligible(&pkg, &func, true)
    };
    (eligible, native)
}

/// Resolves `(choice, tool)` into the concrete enhancer to run (or `Disabled` / `Ineligible`).
pub(crate) fn resolve_enhancer(
    choice: &EnhancementChoice,
    tool_id: &str,
    resolved_tool: Option<&Tool>,
    has_prompt_field_override: Option<bool>,
    registry: &Registry,
) -> Result<ResolvedEnhancer, Error> {
    if matches!(choice, EnhancementChoice::Off) {
        return Ok(ResolvedEnhancer::Disabled);
    }
    let (eligible, native) = tool_capability(tool_id, resolved_tool, has_prompt_field_override, registry);
    if !eligible {
        return Ok(ResolvedEnhancer::Ineligible);
    }
    match choice {
        EnhancementChoice::Off => Ok(ResolvedEnhancer::Disabled),
        EnhancementChoice::Auto => match native {
            Some(meta) => Ok(ResolvedEnhancer::Native(meta)),
            None => Ok(ResolvedEnhancer::Qwen4),
        },
        EnhancementChoice::Native => match native {
            Some(meta) => Ok(ResolvedEnhancer::Native(meta)),
            None => Err(Error::new(
                Kind::Validation,
                "rewriter_unsupported",
                format!(
                    "Tool `{tool_id}` does not declare a native prompt enhancer; use \"auto\" or \"qwen4\" instead."
                ),
            )),
        },
        EnhancementChoice::Qwen4 => Ok(ResolvedEnhancer::Qwen4),
        EnhancementChoice::Explicit(r) => Ok(ResolvedEnhancer::Explicit(r.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choice_parsing_supports_auto_off_native_qwen4_and_model_ref() {
        assert_eq!(EnhancementChoice::parse(None, false).unwrap(), EnhancementChoice::Auto);
        assert_eq!(EnhancementChoice::parse(Some("auto"), false).unwrap(), EnhancementChoice::Auto);
        assert_eq!(EnhancementChoice::parse(Some("default"), false).unwrap(), EnhancementChoice::Auto);
        assert_eq!(EnhancementChoice::parse(Some("off"), false).unwrap(), EnhancementChoice::Off);
        assert_eq!(EnhancementChoice::parse(Some("raw"), false).unwrap(), EnhancementChoice::Off);
        assert_eq!(EnhancementChoice::parse(Some("native"), true).unwrap(), EnhancementChoice::Off);
        assert_eq!(EnhancementChoice::parse(Some("native"), false).unwrap(), EnhancementChoice::Native);
        assert_eq!(EnhancementChoice::parse(Some("qwen4"), false).unwrap(), EnhancementChoice::Qwen4);
        assert_eq!(
            EnhancementChoice::parse(Some("qwen/qwen3.5-9b@0.2.0"), false).unwrap(),
            EnhancementChoice::Explicit("qwen/qwen3.5-9b@0.2.0".to_owned())
        );
        assert!(EnhancementChoice::parse(Some("not a ref!!!"), false).is_err());
    }

    #[test]
    fn owner_decision_2026_12_18_auto_prefers_native_and_falls_back_to_qwen4() {
        // Native image tools default to their official enhancer on Auto.
        for tool_id in [
            "minimax-h3-image/generate",
            "p-h3-image/generate",
            "ideogram-4-6/generate",
            "qwen-image-2/image",
        ] {
            let resolved = resolve_enhancer(&EnhancementChoice::Auto, tool_id, None, None, crate::rewrite::test_registry()).unwrap();
            assert!(
                matches!(resolved, ResolvedEnhancer::Native(_)),
                "expected native enhancer for {tool_id}, got {resolved:?}"
            );
            // Explicit Qwen-4 override is honored on native-capable tools.
            let q4 = resolve_enhancer(&EnhancementChoice::Qwen4, tool_id, None, None, crate::rewrite::test_registry()).unwrap();
            assert_eq!(q4, ResolvedEnhancer::Qwen4);
            // Opt-out disables enhancement.
            let off = resolve_enhancer(&EnhancementChoice::Off, tool_id, None, None, crate::rewrite::test_registry()).unwrap();
            assert_eq!(off, ResolvedEnhancer::Disabled);
        }

        // MiniMax H3 VIDEO and SDXL have no official native enhancer -> Auto falls back to Qwen-4 (cl-1428).
        for tool_id in ["minimax-h3/generate", "minimax-h3/edit", "sdxl/image"] {
            let resolved = resolve_enhancer(&EnhancementChoice::Auto, tool_id, None, None, crate::rewrite::test_registry()).unwrap();
            assert_eq!(
                resolved,
                ResolvedEnhancer::Qwen4,
                "expected Qwen-4 fallback for {tool_id}"
            );
            // Requesting native explicitly on a tool without one fails loudly.
            assert!(resolve_enhancer(&EnhancementChoice::Native, tool_id, None, None, crate::rewrite::test_registry()).is_err());
        }

        // Utility / VLM / non-prompt tools are ineligible (never recursively enhanced).
        for tool_id in [
            "qwen4/ask",
            "qwen3.5/ask",
            "cozy/edit",
            "cozy/frame",
            "sdxl/upscale",
            "minimax-h3/quantize",
            "hunyuan-image-3/think",
        ] {
            let resolved = resolve_enhancer(&EnhancementChoice::Auto, tool_id, None, None, crate::rewrite::test_registry()).unwrap();
            assert_eq!(
                resolved,
                ResolvedEnhancer::Ineligible,
                "expected Ineligible for {tool_id}"
            );
        }
    }
}
