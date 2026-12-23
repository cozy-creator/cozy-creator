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
//! An enhancer this build has no runtime for (Owner decision 2026-12-22: enhancers "are optional after
//! all") — or one that hits an operational failure like OOM/capacity while running under `Auto` —
//! is skipped with an explicit note and the run continues with the original prompt. Cancellation
//! always propagates, and an enhancer the user explicitly named (`Native`, `Qwen4`, `Explicit`) or
//! explicitly invoked via Enhance always fails loudly with its typed error.

use ::api::{
    builtins::BuiltinUnavailable,
    calcifer::tool::{self, Tool, ToolRewriter},
    error::{Error, Kind, LlmUnavailable},
    model_ref::{self, ModelRef},
};

/// Said once on a run whose automatic enhancement was skipped.
pub(crate) const SKIPPED_NOTE: &str =
    "Prompt enhancement skipped: no enhancer is available yet; rendered with your original prompt.";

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
    /// `Auto` picked an enhancer no runtime can serve: the original prompt is sent ([`SKIPPED_NOTE`]).
    Unavailable,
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
            Self::Disabled | Self::Ineligible | Self::Unavailable => None,
            Self::Native(meta) => Some(meta.label.as_str()),
            Self::Qwen4 => Some("Qwen-4"),
            Self::Explicit(r) => Some(r.as_str()),
        }
    }

    /// Stable enhancer id (`"native"`, `"qwen4"`, or explicit ref) for cache keys and provenance.
    pub(crate) fn id(&self) -> Option<&str> {
        match self {
            Self::Disabled | Self::Ineligible | Self::Unavailable => None,
            Self::Native(meta) => Some(meta.id.as_str()),
            Self::Qwen4 => Some("qwen4"),
            Self::Explicit(r) => Some(r.as_str()),
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        !matches!(self, Self::Disabled | Self::Ineligible | Self::Unavailable)
    }

    /// The callable that would run this enhancer for `tool_id`; None when nothing would run.
    fn target(&self, tool_id: &str) -> Option<String> {
        match self {
            Self::Disabled | Self::Ineligible | Self::Unavailable => None,
            Self::Native(_) => {
                let (pkg, entrypoint) = crate::rewrite::parse_tool_parts(tool_id);
                let config = ::api::prompt_compiler::resolve_native_rewriter_config(&pkg, None, &entrypoint);
                Some(::api::prompt_compiler::native_rewriter_target(config.as_ref()).to_owned())
            }
            Self::Qwen4 => Some(crate::vlm::QWEN4_ASK.to_owned()),
            Self::Explicit(r) => Some(crate::rewrite::explicit_enhancer_target(r).to_owned()),
        }
    }

    /// This pick, held to whether a runtime exists for it (`::api::builtins::servable`).
    pub(crate) fn when_servable(self, choice: &EnhancementChoice, tool_id: &str) -> Result<Self, Error> {
        let servable = self.servable(tool_id);
        self.settle(choice, servable)
    }

    pub(crate) fn servable(&self, tool_id: &str) -> Result<(), BuiltinUnavailable> {
        self.target(tool_id).map_or(Ok(()), |target| ::api::builtins::servable(&target))
    }

    fn settle(self, choice: &EnhancementChoice, servable: Result<(), BuiltinUnavailable>) -> Result<Self, Error> {
        match servable {
            Ok(()) => Ok(self),
            Err(_) if matches!(choice, EnhancementChoice::Auto) => Ok(Self::Unavailable),
            Err(why) => Err(unavailable(self.label().unwrap_or("prompt enhancer"), why)),
        }
    }
}

/// The refusal of an enhancer no runtime can serve. `Validation`: asking again changes nothing.
pub(crate) fn unavailable(label: &str, why: BuiltinUnavailable) -> Error {
    Error::new(Kind::Validation, why.code(), format!("{label} can't enhance prompts yet: {why}."))
        .remedy("Render with your original prompt: leave the enhancer on auto, or turn it off.")
}

/// Decides whether an enhancement error during a render should gracefully fall back to the
/// original prompt with an explicit user-facing note (`Some((is_warning, message))`), or abort the
/// render with the typed error (`None`).
///
/// - Only [`EnhancementChoice::Auto`] may fall back; explicit choices (`Native`, `Qwen4`,
///   `Explicit`) always return `None` so their typed error reaches the caller.
/// - Cancellation (`"canceled"` / `"cancelled"`) always returns `None` so stop signals are never
///   swallowed.
/// - [`LlmUnavailable::CODE`] emits the standard informational [`SKIPPED_NOTE`]; operational
///   failures (OOM, capacity, `vlm_run_failed`, etc.) emit a warning note naming the exact error
///   code and message so the render can proceed cleanly with the original prompt.
pub(crate) fn auto_enhance_fallback_note(
    choice: &EnhancementChoice,
    err: &Error,
) -> Option<(bool, String)> {
    if !matches!(choice, EnhancementChoice::Auto) {
        return None;
    }
    if matches!(err.code.as_str(), "canceled" | "cancelled") {
        return None;
    }
    if matches!(err.code.as_str(), LlmUnavailable::CODE | BuiltinUnavailable::UNMIGRATED_CODE) {
        Some((false, SKIPPED_NOTE.to_owned()))
    } else {
        Some((
            true,
            format!(
                "Automatic prompt enhancement skipped ({}): {} Rendered with your original prompt.",
                err.code, err.message
            ),
        ))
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
) -> (bool, Option<ToolRewriter>) {
    let builtin_tool = ::api::builtins::tool_of(tool_id);
    let effective_tool = resolved_tool.or(builtin_tool.as_ref());
    let (pkg, func) = split_tool_id(tool_id);
    let native = resolved_tool
        .and_then(|t| t.native_rewriter.clone())
        .or_else(|| builtin_tool.as_ref().and_then(|t| t.native_rewriter.clone()))
        .or_else(|| {
            // Also check non-UI built-in callables (e.g. `ideogram-4-6/generate` when only
            // `ideogram-4-6/image` carries a `tool` card) so headless `cozy run` uses the exact
            // same official native enhancer as the Canvas tool.
            let bp = ::api::builtins::find(&pkg)?;
            let iface = bp.interface();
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

/// Resolves `(choice, tool)` into the enhancer to run, or why none does: `Disabled`, `Ineligible`, or
/// `Unavailable` on `Auto`. A named enhancer nothing can serve is refused with `llm_unavailable`.
pub(crate) fn resolve_enhancer(
    choice: &EnhancementChoice,
    tool_id: &str,
    resolved_tool: Option<&Tool>,
    has_prompt_field_override: Option<bool>,
) -> Result<ResolvedEnhancer, Error> {
    pick_enhancer(choice, tool_id, resolved_tool, has_prompt_field_override)?.when_servable(choice, tool_id)
}

/// The enhancer `(choice, tool)` names, whether or not a runtime exists for it.
pub(crate) fn pick_enhancer(
    choice: &EnhancementChoice,
    tool_id: &str,
    resolved_tool: Option<&Tool>,
    has_prompt_field_override: Option<bool>,
) -> Result<ResolvedEnhancer, Error> {
    if matches!(choice, EnhancementChoice::Off) {
        return Ok(ResolvedEnhancer::Disabled);
    }
    let (eligible, native) = tool_capability(tool_id, resolved_tool, has_prompt_field_override);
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
            let resolved = pick_enhancer(&EnhancementChoice::Auto, tool_id, None, None).unwrap();
            assert!(
                matches!(resolved, ResolvedEnhancer::Native(_)),
                "expected native enhancer for {tool_id}, got {resolved:?}"
            );
            // Explicit Qwen-4 override is honored on native-capable tools.
            let q4 = pick_enhancer(&EnhancementChoice::Qwen4, tool_id, None, None).unwrap();
            assert_eq!(q4, ResolvedEnhancer::Qwen4);
            // Opt-out disables enhancement.
            let off = pick_enhancer(&EnhancementChoice::Off, tool_id, None, None).unwrap();
            assert_eq!(off, ResolvedEnhancer::Disabled);
        }

        // MiniMax H3 VIDEO and SDXL have no official native enhancer -> Auto falls back to Qwen-4 (cl-1428).
        for tool_id in ["minimax-h3/generate", "minimax-h3/edit", "sdxl/image"] {
            let resolved = pick_enhancer(&EnhancementChoice::Auto, tool_id, None, None).unwrap();
            assert_eq!(
                resolved,
                ResolvedEnhancer::Qwen4,
                "expected Qwen-4 fallback for {tool_id}"
            );
            // Requesting native explicitly on a tool without one fails loudly.
            assert!(pick_enhancer(&EnhancementChoice::Native, tool_id, None, None).is_err());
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
            let resolved = pick_enhancer(&EnhancementChoice::Auto, tool_id, None, None).unwrap();
            assert_eq!(
                resolved,
                ResolvedEnhancer::Ineligible,
                "expected Ineligible for {tool_id}"
            );
        }
    }

    #[test]
    fn owner_decision_2026_12_22_auto_skips_an_unservable_enhancer_and_a_named_one_is_refused() {
        // `minimax-h3-image` has a native enhancer; `sdxl` falls back to Qwen-4.
        let named = EnhancementChoice::Explicit("qwen/qwen3.5-9b@0.2.0".to_owned());
        for (choice, tool_id) in [
            (EnhancementChoice::Auto, "minimax-h3-image/generate"),
            (EnhancementChoice::Auto, "sdxl/image"),
            (EnhancementChoice::Native, "minimax-h3-image/generate"),
            (EnhancementChoice::Qwen4, "sdxl/image"),
            (named, "sdxl/image"),
        ] {
            let picked = pick_enhancer(&choice, tool_id, None, None).unwrap();
            assert_eq!(picked.clone().settle(&choice, Ok(())).unwrap(), picked);
            let without = picked.clone().settle(&choice, Err(BuiltinUnavailable::Llm(LlmUnavailable)));
            if choice == EnhancementChoice::Auto {
                let skipped = without.clone().unwrap();
                assert_eq!(skipped, ResolvedEnhancer::Unavailable);
                assert!(!skipped.is_active() && skipped.id().is_none() && skipped.label().is_none());
            } else {
                assert_eq!(without.clone().unwrap_err().code, LlmUnavailable::CODE);
            }
            // The shared decision follows what the engine can run, not a list of its own.
            let target = picked.target(tool_id).unwrap();
            let expected = if ::api::builtins::servable(&target).is_ok() { Ok(picked) } else { without };
            assert_eq!(resolve_enhancer(&choice, tool_id, None, None), expected);
        }
    }

    #[test]
    fn auto_enhance_fallback_skips_oom_and_capacity_but_preserves_explicit_errors_and_cancel() {
        let oom = Error::new(Kind::Unavailable, "out_of_memory", "CUDA out of memory");
        let cap = Error::new(Kind::Unavailable, "vlm_run_failed", "KV cache capacity exceeded");
        let unavail = Error::new(Kind::Validation, LlmUnavailable::CODE, "no runtime");
        let cancel = Error::new(Kind::Conflict, "canceled", "Prompt enhancement was canceled.");

        // Auto falls back cleanly with a warning note on OOM / runtime failure, and info note on LlmUnavailable.
        let (warn_oom, msg_oom) = auto_enhance_fallback_note(&EnhancementChoice::Auto, &oom)
            .expect("Auto must skip on enhancer OOM rather than failing the whole render");
        assert!(warn_oom);
        assert!(msg_oom.contains("out_of_memory") && msg_oom.contains("original prompt"));

        let (warn_cap, msg_cap) = auto_enhance_fallback_note(&EnhancementChoice::Auto, &cap)
            .expect("Auto must skip on enhancer capacity/runtime failure");
        assert!(warn_cap);
        assert!(msg_cap.contains("vlm_run_failed"));

        let (warn_unavail, msg_unavail) =
            auto_enhance_fallback_note(&EnhancementChoice::Auto, &unavail)
                .expect("Auto must skip on LlmUnavailable");
        assert!(!warn_unavail);
        assert_eq!(msg_unavail, SKIPPED_NOTE);

        // Cancellation must NEVER be swallowed even under Auto.
        assert!(auto_enhance_fallback_note(&EnhancementChoice::Auto, &cancel).is_none());

        // Explicit enhancers must NEVER be silently skipped on OOM or other failures.
        for explicit in [
            EnhancementChoice::Native,
            EnhancementChoice::Qwen4,
            EnhancementChoice::Explicit("qwen/qwen3.5-9b@0.2.0".to_owned()),
        ] {
            assert!(
                auto_enhance_fallback_note(&explicit, &oom).is_none(),
                "explicit choice {explicit:?} must propagate OOM error"
            );
            assert!(
                auto_enhance_fallback_note(&explicit, &unavail).is_none(),
                "explicit choice {explicit:?} must propagate LlmUnavailable"
            );
        }
    }
}
