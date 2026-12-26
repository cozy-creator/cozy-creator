//! Target-model `PROMPT_GUIDE.md` resolution and official native rewriter planning/unwrapping
//! (`cl-1454`, moved out of `crates/calcifer/src/enhance.rs` in `cl-1496`).

use api::canonical_prompt::CanonicalPrompt;
use cozy_plugin_spec::{
    ModelSpec, NativeOutputUnwrapSpec, NativeRewriterSpec, NativeSystemPrompt, NativeUserFormat,
    SlotSpec, ph3_upsampler::edits_picture_1,
};
use serde_json::{Map, Value};

/// Fallback Markdown prompting guide used when neither the caller nor the target model supplies one.
pub const DEFAULT_FALLBACK_GUIDE: &str = "\
You write and format prompts for generative image and video models.\n\
Given a JSON request with `prompt` and optional ordered `media` slots (plus attached images in slot order 1..N):\n\
- When `media` is empty (text-to-image / text-to-video): if the user's draft is brief, expand concrete, visually helpful details (framing, lighting, atmosphere, textures, and natural environment) that fulfill the user's premise, while strictly preserving any explicit medium/style, restraint words (`minimalist`, `empty`, `clean`), and exact quoted text (never drifting stylized art into photorealism or adding clutter to minimalist scenes).\n\
- When `media` is non-empty (image editing / multi-reference): stay strictly grounded in what is visible in the attached media plus only the changes the user requested, preserving every `media[].label` verbatim without dropping any attached media or inventing unrequested props, outfits, or text.\n\
Output ONLY the final prompt text with no headings, markdown fences, or commentary.";

/// Default Qwen-4 checkpoint derived from `cozy_model_catalog::models::qwen4::SPEC`.
pub fn default_qwen4_checkpoint() -> &'static str {
    cozy_model_catalog::models::qwen4::SPEC
        .slots
        .iter()
        .find(|s| s.name == "model")
        .and_then(|s| s.default_ref)
        .expect("qwen4 catalog spec must declare a default model slot")
}

/// Split a target model identifier (`"_/minimax-h3-image/generate"`, `"flux.3-klein/image@0.13.2"`,
/// `"minimax-h3-image/generate#ckpt"`, or bare `"flux.3-klein"`) into `(package, entrypoint)`.
pub fn split_target_model(target: &str) -> (String, Option<String>) {
    let trimmed = target.trim();
    let without_hash = trimmed.split('#').next().unwrap_or(trimmed).trim();
    let without_ver = without_hash.split('@').next().unwrap_or(without_hash).trim();
    let without_root = without_ver.strip_prefix("_/").unwrap_or(without_ver);
    match without_root.split_once('/') {
        Some((pkg, ep)) if !pkg.is_empty() && !ep.is_empty() => {
            (pkg.to_owned(), Some(ep.to_owned()))
        }
        _ => (without_root.to_owned(), None),
    }
}

/// Resolve the effective Markdown prompting guide:
/// 1. Caller-supplied `guide` (when non-empty),
/// 2. Built-in `ModelSpec.prompt_guide` (`PROMPT_GUIDE.md`) for `target_model`,
/// 3. [`DEFAULT_FALLBACK_GUIDE`].
pub fn resolve_guide(caller_guide: Option<&str>, target_model: Option<&str>) -> String {
    if let Some(guide) = caller_guide.map(str::trim).filter(|s| !s.is_empty()) {
        return guide.to_owned();
    }
    if let Some(target) = target_model.map(str::trim).filter(|s| !s.is_empty()) {
        let (pkg, _) = split_target_model(target);
        if let Some(spec) = cozy_model_catalog::find_spec(&pkg) {
            if let Some(guide) = spec.prompt_guide.map(str::trim).filter(|s| !s.is_empty()) {
                return guide.to_owned();
            }
        }
    }
    DEFAULT_FALLBACK_GUIDE.to_owned()
}

/// Fully resolved official native prompt-rewriter execution plan.
#[derive(Clone, Debug, PartialEq)]
pub struct OfficialPlan {
    pub target: &'static str,
    pub label: String,
    pub checkpoint: String,
    pub loras: Vec<String>,
    pub system: String,
    pub user: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    pub presence_penalty: Option<f32>,
    pub thinking: bool,
    pub stop: Vec<String>,
    pub unwrap: NativeOutputUnwrapSpec,
}

fn find_slot<'a>(spec: &'a ModelSpec, entrypoint: Option<&str>, leaf: &str) -> Option<&'a SlotSpec> {
    if let Some(ep_name) = entrypoint
        && let Some(ep) = spec.entrypoint(ep_name)
    {
        let slots = ep.slots.unwrap_or(spec.slots);
        return slots.iter().find(|s| s.name.eq_ignore_ascii_case(leaf));
    }
    for ep in spec.entrypoints {
        let slots = ep.slots.unwrap_or(spec.slots);
        if let Some(found) = slots.iter().find(|s| s.name.eq_ignore_ascii_case(leaf)) {
            return Some(found);
        }
    }
    spec.slots.iter().find(|s| s.name.eq_ignore_ascii_case(leaf))
}

/// Resolve the official native prompt rewriter plan for `target_model` from `cozy-model-catalog`.
pub fn resolve_official_plan(
    target_model: Option<&str>,
    canonical: &CanonicalPrompt,
    has_images: bool,
    checkpoint_override: Option<&str>,
    loras_override: &[String],
) -> Result<OfficialPlan, String> {
    let target = target_model
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "mode=\"official\" requires `target_model`".to_owned())?;
    let (pkg, entrypoint) = split_target_model(target);
    let spec = cozy_model_catalog::find_spec(&pkg)
        .ok_or_else(|| format!("unknown target_model {target:?} for official prompt enhancer"))?;
    let nr = spec
        .prompting
        .native_rewriter
        .ok_or_else(|| format!("no official prompt enhancer is declared for {target}"))?;
    if let Some(ep) = entrypoint.as_deref() {
        if !nr.applies_to_entrypoint(ep) {
            return Err(format!(
                "official prompt enhancer does not apply to {pkg}/{ep}"
            ));
        }
        if let Some(ep_spec) = spec.entrypoint(ep) {
            let ep_slots = ep_spec.slots.unwrap_or(spec.slots);
            if !nr.matches_slots(|want| {
                ep_slots
                    .iter()
                    .any(|s| s.name.eq_ignore_ascii_case(want))
            }) {
                return Err(format!(
                    "official prompt enhancer does not apply to {pkg}/{ep}"
                ));
            }
        }
    }

    let checkpoint = if let Some(ov) = checkpoint_override.map(str::trim).filter(|s| !s.is_empty())
    {
        let matched_slot = nr
            .slots_for(has_images)
            .iter()
            .find_map(|want| find_slot(spec, entrypoint.as_deref(), want));
        api::model_ref::with_components(ov, matched_slot.map_or(&[], |slot| slot.components))
    } else {
        nr.slots_for(has_images)
            .iter()
            .find_map(|want| {
                let slot = find_slot(spec, entrypoint.as_deref(), want)?;
                let default_ref = slot.default_ref?.trim();
                (!default_ref.is_empty())
                    .then(|| api::model_ref::with_components(default_ref, slot.components))
            })
            .ok_or_else(|| format!("official prompt enhancer slot is unavailable for {target}"))?
    };

    let loras = loras_override.to_vec();

    let (system, user) = format_official_prompts(&nr, canonical, has_images);
    let label = if nr.label.trim().is_empty() {
        "Official".to_owned()
    } else {
        nr.label.trim().to_owned()
    };

    Ok(OfficialPlan {
        target: nr.target,
        label,
        checkpoint,
        loras,
        system,
        user,
        max_tokens: if has_images {
            nr.edit_max_tokens.unwrap_or(nr.max_tokens)
        } else {
            nr.max_tokens
        },
        temperature: if has_images {
            nr.edit_temperature.unwrap_or(nr.temperature)
        } else {
            nr.temperature
        },
        top_p: nr.top_p,
        top_k: nr.top_k.map(i64::from),
        presence_penalty: if has_images {
            nr.edit_presence_penalty.or(nr.presence_penalty)
        } else {
            nr.presence_penalty
        },
        thinking: nr.thinking.unwrap_or(false),
        stop: nr.stop.iter().map(|s| (*s).to_owned()).collect(),
        unwrap: nr.unwrap,
    })
}

/// Format `(system, user)` turns according to a [`NativeRewriterSpec`].
pub fn format_official_prompts(
    cfg: &NativeRewriterSpec,
    canonical: &CanonicalPrompt,
    has_images: bool,
) -> (String, String) {
    let sys_spec = if has_images {
        cfg.system_i2i
    } else {
        cfg.system_t2i
    };
    let system = match sys_spec {
        NativeSystemPrompt::Default => String::new(),
        NativeSystemPrompt::Static(text) => text.to_owned(),
    };
    let fmt = if has_images {
        cfg.user_i2i
    } else {
        cfg.user_t2i
    };
    let draft = canonical.prompt.as_str();
    let user = match fmt {
        NativeUserFormat::Default | NativeUserFormat::PlainDraft => draft.to_owned(),
        NativeUserFormat::Template {
            template,
            default_aspect_ratio,
        } => {
            let ar = canonical
                .aspect_ratio
                .as_deref()
                .or(default_aspect_ratio)
                .unwrap_or("1:1");
            template
                .replace("{draft}", draft)
                .replace("{aspect_ratio}", ar)
        }
        NativeUserFormat::OptionalAspectPrefix { prefix, sep } => match &canonical.aspect_ratio {
            Some(ar) => format!("{prefix}{ar}{sep}{draft}"),
            None => draft.to_owned(),
        },
        NativeUserFormat::MediaHeaderPrefix {
            item_template,
            draft_prefix,
        } => {
            let mut out = String::new();
            for m in canonical
                .media
                .iter()
                .filter(|m| m.kind.eq_ignore_ascii_case("image"))
            {
                out.push_str(&item_template.replace("{n}", &m.slot.to_string()));
            }
            let trimmed = draft.trim();
            if let Some(prefix) = draft_prefix
                && edits_picture_1(canonical.is_edit(), canonical.media.len())
            {
                let lead = prefix.trim_end();
                if !trimmed.starts_with(lead) && !trimmed.starts_with("subject_definitions:") {
                    out.push_str(prefix);
                }
            }
            out.push_str(trimmed);
            out
        }
    };
    (system, user)
}

/// Structured result of unwrapping a native prompt rewriter's output envelope (`xs-291`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeUnwrapResult {
    pub prompt: String,
    pub aspect_ratio: Option<String>,
}

/// Unwraps structured output envelopes emitted by official native prompt enhancers, preserving
/// prompt text AND any declared aspect-ratio parameter (`aspect_key` taking precedence over
/// `ratio_follow_key`).
pub fn unwrap_native_output_structured(
    cfg: NativeOutputUnwrapSpec,
    raw: &str,
) -> NativeUnwrapResult {
    let cleaned = api::think::strip_think_blocks(raw);
    let trimmed = cleaned.trim();
    match cfg {
        NativeOutputUnwrapSpec::None => NativeUnwrapResult {
            prompt: trimmed.to_owned(),
            aspect_ratio: None,
        },
        NativeOutputUnwrapSpec::Ph3Upsampler => NativeUnwrapResult {
            prompt: cozy_plugin_spec::ph3_upsampler::validate_ph3_upsampler_output(raw, false)
                .unwrap_or_else(|| trimmed.to_owned()),
            aspect_ratio: None,
        },
        NativeOutputUnwrapSpec::JsonField(keys) => NativeUnwrapResult {
            prompt: extract_json_string_field(trimmed, keys).unwrap_or_else(|| trimmed.to_owned()),
            aspect_ratio: None,
        },
        NativeOutputUnwrapSpec::LastJsonObject {
            prompt_keys,
            aspect_key,
            ratio_follow_key,
        } => {
            let Some(map) =
                api::param_inference::extract_last_json_object_with_any_key(trimmed, prompt_keys)
            else {
                return NativeUnwrapResult {
                    prompt: trimmed.to_owned(),
                    aspect_ratio: None,
                };
            };
            let prompt = first_non_empty_string(&map, prompt_keys)
                .unwrap_or_else(|| trimmed.to_owned());
            let extract_aspect = |key: Option<&str>| -> Option<String> {
                let k = key?;
                let raw_val = map.get(k)?.as_str()?.trim();
                api::param_inference::is_valid_aspect_ratio(raw_val).then(|| raw_val.to_owned())
            };
            let aspect_ratio =
                extract_aspect(aspect_key).or_else(|| extract_aspect(ratio_follow_key));
            NativeUnwrapResult {
                prompt,
                aspect_ratio,
            }
        }
    }
}

/// Unwraps structured output envelopes emitted by official native prompt enhancers.
pub fn unwrap_native_output(cfg: NativeOutputUnwrapSpec, raw: &str) -> String {
    unwrap_native_output_structured(cfg, raw).prompt
}

fn extract_json_string_field(text: &str, keys: &[&str]) -> Option<String> {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(text) {
        return first_non_empty_string(&map, keys);
    }
    api::param_inference::extract_last_json_object_with_any_key(text, keys)
        .and_then(|map| first_non_empty_string(&map, keys))
}

fn first_non_empty_string(map: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    for &key in keys {
        if let Some(s) = map.get(key).and_then(Value::as_str).map(str::trim)
            && !s.is_empty()
        {
            return Some(s.to_owned());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_t2i() -> CanonicalPrompt {
        CanonicalPrompt {
            prompt: "a red panda riding a skateboard".into(),
            media: Vec::new(),
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: Some("16:9".into()),
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            canvas_expansion: None,
        }
    }

    #[test]
    fn resolve_guide_prefers_explicit_then_builtin_then_fallback() {
        assert_eq!(
            resolve_guide(Some("# Custom Guide"), Some("minimax-h3-image/generate")),
            "# Custom Guide"
        );
        let mm_guide = resolve_guide(None, Some("minimax-h3-image/generate"));
        assert!(mm_guide.contains("<Picture 1>"));
        assert_eq!(resolve_guide(None, None), DEFAULT_FALLBACK_GUIDE);
        assert_eq!(
            resolve_guide(None, Some("acme/unknown-model/generate")),
            DEFAULT_FALLBACK_GUIDE
        );
    }

    #[test]
    fn resolve_official_plan_appends_ph3_prompt_upsampler_component_and_handles_overrides() {
        let t2i = sample_t2i();
        let ph3 = resolve_official_plan(Some("p-h3-image/generate"), &t2i, false, None, &[])
            .expect("p-h3-image official plan");
        assert_eq!(ph3.target, "qwen3.5/ask");
        assert_eq!(ph3.checkpoint, "prunaai/p-h3-image@0.2.1:prompt_upsampler");

        let ph3_unqual = resolve_official_plan(
            Some("p-h3-image/generate"),
            &t2i,
            false,
            Some("prunaai/p-h3-image@0.2.2"),
            &[],
        )
        .expect("unqualified override inherits :prompt_upsampler");
        assert_eq!(
            ph3_unqual.checkpoint,
            "prunaai/p-h3-image@0.2.2:prompt_upsampler"
        );

        let klein = resolve_official_plan(Some("flux.3-klein/image"), &t2i, false, None, &[])
            .expect("flux.3-klein official plan");
        assert_eq!(
            klein.checkpoint,
            "black-forest-labs/flux-3-klein-upsampler@0.2.0"
        );

        let qwen_t2i = resolve_official_plan(Some("qwen-image-2/image"), &t2i, false, None, &[])
            .expect("qwen-image-2 T2I official plan");
        assert_eq!(qwen_t2i.target, "qwen3.5/ask");
        assert_eq!(
            qwen_t2i.checkpoint,
            "pottokao/qwen-image-2.1-pe-t2i-abliterated@0.1.0"
        );

        let qwen_i2i = resolve_official_plan(Some("qwen-image-2/image"), &t2i, true, None, &[])
            .expect("qwen-image-2 I2I official plan");
        assert_eq!(
            qwen_i2i.checkpoint,
            "darrellbest/qwen-image-2.1-pe-i2i-abliterated@0.1.0"
        );

        let mm = resolve_official_plan(Some("minimax-h3-image/generate"), &t2i, false, None, &[])
            .expect("minimax-h3-image official plan");
        assert_eq!(mm.checkpoint, "minimaxai/minimax-h3-image-pe@0.1.0");
        // Calcifer sends that checkpoint by its name, so that a quote reads it: the same plan.
        for (target, has_images, plan) in [("p-h3-image/generate", false, &ph3), ("flux.3-klein/image", false, &klein), ("qwen-image-2/image", false, &qwen_t2i), ("qwen-image-2/image", true, &qwen_i2i), ("minimax-h3-image/generate", false, &mm)] {
            assert_eq!(&resolve_official_plan(Some(target), &t2i, has_images, Some(&plan.checkpoint), &[]).unwrap(), plan);
        }

        assert!(
            resolve_official_plan(Some("flux.3-klein/upscale"), &t2i, false, None, &[]).is_err(),
            "flux.3-klein/upscale is excluded from official rewriter"
        );
        assert!(
            resolve_official_plan(Some("orbit/orbit"), &t2i, false, None, &[]).is_err(),
            "orbit/orbit declares no official rewriter"
        );
    }

    #[test]
    fn unwrap_native_output_handles_json_and_tags() {
        assert_eq!(
            unwrap_native_output(
                NativeOutputUnwrapSpec::JsonField(&["expanded_caption", "prompt"]),
                "<think>plan</think>{\"expanded_caption\":\"Crisp scene.\"}"
            ),
            "Crisp scene."
        );
        assert_eq!(
            unwrap_native_output(
                NativeOutputUnwrapSpec::LastJsonObject {
                    prompt_keys: &["rewritten_prompt"],
                    aspect_key: Some("wh_ratio"),
                    ratio_follow_key: None,
                },
                "draft {\"rewritten_prompt\":\"old\"}\n{\"rewritten_prompt\":\"final\"}"
            ),
            "final"
        );
    }

    #[test]
    fn unwrap_native_output_structured_extracts_wh_ratio_and_ratio_follow() {
        let spec = NativeOutputUnwrapSpec::LastJsonObject {
            prompt_keys: &["rewritten_prompt", "rewrited_prompt", "prompt"],
            aspect_key: Some("wh_ratio"),
            ratio_follow_key: Some("ratio_follow"),
        };

        // 1. `wh_ratio` extracted and takes precedence over `ratio_follow`.
        let r1 = unwrap_native_output_structured(
            spec,
            r#"{"rewritten_prompt":"A wide panoramic sunset.","wh_ratio":"16:9","ratio_follow":"1:1"}"#,
        );
        assert_eq!(r1.prompt, "A wide panoramic sunset.");
        assert_eq!(r1.aspect_ratio.as_deref(), Some("16:9"));

        // 2. Falls back to `ratio_follow` when `wh_ratio` is absent or non-ratio.
        let r2 = unwrap_native_output_structured(
            spec,
            r#"{"rewritten_prompt":"A tall portrait.","wh_ratio":"auto","ratio_follow":"9:16"}"#,
        );
        assert_eq!(r2.prompt, "A tall portrait.");
        assert_eq!(r2.aspect_ratio.as_deref(), Some("9:16"));

        // 3. Non-ratio `ratio_follow` sentinel (e.g. `"follow"` or boolean) yields `None`.
        let r3 = unwrap_native_output_structured(
            spec,
            r#"{"rewritten_prompt":"Keep composition.","ratio_follow":"follow"}"#,
        );
        assert_eq!(r3.prompt, "Keep composition.");
        assert_eq!(r3.aspect_ratio, None);
    }

    #[test]
    fn ph3_official_plan_formats_inline_i2i_media_headers_without_stray_newlines() {
        let mk = |prompt: &str, count: usize| CanonicalPrompt {
            prompt: prompt.into(),
            media: (1..=count)
                .map(|slot| api::canonical_prompt::CanonicalMedia {
                    slot,
                    role: if slot == 1 { "edit".into() } else { "reference".into() },
                    kind: "image".into(),
                    label: format!("<Picture {slot}>"),
                    asset: format!("sha256:{slot:04}"),
                    description: None,
                    character_group: None,
                    sheet_kind: None,
                    pinned: true,
                })
                .collect(),
            edit_mode: None,
            negative_prompt: None,
            aspect_ratio: None,
            duration_s: None,
            generate_audio: None,
            hear_source_audio: None,
            canvas_expansion: None,
        };

        let single = resolve_official_plan(
            Some("p-h3-image/generate"),
            &mk("turn the sky into golden sunset", 1),
            true,
            None,
            &[],
        )
        .expect("p-h3-image i2i plan");
        assert_eq!(
            single.user,
            "<Picture 1>: <__media__>Edit <Picture 1>. turn the sky into golden sunset"
        );
        assert_eq!(single.unwrap, NativeOutputUnwrapSpec::Ph3Upsampler);

        let multi = resolve_official_plan(
            Some("p-h3-image/generate"),
            &mk("put the red scarf from <Picture 2> onto <Picture 1>", 2),
            true,
            None,
            &[],
        )
        .expect("p-h3-image multi-picture i2i plan");
        assert_eq!(
            multi.user,
            "<Picture 1>: <__media__><Picture 2>: <__media__>Edit <Picture 1>. put the red scarf from <Picture 2> onto <Picture 1>"
        );

        let already_prefixed = resolve_official_plan(
            Some("p-h3-image/generate"),
            &mk("Edit <Picture 1>. add falling snow", 1),
            true,
            None,
            &[],
        )
        .expect("no double Edit prefix");
        assert_eq!(
            already_prefixed.user,
            "<Picture 1>: <__media__>Edit <Picture 1>. add falling snow"
        );

        // `<name>` only uses a picture (#4806).
        let mut plain = mk("<Picture 1> reads in a cafe", 1);
        plain.media[0].role = "reference".into();
        let plain = resolve_official_plan(Some("p-h3-image/generate"), &plain, true, None, &[]).unwrap();
        assert_eq!(plain.user, "<Picture 1>: <__media__><Picture 1> reads in a cafe");
    }
}
