//! Single-authority human-readable display labels for models, packages, operations, preloads,
//! and runs (`cl-1499`).
//!
//! Computes labels once in Calcifer from declarative `cozy.package/1` metadata — consulting both
//! embedded built-in packages (`api::builtins`) and locally installed third-party `.wasm` packages
//! (`PackagesStore`) — so Web UI and CLI clients never maintain duplicated brand/model tables.

use api::{
    builtins,
    calcifer::Kind as RunKind,
    interface::{Interface, Slot, ToolRole},
    target::Published,
};

use crate::packages_store::PackagesStore;

fn slot_leaf(slot: &Slot) -> &str {
    if !slot.param.is_empty() {
        slot.param.as_str()
    } else {
        slot.path.rsplit('.').next().unwrap_or(slot.path.as_str())
    }
}

fn is_lora_slot(slot: &Slot) -> bool {
    let name = slot_leaf(slot).to_ascii_lowercase();
    name.contains("lora") || slot.class.to_ascii_lowercase().contains("lora")
}

/// Whether a callable's declared model slot is a primary checkpoint weight (as opposed to an
/// auxiliary LoRA, text encoder, VAE, prompt enhancer, or upscaler).
fn is_primary_checkpoint_slot(slot: &Slot) -> bool {
    if is_lora_slot(slot) {
        return false;
    }
    if let Some(primary) = slot.primary {
        return primary;
    }
    matches!(slot_leaf(slot), "model" | "base_model" | "full")
}

/// Format a Hugging Face / Hub repository name segment into readable words, preserving ML acronyms
/// (`MiniMax`, `LoRA`, `VAE`, `VL`, `VLM`, `PE`, `H3`, `32B`, `FP8`, etc.).
pub(crate) fn format_repo_label(repo_name: &str, trim_tuning_suffix: bool) -> String {
    let raw_parts: Vec<&str> = repo_name.split(['-', '_']).filter(|p| !p.is_empty()).collect();
    let trimmed_parts: Vec<&str> = if trim_tuning_suffix && raw_parts.len() > 3 {
        let mut kept: Vec<&str> = raw_parts
            .iter()
            .copied()
            .filter(|part| {
                !matches!(
                    part.to_ascii_lowercase().as_str(),
                    "instruct"
                        | "ultra"
                        | "uncensored"
                        | "heretic"
                        | "abliterated"
                        | "native"
                        | "mtp"
                        | "preserved"
                )
            })
            .collect();
        if kept.is_empty() {
            kept = raw_parts;
        }
        kept
    } else {
        raw_parts
    };
    trimmed_parts
        .into_iter()
        .map(|part| {
            let lower = part.to_ascii_lowercase();
            match lower.as_str() {
                "minimax" => "MiniMax".to_owned(),
                "qwen4" => "Qwen 4".to_owned(),
                "qwen3.5" => "Qwen 3.5".to_owned(),
                "qwen3" => "Qwen3".to_owned(),
                "ltx" => "LTX".to_owned(),
                "vl" => "VL".to_owned(),
                "vlm" => "VLM".to_owned(),
                "vae" => "VAE".to_owned(),
                "llm" => "LLM".to_owned(),
                "lora" => "LoRA".to_owned(),
                "pe" => "PE".to_owned(),
                "t2i" => "T2I".to_owned(),
                "i2i" => "I2I".to_owned(),
                "t2v" => "T2V".to_owned(),
                "i2v" => "I2V".to_owned(),
                "vfx" => "VFX".to_owned(),
                "sdxl" => "SDXL".to_owned(),
                "rmbg" => "RMBG".to_owned(),
                "vsr" => "VSR".to_owned(),
                "seedvr2" => "SeedVR2".to_owned(),
                "birefnet" => "BiRefNet".to_owned(),
                "controlnet" => "ControlNet".to_owned(),
                "fp8" => "FP8".to_owned(),
                "fp4" => "FP4".to_owned(),
                "int8" => "INT8".to_owned(),
                "nvfp4" => "NVFP4".to_owned(),
                _ => {
                    let bytes = part.as_bytes();
                    let is_size = bytes.len() >= 2
                        && bytes[..bytes.len() - 1].iter().all(u8::is_ascii_digit)
                        && matches!(bytes[bytes.len() - 1], b'b' | b'B' | b'k' | b'K');
                    let is_code = (bytes.len() == 2 || bytes.len() == 3)
                        && bytes[0].is_ascii_alphabetic()
                        && bytes[1].is_ascii_digit()
                        && bytes[1..].iter().all(|b| b.is_ascii_alphanumeric());
                    if is_size || is_code {
                        part.to_ascii_uppercase()
                    } else {
                        let mut chars = part.chars();
                        match chars.next() {
                            Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
                            None => String::new(),
                        }
                    }
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Appends a clear component role when a download operation targets a single auxiliary component
/// (e.g. `vae_encoder` on `minimaxai/minimax-h3-image`), so it is never confused with the main
/// model checkpoint (Owner decision 2026-12-18).
pub(crate) fn disambiguate_component_label(label: String, components: &[String]) -> String {
    if components.len() != 1 || label.is_empty() {
        return label;
    }
    let lower = label.to_ascii_lowercase();
    let component = components[0].as_str();
    let suffix = match component {
        "vae_encoder" if !lower.contains("vae") => Some(" (VAE Encoder)"),
        "vae_decoder" if !lower.contains("vae") => Some(" (VAE Decoder)"),
        "vae" if !lower.contains("vae") => Some(" (VAE)"),
        "audio_vae" if !lower.contains("vae") => Some(" (Audio VAE)"),
        "text_encoder" | "text_encoder_2" if !lower.contains("text encoder") => Some(" (Text Encoder)"),
        "upscaler" if !lower.contains("upscaler") => Some(" (Upscaler)"),
        "fl2va_turbo" | "ref2va_turbo" | "fl2va_regenerate" if !lower.contains("lora") => Some(" LoRA"),
        _ => None,
    };
    match suffix {
        Some(tag) => format!("{label}{tag}"),
        None => label,
    }
}

/// Whether `subject` names an auxiliary weight (LoRA, PE, VAE, upscaler, text encoder) that a
/// collapsed parent `label` omitted.
fn prefer_subject_label(label: &str, subject: &str) -> bool {
    if label.is_empty() || subject.is_empty() {
        return false;
    }
    let subj = subject.to_ascii_lowercase();
    let lbl = label.to_ascii_lowercase();
    if subj.contains("lora") && !lbl.contains("lora") {
        return true;
    }
    if has_pe_token(&subj) && !lbl.contains("pe") && !lbl.contains("enhancer") {
        return true;
    }
    if subj.contains("upscaler") && !lbl.contains("upscaler") {
        return true;
    }
    if subj.contains("text-encoder") && !lbl.contains("text encoder") {
        return true;
    }
    if subj.contains("vae") && !lbl.contains("vae") {
        return true;
    }
    false
}

fn has_pe_token(lower: &str) -> bool {
    lower
        .split(['-', '_', '/', '@'])
        .any(|segment| segment == "pe")
}

struct MatchedAux {
    param: String,
    class: String,
    slot_label: Option<String>,
}

fn find_slot_in_interface(interface: &Interface, repo_no_ver: &str) -> Option<Result<(), MatchedAux>> {
    let mut aux: Option<MatchedAux> = None;
    for callable in &interface.callables {
        for slot in &callable.models {
            let matches = slot
                .default
                .as_deref()
                .and_then(|d| d.split('@').next())
                .is_some_and(|d| d.eq_ignore_ascii_case(repo_no_ver));
            if !matches {
                continue;
            }
            if is_primary_checkpoint_slot(slot) {
                return Some(Ok(()));
            }
            if aux.is_none() {
                aux = Some(MatchedAux {
                    param: slot_leaf(slot).to_owned(),
                    class: slot.class.clone(),
                    slot_label: slot.label.clone(),
                });
            }
        }
    }
    aux.map(Err)
}

fn lookup_slot_globally(
    repo_no_ver: &str,
    packages: Option<&PackagesStore>,
) -> Option<Result<String, MatchedAux>> {
    let mut matched_aux: Option<MatchedAux> = None;
    for builtin in builtins::all() {
        if let Some(found) = find_slot_in_interface(&builtin.interface(), repo_no_ver) {
            match found {
                Ok(()) => return Some(Ok(builtin.title())),
                Err(aux) => {
                    if matched_aux.is_none() {
                        matched_aux = Some(aux);
                    }
                }
            }
        }
    }
    if let Some(store) = packages {
        let manifests = store.installed_manifests();
        for (title, iface) in manifests.values() {
            if let Some(found) = find_slot_in_interface(iface, repo_no_ver) {
                match found {
                    Ok(()) => return Some(Ok(title.clone())),
                    Err(aux) => {
                        if matched_aux.is_none() {
                            matched_aux = Some(aux);
                        }
                    }
                }
            }
        }
    }
    matched_aux.map(Err)
}

fn is_auxiliary_subject(subject: &str, packages: Option<&PackagesStore>) -> bool {
    let repo_raw = subject.trim().strip_prefix("hf://").unwrap_or(subject.trim());
    let repo_no_ver = repo_raw.split('@').next().unwrap_or(repo_raw);
    if repo_no_ver.is_empty() {
        return false;
    }
    matches!(lookup_slot_globally(repo_no_ver, packages), Some(Err(_)))
}

fn package_title(pkg: &str, packages: Option<&PackagesStore>) -> Option<String> {
    if pkg.is_empty() {
        return None;
    }
    if let Some(builtin) = builtins::find(pkg) {
        return Some(builtin.title());
    }
    packages.and_then(|store| store.installed_title(pkg))
}

/// Human-readable name for a model or package preload, derived from declarative `cozy.package/1`
/// metadata across both embedded built-ins and installed third-party `.wasm` packages.
///
/// Primary default checkpoints resolve to their package title; auxiliary LoRAs, text encoders,
/// VAEs, prompt enhancers, and upscalers are disambiguated so distinct weights never collapse to
/// the same label (Owner decision 2026-12-18).
pub(crate) fn human_model_label(
    package: &str,
    model: &str,
    packages: Option<&PackagesStore>,
) -> String {
    let pkg_base = package.trim().split('@').next().unwrap_or("");
    let pkg = pkg_base.strip_prefix("_/").unwrap_or(pkg_base);
    let repo_raw = model.trim().strip_prefix("hf://").unwrap_or(model.trim());
    let repo_no_ver = repo_raw.split('@').next().unwrap_or(repo_raw);
    let repo_name = repo_no_ver
        .split_once('/')
        .map(|(_, rest)| rest.split('/').next().unwrap_or(rest))
        .unwrap_or(repo_no_ver);

    let mut matched_aux: Option<MatchedAux> = None;
    if !repo_no_ver.is_empty() {
        if let Some(builtin) = builtins::find(pkg) {
            if let Some(found) = find_slot_in_interface(&builtin.interface(), repo_no_ver) {
                match found {
                    Ok(()) => return builtin.title(),
                    Err(aux) => matched_aux = Some(aux),
                }
            }
        } else if !pkg.is_empty()
            && let Some(store) = packages
            && let Some((_, title, iface)) = store.cached_package(pkg)
            && let Some(found) = find_slot_in_interface(&iface, repo_no_ver)
        {
            match found {
                Ok(()) => return title,
                Err(aux) => matched_aux = Some(aux),
            }
        }

        if matched_aux.is_none() && pkg.is_empty()
            && let Some(found) = lookup_slot_globally(repo_no_ver, packages)
        {
            match found {
                Ok(title) => return title,
                Err(aux) => matched_aux = Some(aux),
            }
        }
    }

    if !repo_name.is_empty() {
        let is_text_encoder = matched_aux.as_ref().is_some_and(|aux| {
            aux.param.contains("text_encoder") || aux.class.to_ascii_lowercase().contains("textencoder")
        });
        let formatted = format_repo_label(repo_name, is_text_encoder);
        if !formatted.is_empty() {
            if let Some(aux) = matched_aux {
                let lower = formatted.to_ascii_lowercase();
                let class_lower = aux.class.to_ascii_lowercase();
                if aux.param.contains("lora") || class_lower.contains("lora") {
                    return if lower.contains("lora") {
                        formatted
                    } else {
                        format!("{formatted} LoRA")
                    };
                }
                if is_text_encoder {
                    return if lower.contains("text encoder") {
                        formatted
                    } else {
                        format!("{formatted} (Text Encoder)")
                    };
                }
                if aux.param.contains("upsampler") || aux.param.contains("expander") {
                    return if lower.contains("pe")
                        || lower.contains("upsampler")
                        || lower.contains("enhancer")
                    {
                        formatted
                    } else {
                        format!("{formatted} (Upsampler)")
                    };
                }
                if aux.param == "vae_encoder" {
                    return if lower.contains("vae") {
                        formatted
                    } else {
                        format!("{formatted} (VAE Encoder)")
                    };
                }
                if aux.param == "vae" {
                    return if lower.contains("vae") {
                        formatted
                    } else {
                        format!("{formatted} (VAE)")
                    };
                }
                if aux.param.contains("upscaler") {
                    return if lower.contains("upscaler") {
                        formatted
                    } else {
                        format!("{formatted} (Upscaler)")
                    };
                }
                if let Some(label) = aux.slot_label.as_deref().map(str::trim).filter(|s| !s.is_empty())
                    && !lower.contains(&label.to_ascii_lowercase())
                {
                    return format!("{formatted} ({label})");
                }
            }
            return formatted;
        }
    }

    if let Some(title) = package_title(pkg, packages) {
        return title;
    }
    pkg.strip_prefix("local/").unwrap_or(pkg).to_owned()
}

/// Human-readable display label for a [`api::calcifer::Readied`] preload item.
pub(crate) fn for_readied(
    package: &str,
    model: &str,
    components: &[String],
    packages: Option<&PackagesStore>,
) -> String {
    let label = human_model_label(package, model, packages);
    disambiguate_component_label(label, components)
}

/// Human-readable display label for a machine [`api::calcifer::Operation`] (download or install).
pub(crate) fn for_operation(
    kind: &str,
    subject: &str,
    components: &[String],
    speculative_label: &str,
    packages: Option<&PackagesStore>,
) -> String {
    if !speculative_label.is_empty()
        && !prefer_subject_label(speculative_label, subject)
        && !(kind == "download" && is_auxiliary_subject(subject, packages))
    {
        return disambiguate_component_label(speculative_label.to_owned(), components);
    }
    if kind == "download" {
        let base = human_model_label("", subject, packages);
        return disambiguate_component_label(base, components);
    }
    // Package install operation: resolve declared title for built-in or installed `.wasm` packages,
    // falling back to the clean package name without `_/` or `local/`.
    let pkg_base = subject.trim().split('@').next().unwrap_or("");
    let pkg = pkg_base.strip_prefix("_/").unwrap_or(pkg_base);
    if let Some(title) = package_title(pkg, packages) {
        return title;
    }
    pkg.strip_prefix("local/").unwrap_or(pkg).to_owned()
}

/// Human-readable display label for a [`api::calcifer::Run`].
///
/// Only populated for `RunKind::Call`; non-call runs (`warm`, `update`, `remove`, `here`)
/// leave `display_label` empty so callers show their own action target directly.
pub(crate) fn for_run(kind: RunKind, target: &str, packages: Option<&PackagesStore>) -> String {
    if kind != RunKind::Call {
        return String::new();
    }
    for_call_target(target, packages, true)
}

/// Human-readable display label for another computer's [`api::calcifer::ClientRun`].
///
/// Encrypted project runs report empty `function` and empty `models` and therefore return `""`.
/// Uses the model/package title (never the `"Prompt Enhancer"` role alias) so loading stages
/// display e.g. `"Loading Qwen4"` rather than `"Loading Prompt Enhancer"`.
pub(crate) fn for_client_run(
    function: &str,
    models: &[String],
    running: bool,
    bytes_left: u64,
    packages: Option<&PackagesStore>,
) -> String {
    if !running && bytes_left > 0 && !models.is_empty() {
        return models
            .iter()
            .map(|m| human_model_label("", m, packages))
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(", ");
    }
    if !function.trim().is_empty() {
        let label = for_call_target(function, packages, false);
        if !label.is_empty() {
            return label;
        }
    }
    if !models.is_empty() {
        return models
            .iter()
            .map(|m| human_model_label("", m, packages))
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(", ");
    }
    String::new()
}

fn looks_like_filesystem_path(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    raw.starts_with('.')
        || raw.starts_with('/')
        || raw.contains('\\')
        || raw.contains(':')
        || raw.contains("..")
        || lower.ends_with(".wasm")
        || lower.ends_with(".py")
        || lower.ends_with(".exe")
}

fn for_call_target(
    raw: &str,
    packages: Option<&PackagesStore>,
    allow_enhancer_alias: bool,
) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains(char::is_whitespace) || trimmed.contains('→') {
        return String::new();
    }
    let no_ver = trimmed.split('@').next().unwrap_or(trimmed).trim();
    if no_ver.is_empty() || looks_like_filesystem_path(no_ver) {
        return String::new();
    }

    // Parse canonical `org/package[/function]` or `package[/function]` targets.
    let (pkg, func): (String, Option<String>) = if let Ok(parsed) = Published::parse(no_ver) {
        (parsed.package, parsed.function)
    } else {
        let stripped = no_ver.strip_prefix("local/").unwrap_or(no_ver);
        match stripped.split_once('/') {
            Some((p, f)) => (p.to_owned(), Some(f.to_owned())),
            None => (stripped.to_owned(), None),
        }
    };

    if let Some(builtin) = builtins::find(&pkg) {
        if allow_enhancer_alias && is_trusted_prompt_enhancer(&builtin.interface(), func.as_deref()) {
            return "Prompt Enhancer".to_owned();
        }
        return builtin.title();
    }

    // Installed third-party `.wasm` packages resolve to their declared package title and are
    // never permitted to spoof the built-in `"Prompt Enhancer"` label.
    if let Some(store) = packages
        && let Some(title) = store.installed_title(&pkg)
    {
        return title;
    }

    // Generic fallback for uninstalled targets (only clean package slugs, never filesystem paths).
    let slug = pkg
        .strip_prefix("_/")
        .or_else(|| pkg.strip_prefix("local/"))
        .unwrap_or(&pkg);
    let base = slug.rsplit('/').next().unwrap_or(slug);
    let normalized = normalize_hyphenated_version(base);
    format_repo_label(&normalized, false)
}

fn is_trusted_prompt_enhancer(interface: &Interface, function: Option<&str>) -> bool {
    let callable = match function {
        Some(name) => interface
            .callables
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(name)),
        None if interface.callables.len() == 1 => interface.callables.first(),
        None => None,
    };
    callable.is_some_and(|c| c.ephemeral && c.effective_role() == ToolRole::Llm)
}

/// Converts version hyphens like `ideogram-4-6` into `ideogram-4.6` for cleaner fallback display.
fn normalize_hyphenated_version(input: &str) -> String {
    let parts: Vec<&str> = input.split('-').collect();
    if parts.len() < 2 {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len());
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            let prev = parts[idx - 1];
            let both_single_digit = prev.len() == 1
                && part.len() == 1
                && prev.as_bytes()[0].is_ascii_digit()
                && part.as_bytes()[0].is_ascii_digit();
            out.push(if both_single_digit { '.' } else { '-' });
        }
        out.push_str(part);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packages_store::InstallInput;

    fn minimal_wasm() -> Vec<u8> {
        b"\0asm\x01\x00\x00\x00".to_vec()
    }

    #[test]
    fn resolves_builtin_run_and_ephemeral_llm_labels_declaratively() {
        assert_eq!(for_run(RunKind::Call, "_/qwen4/ask", None), "Prompt Enhancer");
        assert_eq!(for_run(RunKind::Call, "qwen3.5/ask", None), "Prompt Enhancer");
        // Caption, chat, quantize, and non-enhancer LLM entrypoints must NOT display as "Prompt Enhancer".
        assert_eq!(for_run(RunKind::Call, "_/qwen4/caption", None), "Qwen4");
        assert_eq!(for_run(RunKind::Call, "_/qwen3.5/caption", None), "Qwen3.5");
        assert_eq!(for_run(RunKind::Call, "_/qwen3.6/caption", None), "Qwen3.6");
        assert_eq!(for_run(RunKind::Call, "_/qwen3/ask", None), "Qwen3");
        assert_eq!(for_run(RunKind::Call, "_/qwen3.6/ask", None), "Qwen3.6");
        assert_eq!(for_run(RunKind::Call, "_/qwen4/write", None), "Qwen4");
        assert_eq!(for_run(RunKind::Call, "_/flux-2/image", None), "FLUX.2 Klein");
        assert_eq!(for_run(RunKind::Call, "minimax-h3/generate", None), "MiniMax H3");
        for non_call in [RunKind::Warm, RunKind::Update, RunKind::Remove, RunKind::Here] {
            assert_eq!(
                for_run(non_call, "_/flux-2/image", None),
                "",
                "non-call run kind {non_call:?} must leave display_label empty",
            );
        }
        assert_eq!(for_run(RunKind::Call, "file → org/model", None), "");
        // Filesystem paths (relative, absolute, Windows, .wasm/.py) must never leak path segments.
        for path_target in [
            "./secret-dir/pkg.wasm",
            "secret-dir/pkg.wasm",
            "/Users/alice/private/tool.py",
            r"C:\Users\alice\secret\pkg.wasm",
            "../escape/tool",
        ] {
            assert_eq!(
                for_run(RunKind::Call, path_target, None),
                "",
                "path target {path_target:?} must not leak into display_label",
            );
        }
    }

    #[test]
    fn resolves_third_party_wasm_package_labels_from_packages_store() {
        let dir = tempfile::tempdir().unwrap();
        let store = PackagesStore::new(dir.path().to_path_buf());
        let interface_doc = serde_json::json!({
            "format": "cozy.package/1",
            "package": "acme/prism-gen",
            "release": "1.0.0",
            "functions": [
                {
                    "name": "render",
                    "description": "Render stylized frames with Prism Gen",
                    "tool": { "label": "Prism Render", "named": "frame" },
                    "accelerator": true,
                    "request": { "fields": [{ "name": "prompt", "type": "str" }] },
                    "result": { "fields": [{ "name": "image", "type": { "asset": "image" } }] },
                    "models": [
                        {
                            "parameter": "checkpoint",
                            "path": "render.models.checkpoint",
                            "default": "acme/prism-v2-base@1.0.0",
                            "primary": true
                        },
                        {
                            "parameter": "style_lora",
                            "path": "render.models.style_lora",
                            "default": "acme/prism-ink-style@1.0.0",
                            "class": "LoRA"
                        }
                    ]
                },
                {
                    "name": "rewrite",
                    "description": "Internal prompt helper",
                    "role": "llm",
                    "ephemeral": true,
                    "no_enhance": true,
                    "accelerator": true,
                    "request": { "fields": [{ "name": "prompt", "type": "str" }] },
                    "result": { "fields": [{ "name": "text", "type": "str" }] },
                    "models": []
                }
            ]
        });
        store
            .install(InstallInput {
                package: "acme/prism-gen".into(),
                version: "1.0.0".into(),
                summary: "Prism Gen stylized renderer".into(),
                wasm_bytes: minimal_wasm(),
                expected_sha256: None,
                interface_doc,
                wit_version: None,
                signature: None,
                origin: None,
            })
            .unwrap();

        // Run targets resolve declared title for user tool; third-party `.wasm` declaring
        // `role: "llm", ephemeral: true` must NEVER spoof `"Prompt Enhancer"`.
        assert_eq!(for_run(RunKind::Call, "acme/prism-gen/render", Some(&store)), "Prism Gen");
        assert_eq!(for_run(RunKind::Call, "acme/prism-gen/rewrite", Some(&store)), "Prism Gen");

        // Primary model checkpoint resolves to the package title; LoRA slot stays disambiguated.
        assert_eq!(human_model_label("", "acme/prism-v2-base", Some(&store)), "Prism Gen");
        assert_eq!(
            human_model_label("", "acme/prism-ink-style", Some(&store)),
            "Prism Ink Style LoRA"
        );

        // Operations & Readied items resolve cleanly too.
        assert_eq!(
            for_operation("install", "acme/prism-gen", &[], "", Some(&store)),
            "Prism Gen"
        );
        assert_eq!(
            for_operation("download", "acme/prism-v2-base", &["vae_encoder".into()], "", Some(&store)),
            "Prism Gen (VAE Encoder)"
        );
        // Auxiliary subject is never collapsed onto an overarching speculative package title.
        assert_eq!(
            for_operation("download", "acme/prism-ink-style", &[], "Prism Gen", Some(&store)),
            "Prism Ink Style LoRA"
        );

        // Cache invalidates cleanly on uninstall so removed packages stop resolving to old titles.
        store.uninstall("acme", "prism-gen").unwrap();
        assert_eq!(human_model_label("", "acme/prism-v2-base", Some(&store)), "Prism V2 Base");
    }

    #[test]
    fn client_run_labels_respect_encrypted_runs_and_downloading_models() {
        assert_eq!(for_client_run("", &[], true, 0, None), "");
        assert_eq!(for_client_run("_/flux-2/image", &[], true, 0, None), "FLUX.2 Klein");
        // Client runs name the underlying model ("Qwen4") for loading stages, not "Prompt Enhancer".
        assert_eq!(for_client_run("_/qwen4/ask", &[], true, 0, None), "Qwen4");
        assert_eq!(
            for_client_run(
                "_/minimax-h3/generate",
                &["minimaxai/minimax-h3".into(), "alibaba-pai/minimax-h3-turbo-lora".into()],
                false,
                1024,
                None,
            ),
            "MiniMax H3, MiniMax H3 Turbo LoRA"
        );
    }
}
